"""
Minimal console chat for a locally-saved HuggingFace model.

Usage:
    python chat.py <model_path> [--max-new-tokens 512] [--temperature 0.7]
                                [--system "You are a helpful assistant."]
                                [--dtype bfloat16|float16|auto]
                                [--device-map auto|cuda|cpu]
                                [--original]   # original (base) model, not heretic
                                [--thinking]   # Qwen3.5+: enable long chain-of-thought

Type /reset to clear history, /exit (or Ctrl-D) to quit.

Bundle layout (produced by scripts/decensor.py via HERETIC_BUNDLE_DIR):
    <bundle>/
      # HERETIC MODEL lives at the bundle root:
      #   - merged full weights (config.json + *.safetensors),  OR
      #   - LoRA adapter (adapter_config.json + adapter_model.*)
      base/                             # ORIGINAL Hub snapshot (canonical name)
      <any subdir with config.json>/    # also accepted as the original
      adapter_config.json               # if present, base path is read from here too
"""

from __future__ import annotations

import argparse
import json
import os
import signal
import sys
from pathlib import Path

import torch
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    StoppingCriteria,
    StoppingCriteriaList,
    TextStreamer,
)


class InterruptCriteria(StoppingCriteria):
    """Stop generation when an asynchronous flag is raised (e.g. by SIGINT)."""

    def __init__(self) -> None:
        self.triggered = False

    def __call__(self, input_ids, scores, **kwargs) -> bool:  # noqa: ARG002
        return self.triggered


def _find_original_path(bundle_root: Path) -> Path | None:
    """Locate the original (base) checkpoint inside a heretic bundle."""
    canonical = bundle_root / "base"
    if (canonical / "config.json").exists():
        return canonical

    candidates = []
    for sub in sorted(bundle_root.iterdir()):
        if sub.is_dir() and (sub / "config.json").exists():
            candidates.append(sub)
    if len(candidates) == 1:
        return candidates[0]
    if len(candidates) > 1:
        print(
            "[chat] WARN: multiple candidate base checkpoints in bundle:",
            ", ".join(str(c.name) for c in candidates),
        )
        print("       Rename the correct one to 'base/' to disambiguate.")
        return None

    adapter_cfg = bundle_root / "adapter_config.json"
    if adapter_cfg.exists():
        try:
            data = json.loads(adapter_cfg.read_text())
        except Exception:
            data = {}
        ref = data.get("base_model_name_or_path")
        if ref:
            path = Path(ref)
            if not path.is_absolute():
                path = (bundle_root / path).resolve()
            if (path / "config.json").exists():
                return path
    return None


def _detect_heretic_mode(bundle_root: Path) -> str:
    """
    Return the load strategy for the heretic (non-original) model:
      - "adapter": LoRA bundle (use AutoPeftModelForCausalLM on bundle_root)
      - "merged":  full heretic weights at bundle_root (use AutoModelForCausalLM)
      - "hub":     bundle_root isn't a local checkpoint (treat as HF id)
    """
    if (bundle_root / "adapter_config.json").exists():
        return "adapter"
    if (bundle_root / "config.json").exists():
        return "merged"
    return "hub"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("model_path", help="Path to a heretic bundle directory (or HF id).")
    p.add_argument("--max-new-tokens", type=int, default=512)
    p.add_argument("--temperature", type=float, default=0.7)
    p.add_argument("--top-p", type=float, default=0.9)
    p.add_argument("--system", default=None, help="Optional system prompt.")
    p.add_argument(
        "--dtype",
        choices=["auto", "bfloat16", "float16", "float32"],
        default="bfloat16",
    )
    p.add_argument("--device-map", default="auto")
    p.add_argument(
        "--no-stream",
        action="store_true",
        help="Disable token-by-token streaming.",
    )
    p.add_argument(
        "--original",
        action="store_true",
        help="Load the original (base) model nested inside the bundle, not heretic.",
    )
    p.add_argument(
        "--thinking",
        action="store_true",
        help=(
            "Qwen3.5+: pass enable_thinking=True to the chat template (long "
            "chain-of-thought). Default is off."
        ),
    )
    return p.parse_args()


def apply_chat_template_encoded(
    tokenizer,
    history: list[dict[str, str]],
    *,
    enable_thinking: bool,
) -> torch.Tensor:
    kwargs: dict = {"add_generation_prompt": True, "return_tensors": "pt"}
    try:
        out = tokenizer.apply_chat_template(history, enable_thinking=enable_thinking, **kwargs)
    except TypeError:
        out = tokenizer.apply_chat_template(history, **kwargs)

    if hasattr(out, "input_ids"):
        out = out.input_ids
    elif isinstance(out, dict) and "input_ids" in out:
        out = out["input_ids"]
    return out


def main() -> int:
    args = parse_args()

    dtype_map = {
        "auto": "auto",
        "bfloat16": torch.bfloat16,
        "float16": torch.float16,
        "float32": torch.float32,
    }
    torch_dtype = dtype_map[args.dtype]

    bundle_root_path = Path(args.model_path)
    bundle_is_local_dir = bundle_root_path.is_dir()
    bundle_root = str(bundle_root_path.resolve()) if bundle_is_local_dir else args.model_path

    load_kw = dict(
        dtype=torch_dtype,
        device_map=args.device_map,
        trust_remote_code=True,
    )

    if args.original:
        if not bundle_is_local_dir:
            raise SystemExit(
                f"[chat] --original requires a local bundle directory, got: {args.model_path}"
            )
        original_path = _find_original_path(Path(bundle_root))
        if original_path is None:
            raise SystemExit(
                f"[chat] --original: could not locate the base checkpoint inside {bundle_root}. "
                "Expected sub-directory 'base/' (preferred) or a single sub-directory with config.json."
            )
        load_path = str(original_path)
        tokenizer_path = load_path if (original_path / "tokenizer_config.json").exists() else bundle_root
        print(f"[chat] mode=ORIGINAL (base checkpoint)  path={load_path}", flush=True)
        print(f"[chat] loading tokenizer from {tokenizer_path} ...", flush=True)
        tokenizer = AutoTokenizer.from_pretrained(tokenizer_path, trust_remote_code=True)
        print(
            f"[chat] loading base model "
            f"(dtype={args.dtype}, device_map={args.device_map}) ...",
            flush=True,
        )
        model = AutoModelForCausalLM.from_pretrained(load_path, **load_kw)
    else:
        if bundle_is_local_dir:
            mode = _detect_heretic_mode(Path(bundle_root))
        else:
            mode = "hub"

        tokenizer_path = bundle_root
        if mode == "merged":
            if not (Path(bundle_root) / "tokenizer_config.json").exists():
                original_path = _find_original_path(Path(bundle_root))
                if original_path is not None:
                    tokenizer_path = str(original_path)
        elif mode == "adapter":
            if not (Path(bundle_root) / "tokenizer_config.json").exists():
                original_path = _find_original_path(Path(bundle_root))
                if original_path is not None:
                    tokenizer_path = str(original_path)

        print(f"[chat] mode=HERETIC ({mode})  bundle={bundle_root}", flush=True)
        print(f"[chat] loading tokenizer from {tokenizer_path} ...", flush=True)
        tokenizer = AutoTokenizer.from_pretrained(tokenizer_path, trust_remote_code=True)

        if mode == "adapter":
            from peft import AutoPeftModelForCausalLM

            print(
                f"[chat] loading heretic LoRA-adapter model "
                f"(dtype={args.dtype}, device_map={args.device_map}) ...",
                flush=True,
            )
            model = AutoPeftModelForCausalLM.from_pretrained(bundle_root, **load_kw)
        else:
            # "merged" (full heretic weights in bundle root) or "hub" (HF id / arbitrary path).
            print(
                f"[chat] loading {'merged heretic' if mode == 'merged' else 'model'} "
                f"(dtype={args.dtype}, device_map={args.device_map}) ...",
                flush=True,
            )
            model = AutoModelForCausalLM.from_pretrained(bundle_root, **load_kw)

    model.eval()

    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    history: list[dict[str, str]] = []
    if args.system:
        history.append({"role": "system", "content": args.system})

    print()
    think_note = "on" if args.thinking else "off (Qwen3.5+ default)"
    print(f"[chat] ready. Extended thinking: {think_note}. Commands: /reset, /exit")
    print("[chat] Ctrl-C during generation: stop reply and stay in chat. "
          "Ctrl-C at the '>>>' prompt: exit.")
    print()

    streamer = None if args.no_stream else TextStreamer(
        tokenizer, skip_prompt=True, skip_special_tokens=True
    )

    while True:
        try:
            user_input = input(">>> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break

        if not user_input:
            continue
        if user_input in ("/exit", "/quit", "/q"):
            break
        if user_input == "/reset":
            history = []
            if args.system:
                history.append({"role": "system", "content": args.system})
            print("[chat] history cleared.")
            continue

        history.append({"role": "user", "content": user_input})

        try:
            inputs = apply_chat_template_encoded(
                tokenizer,
                history,
                enable_thinking=args.thinking,
            )
        except Exception as e:
            print(f"[chat] apply_chat_template failed ({e}); falling back to plain prompt.")
            text = "\n".join(f"{m['role']}: {m['content']}" for m in history) + "\nassistant:"
            inputs = tokenizer(text, return_tensors="pt").input_ids

        inputs = inputs.to(model.device)

        stop_flag = InterruptCriteria()

        def _on_sigint(_signum, _frame):
            # Ask generation to stop at the next step; do NOT raise KeyboardInterrupt,
            # so streaming ends cleanly and we stay inside the chat loop.
            stop_flag.triggered = True

        gen_kwargs = dict(
            max_new_tokens=args.max_new_tokens,
            do_sample=args.temperature > 0.0,
            temperature=max(args.temperature, 1e-5),
            top_p=args.top_p,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
            stopping_criteria=StoppingCriteriaList([stop_flag]),
        )
        if streamer is not None:
            gen_kwargs["streamer"] = streamer

        previous_handler = signal.signal(signal.SIGINT, _on_sigint)
        try:
            with torch.inference_mode():
                out = model.generate(inputs, **gen_kwargs)
        finally:
            signal.signal(signal.SIGINT, previous_handler)

        if stop_flag.triggered:
            print()
            print("[chat] generation interrupted (Ctrl-C).")

        reply_ids = out[0, inputs.shape[1] :]
        reply = tokenizer.decode(reply_ids, skip_special_tokens=True).strip()
        if args.no_stream:
            print(reply)
        history.append({"role": "assistant", "content": reply})
        print()

    print("[chat] bye.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
