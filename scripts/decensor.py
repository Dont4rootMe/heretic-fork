"""
Non-interactive driver for `heretic`.

Monkey-patches heretic's interactive prompts (questionary) with deterministic
answers so the whole pipeline runs end-to-end:

  1) If a previous study exists -> start from scratch.
  2) After optimization -> pick the best Pareto trial (lowest refusals, then
     lowest KL-divergence).
  3) Save the LoRA adapter (and tokenizer) to --save-dir; the original Hub
     snapshot lives in ``{save_dir}/base`` (HERETIC_BUNDLE_DIR is set automatically).
  4) Exit cleanly.

Everything else (model id, quantization, n-trials, ...) is forwarded to
`heretic` as normal CLI flags.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path


def _pop_arg(flag: str) -> str | None:
    """Remove and return the value of ``--flag VALUE`` from sys.argv."""
    if flag in sys.argv:
        i = sys.argv.index(flag)
        value = sys.argv[i + 1]
        del sys.argv[i : i + 2]
        return value
    prefix = f"{flag}="
    for i, a in enumerate(sys.argv):
        if a.startswith(prefix):
            del sys.argv[i]
            return a[len(prefix) :]
    return None


save_dir = _pop_arg("--save-dir") or os.environ.get("HERETIC_SAVE_DIR")
if not save_dir:
    print("ERROR: --save-dir <path> (or HERETIC_SAVE_DIR env var) is required.")
    sys.exit(2)

save_dir = str(Path(save_dir).expanduser().resolve())
Path(save_dir).mkdir(parents=True, exist_ok=True)

# Nest the original Hub snapshot under ``{save_dir}/base``; LoRA adapter saves to ``save_dir``.
os.environ["HERETIC_BUNDLE_DIR"] = save_dir

from heretic import main as _main
from heretic import utils as _utils

_state = {"saved": False}


def _value(choice):
    return choice.value if hasattr(choice, "value") else choice


def prompt_select(message, choices):
    msg = (message or "").lower()
    titles = [getattr(c, "title", str(c)) for c in choices]
    print(f"[auto] {message}")
    for t in titles:
        print(f"       - {t}")

    if "how would you like to proceed" in msg:
        for c in choices:
            if _value(c) == "restart":
                print("[auto] -> restart")
                return "restart"
        for c in choices:
            if _value(c) == "continue":
                print("[auto] -> continue")
                return "continue"
        return _value(choices[0])

    if "which trial" in msg:
        if _state["saved"]:
            print("[auto] -> exit program")
            return ""
        print(f"[auto] -> {titles[0]}")
        return _value(choices[0])

    if "what do you want to do" in msg:
        if _state["saved"]:
            print("[auto] -> return to trial selection menu")
            return "Return to the trial selection menu"
        print("[auto] -> save the model to a local folder")
        _state["saved"] = True
        return "Save the model to a local folder"

    if "how do you want to proceed" in msg:
        for c in choices:
            if _value(c) == "adapter":
                print("[auto] -> adapter (keep base under save_dir/base)")
                return "adapter"
        for c in choices:
            if _value(c) == "merge":
                print("[auto] -> merge")
                return "merge"
        return _value(choices[0])

    print("[auto] -> <cancel>")
    return None


def prompt_path(message):
    print(f"[auto] {message} -> {save_dir}")
    return save_dir


def prompt_text(message, default="", qmark="?", unsafe=False):
    print(f"[auto] {message} -> {default!r}")
    return default


def prompt_confirm(message, default=True):
    print(f"[auto] {message} -> {default}")
    return default


def prompt_password(message):
    print(f"[auto] {message} -> <empty>")
    return ""


for mod in (_utils, _main):
    for name, fn in (
        ("prompt_select", prompt_select),
        ("prompt_path", prompt_path),
        ("prompt_text", prompt_text),
        ("prompt_confirm", prompt_confirm),
        ("prompt_password", prompt_password),
    ):
        if hasattr(mod, name):
            setattr(mod, name, fn)


if __name__ == "__main__":
    _main.run()
