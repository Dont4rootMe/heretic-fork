#!/usr/bin/env bash
#
# One-time migration: move a sibling base checkpoint into the heretic bundle layout
#   models/Qwen3.5-27B          ->  models/Qwen3.5-27B-heretic/base
#
# Usage (from repo root):
#   ./scripts/nest_legacy_base_into_heretic_bundle.sh
#   ./scripts/nest_legacy_base_into_heretic_bundle.sh /path/to/models/Qwen3.5-27B-heretic
#
# If adapter_config.json exists under the bundle, base_model_name_or_path is set to "./base".
#
set -Eeuo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$SCRIPT_DIR"

BUNDLE="${1:-$SCRIPT_DIR/models/Qwen3.5-27B-heretic}"
BUNDLE="$(cd "$(dirname "$BUNDLE")" && pwd)/$(basename "$BUNDLE")"

if [[ ! -d "$BUNDLE" ]]; then
    echo "ERROR: bundle directory does not exist: $BUNDLE" >&2
    exit 1
fi

name="$(basename "$BUNDLE")"
if [[ "$name" != *-heretic ]]; then
    echo "ERROR: bundle path should end with -heretic (got: $name)" >&2
    exit 1
fi

base_slug="${name%-heretic}"
LEGACY_BASE="$(dirname "$BUNDLE")/$base_slug"

if [[ ! -d "$LEGACY_BASE" ]]; then
    echo "Nothing to do: no legacy base dir at: $LEGACY_BASE"
    exit 0
fi

if [[ -e "$BUNDLE/base" ]]; then
    echo "ERROR: $BUNDLE/base already exists. Remove or rename it before migrating." >&2
    exit 1
fi

# Avoid mixing a merged full model in the bundle root with a new base/ tree (huge duplicate).
if [[ -f "$BUNDLE/config.json" ]] && [[ ! -f "$BUNDLE/adapter_config.json" ]]; then
    if find "$BUNDLE" -maxdepth 1 -name '*.safetensors' -print -quit | grep -q .; then
        echo "ERROR: $BUNDLE looks like a merged full checkpoint (weights in bundle root, no adapter_config.json)." >&2
        echo "  Move those files aside or use a fresh SAVE_DIR, then re-run. To override: FORCE=1 $0 \"$BUNDLE\"" >&2
        if [[ "${FORCE:-0}" != "1" ]]; then
            exit 1
        fi
        echo "[warn] FORCE=1: migrating anyway; you may want to delete redundant merged shards under the bundle root."
    fi
fi

echo "Moving:"
echo "  from: $LEGACY_BASE"
echo "  to:   $BUNDLE/base"
mv "$LEGACY_BASE" "$BUNDLE/base"

cfg="$BUNDLE/adapter_config.json"
if [[ -f "$cfg" ]]; then
    echo "Patching base_model_name_or_path in $cfg -> ./base"
    python3 - <<PY
import json
path = "$cfg"
with open(path, encoding="utf-8") as f:
    d = json.load(f)
d["base_model_name_or_path"] = "./base"
with open(path, "w", encoding="utf-8") as f:
    json.dump(d, f, indent=2)
    f.write("\n")
PY
    echo "Done."
else
    echo "No adapter_config.json in bundle (OK if you only moved weights)."
fi

echo "Migration complete. Base checkpoint is now at: $BUNDLE/base"
