#!/usr/bin/env bash
set -euo pipefail

if [ "$#" -lt 1 ]; then
  echo "Usage: $0 <baseline_name> [target_dir]"
  echo "Available baselines:"
  python3 -c "import json; m=json.load(open(\"$(dirname "$0")/UPSTREAM_MANIFEST.json\")); print(\" \".join(b[\"name\"] for b in m[\"baselines\"]))"
  exit 1
fi

NAME="$1"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
TARGET_DIR="${2:-$SCRIPT_DIR/third_party_clones/$NAME}"

META="$(python3 - <<PY
import json
m = json.load(open("$SCRIPT_DIR/UPSTREAM_MANIFEST.json"))
for b in m["baselines"]:
    if b["name"] == "$NAME":
        print(b["upstream_url"])
        print(b["pinned_commit"])
        print(b.get("patch_file") or "")
        print(b.get("upstream_subdir") or "")
        break
else:
    raise SystemExit("Unknown baseline: $NAME")
PY
)"

URL="$(echo "$META" | sed -n "1p")"
COMMIT="$(echo "$META" | sed -n "2p")"
PATCH="$(echo "$META" | sed -n "3p")"
SUBDIR="$(echo "$META" | sed -n "4p")"

mkdir -p "$(dirname "$TARGET_DIR")"
if [ ! -d "$TARGET_DIR/.git" ]; then
  git clone "$URL" "$TARGET_DIR"
fi
git -C "$TARGET_DIR" fetch --all --tags
git -C "$TARGET_DIR" checkout "$COMMIT"

if [ -n "$PATCH" ] && [ -f "$REPO_ROOT/$PATCH" ]; then
  echo "Applying patch $PATCH..."
  git -C "$TARGET_DIR" apply "$REPO_ROOT/$PATCH"
fi

echo "Baseline $NAME prepared at $TARGET_DIR (commit $COMMIT)."
if [ -n "$SUBDIR" ]; then
  echo "Relevant policy subdir inside clone: $TARGET_DIR/$SUBDIR"
fi
