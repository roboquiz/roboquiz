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

META="$(python3 - "$SCRIPT_DIR/UPSTREAM_MANIFEST.json" "$NAME" <<'PY'
import json
import sys

with open(sys.argv[1], encoding="utf-8") as stream:
    m = json.load(stream)
name = sys.argv[2]
for b in m["baselines"]:
    if b["name"] == name:
        print(b["upstream_url"])
        print(b["pinned_commit"])
        print(b.get("patch_file") or "")
        print(b.get("upstream_subdir") or "")
        break
else:
    raise SystemExit(f"Unknown baseline: {name}")
PY
)"

URL="${ROBOQUIZ_UPSTREAM_REPO:-${ROBOEXAM_UPSTREAM_REPO:-$(echo "$META" | sed -n "1p")}}"
COMMIT="$(echo "$META" | sed -n "2p")"
PATCH="$(echo "$META" | sed -n "3p")"
SUBDIR="$(echo "$META" | sed -n "4p")"

# This provisions upstream source. Large model/data assets are separate.
export GIT_LFS_SKIP_SMUDGE="${GIT_LFS_SKIP_SMUDGE:-1}"
if [[ ! "$COMMIT" =~ ^[[:xdigit:]]{40}$ ]]; then
  echo "Baseline $NAME must specify a full Git commit." >&2
  exit 2
fi
if [ ! -e "$TARGET_DIR/.git" ]; then
  if [ -d "$TARGET_DIR" ] && [ -n "$(ls -A -- "$TARGET_DIR")" ]; then
    echo "Baseline target must be an empty directory or a Git checkout." >&2
    exit 2
  fi
  git init -q -- "$TARGET_DIR"
  git -C "$TARGET_DIR" remote add origin "$URL"
fi
if ! git -C "$TARGET_DIR" cat-file -e "$COMMIT^{commit}" 2>/dev/null; then
  if ! git -C "$TARGET_DIR" fetch --no-tags --depth=1 -- "$URL" "$COMMIT"; then
    echo "Could not fetch the pinned $NAME commit. Set ROBOQUIZ_UPSTREAM_REPO (or ROBOEXAM_UPSTREAM_REPO) to a Git mirror or checkout that provides it." >&2
    exit 2
  fi
fi
git -C "$TARGET_DIR" checkout --detach "$COMMIT"

if [ -n "$PATCH" ]; then
  if git -C "$TARGET_DIR" apply --reverse --check "$REPO_ROOT/$PATCH" 2>/dev/null; then
    echo "Patch $PATCH is already applied."
  else
    echo "Applying patch $PATCH..."
    git -C "$TARGET_DIR" apply "$REPO_ROOT/$PATCH"
  fi
fi

case "$NAME" in
  irasim)
    mkdir -p "$SCRIPT_DIR/acwm/irasim/vendor"
    LINK_PATH="$SCRIPT_DIR/acwm/irasim/vendor/IRASim"
    REL_TARGET="$(python3 -c 'import os, sys; print(os.path.relpath(sys.argv[1], sys.argv[2]))' "$TARGET_DIR" "$(dirname "$LINK_PATH")")"
    if [ -L "$LINK_PATH" ] || [ ! -e "$LINK_PATH" ]; then
      ln -sfn "$REL_TARGET" "$LINK_PATH"
    fi
    ;;
  xvla)
    if [ -d "$TARGET_DIR/policy/X_VLA/xvla" ]; then
      LINK_PATH="$SCRIPT_DIR/policies/xvla/xvla"
      REL_TARGET="$(python3 -c 'import os, sys; print(os.path.relpath(sys.argv[1], sys.argv[2]))' "$TARGET_DIR/policy/X_VLA/xvla" "$(dirname "$LINK_PATH")")"
      if [ -L "$LINK_PATH" ] || [ ! -e "$LINK_PATH" ]; then
        ln -sfn "$REL_TARGET" "$LINK_PATH"
      fi
    fi
    ;;
  anypos_reader)
    LINK_PATH="$SCRIPT_DIR/acwm/anypos_reader/AnyPos"
    REL_TARGET="$(python3 -c 'import os, sys; print(os.path.relpath(sys.argv[1], sys.argv[2]))' "$TARGET_DIR" "$(dirname "$LINK_PATH")")"
    if [ -L "$LINK_PATH" ] || [ ! -e "$LINK_PATH" ]; then
      ln -sfn "$REL_TARGET" "$LINK_PATH"
    fi
    ;;
esac

echo "Baseline $NAME prepared at $TARGET_DIR (commit $COMMIT)."
if [ -n "$SUBDIR" ]; then
  echo "Relevant policy subdir inside clone: $TARGET_DIR/$SUBDIR"
fi
