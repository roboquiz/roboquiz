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
        print(b.get("real_patch_file") or "")
        print(b.get("upstream_subdir") or "")
        break
else:
    raise SystemExit(f"Unknown baseline: {name}")
PY
)"

URL="${ROBOQUIZ_UPSTREAM_REPO:-${ROBOEXAM_UPSTREAM_REPO:-$(echo "$META" | sed -n "1p")}}"
COMMIT="$(echo "$META" | sed -n "2p")"
PATCH="$(echo "$META" | sed -n "3p")"
REAL_PATCH="$(echo "$META" | sed -n "4p")"
SUBDIR="$(echo "$META" | sed -n "5p")"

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
    echo "Could not fetch the pinned $NAME commit. Set ROBOQUIZ_UPSTREAM_REPO to a Git mirror or checkout that provides it." >&2
    exit 2
  fi
fi
CURRENT_HEAD="$(git -C "$TARGET_DIR" rev-parse HEAD 2>/dev/null || true)"
if [ "$CURRENT_HEAD" != "$COMMIT" ]; then
  git -C "$TARGET_DIR" checkout --detach "$COMMIT"
fi

if [ -n "$REAL_PATCH" ] && git -C "$TARGET_DIR" apply --reverse --check "$REPO_ROOT/$REAL_PATCH" 2>/dev/null; then
  echo "Patches for $NAME ($REAL_PATCH) are already applied."
else
  if [ -n "$PATCH" ]; then
    if git -C "$TARGET_DIR" apply --reverse --check "$REPO_ROOT/$PATCH" 2>/dev/null; then
      echo "Patch $PATCH is already applied."
    else
      echo "Applying patch $PATCH..."
      git -C "$TARGET_DIR" apply "$REPO_ROOT/$PATCH"
    fi
  fi
  if [ -n "$REAL_PATCH" ]; then
    echo "Applying real-robot patch $REAL_PATCH..."
    git -C "$TARGET_DIR" apply "$REPO_ROOT/$REAL_PATCH"
  fi
fi

_link_rel() {
  local src_dir="$1"
  local link_path="$2"
  mkdir -p "$(dirname "$link_path")"
  local rel_target
  rel_target="$(python3 -c 'import os, sys; print(os.path.relpath(sys.argv[1], sys.argv[2]))' "$src_dir" "$(dirname "$link_path")")"
  if [ -L "$link_path" ] || [ ! -e "$link_path" ]; then
    ln -sfn "$rel_target" "$link_path"
  fi
}

case "$NAME" in
  irasim)
    _link_rel "$TARGET_DIR" "$SCRIPT_DIR/acwm/irasim/vendor/IRASim"
    ;;
  anypos_reader)
    _link_rel "$TARGET_DIR" "$SCRIPT_DIR/acwm/anypos_reader/AnyPos"
    ;;
  xvla)
    [ -d "$TARGET_DIR/policy/X_VLA/xvla" ] && _link_rel "$TARGET_DIR/policy/X_VLA/xvla" "$SCRIPT_DIR/policies/xvla/xvla"
    ;;
  pi05)
    [ -d "$TARGET_DIR/policy/Pi_05/openpi" ] && _link_rel "$TARGET_DIR/policy/Pi_05/openpi" "$SCRIPT_DIR/policies/pi05/openpi"
    ;;
  fastwam)
    [ -d "$TARGET_DIR/policy/FastWAM/FastWAM" ] && _link_rel "$TARGET_DIR/policy/FastWAM/FastWAM" "$SCRIPT_DIR/policies/fastwam/FastWAM"
    ;;
  hyvla)
    _link_rel "$TARGET_DIR" "$SCRIPT_DIR/policies/hyvla/Hy-Embodied-0.5-VLA"
    ;;
  openwam)
    [ -d "$TARGET_DIR/policy/OpenWAM/OpenWAM" ] && _link_rel "$TARGET_DIR/policy/OpenWAM/OpenWAM" "$SCRIPT_DIR/policies/openwam/OpenWAM"
    ;;
  lingbot_vla)
    [ -d "$TARGET_DIR/policy/LingBot_VLA/lingbot_vla" ] && _link_rel "$TARGET_DIR/policy/LingBot_VLA/lingbot_vla" "$SCRIPT_DIR/policies/lingbot_vla/lingbot_vla"
    ;;
esac

echo "Baseline $NAME prepared at $TARGET_DIR (commit $COMMIT)."
if [ -n "$SUBDIR" ]; then
  echo "Relevant policy subdir inside clone: $TARGET_DIR/$SUBDIR"
fi
