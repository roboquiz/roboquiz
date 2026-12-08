#!/usr/bin/env bash
set -e

export DISPLAY="${DISPLAY:-:0}"

if [[ -z "${XAUTHORITY:-}" || ! -r "${XAUTHORITY}" ]]; then
    uid="$(id -u)"
    for candidate in \
        "/run/user/${uid}/gdm/Xauthority" \
        "${HOME}/.Xauthority"
    do
        if [[ -r "$candidate" ]]; then
            export XAUTHORITY="$candidate"
            break
        fi
    done
fi

if ! xrandr --listmonitors >/dev/null 2>&1; then
    echo "无法打开显示器 ${DISPLAY}。请在这台天轶本机图形桌面登录后再运行，或手动指定：" >&2
    echo "  DISPLAY=:0 XAUTHORITY=/run/user/\$(id -u)/gdm/Xauthority $0 $*" >&2
    exit 1
fi

exec python3 "$(dirname "$0")/app.py" "$@"
