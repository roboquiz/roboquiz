#!/usr/bin/env python3
"""全屏播放颜色序列，并可记录窗口绘制提交事件。"""

import argparse
import ctypes
import ctypes.util
import json
import math
import os
from pathlib import Path
import re
import signal
import subprocess
import time
import tkinter as tk

COLORS = {
    "R": "#ff0000",
    "RED": "#ff0000",
    "红": "#ff0000",
    "红色": "#ff0000",
    "Y": "#ffff00",
    "YELLOW": "#ffff00",
    "黄": "#ffff00",
    "黄色": "#ffff00",
    "B": "#0000ff",
    "BLUE": "#0000ff",
    "蓝": "#0000ff",
    "蓝色": "#0000ff",
    "G": "#00ff00",
    "GREEN": "#00ff00",
    "绿": "#00ff00",
    "绿色": "#00ff00",
}


class DisplayEvents:
    """Record Tk submissions, not physical screen flips or camera visibility."""

    def __init__(self, path, session_id, nonce):
        if not str(path).strip() or not str(session_id).strip() or not str(nonce).strip():
            raise ValueError("display events require path, session ID and nonce")
        self.path = Path(path)
        self.session_id = str(session_id)
        self.nonce = str(nonce)

    def append(self, event_type, **fields):
        record = {
            "type": event_type,
            "sessionId": self.session_id,
            "nonce": self.nonce,
            "wallTimeSec": time.time(),
            "monotonicTimeSec": time.monotonic(),
            **fields,
        }
        # The orchestrator creates the package directory. A missing/unwritable
        # path must fail instead of silently claiming that a display was logged.
        with self.path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")
            handle.flush()


class ColorAdvanceGate:
    """Advance only after this session's policy ACK and minimum display time."""

    protocol = "t1_start_sync_v1"

    def __init__(self, directory, session_id, nonce, *, color_count, duration):
        self.directory = Path(directory)
        self.session_id, self.nonce = str(session_id), str(nonce)
        session = self._read(self.directory / "session.json")
        self._identity(session)
        self.parent_pid = session.get("parentPid")
        if type(self.parent_pid) is not int or self.parent_pid <= 0:
            raise ValueError("RGB gate requires a positive parentPid")
        if type(session.get("colorCount")) is not int or session["colorCount"] != color_count:
            raise ValueError("RGB gate colorCount differs from the requested sequence")
        configured_duration = session.get("colorDurationSec")
        if (isinstance(configured_duration, bool) or not isinstance(configured_duration, (int, float))
                or not math.isclose(configured_duration, duration)):
            raise ValueError("RGB gate colorDurationSec differs from the requested duration")
        self.timeout = session.get("timeoutSec", 120.0)
        if (isinstance(self.timeout, bool) or not isinstance(self.timeout, (int, float))
                or not math.isfinite(self.timeout) or self.timeout <= 0):
            raise ValueError("RGB gate timeoutSec must be finite and positive")
        self.duration = float(duration)

    @staticmethod
    def _read(path):
        with path.open(encoding="utf-8") as handle:
            value = json.load(handle)
        if not isinstance(value, dict):
            raise ValueError(f"RGB gate file must contain an object: {path.name}")
        return value

    def _identity(self, value):
        if (value.get("protocol") != self.protocol or value.get("sessionId") != self.session_id
                or value.get("nonce") != self.nonce):
            raise ValueError("RGB gate session identity mismatch")

    def check_abort(self):
        cancel = self.directory / "cancel.json"
        if cancel.exists():
            value = self._read(cancel)
            self._identity(value)
            raise RuntimeError(f"RGB sequence cancelled: {value.get('reason', 'stop requested')}")
        try:
            os.kill(self.parent_pid, 0)
        except ProcessLookupError as exc:
            raise RuntimeError("RGB gate parent process exited") from exc

    def ready(self, index, started):
        self.check_abort()
        elapsed = time.monotonic() - started
        if elapsed >= self.timeout:
            raise TimeoutError(f"RGB color {index} inference ACK timed out after {self.timeout}s")
        path = self.directory / f"color_{index:04d}_ack.json"
        if not path.exists():
            return False
        ack = self._read(path)
        self._identity(ack)
        if type(ack.get("index")) is not int or ack["index"] != index:
            raise ValueError("RGB gate ACK color index mismatch")
        if ack.get("status") != "ok":
            raise RuntimeError(f"RGB color {index} inference failed: {ack.get('error', ack.get('status'))}")
        return elapsed >= self.duration


def parse_sequence(values):
    if len(values) == 1:
        raw = values[0].strip().upper()
        if re.fullmatch(r"[RGBY\s→>、,/_-]+", raw):
            values = re.findall(r"[RGBY]", raw)
    sequence = []
    for value in values:
        key = value.strip().upper()
        if key not in COLORS:
            raise ValueError(f"不支持颜色 {value!r}；请使用 R/G/B/Y、英文或中文颜色名")
        sequence.append(COLORS[key])
    if not sequence:
        raise ValueError("至少需要指定 1 个颜色")
    return sequence


def parse_monitors(output):
    pattern = re.compile(
        r"^\s*(\d+):\s+\S+\s+(\d+)/\d+x(\d+)/\d+([+-]\d+)([+-]\d+)\s+(\S+)"
    )
    monitors = []
    for line in output.splitlines():
        match = pattern.match(line)
        if match:
            index, width, height, x, y, name = match.groups()
            monitors.append(
                {
                    "index": int(index),
                    "name": name,
                    "width": int(width),
                    "height": int(height),
                    "x": int(x),
                    "y": int(y),
                }
            )
    return monitors


def get_monitors():
    try:
        output = subprocess.check_output(
            ["xrandr", "--listmonitors"], text=True, stderr=subprocess.STDOUT
        )
    except (FileNotFoundError, subprocess.CalledProcessError) as exc:
        raise RuntimeError(f"无法读取显示器信息，请确认 DISPLAY 环境变量正确：{exc}") from exc
    monitors = parse_monitors(output)
    if not monitors:
        raise RuntimeError("xrandr 未返回可用显示器")
    return monitors


class GlobalKeys:
    """通过 X11 查询全局按键状态，不抢占按键或窗口焦点。"""

    KEYSYMS = {"escape": 0xFF1B, "start": ord("k")}

    def __init__(self):
        library = ctypes.util.find_library("X11")
        if not library:
            raise RuntimeError("未找到 X11 库")
        self.x11 = ctypes.CDLL(library)
        self.x11.XOpenDisplay.argtypes = [ctypes.c_char_p]
        self.x11.XOpenDisplay.restype = ctypes.c_void_p
        self.x11.XKeysymToKeycode.argtypes = [ctypes.c_void_p, ctypes.c_ulong]
        self.x11.XKeysymToKeycode.restype = ctypes.c_uint
        self.x11.XQueryKeymap.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
        self.x11.XCloseDisplay.argtypes = [ctypes.c_void_p]
        self.display = self.x11.XOpenDisplay(None)
        if not self.display:
            raise RuntimeError("无法连接 X11 显示服务")
        self.keycodes = {
            name: self.x11.XKeysymToKeycode(self.display, keysym)
            for name, keysym in self.KEYSYMS.items()
        }
        if not all(self.keycodes.values()):
            self.close()
            raise RuntimeError("无法获取全局快捷键键码")

    def pressed(self):
        keys = ctypes.create_string_buffer(32)
        self.x11.XQueryKeymap(self.display, keys)
        return {
            name: bool(keys.raw[keycode // 8] & (1 << (keycode % 8)))
            for name, keycode in self.keycodes.items()
        }

    def close(self):
        if self.display:
            self.x11.XCloseDisplay(self.display)
            self.display = None


class ColorPlayer:
    def __init__(self, sequence, duration, startup_delay, monitor, events=None, advance=None):
        self.sequence = sequence
        self.duration_ms = round(duration * 1000)
        self.events = events
        self.advance = advance
        self.failure = None
        self.closed = False
        self._closed_event_written = False
        self._sequence_complete = False
        self._play_started = False
        self.current_index = -1
        try:
            self.global_keys = GlobalKeys()
            self.previous_keys = self.global_keys.pressed()
        except RuntimeError:
            self.global_keys = None
            self.previous_keys = {}
        self.root = tk.Tk()
        self.root.withdraw()
        self.root.title("颜色序列播放器")
        self.root.configure(bg="black")
        self.root.overrideredirect(True)
        geometry = (
            f"{monitor['width']}x{monitor['height']}"
            f"{monitor['x']:+d}{monitor['y']:+d}"
        )
        self.root.geometry(geometry)
        self.root.bind("<Escape>", lambda _event: self.close())
        self.root.bind("q", lambda _event: self.close())
        self.root.bind("k", lambda _event: self._manual_play())
        self.root.bind("K", lambda _event: self._manual_play())
        self.job = None
        self.root.deiconify()
        self.root.lift()
        if not self._display_event(-1, "black", "#000000"):
            return
        self.root.after(50, self._poll_global_keys)
        self.root.after(round(startup_delay * 1000), self.play)

    def _fail(self, error):
        if self.failure is None:
            self.failure = error
        # Do not continue the stimulus after losing its timing evidence.
        try:
            if self.job is not None:
                self.root.after_cancel(self.job)
            self.job = None
            self.root.configure(bg="black")
            self.root.update_idletasks()
            if self.events is not None:
                try:
                    self.events.append("player_error", index=self.current_index, error=str(error))
                    # Failure black is deliberately index -1, never a successful
                    # terminal index that the Client could mistake for completion.
                    self.events.append(
                        "display_submitted", index=-1, phase="black", color="#000000",
                        displayAcknowledgement="tk_update_idletasks_not_physical_flip",
                    )
                except Exception:
                    pass  # The original logging failure remains fatal in run().
        finally:
            self.root.quit()

    def _display_event(self, index, phase, color):
        if self.events is None:
            return True
        try:
            self.root.update_idletasks()
            self.events.append(
                "display_submitted", index=index, phase=phase, color=color,
                displayAcknowledgement="tk_update_idletasks_not_physical_flip",
            )
            return True
        except Exception as exc:
            self._fail(exc)
            return False

    def _closed_event(self):
        if self.events is None or self._closed_event_written:
            return
        self.events.append("player_closed")
        self._closed_event_written = True

    def _poll_global_keys(self):
        if self.global_keys is None or self.failure is not None or self.closed:
            return
        pressed = self.global_keys.pressed()
        if pressed["escape"] and not self.previous_keys["escape"]:
            self.close()
            return
        if pressed["start"] and not self.previous_keys["start"]:
            self._manual_play()
        self.previous_keys = pressed
        self.root.after(50, self._poll_global_keys)

    def close(self):
        if self.closed:
            return
        if self.advance is not None and not self._sequence_complete and self.failure is None:
            self._fail(RuntimeError("gated RGB sequence closed before final black"))
        self.closed = True
        try:
            self._closed_event()
        except Exception as exc:
            if self.failure is None:
                self.failure = exc
        finally:
            self.root.destroy()

    def _manual_play(self):
        if self.advance is None:
            self.play()
        elif self.events is not None and not self.closed:
            try:
                self.events.append("player_key_ignored", key="K", reason="inference_gated_sequence")
            except Exception as exc:
                self._fail(exc)

    def play(self):
        if self.failure is not None or self.closed:
            return
        if self.advance is not None:
            if self._play_started:
                return
            try:
                self.advance.check_abort()
            except Exception as exc:
                self._fail(exc)
                return
        self._play_started = True
        if self.job is not None:
            self.root.after_cancel(self.job)
        self._show(0)

    def _show(self, index):
        if self.failure is not None or self.closed:
            return
        if index == len(self.sequence):
            self.root.configure(bg="black")
            self.job = None
            if self._display_event(index, "black", "#000000"):
                self._sequence_complete = True
                if self.advance is not None:
                    self.job = self.root.after(100, self._watch_black)
            return
        self.current_index = index
        self.root.configure(bg=self.sequence[index])
        if not self._display_event(index, "color", self.sequence[index]):
            return
        if self.advance is None:
            self.job = self.root.after(self.duration_ms, self._show, index + 1)
        else:
            started = time.monotonic()
            self.job = self.root.after(50, self._wait_for_ack, index, started)

    def _wait_for_ack(self, index, started):
        if self.failure is not None or self.closed:
            return
        try:
            ready = self.advance.ready(index, started)
        except Exception as exc:
            self._fail(exc)
            return
        if ready:
            self._show(index + 1)
        else:
            self.job = self.root.after(50, self._wait_for_ack, index, started)

    def _watch_black(self):
        if self.failure is not None or self.closed:
            return
        try:
            self.advance.check_abort()
        except Exception as exc:
            self._fail(exc)
            return
        self.job = self.root.after(100, self._watch_black)

    def run(self):
        try:
            if self.failure is None:
                self.root.mainloop()
        finally:
            if self.global_keys is not None:
                self.global_keys.close()
            if self.events is not None:
                self.close()
        if self.failure is not None:
            raise RuntimeError(f"RGB display/event processing failed: {self.failure}") from self.failure


def main():
    parser = argparse.ArgumentParser(
        description="全屏依次显示任意长度的颜色序列；按 K 开始或重播，按 Esc 退出。"
    )
    parser.add_argument("colors", nargs="*", help="任意长度的颜色序列，例如：R B G R")
    parser.add_argument("--black", action="store_true", help="只显示纯黑屏并保持，直到进程被停止")
    parser.add_argument("--duration", type=float, default=2.0, help="每个颜色显示秒数（默认 2）")
    parser.add_argument("--startup-delay", type=float, default=1.0, help="打开后延迟播放秒数（默认 1）")
    parser.add_argument("--monitor", type=int, default=1, help="显示器编号（默认 1）")
    parser.add_argument("--list-monitors", action="store_true", help="列出显示器编号后退出")
    parser.add_argument("--events-file", help="窗口绘制提交事件 JSONL 路径")
    parser.add_argument("--session-id", help="对应评测会话 ID")
    parser.add_argument("--sync-nonce", help="对应本次播放的同步标识")
    parser.add_argument("--advance-dir", help="逐色等待本次评测推理 ACK 的同步目录")
    args = parser.parse_args()
    event_args = (args.events_file, args.session_id, args.sync_nonce)
    if any(value is not None for value in event_args) and not all(
        value is not None and value.strip() for value in event_args
    ):
        parser.error("--events-file、--session-id 和 --sync-nonce 必须同时提供非空值")
    events = DisplayEvents(*event_args) if all(event_args) else None
    if args.advance_dir is not None and (not args.advance_dir.strip() or events is None or args.black):
        parser.error("--advance-dir 需要三个事件参数，且不能与 --black 同用")
    try:
        monitors = get_monitors()
    except RuntimeError as exc:
        parser.error(str(exc))
    if args.list_monitors:
        for monitor in monitors:
            print(
                f"{monitor['index']}: {monitor['name']} "
                f"{monitor['width']}x{monitor['height']} "
                f"位置({monitor['x']},{monitor['y']})"
            )
        return
    selected = next((item for item in monitors if item["index"] == args.monitor), None)
    if selected is None:
        parser.error(
            f"显示器 {args.monitor} 不存在；可用编号："
            + ", ".join(str(item["index"]) for item in monitors)
        )
    if args.duration <= 0 or args.startup_delay < 0:
        parser.error("duration 必须大于 0，startup-delay 不能小于 0")
    if args.black:
        if args.colors:
            parser.error("--black 不能与颜色序列同时使用")
        sequence = ["#000000"]
        # A black waiting screen should remain black until the owner stops it.
        args.duration = 24 * 60 * 60
        args.startup_delay = 0
    else:
        try:
            sequence = parse_sequence(args.colors)
        except ValueError as exc:
            parser.error(str(exc))
    try:
        advance = ColorAdvanceGate(args.advance_dir, args.session_id, args.sync_nonce,
                                   color_count=len(sequence), duration=args.duration) if args.advance_dir else None
    except (OSError, ValueError, TypeError) as exc:
        parser.error(str(exc))
    player = ColorPlayer(sequence, args.duration, args.startup_delay, selected, events=events, advance=advance)
    if events is not None:
        # Managed evaluation shutdown should leave the same close evidence as
        # the local Escape button. Standalone invocation retains its old mode.
        for signum in (signal.SIGINT, signal.SIGTERM):
            signal.signal(signum, lambda _signum, _frame: player.close())
    player.run()


if __name__ == "__main__":
    main()
