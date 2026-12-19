"""The real screen as the environment: `mss` capture + OS-level input.

Capture runs in a dedicated thread (screen grabs are blocking syscalls) at a
target frame rate.  Each grab is compared byte-for-byte with the previous one
(a memcmp, well under a millisecond for a full screen) and unchanged grabs are
skipped before any colour conversion or JPEG encoding, so an idle desktop
costs one grab per tick and nothing else — the desktop analogue of
Chromium's damage-driven screencast.  Changed frames are handed to asyncio
with ``loop.call_soon_threadsafe`` into size-1 newest-wins queues, exactly
like BrowserEnv: a slow consumer only ever sees the latest frame.

Coordinates: every Frame and every action is in *logical* screen units of
the captured monitor (or region), with (0, 0) at its top-left.  On HiDPI
displays (macOS Retina) mss returns physical pixels while the OS input APIs
use logical points, so frames are downscaled to the logical size; actions
are offset by the monitor origin before being sent to the OS.

Input goes through a small backend: `xdotool` on Linux/X11 (one subprocess
per action, ~4 ms) or `pynput` (macOS, Windows, X11).  Wayland sessions are
not supported by either (use an X11 session or XWayland apps).
"""
from __future__ import annotations

import asyncio
import itertools
import os
import re
import shutil
import sys
import threading
import time
from dataclasses import dataclass
from typing import Any, AsyncIterator, Optional, Protocol

import cv2
import numpy as np

from ..types import Frame, now

# ------------------------------------------------------------------ keys
# Canonical key names; every spelling the model or a user might use maps to one.
_KEY_ALIASES = {
    "ctrl": "ctrl", "control": "ctrl", "cmd": "cmd", "command": "cmd", "meta": "cmd", "super": "cmd",
    "win": "cmd", "windows": "cmd", "alt": "alt", "option": "alt", "opt": "alt", "shift": "shift",
    "enter": "enter", "return": "enter", "tab": "tab", "esc": "esc", "escape": "esc",
    "backspace": "backspace", "delete": "delete", "del": "delete", "space": "space", "spacebar": "space",
    "up": "up", "arrowup": "up", "down": "down", "arrowdown": "down", "left": "left", "arrowleft": "left",
    "right": "right", "arrowright": "right", "pageup": "pageup", "pgup": "pageup", "pagedown": "pagedown",
    "pgdn": "pagedown", "home": "home", "end": "end", "insert": "insert", "capslock": "capslock",
    **{f"f{i}": f"f{i}" for i in range(1, 13)},
}


def split_chord(chord: str) -> list[str]:
    """'ctrl+a' -> ['ctrl', 'a'];  'Control+Shift+T' -> ['ctrl', 'shift', 'T'];
    'ctrl++' -> ['ctrl', '+'].  Named keys become canonical lowercase names,
    single characters are kept as-is."""
    chord = chord.strip()
    parts = [p.strip() for p in re.split(r"\+(?=.)", chord)] if chord != "+" else ["+"]
    out = []
    for p in parts:
        if not p:
            continue
        key = p.lower().replace("_", "").replace("-", "") if len(p) > 1 else p
        out.append(_KEY_ALIASES.get(key, p))
    return out


_XDO_NAMES = {
    "ctrl": "ctrl", "cmd": "super", "alt": "alt", "shift": "shift", "enter": "Return", "tab": "Tab",
    "esc": "Escape", "backspace": "BackSpace", "delete": "Delete", "space": "space", "up": "Up",
    "down": "Down", "left": "Left", "right": "Right", "pageup": "Page_Up", "pagedown": "Page_Down",
    "home": "Home", "end": "End", "insert": "Insert", "capslock": "Caps_Lock",
    **{f"f{i}": f"F{i}" for i in range(1, 13)},
    # punctuation needs X keysym names inside a chord
    "+": "plus", "-": "minus", "=": "equal", "/": "slash", "\\": "backslash", ".": "period", ",": "comma",
    ";": "semicolon", "'": "apostrophe", "[": "bracketleft", "]": "bracketright", "`": "grave", " ": "space",
}


def xdotool_chord(chord: str) -> str:
    return "+".join(_XDO_NAMES.get(k, k) for k in split_chord(chord))


# ----------------------------------------------------------------- input
class InputBackend(Protocol):
    """Absolute logical screen coordinates (monitor offset already applied)."""
    name: str

    async def click(self, x: float, y: float, count: int = 1) -> None: ...
    async def type(self, text: str) -> None: ...
    async def key(self, chord: str) -> None: ...
    async def scroll(self, x: float, y: float, dy: float) -> None: ...


class XdotoolInput:
    """Linux/X11 via the `xdotool` CLI (XTEST).  Mouse move and click go in
    one invocation, so the X server applies them in order with no gap."""

    name = "xdotool"

    def __init__(self, type_delay_ms: int = 8) -> None:
        self.type_delay_ms = type_delay_ms

    async def _run(self, *args: str) -> None:
        proc = await asyncio.create_subprocess_exec("xdotool", *args, stdout=asyncio.subprocess.DEVNULL,
                                                    stderr=asyncio.subprocess.PIPE)
        _, err = await proc.communicate()
        if proc.returncode != 0:
            raise RuntimeError(f"xdotool {' '.join(args)} failed: {err.decode(errors='replace').strip()}")

    async def click(self, x: float, y: float, count: int = 1) -> None:
        # xdotool sleeps --delay (default 100 ms!) after *every* click, the last one included
        rep = ["--repeat", str(count), "--delay", "50"] if count > 1 else ["--delay", "1"]
        await self._run("mousemove", str(round(x)), str(round(y)), "click", *rep, "1")

    async def type(self, text: str) -> None:
        await self._run("type", "--delay", str(self.type_delay_ms), "--", text)

    async def key(self, chord: str) -> None:
        await self._run("key", "--clearmodifiers", "--delay", "1", "--", xdotool_chord(chord))

    async def scroll(self, x: float, y: float, dy: float) -> None:
        # X11 wheel: button 4 = up, 5 = down; one click per notch
        n = max(1, round(abs(dy)))
        rep = ["--repeat", str(n), "--delay", "15"] if n > 1 else ["--delay", "1"]
        await self._run("mousemove", str(round(x)), str(round(y)), "click", *rep, "5" if dy > 0 else "4")


class PynputInput:
    """macOS / Windows / X11 via pynput.  pynput calls block briefly, so they
    run in a worker thread.  macOS needs the Accessibility permission."""

    name = "pynput"

    def __init__(self) -> None:
        from pynput import keyboard, mouse
        self._kb_mod, self._mouse_mod = keyboard, mouse
        self._kb = keyboard.Controller()
        self._mouse = mouse.Controller()
        K = keyboard.Key
        self._names: dict[str, Any] = {
            "ctrl": K.ctrl, "cmd": K.cmd, "alt": K.alt, "shift": K.shift, "enter": K.enter, "tab": K.tab,
            "esc": K.esc, "backspace": K.backspace, "delete": K.delete, "space": K.space, "up": K.up,
            "down": K.down, "left": K.left, "right": K.right, "pageup": K.page_up, "pagedown": K.page_down,
            "home": K.home, "end": K.end, "capslock": K.caps_lock,
            **{f"f{i}": getattr(K, f"f{i}") for i in range(1, 13)},
        }
        if hasattr(K, "insert"):
            self._names["insert"] = K.insert

    def _click(self, x: float, y: float, count: int) -> None:
        self._mouse.position = (round(x), round(y))
        time.sleep(0.01)                       # some apps ignore a click in the same tick as the move
        self._mouse.click(self._mouse_mod.Button.left, count)

    async def click(self, x: float, y: float, count: int = 1) -> None:
        await asyncio.to_thread(self._click, x, y, count)

    async def type(self, text: str) -> None:
        await asyncio.to_thread(self._kb.type, text)

    def _key(self, chord: str) -> None:
        keys = [self._names.get(k, k) for k in split_chord(chord)]
        for k in keys:
            self._kb.press(k)
        for k in reversed(keys):
            self._kb.release(k)

    async def key(self, chord: str) -> None:
        await asyncio.to_thread(self._key, chord)

    def _scroll(self, x: float, y: float, dy: float) -> None:
        self._mouse.position = (round(x), round(y))
        self._mouse.scroll(0, -round(dy) or (-1 if dy > 0 else 1))   # pynput: positive dy scrolls up

    async def scroll(self, x: float, y: float, dy: float) -> None:
        await asyncio.to_thread(self._scroll, x, y, dy)


def make_input(kind: str = "auto") -> InputBackend:
    if kind == "auto":
        x11 = sys.platform.startswith("linux") and os.environ.get("DISPLAY")
        kind = "xdotool" if x11 and shutil.which("xdotool") else "pynput"
    if kind == "xdotool":
        return XdotoolInput()
    if kind == "pynput":
        try:
            return PynputInput()
        except ImportError as e:
            raise RuntimeError("no input backend: install xdotool (Linux/X11) or `pip install pynput`") from e
    raise ValueError(f"unknown input backend {kind!r}")


# --------------------------------------------------------------- capture
@dataclass
class CaptureStats:
    grabs: int = 0               # screen grabs taken
    unchanged: int = 0           # grabs skipped because nothing changed
    frames: int = 0              # frames encoded and published
    grab_ms: float = 0.0         # running means
    encode_ms: float = 0.0
    started: float = 0.0

    def summary(self) -> dict[str, float]:
        el = max(1e-9, now() - self.started)
        return {"grabs_per_s": self.grabs / el, "frames_per_s": self.frames / el, "grabs": self.grabs,
                "unchanged": self.unchanged, "frames": self.frames,
                "grab_ms": self.grab_ms, "encode_ms": self.encode_ms}


def _mss() -> Any:
    """A new mss screen grabber (mss >= 10.2 renamed the factory to MSS)."""
    import mss
    return mss.MSS() if hasattr(mss, "MSS") else mss.mss()


def _ema(old: float, new: float, n: int) -> float:
    return new if n <= 1 else old + (new - old) / min(n, 50)


class DesktopEnv:
    """Watch and drive the real screen.

    monitor: mss monitor index (1 = primary; 0 = all monitors stitched).
    region:  optional (left, top, width, height) in logical units, relative to
             the monitor — e.g. to keep the agent's own log window out of view.
    """

    def __init__(self, fps: float = 30.0, quality: int = 70, monitor: int = 1,
                 region: Optional[tuple[int, int, int, int]] = None, input: str = "auto") -> None:
        self.fps, self.quality, self.monitor_index, self.region = fps, quality, monitor, region
        self.input_kind = input
        self.width = self.height = 0
        self.left = self.top = 0                 # logical origin of the captured area (OS coordinates)
        self.scale = 1.0                         # physical pixels per logical unit
        self.input: Optional[InputBackend] = None
        self.stats = CaptureStats()
        self.frames_received = 0
        self._seq = itertools.count(1)
        self._subscribers: list[asyncio.Queue] = []
        self._last_frame: Optional[Frame] = None
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._loop: Optional[asyncio.AbstractEventLoop] = None
        self._first = asyncio.Event()
        self._error: Optional[BaseException] = None

    # ---------------------------------------------------------- lifecycle
    def _geometry(self, sct: Any) -> dict[str, int]:
        mons = sct.monitors
        if not 0 <= self.monitor_index < len(mons):
            raise ValueError(f"monitor {self.monitor_index} not found (have {len(mons) - 1})")
        mon = dict(mons[self.monitor_index])
        if self.region:
            l, t, w, h = self.region
            mon = {"left": mon["left"] + l, "top": mon["top"] + t, "width": w, "height": h}
        return mon

    async def start(self) -> None:
        self._loop = asyncio.get_running_loop()
        # geometry and HiDPI scale, probed once on the loop thread with a throwaway instance
        with _mss() as sct:
            mon = self._geometry(sct)
            shot = sct.grab(mon)
        self.left, self.top, self.width, self.height = mon["left"], mon["top"], mon["width"], mon["height"]
        self.scale = shot.width / mon["width"]
        self.input = make_input(self.input_kind)
        self.stats = CaptureStats(started=now())
        self._stop.clear()
        self._thread = threading.Thread(target=self._capture_loop, args=(mon,), name="rtcua-capture", daemon=True)
        self._thread.start()
        try:
            await asyncio.wait_for(self._first.wait(), 5.0)     # set by the first frame, or by a capture error
        except asyncio.TimeoutError:
            pass
        if self._last_frame is None:
            raise RuntimeError(f"screen capture produced no frame: {self._error!r}") from self._error

    async def close(self) -> None:
        self._stop.set()
        if self._thread is not None:
            await asyncio.to_thread(self._thread.join, 2.0)

    # ------------------------------------------------------------ capture
    def _encode(self, raw: bytes | bytearray, pw: int, ph: int, fmt: str = ".jpg") -> bytes:
        bgra = np.frombuffer(raw, np.uint8).reshape(ph, pw, 4)
        bgr = cv2.cvtColor(bgra, cv2.COLOR_BGRA2BGR)
        if (pw, ph) != (self.width, self.height):     # HiDPI: physical pixels -> logical units
            bgr = cv2.resize(bgr, (self.width, self.height), interpolation=cv2.INTER_AREA)
        params = [cv2.IMWRITE_JPEG_QUALITY, self.quality] if fmt == ".jpg" else []
        ok, buf = cv2.imencode(fmt, bgr, params)
        if not ok:
            raise RuntimeError("frame encode failed")
        return buf.tobytes()

    def _capture_loop(self, mon: dict[str, int]) -> None:
        period = 1.0 / self.fps
        prev: Optional[bytes | bytearray] = None
        st = self.stats
        try:
            # mss handles are not thread-safe: this thread owns its own
            with _mss() as sct:
                next_t = time.perf_counter()
                while not self._stop.is_set():
                    t0 = now()
                    shot = sct.grab(mon)
                    raw = shot.raw
                    t1 = now()
                    st.grabs += 1
                    st.grab_ms = _ema(st.grab_ms, (t1 - t0) * 1000, st.grabs)
                    if prev is not None and raw == prev:      # memcmp: exact, and cheap
                        st.unchanged += 1
                    else:
                        prev = raw
                        jpeg = self._encode(raw, shot.width, shot.height)
                        t2 = now()
                        st.frames += 1
                        st.encode_ms = _ema(st.encode_ms, (t2 - t1) * 1000, st.frames)
                        # t = grab time: that is when the screen looked like this
                        frame = Frame(seq=next(self._seq), t=t0, jpeg=jpeg, width=self.width, height=self.height,
                                      meta={"grab_ms": (t1 - t0) * 1000, "encode_ms": (t2 - t1) * 1000})
                        assert self._loop is not None
                        try:
                            self._loop.call_soon_threadsafe(self._publish, frame)
                        except RuntimeError:        # event loop closed under us: shutting down
                            return
                    # fixed-rate pacing that never builds up a backlog when a tick runs long
                    next_t += period
                    delay = next_t - time.perf_counter()
                    if delay > 0:
                        self._stop.wait(delay)
                    else:
                        next_t = time.perf_counter()
        except BaseException as e:   # surface to start() / logs instead of dying silently
            self._error = e
            print(f"[DesktopEnv] capture thread stopped: {e!r}", file=sys.stderr)
            if self._loop is not None:
                try:
                    self._loop.call_soon_threadsafe(self._first.set)    # wake start() now
                except RuntimeError:
                    pass

    def _publish(self, frame: Frame) -> None:
        self.frames_received += 1
        self._last_frame = frame
        self._first.set()
        for q in self._subscribers:
            if q.full():
                q.get_nowait()          # drop the stale one; newest wins
            q.put_nowait(frame)

    async def frames(self) -> AsyncIterator[Frame]:
        q: asyncio.Queue = asyncio.Queue(maxsize=1)
        if self._last_frame is not None:
            q.put_nowait(self._last_frame)      # an idle screen sends no new frames: start from the current one
        self._subscribers.append(q)
        try:
            while True:
                yield await q.get()
        finally:
            self._subscribers.remove(q)

    async def screenshot(self) -> Frame:
        """Classic pull screenshot: full-resolution PNG at logical size."""
        def grab() -> tuple[float, bytes]:
            with _mss() as sct:
                t = now()
                shot = sct.grab({"left": self.left, "top": self.top, "width": self.width, "height": self.height})
                return t, self._encode(shot.raw, shot.width, shot.height, ".png")

        t, png = await asyncio.to_thread(grab)
        return Frame(seq=next(self._seq), t=t, jpeg=png, width=self.width, height=self.height,
                     meta={"format": "png"})

    # ------------------------------------------------------------ actions
    def _abs(self, x: float, y: float) -> tuple[float, float]:
        x = min(max(x, 0.0), self.width - 1)
        y = min(max(y, 0.0), self.height - 1)
        return self.left + x, self.top + y

    def _in(self) -> InputBackend:
        if self.input is None:
            raise RuntimeError("DesktopEnv.start() was not called")
        return self.input

    async def click(self, x: float, y: float) -> None:
        await self._in().click(*self._abs(x, y))

    async def dclick(self, x: float, y: float) -> None:
        await self._in().click(*self._abs(x, y), count=2)

    async def type(self, text: str) -> None:
        await self._in().type(text)

    async def key(self, key: str) -> None:
        await self._in().key(key)

    async def scroll(self, x: float, y: float, dy: float) -> None:
        await self._in().scroll(*self._abs(x, y), dy)
