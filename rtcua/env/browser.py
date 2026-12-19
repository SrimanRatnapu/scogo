"""A Chromium page as the 'screen', streamed with the DevTools screencast.

Page.startScreencast is a real push video stream: Chromium encodes a JPEG only
when the compositor produces a new frame (damage-driven), and it will not
send the next frame until the previous one is acknowledged — built-in flow
control.  We ack immediately and keep only the newest frame (back-pressure by
dropping), so a slow consumer can never make the stream lag.
"""
from __future__ import annotations

import asyncio
import base64
import itertools
from typing import AsyncIterator, Optional

from ..types import Frame, now
from .base import normalize_key


RIPPLE_JS = """
addEventListener('pointerdown', e => {
  const d = document.createElement('div');
  d.style.cssText = `position:fixed;left:${e.clientX-22}px;top:${e.clientY-22}px;width:44px;height:44px;border-radius:50%;
    border:4px solid #ff2d55;box-sizing:border-box;pointer-events:none;z-index:2147483647;transition:all .6s ease-out;opacity:1`;
  document.documentElement.appendChild(d);
  requestAnimationFrame(() => { d.style.transform = 'scale(1.8)'; d.style.opacity = '0'; });
  setTimeout(() => d.remove(), 700);
}, true);
"""

CHROME_ARGS = ["--disable-component-update", "--disable-background-networking", "--no-first-run",
               "--disable-features=OptimizationHints,MediaRouter,Translate"]


async def launch_chromium(pw, headless: bool = True):
    """Launch Playwright's Chromium; if the bundled build for this Playwright
    version is missing, fall back to a Chromium already on the machine
    (CHROMIUM_PATH, or the sandbox's preinstalled build)."""
    import os
    try:
        return await pw.chromium.launch(headless=headless, args=CHROME_ARGS)
    except Exception:
        for path in (os.environ.get("CHROMIUM_PATH"), "/opt/pw-browsers/chromium_headless_shell" if headless else None,
                     "/opt/pw-browsers/chromium"):
            if path and os.path.exists(path):
                return await pw.chromium.launch(headless=headless, executable_path=path, args=CHROME_ARGS)
        raise


class BrowserEnv:
    def __init__(self, url: str, width: int = 1280, height: int = 800, quality: int = 70,
                 headless: bool = True, record_video_dir: Optional[str] = None) -> None:
        self.url, self.width, self.height = url, width, height
        self.quality, self.headless = quality, headless
        self.record_video_dir = record_video_dir
        self._seq = itertools.count(1)
        self._subscribers: list[asyncio.Queue] = []
        self.frames_received = 0
        self.page = None
        self._last_frame: Optional[Frame] = None
        self.click_ripples = False        # demo videos: draw a ripple where the agent clicks
        self.video_t0: Optional[float] = None
        self.video_path: Optional[str] = None
        self._rec: list[tuple[float, bytes]] = []
        self.snapshots = False            # set True when a simulated model needs per-frame ground truth

    async def start(self) -> None:
        from playwright.async_api import async_playwright
        self._pw = await async_playwright().start()
        self._browser = await launch_chromium(self._pw, self.headless)
        ctx_kw = dict(viewport={"width": self.width, "height": self.height}, device_scale_factor=1)
        self._ctx = await self._browser.new_context(**ctx_kw)
        if self.click_ripples:
            await self._ctx.add_init_script(RIPPLE_JS)
        self.page = await self._ctx.new_page()
        await self.page.goto(self.url)
        self._cdp = await self._ctx.new_cdp_session(self.page)
        self._cdp.on("Page.screencastFrame", self._on_frame)
        await self._cdp.send("Page.startScreencast", {
            "format": "jpeg", "quality": self.quality,
            "maxWidth": self.width, "maxHeight": self.height, "everyNthFrame": 1})

    def _on_frame(self, params: dict) -> None:
        t = now()
        # ack first: lets Chromium start encoding the next frame right away
        asyncio.get_running_loop().create_task(self._ack(params["sessionId"]))
        self.frames_received += 1
        frame = Frame(seq=next(self._seq), t=t, jpeg=base64.b64decode(params["data"]),
                      width=self.width, height=self.height)
        if self.snapshots:
            # ground truth as of this frame, for the simulated model (arena only)
            frame.meta["snap"] = asyncio.get_running_loop().create_task(self._snap())
        if self.record_video_dir is not None:
            self._rec.append((t, frame.jpeg))
        self._last_frame = frame
        for q in self._subscribers:
            if q.full():
                q.get_nowait()          # drop the stale one; newest wins
            q.put_nowait(frame)

    async def _ack(self, session_id: int) -> None:
        try:
            await self._cdp.send("Page.screencastFrameAck", {"sessionId": session_id})
        except Exception:
            pass                        # page closing; nothing left to acknowledge

    async def frames(self) -> AsyncIterator[Frame]:
        q: asyncio.Queue = asyncio.Queue(maxsize=1)
        if self._last_frame is not None:
            q.put_nowait(self._last_frame)      # a static screen sends no new frames: start from the current one
        self._subscribers.append(q)
        try:
            while True:
                yield await q.get()
        finally:
            self._subscribers.remove(q)

    async def screenshot(self) -> Frame:
        """Classic pull screenshot: full-resolution PNG (what most CUA loops send)."""
        t = now()
        snap = asyncio.get_running_loop().create_task(self._snap()) if self.snapshots else None
        png = await self.page.screenshot(type="png")
        return Frame(seq=next(self._seq), t=t, jpeg=png, width=self.width, height=self.height,
                     meta={"format": "png", "snap": snap})

    async def click(self, x: float, y: float) -> None:
        await self.page.mouse.click(x, y)

    async def dclick(self, x: float, y: float) -> None:
        await self.page.mouse.dblclick(x, y)

    async def type(self, text: str) -> None:
        await self.page.keyboard.type(text)

    async def key(self, key: str) -> None:
        await self.page.keyboard.press(normalize_key(key))

    async def scroll(self, x: float, y: float, dy: float) -> None:
        await self.page.mouse.move(x, y)
        await self.page.mouse.wheel(0, dy * 100)

    # ---- arena hooks (only meaningful when the page is the benchmark arena)
    async def _snap(self) -> Optional[int]:
        try:
            return await self.page.evaluate("() => window.arena && window.arena.snapshot ? window.arena.snapshot() : null")
        except Exception:
            return None

    async def oracle(self, text: str, frame: Optional[Frame] = None) -> list[str]:
        """Ground-truth answer for `text`, as of `frame` when given (a real
        model only knows what was in the frame it was sent)."""
        snap = None
        if frame is not None and isinstance(frame.meta.get("snap"), asyncio.Task):
            snap = await frame.meta["snap"]
        return await self.page.evaluate(
            "([t, s]) => window.arena ? window.arena.oracle(t, s === null ? undefined : s) : ['W']", [text, snap])

    async def arena_start(self) -> None:
        await self.page.evaluate("() => window.arena.start()")

    async def arena_state(self) -> dict:
        return await self.page.evaluate("() => window.arena.state()")

    async def goto(self, url: str) -> None:
        await self.page.goto(url)

    async def close(self) -> None:
        try:
            await self._cdp.send("Page.stopScreencast")
        except Exception:
            pass
        await self._ctx.close()
        await self._browser.close()
        await self._pw.stop()
        if self.record_video_dir and self._rec:
            await asyncio.to_thread(self._write_video)

    def _write_video(self) -> None:
        """Encode the recorded screencast frames (exactly what the agent saw)
        at their real timing into an MP4."""
        import os
        import subprocess
        import tempfile
        import uuid
        os.makedirs(self.record_video_dir, exist_ok=True)
        tmp = tempfile.mkdtemp(prefix="rec-")
        lines = []
        end_t = now()
        for i, (t, jpg) in enumerate(self._rec):
            fn = os.path.join(tmp, f"{i:06d}.jpg")
            with open(fn, "wb") as f:
                f.write(jpg)
            t_next = self._rec[i + 1][0] if i + 1 < len(self._rec) else end_t
            lines.append(f"file '{fn}'\nduration {max(0.001, t_next - t):.4f}\n")
        lines.append(f"file '{os.path.join(tmp, f'{len(self._rec) - 1:06d}.jpg')}'\n")
        lst = os.path.join(tmp, "list.txt")
        with open(lst, "w") as f:
            f.writelines(lines)
        self.video_path = os.path.join(self.record_video_dir, f"{uuid.uuid4().hex[:10]}.mp4")
        self.video_t0 = self._rec[0][0]
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", lst,
                        "-vf", "fps=25,format=yuv420p", "-c:v", "libx264", "-crf", "20", self.video_path], check=True)
        import shutil
        shutil.rmtree(tmp, ignore_errors=True)
