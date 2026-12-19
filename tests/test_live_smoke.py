"""Smoke tests for the live (non-benchmark) side: DesktopEnv under Xvfb,
WebSpeechSource over a real websocket, and the `rtcua.live` CLI end to end.

Each test skips (instead of failing) when the machine lacks what it needs:
Xvfb + xdotool + a Chromium binary for the desktop test, Playwright for the
CLI test.
"""
from __future__ import annotations

import asyncio
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from rtcua.stt.base import SttEvent  # noqa: E402

CHROMIUM = next((p for p in (os.environ.get("CHROMIUM_PATH"), "/opt/pw-browsers/chromium",
                             shutil.which("chromium"), shutil.which("chromium-browser"), shutil.which("google-chrome"))
                 if p and os.path.exists(p)), None)

# A page whose state is readable from pixels alone: dark background, a big
# button in the middle that turns the page green; typing "go" + Enter in the
# box turns it blue.  Both targets are tall enough that the click points below
# hit them whatever browser chrome (0-100 px of infobars) sits above the page.
TEST_PAGE = """<!doctype html><html><body style="margin:0;background:#202020;height:100vh">
<button id="b" style="position:fixed;left:340px;top:150px;width:600px;height:300px;font-size:40px"
 onclick="document.body.style.background='#00ff00'">click me</button>
<input id="i" style="position:fixed;left:340px;top:520px;width:600px;height:120px;font-size:30px"
 onkeydown="if(event.key==='Enter'&&this.value==='go')document.body.style.background='#0000ff'">
</body></html>"""


# --------------------------------------------------------------- desktop
@pytest.fixture(scope="module")
def xvfb_display():
    if not sys.platform.startswith("linux"):
        pytest.skip("Xvfb test is Linux-only")
    for tool in ("Xvfb", "xdotool"):
        if shutil.which(tool) is None:
            pytest.skip(f"{tool} not installed")
    if CHROMIUM is None:
        pytest.skip("no Chromium binary")
    pytest.importorskip("mss")
    num = next((n for n in range(91, 120) if not os.path.exists(f"/tmp/.X{n}-lock")), None)
    if num is None:
        pytest.skip("no free X display number")
    disp = f":{num}"
    xvfb = subprocess.Popen(["Xvfb", disp, "-screen", "0", "1280x800x24", "-nolisten", "tcp", "-noreset"],
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    tmp = tempfile.mkdtemp(prefix="rtcua-chrome-")
    page = os.path.join(tmp, "page.html")
    with open(page, "w") as f:
        f.write(TEST_PAGE)
    old = os.environ.get("DISPLAY")
    os.environ["DISPLAY"] = disp
    chrome = None
    try:
        for _ in range(50):
            if os.path.exists(f"/tmp/.X11-unix/X{num}"):
                break
            time.sleep(0.05)
        chrome = subprocess.Popen(
            [CHROMIUM, "--no-sandbox", "--test-type", "--no-first-run", "--disable-gpu", f"--user-data-dir={tmp}/ud",
             "--disable-background-networking", "--disable-component-update",
             "--window-position=0,0", "--window-size=1280,800", f"--app=file://{page}"],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        yield disp
    finally:
        for p in (chrome, xvfb):
            if p is not None:
                p.terminate()
                try:
                    p.wait(5)
                except subprocess.TimeoutExpired:
                    p.kill()
        shutil.rmtree(tmp, ignore_errors=True)
        if old is None:
            os.environ.pop("DISPLAY", None)
        else:
            os.environ["DISPLAY"] = old


def _center_rgb(frame, size: int = 40) -> np.ndarray:
    import cv2
    img = cv2.imdecode(np.frombuffer(frame.jpeg, np.uint8), cv2.IMREAD_COLOR)
    h = img.shape[0]
    # sample a strip left of the button: pure page background
    return img[h // 2 - size // 2:h // 2 + size // 2, 100:100 + size].reshape(-1, 3).mean(0)[::-1]  # -> RGB


def test_desktop_capture_and_input(xvfb_display):
    from rtcua.env.desktop import DesktopEnv, split_chord, xdotool_chord

    assert split_chord("ctrl+a") == ["ctrl", "a"]
    assert split_chord("Control+Shift+T") == ["ctrl", "shift", "T"]
    assert xdotool_chord("ctrl++") == "ctrl+plus"
    assert xdotool_chord("Enter") == "Return" and xdotool_chord("ArrowDown") == "Down"

    async def main() -> None:
        env = DesktopEnv(fps=30, input="xdotool")
        await env.start()
        try:
            assert (env.width, env.height) == (1280, 800) and env.scale == 1.0
            frames = env.frames()

            async def until(pred, timeout: float = 8.0):
                t_end = time.monotonic() + timeout
                while time.monotonic() < t_end:
                    f = await asyncio.wait_for(frames.__anext__(), max(0.05, t_end - time.monotonic()))
                    if pred(f):
                        return f
                raise AssertionError("condition not reached")

            # wait for Chromium to paint the dark page
            first = await until(lambda f: _center_rgb(f).max() < 60, timeout=15)
            assert first.width == 1280 and len(first.jpeg) > 1000

            # an idle screen is grabbed at ~fps, but unchanged grabs are not encoded
            g0, f0 = env.stats.grabs, env.stats.frames
            await asyncio.sleep(0.5)
            grabs, encoded = env.stats.grabs - g0, env.stats.frames - f0
            assert grabs >= 10, grabs
            assert encoded <= 2, encoded

            await env.click(640, 350)
            green = await until(lambda f: _center_rgb(f)[1] > 200 and _center_rgb(f)[0] < 60)
            assert green.seq > first.seq

            await env.click(640, 620)
            await env.type("go")
            await env.key("Enter")
            await until(lambda f: _center_rgb(f)[2] > 200 and _center_rgb(f)[1] < 60)

            shot = await env.screenshot()
            assert shot.meta.get("format") == "png" and shot.width == 1280
            # a new subscriber gets the current frame straight away
            late = env.frames()
            got = await asyncio.wait_for(late.__anext__(), 1.0)
            assert got.seq == env._last_frame.seq
            await late.aclose()
            await frames.aclose()
        finally:
            await env.close()

    asyncio.run(main())


# ------------------------------------------------------------ web speech
def test_webspeech_websocket_protocol():
    aiohttp = pytest.importorskip("aiohttp")
    from rtcua.stt.webspeech import WebSpeechSource

    async def main() -> None:
        src = WebSpeechSource(port=0)
        await src.start()
        events: list[SttEvent] = []

        async def collect() -> None:
            async for ev in src.events():
                events.append(ev)

        collector = asyncio.create_task(collect())
        await src.status("before connect")                 # replayed to the page on connect
        try:
            async with aiohttp.ClientSession() as http:
                async with http.get(src.url) as r:
                    html = await r.text()
                    assert r.status == 200 and "webkitSpeechRecognition" in html and "AudioWorklet" in html
                async with http.ws_connect(src.url + "ws") as ws:
                    first = await ws.receive_json(timeout=2)
                    assert first == {"type": "status", "line": "before connect"}
                    msgs = [
                        {"type": "vad", "on": True},
                        {"type": "partial", "text": "click the", "since_voice_ms": 0},
                        {"type": "partial", "text": "click the", "since_voice_ms": 0},   # duplicate: ignored
                        {"type": "partial", "text": "click  the submit", "since_voice_ms": 20},
                        {"type": "vad", "on": False},
                        {"type": "final", "text": "click the submit button", "since_voice_ms": 400},
                        {"type": "partial", "text": "now cancel", "since_voice_ms": 0},
                        {"type": "final", "text": "now cancel it", "since_voice_ms": 300},
                    ]
                    for m in msgs:
                        await ws.send_json(m)
                    await ws.send_str("not json")              # must not kill the connection
                    bad = await ws.receive_json(timeout=2)
                    assert bad["type"] == "status" and "bad message" in bad["line"]
                    for _ in range(100):
                        if len(events) >= 8:
                            break
                        await asyncio.sleep(0.01)
                    await src.status("ACT C 500 500 -> executed")
                    pushed = await ws.receive_json(timeout=2)
                    assert pushed == {"type": "status", "line": "ACT C 500 500 -> executed"}
        finally:
            collector.cancel()
            await src.close()

        got = [(e.utterance_id, e.text, e.final, e.vad) for e in events]
        assert got == [
            (1, "", False, True),
            (1, "click the", False, None),
            (1, "click the submit", False, None),       # whitespace normalised
            (1, "click the submit", False, False),
            (1, "click the submit button", True, None),
            (2, "now cancel", False, None),
            # VAD was off when utterance 2's first words arrived: repeated so the
            # intent tracker sees the pause
            (2, "now cancel", False, False),
            (2, "now cancel it", True, None),
        ]
        final = events[4]
        assert final.speech_end_t is not None and 0.35 < final.t - final.speech_end_t < 0.5

    asyncio.run(main())


def test_webspeech_page_in_chromium():
    """The served page itself: typed input becomes word-by-word partials + a
    final, status lines show up in the log, and the energy VAD (fed by
    Chromium's fake microphone, which beeps) produces on/off edges."""
    pytest.importorskip("playwright")
    from playwright.async_api import async_playwright

    from rtcua.env.browser import launch_chromium
    from rtcua.stt.webspeech import WebSpeechSource

    async def main() -> None:
        src = WebSpeechSource(port=0)
        await src.start()
        events: list[SttEvent] = []

        async def collect() -> None:
            async for ev in src.events():
                events.append(ev)

        collector = asyncio.create_task(collect())
        pw = await async_playwright().start()
        try:
            try:
                browser = await launch_chromium(pw, headless=True)
            except Exception as e:  # noqa: BLE001
                pytest.skip(f"no Chromium: {e}")
            ctx = await browser.new_context(permissions=["microphone"])
            page = await ctx.new_page()
            errors: list[str] = []
            page.on("pageerror", lambda e: errors.append(str(e)))
            await page.goto(src.url)
            await page.wait_for_function("document.getElementById('connText').textContent === 'connected'")
            await src.status("agent ready")
            await page.type("#typed", "click the submit button", delay=15)
            await page.press("#typed", "Enter")
            for _ in range(100):
                if any(e.final for e in events):
                    break
                await asyncio.sleep(0.02)
            got = [(e.utterance_id, e.text, e.final, e.vad) for e in events]
            assert got == [(1, "", False, True), (1, "click", False, None), (1, "click the", False, None),
                           (1, "click the submit", False, None), (1, "click the submit", False, False),
                           (1, "click the submit button", True, None)], got
            assert "agent ready" in await page.inner_text("#log")
            await browser.close()

            # energy VAD on Chromium's fake microphone
            browser = await _launch_fake_mic(pw)
            page = await browser.new_page()
            page.on("pageerror", lambda e: errors.append(str(e)))
            await page.goto(src.url)
            await page.wait_for_function("document.getElementById('connText').textContent === 'connected'")
            events.clear()
            await page.click("#mic")
            for _ in range(150):
                if sum(e.vad is False for e in events) >= 2:
                    break
                await asyncio.sleep(0.02)
            edges = [e.vad for e in events if e.vad is not None]
            assert edges[:4] == [True, False, True, False], edges
            assert not errors, errors
            await browser.close()
        finally:
            collector.cancel()
            await pw.stop()
            await src.close()

    asyncio.run(main())


async def _launch_fake_mic(pw):
    """Headless Chromium whose microphone is a synthetic beep (same fallback as launch_chromium)."""
    args = ["--use-fake-device-for-media-stream", "--use-fake-ui-for-media-stream"]
    try:
        return await pw.chromium.launch(headless=True, args=args)
    except Exception:
        for path in (os.environ.get("CHROMIUM_PATH"), "/opt/pw-browsers/chromium_headless_shell"):
            if path and os.path.exists(path):
                return await pw.chromium.launch(headless=True, executable_path=path, args=args)
        raise


def test_webspeech_feeds_intent_tracker():
    """The events WebSpeechSource emits drive the tracker the way the agent expects."""
    from rtcua.intent import IntentTracker
    from rtcua.stt.webspeech import WebSpeechSource

    async def main() -> list[str]:
        src = WebSpeechSource(port=0)
        for m in ({"type": "vad", "on": True}, {"type": "partial", "text": "click the red"},
                  {"type": "partial", "text": "click the red no wait green"}, {"type": "vad", "on": False},
                  {"type": "final", "text": "click the red no wait green"}):
            src._handle(m)
        tr = IntentTracker()
        kinds = []
        while not src._queue.empty():
            kinds.append(tr.update(src._queue.get_nowait()))
        assert tr.final and not tr.speaking
        return kinds

    assert asyncio.run(main()) == ["vad", "new_utterance", "correction", "vad", "finalized"]


# -------------------------------------------------------------------- CLI
def test_live_cli_sim_clicks_submit(tmp_path):
    pytest.importorskip("playwright")
    t = time.monotonic()
    try:
        p = subprocess.run(
            [sys.executable, "-m", "rtcua.live", "--screen", "browser", "--sim", "--speech", "script",
             "--say", "Click the submit button", "--task", "click_static", "--exit-when-done",
             "--timeout", "20", "--out", str(tmp_path)],
            cwd=ROOT, capture_output=True, text=True, timeout=60, check=False)
    except subprocess.TimeoutExpired:
        pytest.fail("rtcua.live did not exit")
    wall = time.monotonic() - t
    out = p.stdout + p.stderr
    if p.returncode != 0 and ("Executable doesn't exist" in out or "playwright install" in out):
        pytest.skip("no Chromium for Playwright")
    assert p.returncode == 0, out
    result = json.loads(next(line for line in p.stdout.splitlines() if line.startswith("RESULT "))[7:])
    assert result["arena"]["success"] is True and result["arena"]["wrongActions"] == 0
    # the click lands within ~6 s of the user starting to speak
    assert result["arena"]["goalTime"] < 6000
    assert result["done_after_speech_start_ms"] < 6000
    assert "ACT   C " in p.stdout and "-> executed" in p.stdout
    with open(result["timeline"]) as f:
        dumped = json.load(f)
    assert any(e["kind"] == "action" and e["outcome"] == "executed" for e in dumped["timeline"])
    assert wall < 30
