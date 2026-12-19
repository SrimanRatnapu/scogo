"""Run the streaming agent live: a real screen, a real voice (or typing).

    # your own desktop, Gemini, speak into the browser page that opens
    python -m rtcua.live --screen desktop --speech web --open

    # a Chromium window on a URL (default: the benchmark arena), Gemini
    python -m rtcua.live --screen browser --headful --task click_static

    # no API key, no mic: simulated model + scripted speech on the arena
    python -m rtcua.live --screen browser --sim --speech script --say "Click the submit button"

Every timeline event is printed as one line the moment it happens (and pushed
to the speech page's log when --speech web).  Ctrl-C stops; the timeline is
written to runs/<timestamp>.json.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import re
import signal
import sys
import time
from typing import Any, AsyncIterator, Optional
from urllib.parse import quote

from .agent import AgentConfig, StreamingAgent
from .stt.base import SttEvent
from .types import now

ARENA_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "bench", "arena", "index.html")


def arena_url(task: str, seed: int) -> str:
    return f"file://{quote(ARENA_PATH)}?task={quote(task)}&seed={int(seed)}"


# ------------------------------------------------------------------ logging
def _q(s: Any, n: int = 60) -> str:
    s = " ".join(str(s or "").split())
    return '"' + (s if len(s) <= n else s[:n - 1] + "…") + '"'


def _short_error(err: str) -> str:
    """'HTTP 402: b'[{"error": {"message": "Your credits are ..."' -> 'HTTP 402: Your credits are ...'"""
    m = re.search(r'"message":\s*"([^"]*)', err)
    return (err.split(":")[0] + ": " + m.group(1).strip() if m else err)[:120]


def fmt_event(e: dict, t0: float) -> Optional[str]:
    """One compact line per timeline event (None = not worth printing)."""
    k = e["kind"]
    ts = f"+{e['t'] - t0:7.3f}s"
    rid = f"req#{e.get('id')}"
    if k == "vad":
        body = "vad   " + ("speaking" if e["on"] else "silent")
    elif k == "intent":
        body = f"heard v{e['version']:<3} {e['change']:<15} {_q(e['text'])}" + ("  [final]" if e["final"] else "")
    elif k == "req_start":
        body = (f"{rid} start  frame#{e['frame_seq']} age {e['frame_age_ms']:.0f}ms  "
                f"img {e['image_w']}x{e['image_h']} {e['image_bytes'] // 1024}KB  {_q(e['text'], 40)}")
    elif k == "req_first_token":
        body = f"{rid} first token"
    elif k == "cmd":
        body = f"{rid} cmd    {e['raw']}"
    elif k == "req_end":
        ttft = f"ttft {e['ttft_ms']:.0f}ms" if e.get("ttft_ms") is not None else "no tokens"
        extra = " CANCELLED" if e.get("cancelled") else ""
        extra += f" ERROR {_short_error(e['error'])}" if e.get("error") else ""
        body = (f"{rid} end    {ttft}  tok in {e['input_tokens']} out {e['output_tokens']}  "
                f"{_q(e['text'], 40)}{extra}")
    elif k == "cancel":
        body = f"{rid} cancel ({e['why']})"
    elif k == "action":
        where = f" @({e['x']:.0f},{e['y']:.0f})" if e.get("x") is not None else ""
        detail = f"  [{e['detail']}]" if e.get("detail") else ""
        body = f"ACT   {e['raw']:<14} -> {e['outcome']}{where}{detail}"
    elif k == "done":
        body = "DONE  request satisfied"
    elif k == "give_up":
        body = "GIVE UP  too many requests for this utterance"
    else:
        body = k + " " + json.dumps({a: b for a, b in e.items() if a not in ("kind", "t")}, default=str)
    return f"{ts}  {body}"


class SpeechTap:
    """Pass-through speech source that also records VAD edges in the agent
    timeline (the agent itself only logs transcript changes)."""

    def __init__(self, inner: Any) -> None:
        self.inner = inner
        self.agent: Optional[StreamingAgent] = None

    async def events(self) -> AsyncIterator[SttEvent]:
        async for ev in self.inner.events():
            if ev.vad is not None and self.agent is not None:
                self.agent.log("vad", on=ev.vad, utterance_id=ev.utterance_id)
            yield ev


async def tail_timeline(agent: StreamingAgent, t0: float, speech: Any, quiet: bool) -> None:
    """Print each new timeline entry within ~50 ms of it happening."""
    shown = 0
    push = getattr(speech, "status", None)
    while True:
        while shown < len(agent.timeline):
            line = fmt_event(agent.timeline[shown], t0)
            shown += 1
            if line is None:
                continue
            if not quiet:
                print(line, flush=True)
            if push is not None:
                await push(line)
        await asyncio.sleep(0.05)


# --------------------------------------------------------------------- run
def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(prog="python -m rtcua.live", description=__doc__.split("\n\n")[0])
    ap.add_argument("--screen", choices=["desktop", "browser"], default="browser")
    ap.add_argument("--url", help="page for --screen browser (default: the arena with --task/--seed)")
    ap.add_argument("--task", default="click_static", help="arena task id (see bench/tasks.py)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--headful", action="store_true", help="show the browser window (--screen browser)")
    ap.add_argument("--model", default="gemini-2.5-flash-lite", help="Gemini model id")
    ap.add_argument("--reasoning-effort", default="none")
    ap.add_argument("--sim", action="store_true", help="simulated model reading the arena's ground truth")
    ap.add_argument("--speech", choices=["web", "script"], default="web")
    ap.add_argument("--say", default="Click the submit button", help="utterance for --speech script")
    ap.add_argument("--say-delay", type=float, default=0.8, help="seconds before the scripted user starts talking")
    ap.add_argument("--port", type=int, default=8765, help="speech page port (--speech web)")
    ap.add_argument("--open", action="store_true", help="open the speech page in the default browser")
    ap.add_argument("--fps", type=float, default=30.0, help="desktop capture rate")
    ap.add_argument("--monitor", type=int, default=1, help="desktop monitor (mss index, 1 = primary)")
    ap.add_argument("--region", help="desktop capture region x,y,w,h (logical px, relative to the monitor)")
    ap.add_argument("--input", choices=["auto", "xdotool", "pynput"], default="auto")
    ap.add_argument("--exit-when-done", action="store_true", help="stop once the agent reports the request done")
    ap.add_argument("--timeout", type=float, default=0.0, help="stop after this many seconds (0 = never)")
    ap.add_argument("--out", default="runs", help="directory for the timeline JSON")
    ap.add_argument("--quiet", action="store_true", help="do not print the live log")
    ap.add_argument("--ignore", action="append", default=[], metavar="x0,y0,x1,y1",
                    help="screen region whose changes never wake the agent (e.g. this terminal); repeatable")
    args = ap.parse_args(argv)
    if args.sim and args.screen != "browser":
        ap.error("--sim needs --screen browser (the simulated model reads the arena page's ground truth)")
    if args.sim and args.url and "arena" not in args.url:
        ap.error("--sim only works on the arena page")
    if args.region:
        try:
            r = tuple(int(v) for v in args.region.split(","))
            assert len(r) == 4
            args.region = r
        except (ValueError, AssertionError):
            ap.error("--region must be x,y,w,h")
    return args


def make_env(args: argparse.Namespace) -> Any:
    if args.screen == "desktop":
        from .env.desktop import DesktopEnv
        return DesktopEnv(fps=args.fps, monitor=args.monitor, region=args.region, input=args.input)
    from .env.browser import BrowserEnv
    return BrowserEnv(args.url or arena_url(args.task, args.seed), headless=not args.headful)


def make_model(args: argparse.Namespace, env: Any) -> Any:
    if args.sim:
        from .model.sim import SimBackend
        if hasattr(env, "snapshots"):
            env.snapshots = True              # per-frame ground truth: the sim only knows what its frame showed
        return SimBackend(env.oracle)
    from .model.gemini import GeminiBackend
    return GeminiBackend(model=args.model, reasoning_effort=args.reasoning_effort or None)


def dump(args: argparse.Namespace, agent: StreamingAgent, env: Any, t0: float, extra: dict) -> str:
    os.makedirs(args.out, exist_ok=True)
    ts = time.time()
    path = os.path.join(args.out, time.strftime("%Y%m%d-%H%M%S", time.localtime(ts)) + f"-{int(ts * 1000) % 1000:03d}.json")
    stats = getattr(env, "stats", None)
    doc = {
        "args": {k: v for k, v in vars(args).items()},
        "screen": {"width": env.width, "height": env.height},
        "frames_in": agent.frames_in, "frames_changed": agent.frames_changed,
        "capture": stats.summary() if stats is not None and hasattr(stats, "summary") else None,
        **extra,
        # times in ms since the agent started
        "timeline": [{k: (round((v - t0) * 1000, 1) if k in ("t", "speech_end_t") and isinstance(v, float) else v)
                      for k, v in e.items()} for e in agent.timeline],
    }
    with open(path, "w") as f:
        json.dump(doc, f, indent=1, default=str)
    return path


async def run(args: argparse.Namespace) -> int:
    say = (lambda s: None) if args.quiet else (lambda s: print(s, flush=True))
    env = make_env(args)
    await env.start()
    on_arena = args.screen == "browser" and hasattr(env, "arena_state") and (not args.url or "arena" in args.url)

    if args.speech == "web":
        from .stt.webspeech import WebSpeechSource
        inner: Any = WebSpeechSource(port=args.port)
        await inner.start()
        say(f"speech page: {inner.url}  (open it in Chrome/Edge/Safari; mic or type)")
        if args.open:
            import webbrowser
            webbrowser.open(inner.url)
    else:
        from .stt.scripted import ScriptedSpeech
        inner = ScriptedSpeech(args.say)
    speech = SpeechTap(inner)

    model = make_model(args, env)
    ignore = tuple(tuple(int(v) for v in r.split(",")) for r in args.ignore)
    agent = StreamingAgent(env, model, speech, AgentConfig(ignore_regions=ignore))
    speech.agent = agent
    say(f"screen: {args.screen} {env.width}x{env.height}"
        + (f" ({env.input.name} input, {env.scale:g}x)" if args.screen == "desktop" else "")
        + f" | model: {getattr(model, 'name', '?')} | speech: {args.speech} | Ctrl-C to stop")

    stop = asyncio.Event()
    loop = asyncio.get_running_loop()
    for sig in (signal.SIGINT, signal.SIGTERM):
        try:
            loop.add_signal_handler(sig, stop.set)
        except (NotImplementedError, RuntimeError):
            pass                                  # Windows: KeyboardInterrupt still ends asyncio.run

    t0 = now()
    runner = asyncio.create_task(agent.run(stop))
    tail = asyncio.create_task(tail_timeline(agent, t0, inner if args.speech == "web" else None, args.quiet))
    speech_t0: Optional[float] = None
    if args.speech == "script":
        await asyncio.sleep(args.say_delay)       # model warm-up happens before the user talks
        speech_t0 = now()
        inner.begin(speech_t0)
        say(f"+{speech_t0 - t0:7.3f}s  (scripted user starts saying {_q(args.say)})")
    if on_arena:
        await env.arena_start()                   # start the arena's scheduled UI dynamics, if any

    deadline = t0 + args.timeout if args.timeout > 0 else None
    done_t: Optional[float] = None
    try:
        while not stop.is_set():
            await asyncio.sleep(0.05)
            if runner.done():
                exc = runner.exception()
                if exc is not None:
                    print(f"agent crashed: {exc!r}", file=sys.stderr)
                break
            if agent.done and done_t is None:
                done_t = now()
            if args.exit_when_done and done_t is not None and now() - done_t > 0.3:
                break                             # small grace period so the last log lines land
            if deadline is not None and now() > deadline:
                say("timeout")
                break
    finally:
        stop.set()
        try:
            await asyncio.wait_for(runner, 5)
        except Exception:
            pass
        await asyncio.sleep(0.06)                 # let the tail print the final events
        tail.cancel()
        # agent.done is also set when it gives up; only a "." from the model is success
        satisfied = any(e["kind"] == "done" for e in agent.timeline)
        extra: dict = {"done": satisfied, "gave_up": any(e["kind"] == "give_up" for e in agent.timeline)}
        if speech_t0 is not None:
            extra["speech_start_ms"] = round((speech_t0 - t0) * 1000, 1)
            if done_t is not None:
                extra["done_after_speech_start_ms"] = round((done_t - speech_t0) * 1000, 1)
        if on_arena:
            try:
                st = await env.arena_state()
                extra["arena"] = {k: st.get(k) for k in ("done", "success", "wrongActions", "goalReached", "goalTime")}
            except Exception as e:                # page gone: still dump what we have
                extra["arena"] = {"error": repr(e)}
        path = dump(args, agent, env, t0, extra)
        print("RESULT " + json.dumps({k: v for k, v in extra.items()} | {"timeline": path}), flush=True)
        for closer in (model.close, env.close, getattr(inner, "close", None)):
            if closer is not None:
                try:
                    await closer()
                except Exception:
                    pass
    if args.exit_when_done:
        ok = extra["done"] and (not on_arena or bool(extra.get("arena", {}).get("success")))
        return 0 if ok else 1
    return 0


def main(argv: Optional[list[str]] = None) -> None:
    args = parse_args(argv)
    try:
        sys.exit(asyncio.run(run(args)))
    except KeyboardInterrupt:
        sys.exit(130)


if __name__ == "__main__":
    main()
