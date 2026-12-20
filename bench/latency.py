"""Isolate each latency lever on a REAL model, holding the model fixed.

For one arena screenshot and one instruction, measure end-to-end request
latency under combinations of:
    connection : cold (new TLS connection per request) | warm (persistent HTTP/2)
    image      : full 1280x800 PNG                     | 768x480 JPEG q70
    output     : verbose JSON with reasoning           | terse action line
and report time to first byte, time until the first *executable* action is
complete in the stream, and total time.

    python -m bench.latency --model gemini-3.5-flash-lite --n 5
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import statistics
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from bench.tasks import arena_url  # noqa: E402
from rtcua.env.browser import BrowserEnv  # noqa: E402
from rtcua.model.base import InferRequest, StreamResult  # noqa: E402
from rtcua.model.gemini import GeminiBackend  # noqa: E402
from rtcua.perception import model_image  # noqa: E402
from rtcua.protocol import StreamParser, parse_baseline  # noqa: E402
from rtcua.types import Frame, now  # noqa: E402


async def grab(task: str) -> tuple[Frame, list]:
    env = BrowserEnv(arena_url(task, 0))
    await env.start()
    await asyncio.sleep(0.3)
    f = await env.screenshot()
    layout = await env.page.evaluate("() => window.arena.layout()")
    await env.close()
    return f, layout


async def one(backend: GeminiBackend, frame: Frame, img: bytes, iw: int, ih: int, text: str, verbose: bool) -> dict:
    req = InferRequest(1, frame, img, iw, ih, text, True, [], verbose=verbose)
    res = StreamResult()
    t0 = now()
    first_action = None
    parser = StreamParser(frame.width, frame.height)
    async for d in backend.stream(req, res):
        if not verbose and first_action is None:
            for c in parser.feed(d):
                first_action = first_action or (now() - t0, c)
    if not verbose and first_action is None:
        for c in parser.close():
            first_action = (now() - t0, c)
    total = now() - t0
    if verbose:
        c = parse_baseline(res.text, frame.width, frame.height)
        first_action = (total, c) if c else None
    return {"ttfb_ms": (res.t_first_token - t0) * 1000 if res.t_first_token else None,
            "first_action_ms": first_action[0] * 1000 if first_action else None,
            "total_ms": total * 1000, "error": res.error,
            "cmd": (first_action[1].op, round(first_action[1].x or -1), round(first_action[1].y or -1)) if first_action else None,
            "in_tok": res.usage.input_tokens, "out_tok": res.usage.output_tokens, "text": res.text[:200]}


async def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="gemini-3.5-flash-lite")
    ap.add_argument("--reasoning-effort", default="none")
    ap.add_argument("--n", type=int, default=5)
    ap.add_argument("--pause", type=float, default=4.5, help="seconds between requests (free-tier RPM)")
    ap.add_argument("--task", default="click_static")
    ap.add_argument("--text", default="Click the submit button")
    ap.add_argument("--out", default="results")
    args = ap.parse_args()
    frame, layout = await grab(args.task)
    target = next((e for e in layout if "submit" in e["label"].lower()), None)
    small, sw, sh = model_image(await _png_to_jpeg(frame.jpeg), 768)
    variants = [
        ("cold + full PNG + verbose JSON  (traditional)", False, "png", True),
        ("warm + full PNG + verbose JSON", True, "png", True),
        ("warm + 768 JPEG + verbose JSON", True, "jpg", True),
        ("warm + 768 JPEG + terse lines", True, "jpg", False),
        ("cold + 768 JPEG + terse lines", False, "jpg", False),
    ]
    warm = GeminiBackend(model=args.model, reasoning_effort=args.reasoning_effort, persistent=True)
    await warm.warm()
    cold = GeminiBackend(model=args.model, reasoning_effort=args.reasoning_effort, persistent=False)
    rows: dict[str, list[dict]] = {v[0]: [] for v in variants}
    for i in range(args.n):
        for name, is_warm, kind, verbose in variants:
            img, iw, ih = (frame.jpeg, frame.width, frame.height) if kind == "png" else (small, sw, sh)
            r = await one(warm if is_warm else cold, frame, img, iw, ih, args.text, verbose)
            if target and r["cmd"] and r["cmd"][0] == "click":
                x, y = r["cmd"][1], r["cmd"][2]
                r["hit"] = target["x"] <= x <= target["x"] + target["w"] and target["y"] <= y <= target["y"] + target["h"]
            rows[name].append(r)
            print(f"[{i}] {name:46s} ttfb={r['ttfb_ms'] or -1:6.0f} first_action={r['first_action_ms'] or -1:6.0f} "
                  f"total={r['total_ms']:6.0f} in={r['in_tok']} out={r['out_tok']} hit={r.get('hit')} {r['error'] or ''}",
                  flush=True)
            await asyncio.sleep(args.pause)
    await warm.close()
    os.makedirs(args.out, exist_ok=True)
    path = os.path.join(args.out, f"latency-{args.model}-{time.strftime('%Y%m%d-%H%M%S')}")
    with open(path + ".json", "w") as f:
        json.dump(rows, f, indent=1)
    md = [f"## Real-model latency levers ({args.model}, reasoning_effort={args.reasoning_effort}, n={args.n})\n",
          "| variant | TTFB p50 | first executable action p50 | total p50 | input tok | output tok | clicks on target |",
          "|---|---|---|---|---|---|---|"]
    for name, rs in rows.items():
        ok = [r for r in rs if not r["error"]]
        med = lambda k: statistics.median([r[k] for r in ok if r[k] is not None]) if ok else float("nan")  # noqa: E731
        hits = sum(1 for r in ok if r.get("hit"))
        md.append(f"| {name} | {med('ttfb_ms'):.0f} ms | {med('first_action_ms'):.0f} ms | {med('total_ms'):.0f} ms | "
                  f"{statistics.median([r['in_tok'] for r in ok]) if ok else 0:.0f} | "
                  f"{statistics.median([r['out_tok'] for r in ok]) if ok else 0:.0f} | {hits}/{len(rs)} |")
    open(path + ".md", "w").write("\n".join(md) + "\n")
    print("\n".join(md))


async def _png_to_jpeg(png: bytes) -> bytes:
    import cv2
    import numpy as np
    im = cv2.imdecode(np.frombuffer(png, np.uint8), cv2.IMREAD_COLOR)
    return cv2.imencode(".jpg", im, [cv2.IMWRITE_JPEG_QUALITY, 90])[1].tobytes()


if __name__ == "__main__":
    asyncio.run(main())
