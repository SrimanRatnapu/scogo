"""Micro-benchmarks for the pieces that run on every frame, and a
demonstration of the back-pressure problem (30 FPS producer, ~2 FPS model).

    python -m bench.micro
"""
from __future__ import annotations

import asyncio
import io
import os
import statistics
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np  # noqa: E402

from rtcua.bus import LatestSlot  # noqa: E402
from rtcua.perception import anchor, decode_gray, diff, model_image, thumbnail  # noqa: E402


def timeit(fn, n=200) -> float:
    fn()
    t = time.perf_counter()
    for _ in range(n):
        fn()
    return (time.perf_counter() - t) / n * 1000


async def capture_frames() -> tuple[bytes, bytes, bytes, list]:
    from bench.tasks import arena_url
    from rtcua.env.browser import BrowserEnv
    env = BrowserEnv(arena_url("layout_shift", 0))
    await env.start()
    await asyncio.sleep(0.3)
    before = (await env.page.screenshot(type="jpeg", quality=70))
    png = await env.page.screenshot(type="png")
    await env.arena_start()
    sched = await env.page.evaluate("() => window.arena.schedule")
    await asyncio.sleep(sched["banner_at"] / 1000 + 0.4)
    after = (await env.page.screenshot(type="jpeg", quality=70))
    layout = await env.page.evaluate("() => window.arena.layout()")
    await env.close()
    return before, after, png, layout


async def backpressure(seconds: float = 6.0, fps: float = 30.0, model_s: float = 0.5) -> dict:
    """Producer at `fps`, consumer that takes `model_s` per item. Compare a
    FIFO queue (what a naive pipeline does) with a latest-value slot."""
    out = {}
    # FIFO
    q: asyncio.Queue = asyncio.Queue()
    ages_fifo = []

    async def prod_q():
        t_end = time.perf_counter() + seconds
        while time.perf_counter() < t_end:
            await q.put(time.perf_counter())
            await asyncio.sleep(1 / fps)

    async def cons_q():
        t_end = time.perf_counter() + seconds
        while time.perf_counter() < t_end:
            t = await q.get()
            ages_fifo.append((time.perf_counter() - t) * 1000)
            await asyncio.sleep(model_s)

    await asyncio.gather(prod_q(), cons_q())
    out["fifo"] = {"consumed": len(ages_fifo), "age_first_ms": ages_fifo[0], "age_last_ms": ages_fifo[-1],
                   "backlog_at_end": q.qsize()}
    # latest slot
    slot: LatestSlot[float] = LatestSlot()
    ages = []

    async def prod_s():
        t_end = time.perf_counter() + seconds
        while time.perf_counter() < t_end:
            await slot.put(time.perf_counter())
            await asyncio.sleep(1 / fps)

    async def cons_s():
        v = 0
        t_end = time.perf_counter() + seconds
        while time.perf_counter() < t_end:
            v, t = await slot.get_newer(v)
            ages.append((time.perf_counter() - t) * 1000)
            await asyncio.sleep(model_s)

    await asyncio.gather(prod_s(), cons_s())
    out["latest"] = {"consumed": len(ages), "age_median_ms": statistics.median(ages), "age_max_ms": max(ages),
                     "dropped": slot.dropped}
    return out


async def main() -> None:
    before, after, png, layout = await capture_frames()
    W, H = 1280, 800
    tb, ta = thumbnail(before), thumbnail(after)
    gb, ga = decode_gray(before, W, H), decode_gray(after, W, H)
    submit = next(e for e in layout if "submit" in e["label"].lower())
    cx, cy = submit["x"] + submit["w"] / 2, submit["y"] + submit["h"] / 2
    rows = [
        ("thumbnail (DCT-domain 1/8 decode + resize)", timeit(lambda: thumbnail(after))),
        ("frame diff on 96x60 thumbnails", timeit(lambda: diff(ta, tb, W, H), 2000)),
        ("full grayscale decode 1280x800 (lazy, only when anchoring)", timeit(lambda: decode_gray(after, W, H))),
        ("visual anchor, target unchanged", timeit(lambda: anchor(gb, gb, cx, cy))),
        ("model image: 1280x800 -> 768x480 JPEG q70", timeit(lambda: model_image(before), 50)),
    ]
    img, iw, ih = model_image(before)
    print("## per-frame / per-action CPU cost (this machine, 1 core)\n")
    print("| step | ms |\n|---|---|")
    for name, ms in rows:
        print(f"| {name} | {ms:.2f} |")
    print(f"\npayload: full PNG {len(png)/1024:.0f} KB (1280x800, ~4 image tiles) vs model JPEG {len(img)/1024:.0f} KB ({iw}x{ih}, 1 tile)")
    print(f"layout_shift change score between pre/post banner frames: {diff(ta, tb, W, H).score:.3f}")
    # anchor on the layout shift: aim at Submit where it was BEFORE the banner
    # (found by locating the post-banner button in the pre-banner frame)
    import cv2
    tpl = ga[int(cy) - 20:int(cy) + 20, int(cx) - 50:int(cx) + 50]
    res = cv2.matchTemplate(gb, tpl, cv2.TM_CCOEFF_NORMED)
    _, _, _, loc = cv2.minMaxLoc(res)
    px, py = loc[0] + 50, loc[1] + 20
    r = anchor(gb, ga, px, py)
    print(f"anchor on layout_shift: model aimed at ({px:.0f},{py:.0f}) in the old frame -> {r.how} to "
          f"({r.x:.0f},{r.y:.0f}); true target centre ({cx:.0f},{cy:.0f}); "
          f"t={timeit(lambda: anchor(gb, ga, px, py), 50):.2f} ms")
    print("\n## back-pressure: 30 FPS screen, model takes 500 ms per request\n")
    bp = await backpressure()
    f, l = bp["fifo"], bp["latest"]
    print(f"FIFO queue:   consumed {f['consumed']} frames; age of the frame the model sees grows from "
          f"{f['age_first_ms']:.0f} ms to {f['age_last_ms']:.0f} ms; {f['backlog_at_end']} frames backlogged")
    print(f"latest slot:  consumed {l['consumed']} frames; median age {l['age_median_ms']:.1f} ms, "
          f"max {l['age_max_ms']:.1f} ms; {l['dropped']} stale frames dropped, never processed")


if __name__ == "__main__":
    asyncio.run(main())
