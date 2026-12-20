"""Benchmark: streaming agent vs. the traditional sequential loop.

    python -m bench.run --backend sim --seeds 3
    python -m bench.run --backend gemini --model gemini-3.5-flash-lite --seeds 2

Every run drives the arena (bench/arena) in headless Chromium with a scripted
user utterance, then reads ground truth (success, wrong clicks, timing) from
the page.  Latencies are measured from the moment the user STOPS SPEAKING.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import statistics
import sys
import time
from dataclasses import asdict, replace
from typing import Any, Optional

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from bench.tasks import TASKS, arena_url  # noqa: E402
from rtcua.agent import AgentConfig, StreamingAgent  # noqa: E402
from rtcua.baseline import BaselineConfig, SequentialAgent  # noqa: E402
from rtcua.env.browser import BrowserEnv  # noqa: E402
from rtcua.model.sim import SimBackend, SimParams  # noqa: E402
from rtcua.stt.scripted import ScriptedSpeech  # noqa: E402
from rtcua.types import now  # noqa: E402

FULL = AgentConfig()
CONFIGS: dict[str, dict[str, Any]] = {
    "baseline": {"kind": "baseline", "persistent": False},
    "streaming": {"kind": "streaming", "persistent": True, "cfg": FULL},
    # leave-one-out ablations of the streaming agent
    "-stream_exec": {"kind": "streaming", "persistent": True, "cfg": replace(FULL, stream_exec=False)},
    "-speculate": {"kind": "streaming", "persistent": True, "cfg": replace(FULL, speculate=False)},
    "-anchor": {"kind": "streaming", "persistent": True, "cfg": replace(FULL, verify_anchor=False)},
    "-small_image": {"kind": "streaming", "persistent": True, "cfg": replace(FULL, image_max_side=4096, image_quality=90)},
    "-persistent": {"kind": "streaming", "persistent": False, "cfg": FULL},
    "-scene_restart": {"kind": "streaming", "persistent": True, "cfg": replace(FULL, restart_on_scene_change=False)},
    "-commit_gate": {"kind": "streaming", "persistent": True, "cfg": replace(FULL, commit_hold_ms=0.0)},
}


def make_backend(args: argparse.Namespace, env: BrowserEnv, persistent: bool, seed: int):
    if args.backend == "sim":
        return SimBackend(env.oracle, SimParams(seed=seed, ttft_base_ms=args.sim_ttft_ms,
                                                out_tok_per_s=args.sim_tok_s), persistent=persistent)
    from rtcua.model.gemini import GeminiBackend
    return GeminiBackend(model=args.model, reasoning_effort=args.reasoning_effort, persistent=persistent)


async def run_one(args: argparse.Namespace, task, seed: int, cname: str) -> dict:
    spec = CONFIGS[cname]
    record = getattr(args, "record_dir", None)
    env = BrowserEnv(arena_url(task.id, seed), record_video_dir=record)
    env.click_ripples = bool(record)
    env.snapshots = args.backend == "sim"
    await env.start()
    await asyncio.sleep(0.4)                     # let the first screencast frames arrive
    model = make_backend(args, env, spec["persistent"], seed)
    speech = ScriptedSpeech(task.utterance, words_ms=task.words_ms, pauses=task.pauses,
                            endpoint_ms=args.endpoint_ms)
    speech.start_t = None                        # wait for begin()
    if spec["kind"] == "baseline":
        agent: Any = SequentialAgent(env, model, speech, BaselineConfig(settle_s=args.baseline_settle))
    else:
        agent = StreamingAgent(env, model, speech, spec["cfg"])
    stop = asyncio.Event()
    # model warm-up (connection setup) happens before the user starts talking,
    # as it would in a running assistant
    runner = asyncio.create_task(agent.run(stop))
    await asyncio.sleep(0.5 if spec["persistent"] else 0.05)
    t0 = now()
    speech.begin(t0)
    await env.arena_start()
    sched = speech.schedule(t0)
    speech_end = max(e.speech_end_t or 0 for e in sched)
    state: dict = {}
    t_done_seen: Optional[float] = None
    agent_done_t: Optional[float] = None
    while True:
        await asyncio.sleep(0.02)
        state = await env.arena_state()
        tn = now()
        if state.get("done") and t_done_seen is None:
            t_done_seen = tn
        if t_done_seen and tn - t_done_seen > 0.4:
            break
        if getattr(agent, "done", False) and agent_done_t is None:
            agent_done_t = tn
        if agent_done_t and tn - agent_done_t > 1.5:
            break
        if tn - t0 > task.timeout_s:
            break
        if runner.done():
            if runner.exception():
                print("agent crashed:", repr(runner.exception()), file=sys.stderr)
            await asyncio.sleep(0.5)
            state = await env.arena_state()
            break
    stop.set()
    try:
        await asyncio.wait_for(runner, 5)
    except Exception:
        pass
    await model.close()
    await env.close()
    row = summarize(task, seed, cname, args.backend, t0, speech_end, state, agent)
    if env.video_path:
        row["video"], row["video_offset_s"] = env.video_path, t0 - env.video_t0
    return row


def summarize(task, seed, cname, backend, t0, speech_end, state, agent) -> dict:
    tl = agent.timeline
    acts = [e for e in tl if e["kind"] == "action"]
    executed = [e for e in acts if e["outcome"] in ("executed", "retargeted")]
    reqs = [e for e in tl if e["kind"] == "req_end"]
    events = state.get("events") or []
    success = bool(state.get("success"))
    t_complete = None
    if success and events:
        t_complete = t0 + max(ev["t"] for ev in events) / 1000.0
    first_exec = executed[0]["t"] if executed else None
    ttfts = [r["ttft_ms"] for r in reqs if r.get("ttft_ms") is not None and not r.get("cancelled")]
    return {
        "task": task.id, "seed": seed, "config": cname, "backend": backend,
        "success": success, "wrong_actions": state.get("wrongActions", 0),
        "speech_end_s": speech_end - t0,
        "first_action_ms": (first_exec - speech_end) * 1000 if first_exec else None,
        "complete_ms": (t_complete - speech_end) * 1000 if t_complete else None,
        "requests": len(reqs),
        "cancelled": sum(1 for r in reqs if r.get("cancelled")),
        "input_tokens": sum(r.get("input_tokens") or 0 for r in reqs),
        "output_tokens": sum(r.get("output_tokens") or 0 for r in reqs),
        "cached_tokens": sum(r.get("cached_tokens") or 0 for r in reqs),
        "ttft_ms_median": statistics.median(ttfts) if ttfts else None,
        "stale_ui_drops": sum(1 for a in acts if a["outcome"] == "dropped_stale_ui"),
        "stale_intent_drops": sum(1 for a in acts if a["outcome"] == "dropped_stale_intent"),
        "retargeted": sum(1 for a in acts if a["outcome"] == "retargeted"),
        "errors": [r["error"] for r in reqs if r.get("error")][:3],
        "frames_in": getattr(agent, "frames_in", None),
        "frames_changed": getattr(agent, "frames_changed", None),
        "timeline": [{k: (round((v - t0) * 1000, 1) if k in ("t", "speech_end_t") and isinstance(v, float) else v)
                      for k, v in e.items()} for e in tl],
    }


def pct(xs: list[float], p: float) -> Optional[float]:
    xs = sorted(x for x in xs if x is not None)
    if not xs:
        return None
    k = (len(xs) - 1) * p
    lo, hi = int(k), min(int(k) + 1, len(xs) - 1)
    return xs[lo] + (xs[hi] - xs[lo]) * (k - lo)


def table(rows: list[dict], configs: list[str]) -> str:
    out = ["| config | success | wrong clicks | first action p50 / p90 (ms) | task complete p50 / p90 (ms) | model calls / task | input tok / task | stale-UI drops | retargets |",
           "|---|---|---|---|---|---|---|---|---|"]
    for c in configs:
        rs = [r for r in rows if r["config"] == c]
        if not rs:
            continue
        n = len(rs)
        fa = [r["first_action_ms"] for r in rs]
        cm = [r["complete_ms"] for r in rs if r["success"]]
        f = lambda v: "–" if v is None else f"{v:.0f}"  # noqa: E731
        out.append(f"| {c} | {sum(r['success'] for r in rs)}/{n} | {sum(r['wrong_actions'] > 0 for r in rs)} | "
                   f"{f(pct(fa, .5))} / {f(pct(fa, .9))} | {f(pct(cm, .5))} / {f(pct(cm, .9))} | "
                   f"{statistics.mean(r['requests'] for r in rs):.1f} | {statistics.mean(r['input_tokens'] for r in rs):.0f} | "
                   f"{sum(r['stale_ui_drops'] for r in rs)} | {sum(r['retargeted'] for r in rs)} |")
    return "\n".join(out)


def per_task_table(rows: list[dict], configs: list[str]) -> str:
    tasks = list(dict.fromkeys(r["task"] for r in rows))
    out = ["| task | " + " | ".join(configs) + " |", "|---|" + "---|" * len(configs)]
    for t in tasks:
        cells = []
        for c in configs:
            rs = [r for r in rows if r["task"] == t and r["config"] == c]
            if not rs:
                cells.append("")
                continue
            cm = pct([r["complete_ms"] for r in rs if r["success"]], .5)
            cells.append(f"{sum(r['success'] for r in rs)}/{len(rs)} · {'–' if cm is None else f'{cm:.0f} ms'}")
        out.append(f"| {t} | " + " | ".join(cells) + " |")
    return "\n".join(out)


async def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", choices=["sim", "gemini"], default="sim")
    ap.add_argument("--model", default="gemini-3.5-flash-lite")
    ap.add_argument("--reasoning-effort", default="none")
    ap.add_argument("--configs", default="baseline,streaming")
    ap.add_argument("--tasks", default="all")
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--seed0", type=int, default=0)
    ap.add_argument("--endpoint-ms", type=int, default=700)
    ap.add_argument("--sim-ttft-ms", type=float, default=330.0, help="simulated fixed time-to-first-token")
    ap.add_argument("--sim-tok-s", type=float, default=180.0, help="simulated output tokens/s")
    ap.add_argument("--baseline-settle", type=float, default=0.5)
    ap.add_argument("--out", default="results")
    ap.add_argument("--pause-between", type=float, default=0.0, help="seconds between runs (API rate limits)")
    args = ap.parse_args()
    configs = list(CONFIGS) if args.configs == "all" else args.configs.split(",")
    tasks = TASKS if args.tasks == "all" else [t for t in TASKS if t.id in args.tasks.split(",")]
    os.makedirs(args.out, exist_ok=True)
    stamp = time.strftime("%Y%m%d-%H%M%S")
    path = os.path.join(args.out, f"{args.backend}-{stamp}.jsonl")
    rows = []
    with open(path, "w") as f:
        for seed in range(args.seed0, args.seed0 + args.seeds):
            for task in tasks:
                for c in configs:
                    r = await run_one(args, task, seed, c)
                    rows.append(r)
                    f.write(json.dumps(r) + "\n")
                    f.flush()
                    fa = r["first_action_ms"]
                    cm = r["complete_ms"]
                    print(f"{task.id:16s} seed={seed} {c:14s} ok={r['success']!s:5s} wrong={r['wrong_actions']} "
                          f"first={'-' if fa is None else f'{fa:6.0f}'}ms complete={'-' if cm is None else f'{cm:6.0f}'}ms "
                          f"calls={r['requests']} cancel={r['cancelled']} stale={r['stale_ui_drops']} "
                          f"retarget={r['retargeted']} {r['errors'][:1] if r['errors'] else ''}", flush=True)
                    if args.pause_between:
                        await asyncio.sleep(args.pause_between)
    md = f"## {args.backend} ({args.model if args.backend == 'gemini' else 'simulated model'})\n\n" + \
         table(rows, configs) + "\n\n### per task (successes · median completion after speech end)\n\n" + \
         per_task_table(rows, configs) + "\n"
    with open(path.replace(".jsonl", ".md"), "w") as f:
        f.write(md)
    print("\n" + md)
    print("wrote", path)


if __name__ == "__main__":
    asyncio.run(main())
