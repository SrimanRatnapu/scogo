"""Record a side-by-side demo video: sequential baseline vs streaming agent,
same task, same spoken instruction, captioned with what each agent is doing.

    python -m bench.demo --backend sim --tasks layout_shift,correction,form_fill,menu
    -> results/demo/demo.mp4
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import shutil
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from bench.run import run_one  # noqa: E402
from bench.tasks import TASKS  # noqa: E402
from rtcua.stt.scripted import ScriptedSpeech  # noqa: E402

FONT = next((f for f in ("/usr/share/fonts/opentype/inter/Inter-Regular.otf",
                         "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf") if os.path.exists(f)), "")
FONT_B = next((f for f in ("/usr/share/fonts/opentype/inter/Inter-SemiBold.otf",
                           "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf") if os.path.exists(f)), FONT)
SW, SH, CAP, HEAD = 960, 600, 170, 150


def captions(row: dict) -> list[tuple[float, str]]:
    """(time_s since t0, line) for the events worth narrating."""
    out = []
    starts = {}
    for e in row["timeline"]:
        t = e["t"] / 1000
        k = e["kind"]
        if k == "req_start":
            starts[e["id"]] = e
            out.append((t, f"-> model request #{e['id']}" + ("" if e.get("final") else " (on partial transcript)")))
        elif k == "cancel" and e.get("why") != "shutdown":
            out.append((t, f"x  request #{e['id']} cancelled ({e.get('why')})"))
        elif k == "action":
            o, raw = e["outcome"], (e.get("raw") or "")[:28]
            if o == "executed":
                out.append((t, f"*  executed  {raw}"))
            elif o == "retargeted":
                out.append((t, f"<> UI moved - click retargeted by visual anchor"))
            elif o == "dropped_stale_ui":
                out.append((t, f"x  target moved - dropped {raw}, re-planning"))
            elif o == "dropped_stale_intent":
                out.append((t, f"x  user corrected - dropped {raw}"))
    if row.get("success") and row.get("complete_ms") is not None:
        last = max((t for t, c in out if c.startswith("*")), default=0.0)
        out.append((max(row["speech_end_s"] + row["complete_ms"] / 1000, last + 0.001),
                    f"OK task complete  {row['complete_ms']:.0f} ms after speech end"))
    elif not row.get("success"):
        out.append((row["speech_end_s"] + 8, "FAILED"))
    return sorted(out)


def write(path: str, text: str) -> str:
    with open(path, "w") as f:
        f.write(text)
    return path


def drawtext(textfile: str, x: str, y: str, size: int, t0: float, t1: float, color: str = "white",
             bold: bool = False) -> str:
    return (f"drawtext=fontfile={FONT_B if bold else FONT}:textfile={textfile}:expansion=none:x={x}:y={y}:"
            f"fontsize={size}:fontcolor={color}:enable='between(t,{t0:.3f},{t1:.3f})'")


def compose(task, rows: dict, workdir: str, out: str) -> None:
    os.makedirs(workdir, exist_ok=True)
    dur = max((r["speech_end_s"] + (r["complete_ms"] or 6000) / 1000) for r in rows.values()) + 1.6
    speech = ScriptedSpeech(task.utterance, words_ms=task.words_ms, pauses=task.pauses).schedule(0.0)
    words = [(e.speech_end_t, e.text) for e in speech if e.vad is None and not e.final]
    speech_end = words[-1][0]
    filters = []
    inputs = []
    for i, side in enumerate(("baseline", "streaming")):
        r = rows[side]
        inputs += ["-ss", f"{max(0.0, r['video_offset_s']):.3f}", "-i", r["video"]]
        chain = [f"[{i}:v]setpts=PTS-STARTPTS,scale={SW}:{SH},pad={SW}:{SH + CAP}:0:0:color=0x111111"]
        title = write(f"{workdir}/{side}_title.txt", "SEQUENTIAL BASELINE  (screenshot -> wait for model -> act)"
                      if side == "baseline" else "STREAMING AGENT  (perceive | listen | infer | act concurrently)")
        chain.append(drawtext(title, "16", f"{SH + 12}", 22, 0, dur, "0xf47230" if side == "baseline" else "0x4ea1ff", True))
        caps = captions(r)
        for j, (t, _) in enumerate(caps):
            t_next = caps[j + 1][0] if j + 1 < len(caps) else dur
            lines = [c for _, c in caps[max(0, j - 3):j + 1]]
            tf = write(f"{workdir}/{side}_cap{j}.txt", "\n".join(lines))
            chain.append(drawtext(tf, "16", f"{SH + 46}", 19, t, t_next, "0xdddddd"))
        filters.append(",".join(chain) + f"[s{i}]")
    head = [f"[s0][s1]hstack=inputs=2,pad={2 * SW}:{SH + CAP + HEAD}:0:{HEAD}:color=0x111111"]
    lab = write(f"{workdir}/says.txt", "User says:")
    head.append(drawtext(lab, "24", "22", 24, 0, dur, "0x9c9c9c"))
    for j, (t, text) in enumerate(words):
        t_next = words[j + 1][0] if j + 1 < len(words) else dur
        tf = write(f"{workdir}/w{j}.txt", f"\u201c{text}\u201d")
        head.append(drawtext(tf, "160", "16", 34, t, t_next, "white", True))
    note = write(f"{workdir}/note.txt", f"task: {task.id}  -  same model, same screen, same voice  -  "
                                        f"{'SIMULATED model latency' if rows['streaming']['backend'] == 'sim' else 'model: ' + rows['streaming']['backend']}")
    head.append(drawtext(note, "24", "70", 20, 0, dur, "0x9c9c9c"))
    ended = write(f"{workdir}/ended.txt", "(user stopped speaking)")
    head.append(drawtext(ended, "24", "104", 20, speech_end, dur, "0xffcc66"))
    head.append(f"drawtext=fontfile={FONT}:text='t = %{{eif\\:t*1000\\:d}} ms':x=w-tw-24:y=22:fontsize=26:fontcolor=white")
    filters.append(",".join(head) + "[v]")
    cmd = ["ffmpeg", "-y", "-loglevel", "error", *inputs, "-filter_complex", ";".join(filters), "-map", "[v]",
           "-t", f"{dur:.2f}", "-r", "25", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "23", out]
    subprocess.run(cmd, check=True)


async def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", choices=["sim", "gemini"], default="sim")
    ap.add_argument("--model", default="gemini-3.5-flash-lite")
    ap.add_argument("--reasoning-effort", default="none")
    ap.add_argument("--tasks", default="layout_shift,correction,form_fill,menu")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--out", default="results/demo")
    ap.add_argument("--endpoint-ms", type=int, default=700)
    ap.add_argument("--baseline-settle", type=float, default=0.5)
    ap.add_argument("--sim-ttft-ms", type=float, default=330.0)
    ap.add_argument("--sim-tok-s", type=float, default=180.0)
    ap.add_argument("--pause-between", type=float, default=0.0, help="seconds between runs (API rate limits)")
    args = ap.parse_args()
    args.record_dir = os.path.abspath(os.path.join(args.out, "raw"))
    os.makedirs(args.record_dir, exist_ok=True)
    clips = []
    for tid in args.tasks.split(","):
        task = next(t for t in TASKS if t.id == tid)
        rows = {}
        for c in ("baseline", "streaming"):
            r = await run_one(args, task, args.seed, c)
            rows[c] = r
            if args.pause_between:
                await asyncio.sleep(args.pause_between)
            print(f"{tid} {c}: ok={r['success']} complete={r['complete_ms']}", flush=True)
        clip = os.path.join(args.out, f"{tid}.mp4")
        compose(task, rows, os.path.join(args.out, "work", tid), clip)
        clips.append(clip)
        with open(os.path.join(args.out, f"{tid}.json"), "w") as f:
            json.dump({k: {kk: vv for kk, vv in v.items() if kk != "timeline"} for k, v in rows.items()}, f, indent=1)
    lst = os.path.join(args.out, "clips.txt")
    with open(lst, "w") as f:
        f.writelines(f"file '{os.path.abspath(c)}'\n" for c in clips)
    final = os.path.join(args.out, "demo.mp4")
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", lst, "-c", "copy", final],
                   check=True)
    shutil.rmtree(os.path.join(args.out, "work"), ignore_errors=True)
    print("wrote", final)


if __name__ == "__main__":
    asyncio.run(main())
