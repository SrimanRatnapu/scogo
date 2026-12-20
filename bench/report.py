"""Build a self-contained HTML report from benchmark JSONL files.

    python -m bench.report results/sim-*.jsonl -o results/report.html

Shows: headline numbers, per-task dumbbell (baseline vs streaming), the
leave-one-out ablations, and per-run timelines (speech, model requests,
cancellations, actions, scheduled UI changes) on one clock.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from bench.tasks import TASKS, arena_url  # noqa: E402
from rtcua.stt.scripted import ScriptedSpeech  # noqa: E402


async def schedules(pairs: set[tuple[str, int]]) -> dict[str, dict]:
    from rtcua.env.browser import BrowserEnv
    out = {}
    env = BrowserEnv(arena_url("click_static", 0))
    await env.start()
    for task, seed in sorted(pairs):
        await env.goto(arena_url(task, seed))
        out[f"{task}:{seed}"] = await env.page.evaluate("() => window.arena.schedule || {}")
    await env.close()
    return out


def speech_words(endpoint_ms: int = 700) -> dict[str, list]:
    out = {}
    for t in TASKS:
        evs = ScriptedSpeech(t.utterance, words_ms=t.words_ms, pauses=t.pauses, endpoint_ms=endpoint_ms).schedule(0.0)
        words, prev_end = [], 0.0
        for e in evs:
            if e.vad is None and not e.final:
                w = e.text.split()[-1]
                end = e.speech_end_t * 1000
                words.append([w, end - t.words_ms, end])
        final = [e.t * 1000 for e in evs if e.final][0]
        out[t.id] = {"words": words, "final_ms": final, "utterance": t.utterance}
    return out


def slim(r: dict) -> dict:
    keep = ("task", "seed", "config", "backend", "success", "wrong_actions", "speech_end_s", "first_action_ms",
            "complete_ms", "requests", "cancelled", "input_tokens", "output_tokens", "stale_ui_drops",
            "stale_intent_drops", "retargeted")
    d = {k: r.get(k) for k in keep}
    tl = []
    for e in r.get("timeline", []):
        k = e["kind"]
        if k in ("req_start", "req_first_token", "req_end", "cancel", "action", "intent", "done"):
            tl.append({x: e.get(x) for x in ("kind", "t", "id", "raw", "outcome", "text", "final", "cancelled",
                                              "why", "detail", "input_tokens", "output_tokens", "ttft_ms", "change")
                       if e.get(x) is not None})
    d["timeline"] = tl
    return d


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="+")
    ap.add_argument("-o", "--out", default="results/report.html")
    ap.add_argument("--title", default=None)
    ap.add_argument("--exclude-api-errors", action="store_true",
                    help="drop runs where the model API returned an error or never answered (rate limits, overload)")
    ap.add_argument("--sim-ttft-ms", type=float, default=330.0, help="the simulated TTFT the runs used (for the caption)")
    args = ap.parse_args()
    rows = []
    for f in args.files:
        rows += [json.loads(l) for l in open(f) if l.strip()]
    if args.exclude_api_errors:
        def api_failed(r):
            tl = r.get("timeline", [])
            hung = any(e["kind"] == "req_start" for e in tl) and not any(e["kind"] == "req_end" for e in tl)
            return bool(r.get("errors")) or hung
        dropped = sum(api_failed(r) for r in rows)
        rows = [r for r in rows if not api_failed(r)]
        print(f"excluded {dropped} runs with API errors")
    else:
        dropped = 0
    backend = rows[0]["backend"] if rows else "?"
    pairs = {(r["task"], r["seed"]) for r in rows}
    sched = asyncio.run(schedules(pairs))
    data = {"rows": [slim(r) for r in rows], "schedules": sched, "speech": speech_words(),
            "backend": backend, "tasks": [t.id for t in TASKS if any(r["task"] == t.id for r in rows)],
            "configs": list(dict.fromkeys(r["config"] for r in rows)), "sim_ttft": args.sim_ttft_ms, "excluded": dropped}
    title = args.title or ("Streaming vs. sequential computer-use agent — " +
                           ("simulated model" if backend == "sim" else backend))
    html = TEMPLATE.replace("__DATA__", json.dumps(data)).replace("__TITLE__", title)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    open(args.out, "w").write(html)
    print("wrote", args.out, f"({len(rows)} runs)")


TEMPLATE = r"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>__TITLE__</title>
<meta name="claude:search" content="Benchmark report comparing a streaming real-time computer-use agent against the traditional screenshot-then-act loop. Shows headline latency tiles, a per-task dumbbell chart, leave-one-out ablation bars and interactive per-run timelines of speech, model requests and actions. Also known as a latency benchmark, ablation study or agent evaluation dashboard.">
<style>
.viz-root{color-scheme:light;--surface-1:#ffffff;--page:#f9f9f9;--text-primary:#191919;--text-secondary:#666666;
 --grid:#e7e7e7;--axis:#c2c2c2;--border:rgba(11,11,11,.10);--series-1:#257de0;--series-2:#f47230;--neutral:#9c9c9c;--good:#006c10;--crit:#dc3c3d}
@media (prefers-color-scheme:dark){:root:where(:not([data-theme="light"])) .viz-root{color-scheme:dark;--surface-1:#191919;--page:#0b0b0b;
 --text-primary:#efefef;--text-secondary:#9c9c9c;--grid:#303030;--axis:#474747;--border:rgba(255,255,255,.10);--series-1:#338ced;--series-2:#e76624;--neutral:#6b6b6b;--good:#53c556;--crit:#eb6263}}
:root[data-theme="dark"] .viz-root{color-scheme:dark;--surface-1:#191919;--page:#0b0b0b;--text-primary:#efefef;--text-secondary:#9c9c9c;--grid:#303030;--axis:#474747;--border:rgba(255,255,255,.10);--series-1:#338ced;--series-2:#e76624;--neutral:#6b6b6b;--good:#53c556;--crit:#eb6263}
*{box-sizing:border-box}
body{margin:0;font-family:system-ui,-apple-system,"Segoe UI",sans-serif}
.viz-root{background:var(--page);color:var(--text-primary);min-height:100vh;padding:28px clamp(16px,4vw,48px) 60px}
h1{font-size:22px;margin:0 0 6px;font-weight:650}
h2{font-size:16px;margin:36px 0 4px;font-weight:620}
p.sub,.note{color:var(--text-secondary);font-size:13.5px;line-height:1.5;margin:0 0 12px;max-width:860px}
.badge{display:inline-block;font-size:12px;padding:2px 8px;border-radius:999px;border:1px solid var(--border);color:var(--text-secondary);margin-left:8px;vertical-align:2px}
.tiles{display:grid;grid-template-columns:repeat(auto-fit,minmax(190px,1fr));gap:12px;margin:18px 0 6px;max-width:1100px}
.tile{background:var(--surface-1);border:1px solid var(--border);border-radius:10px;padding:14px 16px}
.tile .k{font-size:12.5px;color:var(--text-secondary)}.tile .v{font-size:28px;font-weight:650;margin-top:4px}
.tile .d{font-size:12.5px;color:var(--text-secondary);margin-top:2px}
.card{background:var(--surface-1);border:1px solid var(--border);border-radius:10px;padding:16px;max-width:1100px;margin-top:10px}
.legend{display:flex;gap:16px;font-size:12.5px;color:var(--text-secondary);margin:0 0 8px;flex-wrap:wrap}
.legend i{display:inline-block;width:10px;height:10px;border-radius:50%;margin-right:6px;vertical-align:-1px}
svg text{font-family:inherit}
.tick{font-size:11px;fill:var(--text-secondary);font-variant-numeric:tabular-nums}
.lab{font-size:12.5px;fill:var(--text-primary)}
.lab2{font-size:11.5px;fill:var(--text-secondary)}
#tip{position:fixed;pointer-events:none;background:var(--surface-1);color:var(--text-primary);border:1px solid var(--border);
 border-radius:8px;padding:8px 10px;font-size:12.5px;line-height:1.45;box-shadow:0 4px 16px rgba(0,0,0,.12);display:none;max-width:340px;z-index:9}
select{font:inherit;font-size:13px;padding:5px 8px;border-radius:7px;border:1px solid var(--border);background:var(--surface-1);color:var(--text-primary)}
table{border-collapse:collapse;font-size:12.5px;font-variant-numeric:tabular-nums;width:100%}
th,td{padding:6px 8px;border-bottom:1px solid var(--grid);text-align:right}th:first-child,td:first-child{text-align:left}
th{color:var(--text-secondary);font-weight:560}
details summary{cursor:pointer;color:var(--text-secondary);font-size:13px;margin-top:10px}
.controls{display:flex;gap:10px;align-items:center;font-size:13px;color:var(--text-secondary);margin-bottom:8px;flex-wrap:wrap}
</style></head>
<body><div class="viz-root">
<h1>__TITLE__<span class="badge" id="badge"></span></h1>
<p class="sub" id="lede"></p>
<div class="tiles" id="tiles"></div>

<h2>Per task: time from end of speech to task complete (median)</h2>
<p class="note">Same model, same screen, same spoken instruction. Lower is better. Rows marked ✗ had failed runs (counts in the table).</p>
<div class="card"><div class="legend"><span><i style="background:var(--series-2)"></i>sequential baseline</span><span><i style="background:var(--series-1)"></i>streaming agent</span></div>
<svg id="dumb" width="100%"></svg>
<details><summary>Table view</summary><div id="tbl1"></div></details></div>

<h2>Which technique buys what (leave-one-out ablations)</h2>
<p class="note">Each bar removes one technique from the full streaming agent. Bar = median task completion after speech end across all tasks and seeds; label = successful runs.</p>
<div class="card"><svg id="abl" width="100%"></svg><details><summary>Table view</summary><div id="tbl2"></div></details></div>

<h2>Timelines: what each agent was doing, on one clock</h2>
<p class="note">0 ms = the user starts speaking. Word blocks are the scripted speech; the dashed line marks end of speech, the dotted line a scheduled UI change (banner, modal, shuffle…). Bars are model requests from send to last token (tick = first token); hollow bars were cancelled. Markers are actions: ● executed, ◆ retargeted by the visual anchor, ✕ dropped as stale.</p>
<div class="card"><div class="controls">Task <select id="selTask"></select> Seed <select id="selSeed"></select></div>
<svg id="tl" width="100%"></svg></div>
<div id="tip"></div>
</div>
<script>
const D = __DATA__;
const $ = s => document.querySelector(s);
const NS = "http://www.w3.org/2000/svg";
const el = (tag, attrs={}, parent) => { const e = document.createElementNS(NS, tag); for (const k in attrs) e.setAttribute(k, attrs[k]); if (parent) parent.appendChild(e); return e; };
const css = v => getComputedStyle(document.querySelector('.viz-root')).getPropertyValue(v).trim();
const med = xs => { xs = xs.filter(x => x != null).sort((a,b)=>a-b); if (!xs.length) return null; const m = (xs.length-1)/2; return (xs[Math.floor(m)] + xs[Math.ceil(m)])/2; };
const mean = xs => xs.length ? xs.reduce((a,b)=>a+b,0)/xs.length : null;
const fmt = v => v == null ? "–" : Math.round(v).toLocaleString() + " ms";
const tip = $("#tip");
function showTip(ev, html){ tip.innerHTML = html; tip.style.display = "block"; const x = Math.min(ev.clientX + 14, innerWidth - 360); tip.style.left = x + "px"; tip.style.top = (ev.clientY + 14) + "px"; }
function hideTip(){ tip.style.display = "none"; }
const rows = D.rows, CFG = D.configs;
const has = c => rows.some(r => r.config === c);
const sel = (c, t) => rows.filter(r => r.config === c && (!t || r.task === t));
const LABEL = {"baseline":"sequential baseline","streaming":"streaming (all techniques)","-stream_exec":"− execute-while-streaming","-speculate":"− speculative start on partial transcript","-anchor":"− visual anchor check","-small_image":"− downscaled single-tile image","-persistent":"− persistent warm connection","-commit_gate":"− VAD commit gate","-scene_restart":"− restart when the screen changes mid-request"};

$("#badge").textContent = D.backend === "sim" ? "SIMULATED model latency" : "real model: " + D.backend;
$("#lede").textContent = (D.backend === "sim"
  ? "Model calls are simulated: perfect grounding, latency from fixed parameters (TTFT ≈ " + D.sim_ttft + " ms + prefill, 180 tok/s). Screen, speech timing, actions and scoring are real. Use these numbers for the architecture's shape, not for absolute model latency."
  : "Real model calls; screen, actions and scoring are real; speech is a scripted streaming-STT stream.") +
  " " + rows.length + " runs over " + D.tasks.length + " tasks." +
  (D.excluded ? " " + D.excluded + " runs where the model API returned a rate-limit/overload error or never answered are excluded (for both agents)." : "");

// ---------------------------------------------------------------- tiles
(function(){
  const b = sel("baseline"), s = sel("streaming");
  const bc = med(b.filter(r=>r.success).map(r=>r.complete_ms)), sc = med(s.filter(r=>r.success).map(r=>r.complete_ms));
  const bf = med(b.map(r=>r.first_action_ms)), sf = med(s.map(r=>r.first_action_ms));
  const tiles = [
    ["Task complete after speech end", fmt(sc), `streaming · baseline ${fmt(bc)}` + (bc && sc ? ` (${(bc/sc).toFixed(1)}× faster)` : "")],
    ["First action after speech end", fmt(sf), `streaming · baseline ${fmt(bf)}`],
    ["Tasks succeeded", `${s.filter(r=>r.success).length}/${s.length}`, `streaming · baseline ${b.filter(r=>r.success).length}/${b.length}`],
    ["Model calls per task", s.length ? mean(s.map(r=>r.requests)).toFixed(1) : "–", `streaming (${s.length ? mean(s.map(r=>r.cancelled)).toFixed(1) : 0} cancelled) · baseline ${b.length ? mean(b.map(r=>r.requests)).toFixed(1) : "–"}`],
    ["Input tokens per task", s.length ? Math.round(mean(s.map(r=>r.input_tokens))).toLocaleString() : "–", `streaming · baseline ${b.length ? Math.round(mean(b.map(r=>r.input_tokens))).toLocaleString() : "–"}`],
  ];
  $("#tiles").innerHTML = tiles.map(([k,v,d]) => `<div class="tile"><div class="k">${k}</div><div class="v">${v}</div><div class="d">${d}</div></div>`).join("");
})();

// ------------------------------------------------------------ dumbbell
function drawDumb(){
  const svg = $("#dumb"); svg.innerHTML = "";
  const W = svg.clientWidth || 900, L = 150, R = 30, rowH = 30, top = 8;
  const tasks = D.tasks;
  const data = tasks.map(t => {
    const b = sel("baseline", t), s = sel("streaming", t);
    return {t, b: med(b.filter(r=>r.success).map(r=>r.complete_ms)), s: med(s.filter(r=>r.success).map(r=>r.complete_ms)),
            bn: b.length, bok: b.filter(r=>r.success).length, sn: s.length, sok: s.filter(r=>r.success).length};
  });
  const maxV = Math.max(1000, ...data.flatMap(d => [d.b||0, d.s||0])) * 1.08;
  const H = top + tasks.length * rowH + 28; svg.setAttribute("height", H);
  const x = v => L + (W - L - R) * v / maxV;
  const step = maxV > 4000 ? 1000 : 500;
  for (let v = 0; v <= maxV; v += step) {
    el("line", {x1:x(v), x2:x(v), y1:top, y2:H-22, stroke: v===0 ? css("--axis") : css("--grid"), "stroke-width":1}, svg);
    el("text", {x:x(v), y:H-6, "text-anchor":"middle", class:"tick"}, svg).textContent = v >= 1000 ? (v/1000)+" s" : v+" ms";
  }
  data.forEach((d, i) => {
    const y = top + i*rowH + rowH/2;
    el("text", {x:L-10, y:y+4, "text-anchor":"end", class:"lab"}, svg).textContent = d.t + ((d.bok < d.bn || d.sok < d.sn) ? " ✗" : "");
    if (d.b != null && d.s != null) el("line", {x1:x(d.s), x2:x(d.b), y1:y, y2:y, stroke:css("--axis"), "stroke-width":2}, svg);
    [["b","--series-2","sequential baseline",d.bok,d.bn],["s","--series-1","streaming agent",d.sok,d.sn]].forEach(([k,c,name,ok,n]) => {
      if (d[k] == null) return;
      el("circle", {cx:x(d[k]), cy:y, r:5.5, fill:css(c), stroke:css("--surface-1"), "stroke-width":2}, svg);
      const hit = el("circle", {cx:x(d[k]), cy:y, r:12, fill:"transparent"}, svg);
      hit.addEventListener("mousemove", e => showTip(e, `<b>${d.t}</b><br>${name}: ${fmt(d[k])} median<br>${ok}/${n} runs succeeded`));
      hit.addEventListener("mouseleave", hideTip);
    });
    // label the left dot on its left and the right dot on its right, so labels never collide
    const vals = [d.s, d.b].filter(v => v != null);
    const lo = Math.min(...vals), hi = Math.max(...vals);
    if (vals.length) el("text", {x:x(lo)-10, y:y+4, "text-anchor":"end", class:"lab2"}, svg).textContent = fmt(lo);
    if (vals.length === 2) el("text", {x:x(hi)+10, y:y+4, class:"lab2"}, svg).textContent = fmt(hi);
  });
  $("#tbl1").innerHTML = "<table><tr><th>task</th><th>baseline ok</th><th>baseline p50</th><th>streaming ok</th><th>streaming p50</th><th>speed-up</th></tr>" +
    data.map(d => `<tr><td>${d.t}</td><td>${d.bok}/${d.bn}</td><td>${fmt(d.b)}</td><td>${d.sok}/${d.sn}</td><td>${fmt(d.s)}</td><td>${d.b&&d.s ? (d.b/d.s).toFixed(1)+"×" : "–"}</td></tr>`).join("") + "</table>";
}

// ------------------------------------------------------------ ablations
function drawAbl(){
  const svg = $("#abl"); svg.innerHTML = "";
  const cfgs = CFG.filter(has);
  const W = svg.clientWidth || 900, L = 270, R = 120, rowH = 30, top = 6;
  const data = cfgs.map(c => { const rs = sel(c); const ok = rs.filter(r=>r.success);
    return {c, v: med(ok.map(r=>r.complete_ms)), ok: ok.length, n: rs.length, wrong: rs.filter(r=>r.wrong_actions>0).length,
            calls: mean(rs.map(r=>r.requests)), tok: mean(rs.map(r=>r.input_tokens)), first: med(rs.map(r=>r.first_action_ms))}; });
  const maxV = Math.max(...data.map(d => d.v || 0)) * 1.05 || 1;
  const H = top + data.length * rowH + 24; svg.setAttribute("height", H);
  const x = v => L + (W - L - R) * v / maxV;
  data.forEach((d, i) => {
    const y = top + i*rowH;
    el("text", {x:L-10, y:y+rowH/2+4, "text-anchor":"end", class:"lab"}, svg).textContent = LABEL[d.c] || d.c;
    if (d.v == null) return;
    const color = d.c === "baseline" ? css("--series-2") : css("--series-1");
    const w = Math.max(2, x(d.v) - L);
    el("path", {d:`M${L},${y+7} h${w-4} a4,4 0 0 1 4,4 v${rowH-22} a4,4 0 0 1 -4,4 h${-(w-4)} z`, fill:color, opacity: d.c==="streaming"||d.c==="baseline" ? 1 : .78}, svg);
    el("text", {x:L+w+8, y:y+rowH/2+4, class:"lab2"}, svg).textContent = `${fmt(d.v)} · ${d.ok}/${d.n} ok`;
    const hit = el("rect", {x:L, y:y+2, width:W-L, height:rowH-4, fill:"transparent"}, svg);
    hit.addEventListener("mousemove", e => showTip(e, `<b>${LABEL[d.c]||d.c}</b><br>task complete p50: ${fmt(d.v)}<br>first action p50: ${fmt(d.first)}<br>success ${d.ok}/${d.n}, runs with a wrong click: ${d.wrong}<br>model calls/task ${d.calls.toFixed(1)}, input tokens/task ${Math.round(d.tok)}`));
    hit.addEventListener("mouseleave", hideTip);
  });
  el("line", {x1:L, x2:L, y1:top, y2:H-20, stroke:css("--axis")}, svg);
  $("#tbl2").innerHTML = "<table><tr><th>config</th><th>success</th><th>runs w/ wrong click</th><th>first action p50</th><th>complete p50</th><th>calls/task</th><th>input tok/task</th></tr>" +
    data.map(d => `<tr><td>${LABEL[d.c]||d.c}</td><td>${d.ok}/${d.n}</td><td>${d.wrong}</td><td>${fmt(d.first)}</td><td>${fmt(d.v)}</td><td>${d.calls.toFixed(1)}</td><td>${Math.round(d.tok)}</td></tr>`).join("") + "</table>";
}

// ------------------------------------------------------------ timelines
const selTask = $("#selTask"), selSeed = $("#selSeed");
D.tasks.forEach(t => selTask.add(new Option(t, t)));
[...new Set(rows.map(r=>r.seed))].sort((a,b)=>a-b).forEach(s => selSeed.add(new Option(s, s)));
selTask.onchange = selSeed.onchange = drawTL;
function drawTL(){
  const svg = $("#tl"); svg.innerHTML = "";
  const task = selTask.value, seed = +selSeed.value;
  const runs = ["baseline","streaming"].map(c => rows.find(r => r.task===task && r.seed===seed && r.config===c)).filter(Boolean);
  const sp = D.speech[task]; const sch = D.schedules[task+":"+seed] || {};
  const changes = Object.entries(sch).filter(([k,v]) => /_at$/.test(k) && typeof v === "number");
  let maxT = sp.final_ms + 500;
  runs.forEach(r => r.timeline.forEach(e => { maxT = Math.max(maxT, e.t + 100); }));
  maxT = Math.min(maxT, 12000);
  const W = svg.clientWidth || 900, L = 120, R = 20;
  const x = t => L + (W-L-R) * t / maxT;
  const laneH = 64, speechH = 40, top = 6;
  const H = top + speechH + runs.length*laneH + 26; svg.setAttribute("height", H);
  const step = maxT > 6000 ? 1000 : 500;
  for (let v = 0; v <= maxT; v += step) {
    el("line", {x1:x(v), x2:x(v), y1:top, y2:H-20, stroke:css("--grid")}, svg);
    el("text", {x:x(v), y:H-5, "text-anchor":"middle", class:"tick"}, svg).textContent = (v/1000).toFixed(v%1000?1:0)+" s";
  }
  // speech
  el("text", {x:L-10, y:top+speechH/2+4, "text-anchor":"end", class:"lab"}, svg).textContent = "user speech";
  sp.words.forEach(([w,s,e]) => {
    el("rect", {x:x(s)+1, y:top+8, width:Math.max(2,x(e)-x(s)-2), height:22, rx:4, fill:css("--grid")}, svg);
    el("text", {x:(x(s)+x(e))/2, y:top+23, "text-anchor":"middle", class:"lab2"}, svg).textContent = w;
  });
  const speechEnd = sp.words[sp.words.length-1][2];
  const vline = (t, dash, label, y0) => { el("line", {x1:x(t), x2:x(t), y1:top, y2:H-20, stroke:css("--text-secondary"), "stroke-dasharray":dash, "stroke-width":1.2}, svg);
    if (label) el("text", {x:x(t)+4, y:y0, class:"lab2"}, svg).textContent = label; };
  vline(speechEnd, "5 4", "speech ends", top+speechH+12);
  changes.forEach(([k,v]) => vline(v, "2 3", k.replace(/_at$/,"") + " (UI change)", H-26));
  runs.forEach((r, i) => {
    const y0 = top + speechH + i*laneH;
    const color = r.config === "baseline" ? css("--series-2") : css("--series-1");
    el("text", {x:L-10, y:y0+laneH/2-4, "text-anchor":"end", class:"lab"}, svg).textContent = r.config === "baseline" ? "baseline" : "streaming";
    el("text", {x:L-10, y:y0+laneH/2+12, "text-anchor":"end", class:"lab2"}, svg).textContent = (r.success ? "✓ " : "✗ ") + (r.complete_ms != null ? fmt(r.complete_ms) + " after" : "failed");
    const starts = {}, firsts = {};
    r.timeline.forEach(e => { if (e.kind==="req_start") starts[e.id]=e; if (e.kind==="req_first_token") firsts[e.id]=e; });
    let row = 0;
    r.timeline.filter(e => e.kind==="req_end").forEach(e => {
      const s = starts[e.id]; if (!s) return;
      const yy = y0 + 8 + (row++ % 2) * 14;
      const w = Math.max(3, x(e.t) - x(s.t));
      const cancelled = !!e.cancelled;
      el("rect", {x:x(s.t), y:yy, width:w, height:10, rx:3, fill: cancelled ? "none" : color, stroke: color, "stroke-width": cancelled ? 1.5 : 0}, svg);
      if (firsts[e.id]) el("line", {x1:x(firsts[e.id].t), x2:x(firsts[e.id].t), y1:yy-2, y2:yy+12, stroke:css("--text-primary"), "stroke-width":1.5}, svg);
      const hit = el("rect", {x:x(s.t), y:yy-3, width:Math.max(8,w), height:16, fill:"transparent"}, svg);
      hit.addEventListener("mousemove", ev => showTip(ev, `<b>request ${e.id}${cancelled ? " (cancelled)" : ""}</b><br>sent at ${fmt(s.t)} with transcript “${s.text||""}”${s.final===false ? " (partial)" : ""}<br>${e.ttft_ms ? "first token after " + fmt(e.ttft_ms) + "<br>" : ""}${e.input_tokens||0} input / ${e.output_tokens||0} output tokens<br>${e.text ? "<code>"+e.text.replace(/</g,"&lt;").replace(/\n/g," ⏎ ")+"</code>" : ""}`));
      hit.addEventListener("mouseleave", hideTip);
    });
    r.timeline.filter(e => e.kind==="action" && !["wait","done"].includes(e.outcome)).forEach(e => {
      const yy = y0 + 46, cx = x(e.t);
      const sym = e.outcome === "executed" ? "●" : e.outcome === "retargeted" ? "◆" : "✕";
      const t = el("text", {x:cx, y:yy+4, "text-anchor":"middle", style:"font-size:13px", fill:css("--text-primary")}, svg); t.textContent = sym;
      const hit = el("circle", {cx, cy:yy, r:10, fill:"transparent"}, svg);
      hit.addEventListener("mousemove", ev => showTip(ev, `<b>${e.outcome.replace(/_/g," ")}</b> at ${fmt(e.t)}<br><code>${e.raw||""}</code>${e.detail ? "<br>"+e.detail : ""}`));
      hit.addEventListener("mouseleave", hideTip);
    });
  });
}
function drawAll(){ drawDumb(); drawAbl(); drawTL(); }
selTask.value = D.tasks.includes("layout_shift") ? "layout_shift" : D.tasks[0];
addEventListener("resize", drawAll);
matchMedia("(prefers-color-scheme: dark)").addEventListener("change", drawAll);
new MutationObserver(drawAll).observe(document.documentElement, {attributes: true, attributeFilter: ["data-theme"]});
drawAll();
</script></body></html>
"""

if __name__ == "__main__":
    main()
