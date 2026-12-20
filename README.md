# rtcua: a real-time computer-use agent

A computer-use agent that **sees the screen, listens to your voice and acts at the same time**, instead of the
usual `screenshot -> send -> wait -> act -> repeat` loop.

Perception, intent, inference and execution are four independent concurrent loops, connected by
latest-value slots and versioned state. On the same model, screen and spoken instruction, the streaming
agent finishes the task **~0.6 s after you stop talking**. The traditional loop takes **~3.5 s**.

> **About the numbers.** The Gemini key available while building this returned `HTTP 402 (prepaid credits
> depleted)`, so **every end-to-end number below comes from a simulated model with stated latency
> parameters**. The screen, speech timing, actions, scoring and all perception costs are real and measured.
> The real-model harness is ready: one command (see [Run it on a real model](#run-it-on-a-real-model))
> produces the same tables with Gemini. Simulated numbers show the architecture's shape, not absolute model latency.

| 400 runs, 10 tasks × 5 seeds (simulated model) | sequential baseline | streaming agent |
|---|---|---|
| tasks succeeded | 49/50 | **50/50** |
| **first action after you stop talking** (p50 / p90) | 1,878 / 2,096 ms | **546 / 887 ms** |
| **task complete after you stop talking** (p50 / p90) | 3,450 / 4,107 ms | **580 / 1,275 ms** (5.9× faster) |
| model calls per task | 1.7 | 3.4 (1.7 of them cancelled early) |
| input tokens per task | 2,145 | 2,413 |

The interactive report (per-task results, ablations, and a timeline for every run) is in
[`results/report-sim.html`](results/report-sim.html). The side-by-side demo video is
[`results/demo/demo.mp4`](results/demo/demo.mp4).

---

## Architecture

```
               30-60 FPS                         ~2 req/s
  screen ──► observe ──► [latest-frame slot] ──► infer ──stream──► parse line-by-line ──► [action queue] ──► execute ──► screen
              │  thumbnail diff (0.5 ms)            ▲   │ one request in flight,                               │ 1. intent still valid?
              │  "did anything change?"             │   │ cancelled if it became                               │ 2. user done talking? (VAD gate)
              └──────── scene changed ──────────────┤   │ pointless                                            │ 3. target still there?
                                                    │   ▼                                                      │    (visual anchor; retarget / drop)
  mic ────► listen ──► [intent tracker: version, barrier, VAD] ──────────────────────────────────────────────────┘
              partial transcripts, corrections, voice activity
```

| loop | file | what it does |
|---|---|---|
| observe | `rtcua/agent.py::observe` | Consumes a **push** frame stream (DevTools screencast / `mss` capture thread). Builds a 96×60 thumbnail per frame, keeps only frames that changed, and puts the newest in a single-value slot. |
| listen | `rtcua/agent.py::listen`, `rtcua/intent.py` | Turns streaming STT and VAD into versioned intent. Classifies each change as filler, new content, correction or revision. |
| infer | `rtcua/agent.py::infer` | Event-driven. When intent or the scene changes, sends the **newest** frame plus transcript, streams the answer and parses each command as soon as its line is complete. |
| execute | `rtcua/agent.py::execute` | Checks before every action that it is still valid, then acts through the environment. |

The model speaks a terse line protocol (`rtcua/protocol.py`): `C x y` / `T text` / `K Enter` / `W` / `.`, with
coordinates normalised to 0–1000. A click is 4–6 output tokens instead of a ~60-token JSON object with a
"reasoning" field, and each line executes the moment its newline arrives.

## The four hard problems

### 1. Back-pressure: the screen runs at 30 FPS, the model at ~2 FPS
- **Never queue frames.** The producer overwrites a latest-value slot (`rtcua/bus.py::LatestSlot`), and inference reads the
  newest frame when it *starts* a request.
- **Push, don't poll.** Chromium's screencast and the `mss` capture thread only emit frames when pixels change, with
  ack-based flow control. An idle screen costs nothing.
- **Gate cheaply.** A DCT-domain JPEG thumbnail plus a 96×60 diff costs **0.5 ms per frame**. Only a significant change counts as
  a "scene change".

Measured (`python -m bench.micro`), with a 30 FPS producer and a consumer that takes 500 ms per item:

| strategy | age of the frame the model sees | backlog after 6 s |
|---|---|---|
| FIFO queue (naive) | grows from 0 ms to **5,132 ms** | 164 frames |
| latest-value slot | median **16 ms**, max 32 ms | 0 (163 frames dropped unprocessed) |

### 2. The UI changes while the model is generating coordinates
Every command carries the sequence number of the frame it was grounded on. Before a pointer action, the
executor runs a **visual anchor** check (`rtcua/perception.py::anchor`):
1. Compare the patch around the target in the grounding frame with the latest frame (0.07 ms). If it is unchanged, click.
2. If it changed, template-match the old patch in a ±260 px window of the latest frame. Require a strong, *unique* peak,
   and require the exact click point to match too. If both hold, **retarget** the click (4.5 ms).
3. If the target is gone or ambiguous (e.g. identical tiles), **drop** the command, cancel the stream and replan
   on a fresh frame.

On a real banner layout shift, a click aimed at the old Submit position was relocated **to the exact new centre**
(661, 535) → (661, 622). Without the anchor, the agent clicked the wrong tile after a reshuffle in 2 of 50
runs. With it, there were 0 wrong clicks. The sequential baseline has no such check: it clicked a stale tile in
`shuffle_grid`, and in `layout_shift` its first click missed and cost a full extra round trip.

### 3. You change your instruction mid-sentence
- Intent is **versioned**. A correction ("…no wait, the green one") raises a **barrier**: the in-flight stream is
  cancelled, and queued commands from older versions are dropped in the executor.
- The agent **starts inferring on the partial transcript** as soon as it names a target ("click the submit…"), so
  the model call overlaps your speech. This is the single biggest latency win (see the ablations).
- To avoid acting on words you are about to take back, actions are **committed** only after the recogniser endpoints,
  or after voice activity has been silent for 350 ms (**VAD commit gate**). VAD reacts in ~50 ms; recognised
  words lag by a whole word. Without the gate, "click the red button … no wait, the green one" clicks red in 4 of 5
  runs.

### 4. Continuous awareness without burning credits
- **Event-driven inference.** There are no requests while idle, while nothing changed, or while the model said `W` and the screen
  is static (heartbeat every 2 s). At most one request is in flight.
- **One image tile.** Frames are downscaled to 768×480 JPEG (22 KB, 258 tokens) instead of a full PNG (4 tiles).
  In the simulator (which assumes per-tile billing) removing this doubles input tokens; on gemini-3.5-flash-lite image tokens are fixed per image, so the real saving is upload size and latency.
- **Cancel what became pointless**: superseded speculative requests and streams whose target moved.
- Net: speculation makes **2× the calls** but costs about the same input tokens as the baseline (2,413 vs 2,145).
  The baseline's PNG screenshots are 4× the image tokens.

## Real model: first measurements (gemini-3.5-flash-lite)

With a working key, `python -m bench.latency` isolates each latency technique on the real model (same screenshot,
same instruction, n=4, free tier):

| variant | TTFB p50 | first executable action p50 | total p50 | input tok | output tok | clicks on target |
|---|---|---|---|---|---|---|
| cold + full PNG + verbose JSON  (traditional) | 851 ms | 995 ms | 995 ms | 1328 | 60 | 4/4 |
| warm + full PNG + verbose JSON | 878 ms | 1103 ms | 1103 ms | 1328 | 63 | 4/4 |
| warm + 768 JPEG + verbose JSON | 733 ms | 990 ms | 990 ms | 1328 | 64 | 4/4 |
| warm + 768 JPEG + terse lines | 675 ms | 693 ms | 693 ms | 1552 | 9 | 4/4 |
| cold + 768 JPEG + terse lines | 833 ms | 834 ms | 834 ms | 1552 | 9 | 4/4 |

- The fully optimised request (**warm connection, 768 px JPEG, terse output**) takes **693 ms** median versus
  **995 ms** for the traditional request, about **30% less per model call** on the same model.
- The terse protocol is the biggest lever on a real model: 9 output tokens instead of ~60.
- **Correction to the simulated assumptions:** this model bills the **same image tokens** for a full PNG and a 768 px
  JPEG (1,328 input tokens either way). Downscaling cuts upload size and a little latency, not tokens.
- The model hit the target **4/4 in every variant**, so the terse 0–1000 coordinate format works on a real model.
- End-to-end real runs (`results/gemini/`) found a failure mode the simulator could not: a click swallowed by a
  modal's backdrop was repeated 4 times. Fix: the agent marks actions that changed nothing on screen as
  `(no visible effect)` in the history it sends, and the prompt says not to repeat them.

## Results

### Which technique buys what (leave-one-out, simulated model, 50 runs each)

| configuration | success | runs with a wrong click | first action p50 | task complete p50 | input tok / task |
|---|---|---|---|---|---|
| sequential baseline | 49/50 | 1 | 1,878 ms | 3,450 ms | 2,145 |
| **streaming (all techniques)** | **50/50** | **0** | **546 ms** | **580 ms** | 2,413 |
| − speculative start on partial transcript | 50/50 | 0 | 1,159 ms | 1,321 ms | 1,733 |
| − persistent warm HTTP/2 connection | 50/50 | 0 | 771 ms | 828 ms | 2,480 |
| − downscaled single-tile image | 50/50 | 0 | 637 ms | 687 ms | **5,192** |
| − execute-while-streaming | 50/50 | 0 | 550 ms | 595 ms | 2,427 |
| − visual anchor | **48/50** | **2** | 495 ms | 622 ms | 2,441 |
| − VAD commit gate | **46/50** | **4** | 526 ms | 578 ms | 2,428 |

Per task, median ms from end of speech to task complete:

| task | what it tests | baseline | streaming |
|---|---|---|---|
| click_static | one click | 1,862 | **402** |
| layout_shift | banner pushes content down 80–120 px mid-flight | 3,450 | **403** |
| modal_interrupt | consent modal pops over the target | 3,510 | **1,353** |
| correction | "click the red button … no wait, the green one" | 1,865 | **402** |
| form_fill | click field, type "Alice", click Save | 5,367 | **592** |
| menu | open File, then click Export (needs a second screen) | 3,579 | **1,140** |
| shuffle_grid | tiles reshuffle mid-flight | 1,841 (4/5 ok) | **551** |
| moving_target | button slides 260+ px | 3,485 | **547** |
| two_step_dialog | Delete, then confirm in a dialog | 3,530 | **1,152** |
| late_load | target only appears after a load | 3,344 | **1,207** |

### Findings
1. **The latency floor moves from the model to the human.** For one-step tasks the streaming agent had its answer
   *before the user finished talking*. The 402 ms it reports is almost entirely the VAD commit gate (50 ms VAD lag + 350 ms
   silence). The baseline pays STT endpointing (700 ms), then a cold connection, a 4-tile upload, a verbose answer and a fixed settle.
2. **Speculating on partial transcripts is the biggest lever** (−740 ms median). It costs extra calls, about 1.7
   cancelled requests per task. Cancelling early keeps the token bill flat.
3. **Correctness and latency trade off explicitly at the commit gate.** Dropping the gate saves ~240 ms on one-step tasks
   (402 → 160 ms) and breaks self-corrections. A 350 ms hold covers a typical hesitation before "no wait"; a longer pause would beat it.
4. **The visual anchor is cheap insurance, not a speed-up.** It retargets or drops stale clicks for 0.07–4.5 ms. It is
   deliberately conservative: when the UI changes *around* the target (a modal animating in), it drops a click that
   might have landed. On `modal_interrupt` that cost ~450 ms on 1 seed and saved ~240 ms on 2 others.
5. **Execute-while-streaming barely matters for one-line answers.** It matters when a single answer holds several actions
   (`form_fill`: click → type → click) or when output is slow. With a terse protocol, most answers are 1–3 lines.
6. **A simulator must not know more than the frame.** The first version of the simulated model read the live page
   and "saw" UI changes that had not reached the frame yet (~22 ms screencast latency). That produced a confidently
   wrong retarget. Fixed by snapshotting ground truth per frame (`arena.snapshot()`).

### When the model is slower, the anchor decides correctness
Simulated TTFT ≈ 900 ms + prefill (closer to real vision requests), the four tasks whose UI changes mid-flight,
10 seeds each ([report](results/report-slow-model.html)):

| configuration | success | runs with a wrong click | task complete p50 | stale clicks dropped / retargeted |
|---|---|---|---|---|
| sequential baseline | 38/40 | 2 | 4,462 ms | – |
| **streaming** | **40/40** | **0** | **1,720 ms** | 21 / 9 |
| streaming without visual anchor | 30/40 | 10 | 1,832 ms | – |

Without the anchor, `shuffle_grid` fails **10/10**: the click lands on whichever tile now occupies the old spot.
The one place the anchor costs time is `moving_target` (1,676 vs 1,146 ms). It refuses to click while the
button is mid-slide, where a missed click on empty space would have been harmless.

### Per-frame and per-action costs (measured, 1 CPU core)

| step | cost |
|---|---|
| thumbnail (libjpeg 1/8 DCT decode + resize) | 0.45 ms |
| change detection (96×60 diff) | 0.03 ms |
| visual anchor, target unchanged / relocated | 0.07 ms / 4.5 ms |
| model image 1280×800 → 768×480 JPEG | 7.3 ms |
| desktop capture (`mss`, 1280×800, Xvfb) | 30 FPS; grab 1.2–1.6 ms, encode 2.1–2.4 ms, grab→agent 3–4 ms |
| xdotool click / pynput click | 4–5 ms / ~12 ms |

## Try it

```bash
pip install -r requirements.txt
python -m pytest -q                                    # 17 tests

# no key, no mic: simulated model + scripted voice on the arena (headless)
python -m rtcua.live --screen browser --sim --speech script --say "Click the submit button" --exit-when-done

# your own desktop, Gemini, talk (or type) into the page that opens
export GEMINI_API_KEY=...
python -m rtcua.live --screen desktop --speech web --open --ignore 0,0,800,300   # ignore your terminal's region
```

On macOS, grant your terminal **Screen Recording** and **Accessibility** permissions. On Linux use X11 with
`xdotool` installed. The speech page uses the browser's Web Speech API and an energy VAD. Firefox has no Web Speech
API, but typed input works everywhere.

### Run it on a real model

```bash
export GEMINI_API_KEY=...       # free-tier key from AI Studio (project without billing)
python -m bench.latency --model gemini-2.5-flash-lite --n 5               # isolates each latency lever on the real model
python -m bench.run --backend gemini --model gemini-2.5-flash-lite \
       --configs baseline,streaming --seeds 2 --pause-between 4           # end-to-end, rate-limit friendly
python -m bench.report results/gemini-*.jsonl -o results/report-gemini.html
python -m bench.demo --backend gemini                                     # side-by-side video
```

### Reproduce the simulated results

```bash
python -m bench.run --backend sim --configs all --seeds 5      # ~30 min, 400 runs
python -m bench.report results/sim-*.jsonl -o results/report-sim.html
python -m bench.micro                                         # perception costs + back-pressure demo
python -m bench.demo --backend sim                            # results/demo/demo.mp4
python bench/arena/selftest.py                                # arena ground-truth checks (359)
```

## What is real and what is simulated

| component | status |
|---|---|
| screen (Chromium screencast, desktop `mss` capture) | real |
| actions (Playwright input, xdotool, pynput) | real |
| task success and wrong clicks | real, judged by the arena page |
| speech | **scripted** in the benchmark: words at 380 ms each, partial transcripts 120 ms after each word, VAD with 50 ms lag, final transcript 700 ms after the last word. The live demo uses real Web Speech + VAD. |
| model | **simulated** in the published numbers: perfect grounding from a per-frame ground-truth snapshot; TTFT = 330 ms + 90 ms/1k input tokens (×lognormal jitter), 180 output tok/s, +220 ms on a cold connection, upload at 20 Mbit/s. The Gemini backend (`rtcua/model/gemini.py`) is implemented, but its runs were blocked by the API key. |

Because the simulated model never misreads a screen, absolute success rates are optimistic for *both* agents. Its
timing parameters favour neither side: the same parameters drive both agents, and the baseline gets a generous
0.5 s settle.

## Repository layout

```
rtcua/
  agent.py        the four concurrent loops (StreamingAgent)
  baseline.py     the traditional sequential loop (SequentialAgent)
  intent.py       transcript -> versioned intent, corrections, VAD commit gate
  perception.py   thumbnails, change detection, visual anchor, model images
  protocol.py     terse action protocol + streaming parser; baseline JSON prompt
  bus.py          LatestSlot (newest-wins mailbox), Pulse (coalescing wake-up)
  model/          gemini.py (persistent HTTP/2 SSE), sim.py (latency-faithful simulator)
  env/            browser.py (CDP screencast), desktop.py (mss + xdotool/pynput)
  stt/            scripted.py (benchmark speech + VAD), webspeech.py (live mic page)
  live.py         `python -m rtcua.live`
bench/
  arena/          10-task benchmark web app with timed UI dynamics, oracle, snapshots, selftest
  run.py          benchmark runner (configs, ablations)    report.py   HTML findings report
  latency.py      real-model latency levers                micro.py    perception + back-pressure
  demo.py         side-by-side demo video
tests/            unit tests + live smoke tests (Xvfb)
```

## Limitations and next steps
- **Real-model numbers are pending.** Run `bench.latency` and `bench.run --backend gemini` with a working key. Expect the
  absolute gaps to grow: real vision TTFT is usually longer than the simulated 330 ms, and that is exactly where
  speculation and the anchor pay most.
- A native streaming multimodal API (Gemini Live / OpenAI Realtime) could replace the request-per-event model. The
  scheduling, intent versioning and execution guards would carry over unchanged.
- The commit gate is a fixed 350 ms. An adaptive gate (learned from the user's pause patterns, or skipped for
  reversible actions such as hover or scroll) would cut the floor further.
- The anchor works on pixels. Pairing it with an accessibility tree (element IDs instead of coordinates) would make
  retargeting exact where one exists.
