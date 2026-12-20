# rtcua: a real-time computer-use agent

A computer-use agent that **sees the screen, listens to your voice and acts at the same time**, instead of the
usual `screenshot -> send -> wait -> act -> repeat` loop.

Perception, intent, inference and execution are four independent concurrent loops, connected by latest-value
slots and versioned state. Same model, same screen, same spoken instruction, only the architecture differs:

| real model: `gemini-3.1-flash-lite`, 10 tasks × 3 seeds | sequential baseline | streaming agent |
|---|---|---|
| tasks succeeded | 24/26 | **24/25** |
| runs with a wrong click | 1 | **0** |
| **first action after you stop talking** (p50) | 1,741 ms | **940 ms** |
| **task complete after you stop talking** (p50 / p90) | 2,995 / 4,755 ms | **1,252 / 2,210 ms** |
| same task and seed, both succeeded: streaming faster in | | **17 of 20** (median speed-up 1.87×) |
| model calls per task | 1.8 | 3.3 (2.0 cancelled early) |
| input tokens per task | 2,409 | 2,131 |

Free-tier rate limits made the API fail or not answer in 4 baseline and 5
streaming runs. Those are excluded for both agents (raw data in [`results/gemini_final/`](results/gemini_final/)).
On a simulated model with the same interfaces, the streaming agent finishes **634 ms** after you stop
talking versus **3,459 ms** (5.5×, 50/50 vs 49/50 succeeded); the real
gap is smaller because a real vision request takes 0.7–2.5 s, which speculation can only partly hide.

- **Interactive reports** (per-task results, per-run timelines of speech, requests, cancellations and actions):
  [real model](results/report-gemini.html) · [simulated model, with ablations](results/report-sim.html) ·
  [slow simulated model](results/report-slow-model.html)
- **Demo videos**, side by side, single unedited takes: [real model](results/demo_gemini/demo.mp4) ·
  [simulated model](results/demo/demo.mp4)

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
(661, 535) → (661, 622). In simulation, removing the anchor gave 1 run with a wrong click out of 50
(full agent: 0); with a slower model it matters far more (below). The sequential baseline has no such check: it clicked a stale tile in
`shuffle_grid`, and in `layout_shift` its first click missed and cost a full extra round trip.

### 3. You change your instruction mid-sentence
- Intent is **versioned**. A correction ("…no wait, the green one") raises a **barrier**: the in-flight stream is
  cancelled, and queued commands from older versions are dropped in the executor.
- The agent **starts inferring on the partial transcript** as soon as it names a target ("click the submit…"), so
  the model call overlaps your speech. This is the single biggest latency win (see the ablations).
- To avoid acting on words you are about to take back, actions are **committed** only after the recogniser endpoints,
  or after voice activity has been silent for 350 ms (**VAD commit gate**). VAD reacts in ~50 ms; recognised
  words lag by a whole word. Without the gate, "click the red button … no wait, the green one" clicks red in 4 of 5
  simulated runs.

### 4. Continuous awareness without burning credits
- **Event-driven inference.** No requests while idle or while nothing changed. At most one request is in flight.
  After the model answers `W` ("nothing to do yet") on a static screen, it is asked again after 0.8 s, then 1.6 s,
  then every 2 s.
- **Cancel what became pointless**: speculative requests superseded by new words, requests whose screen changed
  under them, streams whose target moved.
- **Small images.** Frames are downscaled to 768×480 JPEG (22 KB) instead of a full PNG (67 KB). On
  `gemini-3.5-flash-lite` image tokens turned out to be fixed per image (1,328 input tokens either way), so the
  real saving is upload size and latency, not tokens.
- **Respect the API.** On 429/503 the agent waits the server's `retryDelay`; if that delay says a daily quota is
  gone, it stops instead of retrying.
- Net on the real model: 3.3 calls per task versus 1.8, but most are cancelled after a
  few hundred ms, and input tokens per task were 2,131 versus 2,409. Across the five real runs
  recorded while developing (`results/gemini*`), streaming used between 12% fewer and 27% more input tokens than the baseline.

## Results on a real model

### End to end (final code, `gemini-3.1-flash-lite`, median ms from end of speech to task complete)

| task | what it tests | baseline | streaming |
|---|---|---|---|
| click_static | one click | 2,100 | **1,003** |
| layout_shift | banner pushes content down 80–120 px mid-flight | 2,616 | **690** |
| modal_interrupt | consent modal pops over the target | 3,050 | **1,995 (2/3)** |
| correction | "click the red button … no wait, the green one" | 1,889 | **526** |
| form_fill | click field, type "Alice", click Save | 4,822 (2/3) | **848** |
| menu | open File, then click Export (needs a second screen) | 3,123 | **1,797** |
| shuffle_grid | tiles reshuffle mid-flight | 1,518 (2/3) | **1,237** |
| moving_target | button slides 260+ px | 4,364 | **934** |
| two_step_dialog | Delete, then confirm in a dialog | 3,064 | **2,190** |
| late_load | target only appears after a load | 1,611 | **1,666** |

Cells show the median over successful runs, with (successes/runs) where some failed. n is small (≤ 3 per cell after
excluding rate-limited runs), so read the per-task numbers as indicative. Streaming lost on `late_load` (by ~50 ms):
it asks before the report has loaded, so one round trip is spent on a screen without the target.

### Each latency technique in isolation (`gemini-3.5-flash-lite`, n=4)

`python -m bench.latency`: same screenshot, same instruction, one request at a time.

| variant | TTFB p50 | first executable action p50 | total p50 | input tok | output tok | clicks on target |
|---|---|---|---|---|---|---|
| cold + full PNG + verbose JSON  (traditional) | 851 ms | 995 ms | 995 ms | 1328 | 60 | 4/4 |
| warm + full PNG + verbose JSON | 878 ms | 1103 ms | 1103 ms | 1328 | 63 | 4/4 |
| warm + 768 JPEG + verbose JSON | 733 ms | 990 ms | 990 ms | 1328 | 64 | 4/4 |
| warm + 768 JPEG + terse lines | 675 ms | 693 ms | 693 ms | 1552 | 9 | 4/4 |
| cold + 768 JPEG + terse lines | 833 ms | 834 ms | 834 ms | 1552 | 9 | 4/4 |


- The optimised request (**warm connection, 768 px JPEG, terse output**) takes **693 ms** median versus **995 ms**
  for the traditional request: about **30% less per model call** on the same model.
- The terse protocol is the biggest per-request lever: 9 output tokens instead of ~60.
- The model hit the target **4/4 in every variant**, so the terse 0–1000 coordinate format works on a real model.

### What the real model taught us

Running against Gemini surfaced failure modes the simulator could not. Each fix is in the code and covered by a test
where that is possible (`tests/test_agent.py`).

| what happened on the real model | fix | effect |
|---|---|---|
| A click swallowed by a modal's backdrop was repeated 4 times (`modal_interrupt`: 12 s) | Actions that changed nothing on screen are sent back as `(no visible effect)` | the model dismisses the modal first |
| …then the model declared the task done, counting the swallowed click | Prompt: an action marked `(no visible effect)` did not happen | 5/5 on a targeted re-test; still the one remaining failure mode (1 of 3 final runs) |
| A replacement for a cancelled speculative request waited ~500 ms for an unrelated event | Wake the scheduler when the cancelled request has finished unwinding | replacement starts within ~7 ms |
| `W` on a static screen waited for the 2 s heartbeat | Retry after `W` at 0.8 s, 1.6 s, then 2 s | |
| A request kept thinking about a screen that changed under it (report finished loading) | Cancel a silent in-flight request on a big screen change, at most twice per instruction | |
| …but re-asked on a frame captured mid-animation, then dropped its own stale answer | Wait for ~90 ms of stillness (max 0.5 s) before grounding any request | `layout_shift` 3.8 → 0.7 s |
| The model answered "click File" *and* guessed the menu item below it; the guess executed before the menu opened | A click that follows our own click in the same answer waits for the UI to react, then is re-verified | `menu` 5.2 → 1.8 s |
| Rate limits: every retry within the 15 s task budget burnt a request | Honour `retryDelay`; give up when the daily quota is exhausted | |

(Before/after numbers are medians of the same task on the same model, from consecutive runs in `results/gemini_final*`
and `results/gemini_prev_code`.)

## Results in simulation

The simulated model never misreads a screen and its latency is fixed by parameters (TTFT ≈ 330 ms + 90 ms per 1k input
tokens, 180 tok/s, +220 ms on a cold connection), so it isolates what the *architecture* does. Same final code,
10 tasks × 5 seeds per configuration.

### Which technique buys what (leave-one-out)

| configuration | success | runs with a wrong click | first action p50 | task complete p50 | input tok / task |
|---|---|---|---|---|---|
| sequential baseline | 49/50 | 1 | 1,885 ms | 3,459 ms | 2,145 |
| **streaming (all techniques)** | 50/50 | 0 | 547 ms | 634 ms | 2,655 |
| − speculative start on partial transcript | 50/50 | 0 | 1,183 ms | 1,361 ms | 1,916 |
| − persistent warm HTTP/2 connection | 50/50 | 0 | 781 ms | 989 ms | 2,743 |
| − downscaled image | 50/50 | 0 | 645 ms | 742 ms | 5,471 |
| − execute-while-streaming | 50/50 | 0 | 553 ms | 641 ms | 2,655 |
| − restart when the screen changes mid-request | 50/50 | 0 | 549 ms | 585 ms | 2,624 |
| − visual anchor | 49/50 | 1 | 531 ms | 665 ms | 2,655 |
| − VAD commit gate | 46/50 | 4 | 532 ms | 596 ms | 2,671 |

The token column for "− downscaled image" reflects the simulator's per-tile image billing. On Gemini, image tokens
turned out to be fixed per image, so downscaling saves upload time there, not tokens.

### Per task (simulated, median ms from end of speech to task complete)

| task | what it tests | baseline | streaming |
|---|---|---|---|
| click_static | one click | 1,852 | **403** |
| layout_shift | banner pushes content down 80–120 px mid-flight | 3,470 | **404** |
| modal_interrupt | consent modal pops over the target | 3,541 | **1,127** |
| correction | "click the red button … no wait, the green one" | 1,875 | **403** |
| form_fill | click field, type "Alice", click Save | 5,335 | **599** |
| menu | open File, then click Export (needs a second screen) | 3,578 | **1,154** |
| shuffle_grid | tiles reshuffle mid-flight | 1,845 (4/5) | **563** |
| moving_target | button slides 260+ px | 3,482 | **558** |
| two_step_dialog | Delete, then confirm in a dialog | 3,552 | **1,166** |
| late_load | target only appears after a load | 3,359 | **1,295** |

### When the model is slower, the anchor decides correctness (earlier version of the agent)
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


## Findings
1. **The architecture wins on a real model too, by less than in simulation.** 17 of 20 paired runs were faster,
   median 1.87×, with zero wrong clicks. In simulation the agent usually has its answer before you finish talking,
   so latency collapses to the 350 ms commit gate. A real vision request takes 0.7–2.5 s, and that time is still paid
   once per screen the task needs.
2. **Speculating on partial transcripts is the biggest lever.** It overlaps the model call with your speech and with
   the recogniser's endpointing delay. Its cost is extra calls, most of them cancelled within a few hundred ms.
3. **Correctness and latency trade off explicitly at the commit gate.** Without it, self-corrections fail; with it,
   one-step tasks wait 350 ms of silence. A longer hesitation than that would beat it.
4. **The visual anchor is insurance, not a speed-up.** It costs 0.07–4.5 ms per click and decides correctness once
   the model is slow enough for the UI to change mid-request (with a 900 ms simulated model, 0 vs 10 wrong clicks).
5. **Terse output matters more than anything on the request itself.** On the real model it removes ~50 output tokens
   per action, which is most of the per-request saving.
6. **A real model fails in ways a simulator cannot.** Swallowed clicks, guessed next steps and premature "done" all
   came from the real runs. The agent now feeds observed effects back to the model and re-verifies anything
   grounded on a screen that its own actions have since changed.
7. **Some fixes only pay on a slow model.** Restarting a request when the screen changes under it costs ~50 ms in
   simulation, where requests take ~0.4 s and finish before most changes land (`− restart` row above). It
   exists for real requests that take 1–2 s, where an answer about a screen that has since changed costs a full round trip.
8. **A simulator must not know more than the frame.** The first simulated model read the live page and "saw" UI changes
   that had not reached the frame yet (~22 ms screencast latency), which produced a confidently wrong retarget. Fixed
   by snapshotting ground truth per frame (`arena.snapshot()`).

## Try it

```bash
pip install -r requirements.txt
python -m pytest -q                                    # 20 tests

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
export GEMINI_API_KEY=...       # AI Studio key from a project without billing (free tier: 500 requests/day per model)
python -m bench.latency --model gemini-3.5-flash-lite --n 4                # each latency technique in isolation
python -m bench.run --backend gemini --model gemini-3.1-flash-lite \
       --configs baseline,streaming --seeds 3 --pause-between 6 --out results/gemini_final
python -m bench.report results/gemini_final/*.jsonl --exclude-api-errors -o results/report-gemini.html
python -m bench.demo --backend gemini --model gemini-3.1-flash-lite --pause-between 10 --out results/demo_gemini
```

### Reproduce the simulated results

```bash
python -m bench.run --backend sim --configs all --seeds 5 --out results/sim_final   # ~40 min, 450 runs
python -m bench.report results/sim_final/*.jsonl -o results/report-sim.html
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
| model | **real** (`gemini-3.1-flash-lite`, `gemini-3.5-flash-lite`) in the "real model" sections; **simulated** in the "simulation" sections |
| speech | **scripted** in every benchmark: words at 380 ms each, partial transcripts 120 ms after each word, VAD with 50 ms lag, final transcript 700 ms after the last word. The live demo (`rtcua.live --speech web`) uses real Web Speech + VAD. |

The simulator's timing parameters favour neither side: the same parameters drive both agents, and the baseline gets a
generous 0.5 s settle after each action.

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
- **Small real-model samples.** Free-tier quotas (500 requests per day per model, low per-minute limits) cap the real
  benchmark at a few seeds per task. Streaming makes about twice as many calls, so it is also the more exposed of the
  two to per-minute limits.
- **Premature "done"** after dismissing a popup is the remaining real-model failure. Verifying "done" against the
  screen with one extra call would fix it, at the cost of a round trip per task.
- A native streaming multimodal API (Gemini Live / OpenAI Realtime) could replace the request-per-event model. The
  scheduling, intent versioning and execution guards would carry over unchanged.
- The commit gate is a fixed 350 ms. An adaptive gate (learned from the user's pause patterns, or skipped for
  reversible actions such as hover or scroll) would cut the floor further.
- The anchor works on pixels. Pairing it with an accessibility tree (element IDs instead of coordinates) would make
  retargeting exact where one exists.
