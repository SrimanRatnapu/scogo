# results

Each `.jsonl` file holds one benchmark run per line, with the full per-run timeline (speech, requests, cancellations,
actions). The matching `.md` file is the summary table printed by `bench.run`.

| path | model | agent code | what it is |
|---|---|---|---|
| `gemini_final/final-combined.jsonl` | gemini-3.1-flash-lite | final | **headline real-model result**: baseline runs from `gemini_final/gemini-*.jsonl` + streaming runs from `gemini_final_streaming/` (same tasks and seeds; the baseline's code did not change in between) |
| `gemini_final/gemini-*.jsonl` | gemini-3.1-flash-lite | before the last two fixes | baseline + streaming |
| `gemini_final_streaming/` | gemini-3.1-flash-lite | final | streaming only |
| `gemini_prev_code/` | gemini-3.5-flash-lite | before scene restart / quiet-before-request / post-click re-verify | baseline + streaming, 3 seeds |
| `gemini/` | gemini-3.5-flash-lite | first real runs (2 and 3 seeds) | where the real-model failure modes were found |
| `gemini_modal/` | gemini-3.5-flash-lite | after the "(no visible effect)" prompt fix | targeted re-test of `modal_interrupt`, 5 seeds |
| `latency-gemini-3.5-flash-lite-*.md` | gemini-3.5-flash-lite | – | each latency technique in isolation (`bench.latency`) |
| `sim_final/` | simulated | final | all 9 configurations (baseline, streaming, 7 leave-one-out ablations) × 10 tasks × 5 seeds |
| `slow_model/` | simulated, TTFT ≈ 900 ms | earlier version | dynamic tasks × 10 seeds: streaming vs. no anchor vs. baseline |
| `report-*.html` | | | interactive reports built with `bench.report` (`report-gemini.html` excludes API-error runs) |
| `demo/`, `demo_gemini/` | simulated / gemini-3.1-flash-lite | final | side-by-side videos, single unedited takes |

Runs where the API returned 429/503 or never answered are kept in the raw files and flagged by a non-empty `errors`
field or a request without a `req_end` event.
