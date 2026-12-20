## Real-model latency levers (gemini-3.5-flash-lite, reasoning_effort=none, n=4)

| variant | TTFB p50 | first executable action p50 | total p50 | input tok | output tok | clicks on target |
|---|---|---|---|---|---|---|
| cold + full PNG + verbose JSON  (traditional) | 851 ms | 995 ms | 995 ms | 1328 | 60 | 4/4 |
| warm + full PNG + verbose JSON | 878 ms | 1103 ms | 1103 ms | 1328 | 63 | 4/4 |
| warm + 768 JPEG + verbose JSON | 733 ms | 990 ms | 990 ms | 1328 | 64 | 4/4 |
| warm + 768 JPEG + terse lines | 675 ms | 693 ms | 693 ms | 1552 | 9 | 4/4 |
| cold + 768 JPEG + terse lines | 833 ms | 834 ms | 834 ms | 1552 | 9 | 4/4 |
