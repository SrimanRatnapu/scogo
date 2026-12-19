"""A latency-faithful simulated model, for developing and testing the
pipeline without spending API credits.

It is NOT a substitute for real measurements: it is perfect at grounding (it
reads the ground-truth UI state through an oracle) and its timing follows the
parameters below.  The benchmark labels every simulated number as such.

What it does model faithfully, because it is the point of the exercise:
* it answers about the screen *as it was when the request started*, so if the
  UI moves while it is "generating", its coordinates are stale — exactly the
  failure a real model has;
* time-to-first-token grows with input tokens (image tiles) and upload size;
* output streams token by token, so verbose answers are slower than terse ones;
* a request on a cold connection pays a handshake.
"""
from __future__ import annotations

import asyncio
import json
import math
import random
from dataclasses import dataclass
from typing import AsyncIterator, Awaitable, Callable, Optional

from ..protocol import BASELINE_SYSTEM_PROMPT, SYSTEM_PROMPT
from ..types import now
from .base import InferRequest, StreamResult, build_user_text, image_tokens

Oracle = Callable[..., Awaitable[list[str]]]   # (text, frame) -> DSL lines


@dataclass
class SimParams:
    connect_ms: float = 220.0          # DNS + TCP + TLS + HTTP/2 setup on a cold connection
    ttft_base_ms: float = 330.0        # queueing + fixed server overhead
    prefill_ms_per_1k: float = 90.0    # input processing cost per 1k input tokens
    upload_mbps: float = 20.0          # client uplink
    out_tok_per_s: float = 180.0
    jitter_sigma: float = 0.18         # lognormal multiplicative jitter on TTFT
    seed: int = 0


class SimBackend:
    def __init__(self, oracle: Oracle, params: Optional[SimParams] = None, persistent: bool = True) -> None:
        self.name = "sim"
        self.oracle = oracle
        self.p = params or SimParams()
        self.persistent = persistent
        self.rng = random.Random(self.p.seed)
        self._warm = False

    async def warm(self) -> None:
        if self.persistent:
            await asyncio.sleep(self.p.connect_ms / 1000)
            self._warm = True

    async def close(self) -> None:
        pass

    async def stream(self, req: InferRequest, result: StreamResult) -> AsyncIterator[str]:
        p = self.p
        result.t_start = now()
        # The "model" knows exactly what was on the frame it was sent — no more.
        lines = await self.oracle(req.transcript, req.frame)
        system = req.system_prompt or (BASELINE_SYSTEM_PROMPT if req.verbose else SYSTEM_PROMPT)
        img_tok = image_tokens(req.image_w, req.image_h)
        in_tok = img_tok + (len(system) + len(build_user_text(req))) // 4
        result.usage.input_tokens = in_tok
        result.usage.image_tokens = img_tok
        if req.verbose:
            text = self._verbose(lines, req)
        else:
            text = "\n".join(lines) + "\n"
        out_tok = max(1, math.ceil(len(text) / 3.5))
        result.usage.output_tokens = out_tok

        delay = 0.0 if (self.persistent and self._warm) else p.connect_ms
        delay += len(req.image_jpeg) * 8 / (p.upload_mbps * 1e6) * 1000
        delay += (p.ttft_base_ms + p.prefill_ms_per_1k * in_tok / 1000) * self.rng.lognormvariate(0, p.jitter_sigma)
        try:
            await asyncio.sleep(delay / 1000)
            per_tok = 1.0 / p.out_tok_per_s
            # stream in ~3-token chunks like real SSE deltas
            i = 0
            chunk_chars = 10
            while i < len(text):
                piece = text[i:i + chunk_chars]
                i += chunk_chars
                await asyncio.sleep(per_tok * len(piece) / 3.5)
                if result.t_first_token is None:
                    result.t_first_token = now()
                result.text += piece
                yield piece
        except (asyncio.CancelledError, GeneratorExit):
            result.usage.cancelled = True
            raise
        finally:
            result.t_end = now()

    def _verbose(self, lines: list[str], req: InferRequest) -> str:
        first = lines[0] if lines else "W"
        reasoning = ("The screenshot shows the application window. The user asked: '%s'. "
                     "I can see the relevant controls on screen, so the next step is to interact with the "
                     "element that matches the request." % req.transcript)
        parts = first.split()
        if parts[0] == "C":
            obj = {"reasoning": reasoning, "action": "click", "x": int(float(parts[1])), "y": int(float(parts[2]))}
        elif parts[0] == "T":
            obj = {"reasoning": reasoning, "action": "type", "text": first[2:]}
        elif parts[0] == "K":
            obj = {"reasoning": reasoning, "action": "key", "text": first[2:]}
        elif parts[0] == ".":
            obj = {"reasoning": reasoning, "action": "done"}
        else:
            obj = {"reasoning": reasoning, "action": "wait"}
        return json.dumps(obj, indent=2)
