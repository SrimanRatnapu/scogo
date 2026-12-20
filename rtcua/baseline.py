"""The traditional computer-use loop, for comparison.

    wait for the final transcript
    loop:
        screenshot (full-resolution PNG)          # pull, on demand
        send to model, wait for the full answer   # one JSON action with reasoning
        parse, execute
        sleep a fixed settle time
    until the model says done

Same model, same screen, same speech; only the architecture differs.
"""
from __future__ import annotations

import asyncio
import itertools
from dataclasses import dataclass
from typing import Any, Optional

from .model.base import InferRequest, StreamResult, backoff_after_error
from .protocol import parse_baseline
from .types import now


@dataclass
class BaselineConfig:
    settle_s: float = 0.5        # fixed wait after each action (common CUA loops use 0.5-2 s)
    max_steps: int = 12


class SequentialAgent:
    def __init__(self, env: Any, model: Any, speech: Any, cfg: Optional[BaselineConfig] = None) -> None:
        self.env, self.model, self.speech = env, model, speech
        self.cfg = cfg or BaselineConfig()
        self.timeline: list[dict] = []
        self._ids = itertools.count(1)
        self.done = False
        self.history: list[str] = []

    def log(self, kind: str, **kw: Any) -> None:
        kw["kind"], kw["t"] = kind, now()
        self.timeline.append(kw)

    async def run(self, until: Optional[asyncio.Event] = None) -> None:
        main = asyncio.create_task(self._main())
        if until is None:
            await main
            return
        waiter = asyncio.create_task(until.wait())
        await asyncio.wait({main, waiter}, return_when=asyncio.FIRST_COMPLETED)
        for t in (main, waiter):
            t.cancel()
        await asyncio.gather(main, waiter, return_exceptions=True)

    async def _main(self) -> None:
        await self.model.warm()
        text = None
        async for ev in self.speech.events():
            if ev.vad is not None:
                continue
            self.log("intent", text=ev.text, final=ev.final, speech_end_t=ev.speech_end_t)
            if ev.final:
                text = ev.text
                break
        errors = 0
        for _ in range(self.cfg.max_steps):
            frame = await self.env.screenshot()
            rid = next(self._ids)
            req = InferRequest(rid, frame, frame.jpeg, frame.width, frame.height, text or "", True,
                               list(self.history), verbose=True)
            res = StreamResult()
            self.log("req_start", id=rid, frame_seq=frame.seq, frame_age_ms=0.0, text=text, final=True,
                     image_bytes=len(frame.jpeg), image_w=frame.width, image_h=frame.height)
            async for _ in self.model.stream(req, res):
                pass                                    # wait for the complete answer
            u = res.usage
            self.log("req_end", id=rid, text=res.text, error=res.error, input_tokens=u.input_tokens,
                     output_tokens=u.output_tokens, cached_tokens=u.cached_tokens, image_tokens=u.image_tokens,
                     cancelled=False, bad_lines=0,
                     ttft_ms=((res.t_first_token - res.t_start) * 1000) if res.t_first_token else None)
            if res.error:
                errors += 1
                delay = backoff_after_error(res, errors - 1)
                if delay is None:
                    self.log("give_up", why="quota exhausted")
                    return
                await asyncio.sleep(delay)
                continue
            errors = 0
            cmd = parse_baseline(res.text, frame.width, frame.height)
            if cmd is None:
                self.log("action", id=rid, raw=res.text[:80], op="invalid", outcome="dropped_invalid")
                continue
            cmd.request_id = rid
            if cmd.op == "done":
                self.log("action", id=rid, raw="done", op="done", outcome="done")
                self.log("done")
                self.done = True
                return
            if cmd.op == "wait":
                self.log("action", id=rid, raw="wait", op="wait", outcome="wait")
                await asyncio.sleep(self.cfg.settle_s)
                continue
            if cmd.op == "click":
                await self.env.click(cmd.x, cmd.y)
            elif cmd.op == "dclick":
                await self.env.dclick(cmd.x, cmd.y)
            elif cmd.op == "type":
                await self.env.type(cmd.text or "")
            elif cmd.op == "key":
                await self.env.key(cmd.text or "")
            elif cmd.op == "scroll":
                await self.env.scroll(cmd.x, cmd.y, float(cmd.text or 3))
            desc = cmd.op if cmd.x is None else \
                f"{cmd.op} {round(cmd.x / frame.width * 1000)} {round(cmd.y / frame.height * 1000)}"
            if cmd.text and cmd.op in ("type", "key"):
                desc += f" {cmd.text}"
            self.history.append(desc)
            self.log("action", id=rid, raw=desc, op=cmd.op, outcome="executed", x=cmd.x, y=cmd.y)
            await asyncio.sleep(self.cfg.settle_s)
        self.log("give_up")
