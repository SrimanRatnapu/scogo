"""The streaming agent: observe, listen, infer and execute run concurrently.

    observe  --frames-->  [latest-frame slot]  -- newest only --> infer
    listen   --STT----->  [intent tracker]     -- version/barrier --> infer, execute
    infer    --model stream, parsed line by line--> [action queue] --> execute
    execute  --verify intent + visual anchor, then act--> screen

Answers to the four hard questions:

1. Back-pressure (30 FPS in, ~2 FPS model): frames go into a latest-value slot.
   Inference reads the newest frame when it *starts* a request and never
   queues frames; everything in between is dropped. Change detection on 96x60
   thumbnails (~1 ms) decides whether a frame matters at all.
2. UI changes while coordinates are generated: every command carries the
   sequence number of the frame it was grounded on. Before a pointer action
   the executor compares the target patch in that frame with the latest frame;
   if it moved it template-matches it ("visual anchor") and retargets, if it is
   gone it drops the command, cancels the stream and replans on a fresh frame.
3. Instruction changes mid-sentence: intent is versioned. A correction raises a
   barrier: the in-flight stream is cancelled and queued commands below the
   barrier are dropped. Actions are only committed once VAD says the user
   paused (commit gate), so speculative inference overlaps speech without
   acting on words the user is about to retract.
4. Continuous awareness without burning credits: inference is event-driven.
   No request is made while idle, while nothing changed, or while waiting on
   the UI; one request at a time; downscaled single-tile images; terse output;
   streams that became pointless are cancelled.
"""
from __future__ import annotations

import asyncio
import itertools
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Optional

import numpy as np

from .bus import LatestSlot, Pulse
from .intent import IntentTracker, actionable
from .model.base import InferRequest, StreamResult, backoff_after_error
from .perception import anchor, diff, model_image, thumbnail
from .protocol import StreamParser
from .types import ActionRecord, Command, Frame, now


@dataclass
class AgentConfig:
    stream_exec: bool = True          # execute each command as soon as its line is complete
    speculate: bool = True            # start inference on actionable partial transcripts
    commit_hold_ms: float = 350.0     # VAD silence needed before committing actions while not final
    verify_anchor: bool = True        # visual-anchor check before pointer actions
    image_max_side: int = 768         # downscale frames sent to the model
    image_quality: int = 70
    heartbeat_s: float = 2.0          # longest re-check interval while a task is active and nothing changed
    restart_on_scene_change: bool = True   # cancel a silent in-flight request when the screen changes under it
    restart_min_age_s: float = 0.12        # ... unless it only just started (its frame is still fresh)
    max_scene_restarts: int = 2            # per instruction, so animations cannot cause thrash
    wait_retry_s: float = 0.4         # after the model says W: re-check after 0.8 s, 1.6 s, then heartbeat_s
    scene_threshold: float = 0.004    # fraction of thumbnail cells that must change to count as "scene changed"
    settle_first_ms: float = 250.0    # after acting: wait up to this for the UI to react
    settle_quiet_ms: float = 90.0     # ... then for this much quiet
    settle_max_ms: float = 700.0
    quiet_max_ms: float = 500.0       # before a request: wait at most this long for an animating screen to settle
    optimistic_done: bool = True      # trust "." emitted after actions in the same response
    max_requests_per_task: int = 12
    # screen regions (x0, y0, x1, y1 in screen px) whose changes never count as a
    # scene change — e.g. the agent's own log window on a live desktop
    ignore_regions: tuple = ()


@dataclass
class _Req:
    id: int
    frame: Frame
    intent_version: int
    text: str
    final: bool
    task: Optional[asyncio.Task] = None
    result: StreamResult = field(default_factory=StreamResult)
    emitted: int = 0
    executed: int = 0
    outstanding: int = 0
    stale: bool = False
    first_logged: bool = False
    last_op_pointer: bool = False      # the last command executed from this request was a click


class StreamingAgent:
    def __init__(self, env: Any, model: Any, speech: Any, cfg: Optional[AgentConfig] = None) -> None:
        self.env, self.model, self.speech = env, model, speech
        self.cfg = cfg or AgentConfig()
        self.latest: LatestSlot[Frame] = LatestSlot()
        self.wake = Pulse()
        self.intent = IntentTracker()
        self.actions: asyncio.Queue[Command] = asyncio.Queue()
        self.timeline: list[dict] = []
        self.records: list[ActionRecord] = []
        self._ids = itertools.count(1)
        self._req: Optional[_Req] = None
        self._reqs: dict[int, _Req] = {}
        self._last_thumb: Optional[np.ndarray] = None
        self._last_change_t = 0.0
        self._last_sent_thumb: Optional[np.ndarray] = None
        self._need_infer = False
        self._active = False
        self._done = False
        self.gave_up = False              # stopped because of the request budget, not because it finished
        self._waits = 0                   # consecutive "W" answers (drives the retry backoff)
        self._errors = 0                  # consecutive failed requests (drives error back-off)
        self._scene_restarts: dict[int, int] = {}   # per intent barrier
        self._last_action_t = 0.0
        self._task_requests = 0
        self._gate_changed = asyncio.Event()
        self._running = True
        self.frames_in = 0
        self.frames_changed = 0

    # ------------------------------------------------------------- utilities
    def log(self, kind: str, **kw: Any) -> None:
        kw["kind"], kw["t"] = kind, now()
        self.timeline.append(kw)

    # --------------------------------------------------------------- observe
    async def observe(self) -> None:
        async for frame in self.env.frames():
            self.frames_in += 1
            frame.thumb = self._masked(thumbnail(frame.jpeg), frame)
            if self._last_thumb is not None:
                ch = diff(frame.thumb, self._last_thumb, frame.width, frame.height)
                if ch.score == 0.0:
                    continue                    # identical: nothing to do, keep the older frame
                self._last_change_t = frame.t
            self.frames_changed += 1
            self._last_thumb = frame.thumb
            await self.latest.put(frame)
            if self._active and not self._done and self._last_sent_thumb is not None:
                ch = diff(frame.thumb, self._last_sent_thumb, frame.width, frame.height)
                if ch.score >= self.cfg.scene_threshold:
                    self._maybe_restart_on_scene_change(frame)
                    self.wake.fire("scene")

    def _maybe_restart_on_scene_change(self, frame: Frame) -> None:
        """The screen changed while a request is still thinking and has not
        produced anything yet: its answer will be about a screen that no longer
        exists (a target that just loaded, a banner that moved everything).
        Cancel it and ask again on the fresh frame.  Bounded per instruction so
        an animation cannot make the agent thrash."""
        req = self._req
        if not self.cfg.restart_on_scene_change or req is None or req.task is None or req.task.done():
            return
        if req.emitted > 0 or now() - req.result.t_start < self.cfg.restart_min_age_s or not req.result.t_start:
            return
        if self._scene_restarts.get(self.intent.barrier, 0) >= self.cfg.max_scene_restarts:
            return
        self._scene_restarts[self.intent.barrier] = self._scene_restarts.get(self.intent.barrier, 0) + 1
        self._cancel_inflight("scene_changed")
        self._need_infer = True

    def _masked(self, thumb: np.ndarray, frame: Frame) -> np.ndarray:
        if not self.cfg.ignore_regions:
            return thumb
        th, tw = thumb.shape
        for x0, y0, x1, y1 in self.cfg.ignore_regions:
            thumb[int(y0 / frame.height * th):int(np.ceil(y1 / frame.height * th)),
                  int(x0 / frame.width * tw):int(np.ceil(x1 / frame.width * tw))] = 0
        return thumb

    # ---------------------------------------------------------------- listen
    async def listen(self) -> None:
        async for ev in self.speech.events():
            kind = self.intent.update(ev)
            if kind == "vad":
                self._gate_changed.set()
                continue
            self.log("intent", text=ev.text, final=ev.final, change=kind, version=self.intent.version,
                     speech_end_t=ev.speech_end_t)
            req = self._req
            if kind == "new_utterance":
                self._active, self._done, self._task_requests = True, False, 0
                self.gave_up = False
                self._waits = 0
                self._cancel_inflight("new_utterance")
                self._need_infer = True
            elif kind in ("correction", "revised"):
                self._cancel_inflight(kind)
                self._need_infer = True
            elif kind == "append_content":
                if req and req.task and not req.task.done() and req.emitted == 0:
                    self._cancel_inflight("superseded")
                self._need_infer = True
            elif kind in ("append_filler", "finalized"):
                if not self._has_inferred_on_actionable():
                    self._need_infer = True
            self._gate_changed.set()
            self.wake.fire("intent")

    def _has_inferred_on_actionable(self) -> bool:
        return any(r.intent_version >= self.intent.barrier and actionable(r.text) for r in self._reqs.values())

    # ----------------------------------------------------------------- infer
    async def infer(self) -> None:
        while self._running:
            timeout = None
            if self._active and not self._done:
                # after "W" on a static screen, look again soon, then back off
                timeout = min(self.cfg.heartbeat_s, self.cfg.wait_retry_s * 2 ** self._waits) if self._waits \
                    else self.cfg.heartbeat_s
            reasons = await self.wake.wait(timeout=timeout)
            if not self._active or self._done:
                continue
            if self._req and self._req.task and not self._req.task.done():
                continue                        # one request in flight at a time
            if self._req and self._req.outstanding > 0:
                continue                        # let the executor drain first
            if not self.actions.empty():
                continue
            scene = "scene" in reasons or "timeout" in reasons
            if not (self._need_infer or scene):
                continue
            text, final = self.intent.text, self.intent.final
            if not final and not (self.cfg.speculate and actionable(text)):
                continue
            if self._task_requests >= self.cfg.max_requests_per_task:
                self.log("give_up")
                self.gave_up = True
                self._done = True
                continue
            if self._last_action_t and now() - self._last_action_t < self.cfg.settle_max_ms / 1000:
                await self._settle()
            await self._quiet()
            frame = self.latest.peek()
            if frame is None:
                continue
            self._need_infer = False
            self._launch(frame, text, final)

    async def _settle(self) -> None:
        """After acting, give the UI a moment to react so the next request sees
        the consequence of the action, not the screen from before it."""
        t_act = self._last_action_t
        deadline = t_act + self.cfg.settle_max_ms / 1000
        first_deadline = t_act + self.cfg.settle_first_ms / 1000
        while now() < first_deadline and self._last_change_t <= t_act:
            await asyncio.sleep(0.01)
        while now() < deadline and now() - self._last_change_t < self.cfg.settle_quiet_ms / 1000:
            await asyncio.sleep(0.01)

    async def _quiet(self) -> None:
        """Don't ground a request on a frame that is mid-animation (a banner
        sliding in, a list reshuffling): wait until the screen has been still
        for settle_quiet_ms, at most quiet_max_ms."""
        deadline = now() + self.cfg.quiet_max_ms / 1000
        while now() < deadline and now() - self._last_change_t < self.cfg.settle_quiet_ms / 1000:
            await asyncio.sleep(0.01)

    def _launch(self, frame: Frame, text: str, final: bool) -> None:
        # Tell the model when its last action changed nothing on screen (e.g. a
        # click swallowed by an overlay); otherwise it tends to repeat it.
        h = self.intent.history
        if h and self._last_action_t and self._last_change_t <= self._last_action_t \
                and not h[-1].endswith(")"):
            h[-1] += "  (no visible effect)"
        req = _Req(next(self._ids), frame, self.intent.version, text, final)
        self._req = req
        self._reqs[req.id] = req
        self._task_requests += 1
        self._last_sent_thumb = frame.thumb
        req.task = asyncio.create_task(self._run_request(req))

    async def _run_request(self, req: _Req) -> None:
        cfg = self.cfg
        img, iw, ih = model_image(req.frame.jpeg, cfg.image_max_side, cfg.image_quality)
        ir = InferRequest(req.id, req.frame, img, iw, ih, req.text, req.final, list(self.intent.history))
        self.log("req_start", id=req.id, frame_seq=req.frame.seq, frame_age_ms=(now() - req.frame.t) * 1000,
                 text=req.text, final=req.final, image_bytes=len(img), image_w=iw, image_h=ih)
        parser = StreamParser(req.frame.width, req.frame.height)
        held: list[Command] = []
        try:
            async for delta in self.model.stream(ir, req.result):
                if req.result.t_first_token and not req.first_logged:
                    req.first_logged = True
                    self.log("req_first_token", id=req.id)
                for cmd in parser.feed(delta):
                    self._emit(req, cmd, held)
            for cmd in parser.close():
                self._emit(req, cmd, held)
            for cmd in held:
                await self.actions.put(cmd)
        except asyncio.CancelledError:
            self.log("req_cancel", id=req.id)
            # the scheduler may have been woken (e.g. by the intent change that
            # caused this cancel) while this task was still unwinding; wake it
            # again now that the slot is free, or the replacement request waits
            # for some unrelated event
            asyncio.get_running_loop().call_soon(self.wake.fire, "cancelled")
            raise
        finally:
            u = req.result.usage
            self.log("req_end", id=req.id, text=req.result.text, error=req.result.error,
                     input_tokens=u.input_tokens, output_tokens=u.output_tokens, cached_tokens=u.cached_tokens,
                     image_tokens=u.image_tokens, cancelled=u.cancelled, bad_lines=parser.bad_lines,
                     ttft_ms=((req.result.t_first_token - req.result.t_start) * 1000) if req.result.t_first_token else None)
        if req.result.error:
            self._errors += 1
            delay = backoff_after_error(req.result, self._errors - 1)
            if delay is None:
                self.log("give_up", why="quota exhausted: " + (req.result.error or "")[:80])
                self.gave_up = True
                self._done = True
                return
            await asyncio.sleep(delay)
            self._need_infer = True
            self.wake.fire("error")
            return
        self._errors = 0
        if req.emitted == 0:
            self._need_infer = True
            self.wake.fire("empty")
        else:
            # the model only said W (or everything ran already): if the screen
            # changed while it was thinking, look again; otherwise wait for an event
            latest = self.latest.peek()
            if latest is not None and latest.thumb is not None and req.frame.thumb is not None:
                if diff(latest.thumb, req.frame.thumb, latest.width, latest.height).score >= self.cfg.scene_threshold:
                    self._need_infer = True
            self.wake.fire("req_done")

    def _emit(self, req: _Req, cmd: Command, held: list[Command]) -> None:
        cmd.frame_seq, cmd.intent_version, cmd.request_id, cmd.t_emitted = (
            req.frame.seq, req.intent_version, req.id, now())
        req.emitted += 1
        req.outstanding += 1
        self.log("cmd", id=req.id, raw=cmd.raw, op=cmd.op)
        if self.cfg.stream_exec:
            self.actions.put_nowait(cmd)
        else:
            held.append(cmd)

    def _cancel_inflight(self, why: str) -> None:
        req = self._req
        if req and req.task and not req.task.done():
            req.task.cancel()
            self.log("cancel", id=req.id, why=why)

    # --------------------------------------------------------------- execute
    async def execute(self) -> None:
        while self._running:
            cmd = await self.actions.get()
            req = self._reqs.get(cmd.request_id)
            try:
                await self._execute_one(cmd, req)
            finally:
                if req:
                    req.outstanding -= 1
                    if req.outstanding == 0 and req.task and req.task.done():
                        self.wake.fire("drained")

    async def _execute_one(self, cmd: Command, req: Optional[_Req]) -> None:
        if cmd.intent_version < self.intent.barrier:
            return self._record(cmd, "dropped_stale_intent")
        if req and req.stale:
            return self._record(cmd, "dropped_stale_ui", detail="earlier command of this request was stale")
        if cmd.op == "wait":
            self._waits += 1
            self._record(cmd, "wait")
            return
        if cmd.op == "done":
            if req and (req.executed == 0 or self.cfg.optimistic_done):
                self._done = True
                self._record(cmd, "done")
                self.log("done")
            return
        # commit gate: do not act on words the user might still retract
        while not self.intent.commit_open(self.cfg.commit_hold_ms / 1000):
            if cmd.intent_version < self.intent.barrier:
                return self._record(cmd, "dropped_stale_intent")
            self._gate_changed.clear()
            wait = self.cfg.commit_hold_ms / 1000
            if not self.intent.speaking and self.intent.silence_since:
                wait = max(0.005, self.intent.silence_since + wait - now())
            try:
                await asyncio.wait_for(self._gate_changed.wait(), wait)
            except asyncio.TimeoutError:
                pass
        if cmd.intent_version < self.intent.barrier:
            return self._record(cmd, "dropped_stale_intent")

        x, y, outcome, detail = cmd.x, cmd.y, "executed", ""
        if cmd.is_pointer() and self.cfg.verify_anchor and req is not None and req.last_op_pointer:
            # this command was grounded on a frame from before our own click
            # (which may have opened a menu or dialog): let the UI react first,
            # so the anchor check below compares against what is there now
            await self._settle()
        if cmd.is_pointer() and self.cfg.verify_anchor and req is not None:
            latest = self.latest.peek()
            if latest is not None and latest.seq != req.frame.seq:
                a = anchor(req.frame.gray(), latest.gray(), cmd.x, cmd.y)
                detail = f"{a.how} score={a.score:.2f}"
                if not a.ok:
                    req.stale = True
                    self._cancel_inflight("stale_ui")
                    self._need_infer = True
                    self._record(cmd, "dropped_stale_ui", detail=detail)
                    self.wake.fire("stale")
                    return
                if a.how == "relocated":
                    x, y, outcome = a.x, a.y, "retargeted"
        await self._act(cmd, x, y)
        if req:
            req.executed += 1
            req.last_op_pointer = cmd.is_pointer()
        self.intent.history.append(self._describe(cmd, x, y))
        self._last_action_t = now()
        self._waits = 0
        self._need_infer = True
        self._record(cmd, outcome, x, y, detail)

    async def _act(self, cmd: Command, x: Optional[float], y: Optional[float]) -> None:
        if cmd.op == "click":
            await self.env.click(x, y)
        elif cmd.op == "dclick":
            await self.env.dclick(x, y)
        elif cmd.op == "type":
            await self.env.type(cmd.text or "")
        elif cmd.op == "key":
            await self.env.key(cmd.text or "")
        elif cmd.op == "scroll":
            await self.env.scroll(x, y, float(cmd.text or 3))

    def _describe(self, cmd: Command, x: Optional[float], y: Optional[float]) -> str:
        if cmd.op in ("click", "dclick", "scroll") and x is not None:
            w, h = self.env.width, self.env.height
            return f"{cmd.raw.split()[0]} {round(x / w * 1000)} {round(y / h * 1000)}" + \
                   (f" {cmd.text}" if cmd.op == "scroll" else "")
        return cmd.raw

    def _record(self, cmd: Command, outcome: str, x: Optional[float] = None, y: Optional[float] = None,
                detail: str = "") -> None:
        rec = ActionRecord(cmd, outcome, now(), x, y, detail)
        self.records.append(rec)
        self.log("action", id=cmd.request_id, raw=cmd.raw, op=cmd.op, outcome=outcome, x=x, y=y, detail=detail,
                 frame_seq=cmd.frame_seq)

    # ------------------------------------------------------------------- run
    async def run(self, until: Optional[asyncio.Event] = None) -> None:
        await self.model.warm()
        tasks = [asyncio.create_task(c) for c in (self.observe(), self.listen(), self.infer(), self.execute())]
        try:
            if until is not None:
                await until.wait()
            else:
                await asyncio.gather(*tasks)
        finally:
            self._running = False
            self._cancel_inflight("shutdown")
            for t in tasks:
                t.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)

    @property
    def done(self) -> bool:
        return self._done
