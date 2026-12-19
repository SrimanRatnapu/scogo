"""Deterministic stand-in for 'user speaks + streaming STT + VAD'.

Models what a streaming recogniser (Deepgram, Google, Whisper-streaming, the
browser Web Speech API ...) actually delivers:
* voice-activity on/off events with a small lag (frame-level VAD, ~50 ms);
* an interim transcript after each word, with a recognition lag;
* a final transcript only after an end-of-utterance silence timeout
  ('endpointing', typically 500-1000 ms).
The endpoint delay is latency a sequential agent always pays.
"""
from __future__ import annotations

import asyncio
from typing import AsyncIterator, Optional, Sequence

from ..types import now
from .base import SttEvent


class ScriptedSpeech:
    def __init__(self, utterance: str, words_ms: int = 380, pauses: Sequence[tuple[int, int]] = (),
                 stt_lag_ms: int = 120, endpoint_ms: int = 700, vad_lag_ms: int = 50,
                 utterance_id: int = 1, start_t: Optional[float] = None) -> None:
        self.words = utterance.split()
        self.words_ms = words_ms
        self.pauses = dict(pauses)
        self.stt_lag_ms = stt_lag_ms
        self.endpoint_ms = endpoint_ms
        self.vad_lag_ms = vad_lag_ms
        self.utterance_id = utterance_id
        self.start_t = start_t
        self.speech_end_t: Optional[float] = None
        self._begun: Optional[asyncio.Event] = None

    def begin(self, t0: Optional[float] = None) -> None:
        """Start 'speaking' now (or at t0). Until then events() waits."""
        self.start_t = t0 if t0 is not None else now()
        if self._begun is not None:
            self._begun.set()

    def schedule(self, t0: float) -> list[SttEvent]:
        lag, vlag = self.stt_lag_ms / 1000, self.vad_lag_ms / 1000
        evs: list[SttEvent] = [SttEvent(self.utterance_id, "", False, t0 + vlag, None, vad=True)]
        t = t0
        for i, w in enumerate(self.words):
            p = self.pauses.get(i, 0) / 1000
            if p > 0 and i > 0:
                evs.append(SttEvent(self.utterance_id, "", False, t + vlag, t, vad=False))
                evs.append(SttEvent(self.utterance_id, "", False, t + p + vlag, t, vad=True))
            t += p + self.words_ms / 1000
            evs.append(SttEvent(self.utterance_id, " ".join(self.words[:i + 1]), False, t + lag, t))
        end = t
        evs.append(SttEvent(self.utterance_id, "", False, end + vlag, end, vad=False))
        evs.append(SttEvent(self.utterance_id, " ".join(self.words), True, end + self.endpoint_ms / 1000, end))
        evs.sort(key=lambda e: e.t)
        return evs

    async def events(self) -> AsyncIterator[SttEvent]:
        if self.start_t is None:
            self._begun = asyncio.Event()
            await self._begun.wait()
        t0 = self.start_t
        sched = self.schedule(t0)
        self.speech_end_t = sched[-1].speech_end_t
        for ev in sched:
            d = ev.t - now()
            if d > 0:
                await asyncio.sleep(d)
            yield ev
