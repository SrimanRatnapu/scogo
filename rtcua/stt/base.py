from __future__ import annotations

from dataclasses import dataclass
from typing import AsyncIterator, Optional, Protocol


@dataclass
class SttEvent:
    utterance_id: int
    text: str                 # full transcript of the utterance so far
    final: bool               # recogniser endpointed the utterance
    t: float                  # when this event was produced (rtcua clock)
    speech_end_t: Optional[float] = None   # when the last word ended (audio time)
    vad: Optional[bool] = None   # if not None this is a voice-activity event (speaking on/off); text unchanged


class SpeechSource(Protocol):
    def events(self) -> AsyncIterator[SttEvent]: ...
