"""Core data types shared by every loop."""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Optional

import numpy as np


def now() -> float:
    """Monotonic clock in seconds. Every timestamp in rtcua uses this clock."""
    return time.perf_counter()


@dataclass
class Frame:
    """One captured screen frame.

    Frames arrive as encoded JPEG bytes (that is what a screencast / WebRTC
    track delivers).  Decoding is lazy and cached so that frames which are
    dropped by back-pressure never cost a full decode.
    """

    seq: int
    t: float                      # capture time (rtcua clock)
    jpeg: bytes
    width: int                    # logical screen size the actions are expressed in
    height: int
    thumb: Optional[np.ndarray] = None   # small grayscale thumbnail for change detection
    meta: dict[str, Any] = field(default_factory=dict)
    _gray: Optional[np.ndarray] = field(default=None, repr=False)

    def gray(self) -> np.ndarray:
        """Full-resolution grayscale image (uint8, HxW) in screen coordinates."""
        if self._gray is None:
            from .perception import decode_gray
            self._gray = decode_gray(self.jpeg, self.width, self.height)
        return self._gray


@dataclass
class Intent:
    """What the user wants, as understood so far."""

    version: int
    text: str
    final: bool                   # STT endpointed (user stopped talking)
    t: float                      # time of the update
    speech_end_t: Optional[float] = None   # when the last word was heard


@dataclass
class Command:
    """One fully-parsed action emitted by the model."""

    op: str                       # 'click' | 'dclick' | 'type' | 'key' | 'scroll' | 'wait' | 'done'
    x: Optional[float] = None     # screen px (already de-normalised)
    y: Optional[float] = None
    text: Optional[str] = None
    raw: str = ""
    # provenance — used by the executor to decide whether the command is stale
    frame_seq: int = -1
    intent_version: int = -1
    request_id: int = -1
    t_emitted: float = 0.0

    def is_pointer(self) -> bool:
        return self.op in ("click", "dclick", "scroll") and self.x is not None


@dataclass
class ActionRecord:
    """What the executor actually did with a command (for metrics / logs)."""

    cmd: Command
    outcome: str                  # 'executed' | 'retargeted' | 'dropped_stale_intent' | 'dropped_stale_ui' | 'dropped_invalid'
    t: float
    x: Optional[float] = None
    y: Optional[float] = None
    detail: str = ""
