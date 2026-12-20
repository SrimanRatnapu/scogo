from __future__ import annotations

from dataclasses import dataclass, field
from typing import AsyncIterator, Optional, Protocol

from ..types import Frame


@dataclass
class InferRequest:
    request_id: int
    frame: Frame
    image_jpeg: bytes             # what is actually sent (possibly downscaled)
    image_w: int
    image_h: int
    transcript: str
    transcript_final: bool
    history: list[str] = field(default_factory=list)   # actions already executed for this request
    verbose: bool = False         # baseline mode: JSON + reasoning, one action
    system_prompt: str = ""


@dataclass
class Usage:
    input_tokens: int = 0
    output_tokens: int = 0
    cached_tokens: int = 0
    image_tokens: int = 0
    cancelled: bool = False


@dataclass
class StreamResult:
    """Filled in while/after streaming. Times are rtcua clock seconds."""
    t_start: float = 0.0
    t_first_token: Optional[float] = None
    t_end: Optional[float] = None
    text: str = ""
    usage: Usage = field(default_factory=Usage)
    error: Optional[str] = None
    retry_after_s: Optional[float] = None   # server-requested back-off (429 / 503)


class ModelBackend(Protocol):
    name: str

    async def warm(self) -> None:
        """Open connections / prime caches before the first real request."""

    def stream(self, req: InferRequest, result: StreamResult) -> AsyncIterator[str]:
        """Yield text deltas. Must stop promptly when the consumer stops
        iterating (that is how cancellation saves output tokens)."""

    async def close(self) -> None: ...


def image_tokens(w: int, h: int) -> int:
    """Gemini-style image token accounting: <=384px on both sides -> 258,
    otherwise 258 per 768x768 tile."""
    if w <= 384 and h <= 384:
        return 258
    import math
    return 258 * math.ceil(w / 768) * math.ceil(h / 768)


def build_user_text(req: InferRequest) -> str:
    hist = "\n".join(req.history[-8:]) if req.history else "(none)"
    state = "final" if req.transcript_final else "LIVE - the user may still be talking"
    return (f"Actions already taken for this request:\n{hist}\n\n"
            f"Transcript ({state}): \"{req.transcript}\"")


def backoff_after_error(result: StreamResult, attempt: int) -> Optional[float]:
    """Seconds to wait before retrying a failed request, or None to give up.

    Honours the server's retry delay (rate limits); otherwise exponential from
    0.5 s.  A delay beyond a minute means a quota is exhausted (e.g. a daily
    cap): retrying would only burn requests, so give up."""
    if result.retry_after_s is not None:
        return None if result.retry_after_s > 60 else result.retry_after_s
    return min(8.0, 0.5 * 2 ** attempt)
