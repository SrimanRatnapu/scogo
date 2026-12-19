"""Concurrency primitives that connect the loops.

The whole design rests on one idea: producers never wait for consumers.
A 30 FPS screen and a ~2 FPS model are connected by a *latest-value slot*:
the producer overwrites, the consumer always reads the newest value, and
everything in between is dropped.  That is the back-pressure strategy.
"""
from __future__ import annotations

import asyncio
from typing import Generic, Optional, TypeVar

T = TypeVar("T")


class LatestSlot(Generic[T]):
    """Single-value mailbox. put() never blocks and overwrites; get_newer()
    waits until a value newer than the one the caller already has exists."""

    def __init__(self) -> None:
        self._value: Optional[T] = None
        self._version = 0
        self._cond = asyncio.Condition()
        self.dropped = 0          # values overwritten before anyone read them
        self._read_version = 0

    @property
    def version(self) -> int:
        return self._version

    def peek(self) -> Optional[T]:
        return self._value

    async def put(self, value: T) -> None:
        async with self._cond:
            if self._version > self._read_version:
                self.dropped += 1
            self._value = value
            self._version += 1
            self._cond.notify_all()

    def put_nowait(self, value: T) -> None:
        """Synchronous overwrite (safe from the event-loop thread)."""
        if self._version > self._read_version:
            self.dropped += 1
        self._value = value
        self._version += 1
        loop_cond = self._cond

        async def _notify() -> None:
            async with loop_cond:
                loop_cond.notify_all()

        asyncio.get_running_loop().create_task(_notify())

    async def get_newer(self, than_version: int) -> tuple[int, T]:
        async with self._cond:
            await self._cond.wait_for(lambda: self._version > than_version)
            self._read_version = self._version
            return self._version, self._value  # type: ignore[return-value]


class Pulse:
    """A level-triggered wake-up signal with a reason string.

    Several producers can fire() it; one consumer wait()s and receives the set
    of reasons accumulated since it last woke.  Repeated fires coalesce, which
    is exactly what we want for "state changed, consider re-inferring".
    """

    def __init__(self) -> None:
        self._event = asyncio.Event()
        self._reasons: set[str] = set()

    def fire(self, reason: str) -> None:
        self._reasons.add(reason)
        self._event.set()

    async def wait(self, timeout: Optional[float] = None) -> set[str]:
        try:
            if timeout is None:
                await self._event.wait()
            else:
                await asyncio.wait_for(self._event.wait(), timeout)
        except asyncio.TimeoutError:
            return {"timeout"}
        self._event.clear()
        reasons, self._reasons = self._reasons, set()
        return reasons

    def pending(self) -> bool:
        return self._event.is_set()
