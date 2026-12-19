from __future__ import annotations

from typing import AsyncIterator, Optional, Protocol

from ..types import Frame


class Environment(Protocol):
    """A screen you can watch and act on.

    frames() is a PUSH stream (screencast / WebRTC track / capture loop);
    screenshot() is the classic on-demand PULL used by the sequential baseline.
    Coordinates are logical screen pixels (width x height).
    """

    width: int
    height: int

    async def start(self) -> None: ...
    async def close(self) -> None: ...
    def frames(self) -> AsyncIterator[Frame]: ...
    async def screenshot(self) -> Frame: ...
    async def click(self, x: float, y: float) -> None: ...
    async def dclick(self, x: float, y: float) -> None: ...
    async def type(self, text: str) -> None: ...
    async def key(self, key: str) -> None: ...
    async def scroll(self, x: float, y: float, dy: float) -> None: ...

    # optional: ground truth for the simulated model and for scoring,
    # answered as of `frame` (what a real model would have seen) when given
    async def oracle(self, text: str, frame: Optional[Frame] = None) -> list[str]: ...


def normalize_key(k: str) -> str:
    """'ctrl+a' -> 'Control+a', 'enter' -> 'Enter' (Playwright naming)."""
    names = {"ctrl": "Control", "control": "Control", "cmd": "Meta", "meta": "Meta", "alt": "Alt",
             "shift": "Shift", "enter": "Enter", "return": "Enter", "tab": "Tab", "esc": "Escape",
             "escape": "Escape", "backspace": "Backspace", "delete": "Delete", "space": "Space",
             "up": "ArrowUp", "down": "ArrowDown", "left": "ArrowLeft", "right": "ArrowRight",
             "pageup": "PageUp", "pagedown": "PageDown", "home": "Home", "end": "End"}
    parts = [p.strip() for p in k.replace(" ", "").split("+") if p.strip()]
    return "+".join(names.get(p.lower(), p if len(p) == 1 else p[:1].upper() + p[1:]) for p in parts)
