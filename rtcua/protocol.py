"""The action protocol between model and executor.

The model writes one command per line in a terse DSL.  Terse matters: output
tokens are generated serially, so a 6-token `C 412 233` beats a 60-token JSON
object with a "reasoning" field by hundreds of milliseconds per action.
A line is executed as soon as its newline arrives — the rest of the response
is still streaming while the first click lands.

    C x y        click            (x, y in 0..1000 normalised screen space)
    D x y        double-click
    T text       type text into the focused element
    K key        press a key / chord   (Enter, Tab, Escape, ctrl+a ...)
    S x y dy     scroll at (x,y) by dy (positive = down, in notches)
    W            nothing to do yet (target not visible / instruction unclear)
    .            the user's request is satisfied
"""
from __future__ import annotations

import json
import re
from typing import Iterator, Optional

from .types import Command

SYSTEM_PROMPT = """You are the hands of a real-time computer-use agent. You see the user's live screen and hear their spoken request (a live, possibly unfinished, possibly self-correcting transcript).

Reply ONLY with action lines, no prose, no markdown, no code fences. One action per line:
C x y      click at (x, y)
D x y      double-click at (x, y)
T text     type text into the focused field (click the field first)
K key      press a key: Enter, Tab, Escape, Backspace, ctrl+a, ...
S x y dy   scroll at (x, y); dy>0 scrolls down, dy<0 up (notches)
W          nothing to do yet: the target is not visible yet or the request is still too unclear to act on
.          the request is already fully satisfied on screen

Coordinates are integers normalised to 0..1000 on both axes: x=0 is the left edge, x=1000 the right edge, y=0 the top, y=1000 the bottom. Aim at the CENTER of the element.

Rules:
- Act on the user's LATEST wording. If they correct themselves ("the red one, no wait, the green one"), obey the correction only.
- Emit every action you can already ground on THIS screenshot, in order. Stop when the next step depends on a screen you cannot see yet (e.g. a menu that has not opened); you will get a fresh screenshot after your actions run.
- If a dialog, popup, overlay or banner covers or blocks the target, first act on what dismisses it. An action marked "(no visible effect)" did NOT happen (something was in the way): do not repeat it while the obstacle is there, and redo it once the obstacle is gone.
- If the transcript is only a fragment that does not identify a target yet, output W.
- If the actions you emit will fully complete the request (no further screen needed), end with a final line: .
- If the actions already taken (listed below) completed the request and the screen confirms it, output only . — never count an action marked "(no visible effect)" as done.
- Never explain. Never output anything except action lines."""


_NUM = r"(-?\d+(?:\.\d+)?)"
_RE = {
    "C": re.compile(rf"^C\s+{_NUM}[\s,]+{_NUM}$"),
    "D": re.compile(rf"^D\s+{_NUM}[\s,]+{_NUM}$"),
    "S": re.compile(rf"^S\s+{_NUM}[\s,]+{_NUM}[\s,]+{_NUM}$"),
}


def parse_line(line: str, width: int, height: int) -> Optional[Command]:
    s = line.strip().strip("`").strip()
    if not s:
        return None
    head = s[0].upper()
    if s in (".", "DONE"):
        return Command("done", raw=s)
    if s.upper() == "W":
        return Command("wait", raw=s)
    if head in ("C", "D"):
        m = _RE[head].match("%s%s" % (head, s[1:]))
        if not m:
            return None
        x, y = float(m.group(1)), float(m.group(2))
        if not (0 <= x <= 1000 and 0 <= y <= 1000):
            return None
        return Command("click" if head == "C" else "dclick", x=x / 1000 * width, y=y / 1000 * height, raw=s)
    if head == "S":
        m = _RE["S"].match("S" + s[1:])
        if not m:
            return None
        x, y, dy = (float(g) for g in m.groups())
        return Command("scroll", x=x / 1000 * width, y=y / 1000 * height, text=str(dy), raw=s)
    if head == "T" and len(s) > 2 and s[1] == " ":
        return Command("type", text=s[2:], raw=s)
    if head == "K" and len(s) > 2 and s[1] == " ":
        return Command("key", text=s[2:].strip(), raw=s)
    return None


class StreamParser:
    """Feed model text deltas in, get complete Commands out as soon as each
    line is finished.  Unparseable lines are counted and skipped."""

    def __init__(self, width: int, height: int) -> None:
        self.width, self.height = width, height
        self.buf = ""
        self.bad_lines = 0
        self.text = ""

    def feed(self, delta: str) -> Iterator[Command]:
        self.text += delta
        self.buf += delta
        while "\n" in self.buf:
            line, self.buf = self.buf.split("\n", 1)
            yield from self._emit(line)

    def close(self) -> Iterator[Command]:
        line, self.buf = self.buf, ""
        yield from self._emit(line)

    def _emit(self, line: str) -> Iterator[Command]:
        if not line.strip() or line.strip().startswith("```"):
            return
        cmd = parse_line(line, self.width, self.height)
        if cmd is None:
            self.bad_lines += 1
            return
        yield cmd


# ------------------------------------------------------------------ baseline
BASELINE_SYSTEM_PROMPT = """You are a computer-use agent. You are given a screenshot of the user's screen and the user's request.
Think about what is on the screen and decide the single next action.
Respond with a JSON object and nothing else:
{"reasoning": "<brief reasoning about the screen and the next step>", "action": "click" | "double_click" | "type" | "key" | "scroll" | "wait" | "done", "x": <int 0-1000>, "y": <int 0-1000>, "text": "<text for type/key>"}
Coordinates are normalised to 0..1000 on both axes (0,0 = top-left, 1000,1000 = bottom-right) and should hit the CENTER of the target element.
Use "done" when the request is complete, "wait" if nothing can be done yet. If a dialog blocks the target, dismiss it first."""


def parse_baseline(text: str, width: int, height: int) -> Optional[Command]:
    s = text.strip()
    if s.startswith("```"):
        s = s.strip("`")
        s = s[s.find("{"):]
    i, j = s.find("{"), s.rfind("}")
    if i < 0 or j < 0:
        return None
    try:
        obj = json.loads(s[i:j + 1])
    except json.JSONDecodeError:
        return None
    act = str(obj.get("action", "")).lower()
    x, y = obj.get("x"), obj.get("y")
    if act in ("click", "double_click"):
        if x is None or y is None:
            return None
        return Command("click" if act == "click" else "dclick", x=float(x) / 1000 * width,
                       y=float(y) / 1000 * height, raw=s)
    if act == "type":
        return Command("type", text=str(obj.get("text", "")), raw=s)
    if act == "key":
        return Command("key", text=str(obj.get("text", "")), raw=s)
    if act == "scroll":
        return Command("scroll", x=float(x or 500) / 1000 * width, y=float(y or 500) / 1000 * height,
                       text=str(obj.get("text", "3")), raw=s)
    if act == "done":
        return Command("done", raw=s)
    return Command("wait", raw=s)
