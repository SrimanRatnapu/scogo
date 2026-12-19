"""Turns a stream of (partial, final) transcripts into versioned intent.

The interesting question is what a *change* in the transcript means:

* "click the"            -> not actionable yet: no target named.
* "click the submit"     -> actionable: start inferring speculatively.
* "... submit button"    -> filler appended: the in-flight request is still valid.
* "... and press save"   -> content appended: the request in flight may be incomplete.
* "... no wait, green"   -> correction: everything derived from the old
                            wording is invalid (cancel stream, purge queue).
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Optional

from .stt.base import SttEvent
from .types import Intent, now

CORRECTION = {"no", "not", "nope", "wait", "actually", "instead", "sorry", "scratch", "cancel",
              "stop", "undo", "rather", "oops", "hold"}
FILLER = {"button", "please", "now", "the", "a", "an", "one", "thing", "it", "for", "me", "that",
          "this", "um", "uh", "okay", "ok", "thanks", "there", "here", "just", "icon", "link"}
NOT_ACTIONABLE_TAIL = {"the", "a", "an", "to", "on", "in", "and", "then", "of", "at", "into", "with",
                       "no", "wait", "click", "open", "press", "type", "select", "choose", "hit",
                       "tap", "go", "number", "my", "your", "find", "put", "enter", "write", "is",
                       "actually", "instead", "but", "or", "first", "please", "um", "uh", "so"}


def words(s: str) -> list[str]:
    return re.findall(r"[a-z0-9']+", s.lower())


def actionable(text: str) -> bool:
    w = words(text)
    return len(w) >= 2 and w[-1] not in NOT_ACTIONABLE_TAIL


@dataclass
class IntentTracker:
    utterance_id: int = 0
    text: str = ""
    final: bool = False
    version: int = 0
    barrier: int = 0                  # commands from intent versions below this are invalid
    last_word_t: float = 0.0
    updated_t: float = 0.0
    speaking: bool = False            # voice activity right now
    silence_since: float = 0.0        # when voice activity last went off
    history: list[str] = field(default_factory=list)

    def snapshot(self) -> Intent:
        return Intent(self.version, self.text, self.final, self.updated_t, self.last_word_t)

    def commit_open(self, hold_s: float) -> bool:
        """May actions derived from the current wording be executed yet?
        Yes once the recogniser endpointed, or once the user has been silent
        (per VAD) for hold_s.  Holding while the user is still speaking is what
        stops "click the red button ... no wait, green" from clicking red."""
        if self.final:
            return True
        return (not self.speaking) and self.silence_since > 0 and now() - self.silence_since >= hold_s

    def update(self, ev: SttEvent) -> str:
        """Apply an STT event; return what kind of change it was."""
        if ev.vad is not None:
            if ev.utterance_id != self.utterance_id:
                return "vad"           # VAD for an utterance we have no words for yet
            self.speaking = ev.vad
            if not ev.vad:
                self.silence_since = now()
            return "vad"
        self.updated_t = now()
        if ev.speech_end_t is not None:
            self.last_word_t = ev.speech_end_t
        else:
            self.last_word_t = ev.t
        if ev.utterance_id != self.utterance_id:
            self.utterance_id = ev.utterance_id
            self.text, self.final = ev.text, ev.final
            self.version += 1
            self.barrier = self.version
            self.history = []
            self.speaking = not ev.final
            self.silence_since = 0.0
            return "new_utterance"
        old = words(self.text)
        new = words(ev.text)
        was_final = self.final
        self.text, self.final = ev.text, ev.final
        if new == old:
            return "finalized" if (ev.final and not was_final) else "nochange"
        self.version += 1
        if new[:len(old)] != old:
            # recogniser revised earlier words: treat like a correction
            self.barrier = self.version
            return "revised"
        added = new[len(old):]
        if any(w in CORRECTION for w in added):
            self.barrier = self.version
            return "correction"
        if all(w in FILLER for w in added):
            return "append_filler"
        return "append_content"
