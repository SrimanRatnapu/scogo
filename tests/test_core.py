import asyncio

import cv2
import numpy as np
import pytest

from rtcua.bus import LatestSlot, Pulse
from rtcua.intent import IntentTracker, actionable
from rtcua.perception import anchor, diff, model_image, thumbnail
from rtcua.protocol import StreamParser, parse_baseline, parse_line
from rtcua.stt.base import SttEvent
from rtcua.stt.scripted import ScriptedSpeech


# ------------------------------------------------------------------ protocol
def test_stream_parser_emits_each_command_when_its_line_completes():
    p = StreamParser(1000, 500)
    out = []
    for chunk in ["C 10", "0 200\nT hel", "lo world\nK ent", "er\n."]:
        out += [c.op for c in p.feed(chunk)]
        if chunk.startswith("C"):
            assert out == []               # not complete yet -> nothing emitted
    out += [c.op for c in p.close()]
    assert out == ["click", "type", "key", "done"]


def test_parse_line_denormalises_and_rejects_garbage():
    c = parse_line("C 500 250", 1280, 800)
    assert (c.x, c.y) == (640.0, 200.0)
    assert parse_line("C 1200 5", 1280, 800) is None          # out of range
    assert parse_line("Sure! I will click", 1280, 800) is None
    assert parse_line("W", 1, 1).op == "wait"
    assert parse_line("T Alice", 1, 1).text == "Alice"


def test_parse_baseline_json():
    c = parse_baseline('```json\n{"reasoning": "x", "action": "click", "x": 100, "y": 1000}\n```', 1000, 800)
    assert c.op == "click" and c.x == 100 and c.y == 800


# -------------------------------------------------------------------- intent
def _ev(text, final=False, uid=1, vad=None):
    return SttEvent(uid, text, final, 0.0, None, vad=vad)


def test_intent_change_kinds():
    it = IntentTracker()
    assert it.update(_ev("click")) == "new_utterance"
    assert it.update(_ev("click the")) == "append_filler"
    assert it.update(_ev("click the red")) == "append_content"
    v = it.version
    assert it.update(_ev("click the red button")) == "append_filler"
    assert it.barrier < it.version
    assert it.update(_ev("click the red button no")) == "correction"
    assert it.barrier == it.version > v
    assert it.update(_ev("click the red button no", final=True)) == "finalized"
    assert it.update(_ev("open", uid=2)) == "new_utterance"


def test_actionable():
    assert not actionable("click")
    assert not actionable("click the")
    assert actionable("click the submit")
    assert not actionable("click tile number")
    assert actionable("click tile number seven")


def test_commit_gate_waits_for_vad_silence():
    it = IntentTracker()
    it.update(_ev("click the submit"))
    assert not it.commit_open(0.05)          # still speaking
    it.update(_ev("", vad=False))
    assert not it.commit_open(0.05)          # silent, but not long enough
    import time
    time.sleep(0.06)
    assert it.commit_open(0.05)
    it.update(_ev("", vad=True))             # user resumed talking
    assert not it.commit_open(0.05)
    it.update(_ev("click the submit button", final=True))
    assert it.commit_open(10.0)              # endpointed: always open


def test_scripted_speech_schedule_has_vad_and_final_after_endpoint():
    s = ScriptedSpeech("a b c", words_ms=100, pauses=((2, 300),), stt_lag_ms=20, endpoint_ms=500, vad_lag_ms=10)
    ev = s.schedule(0.0)
    finals = [e for e in ev if e.final]
    assert len(finals) == 1 and abs(finals[0].t - (0.6 + 0.5)) < 1e-9
    vads = [(round(e.t, 3), e.vad) for e in ev if e.vad is not None]
    assert vads == [(0.01, True), (0.21, False), (0.51, True), (0.61, False)]


# ----------------------------------------------------------------------- bus
def test_latest_slot_drops_and_returns_newest():
    async def go():
        s: LatestSlot[int] = LatestSlot()
        for i in range(10):
            await s.put(i)
        v, x = await s.get_newer(0)
        assert x == 9 and s.dropped == 9
        t = asyncio.create_task(s.get_newer(v))
        await asyncio.sleep(0.01)
        assert not t.done()
        await s.put(42)
        assert (await t)[1] == 42
    asyncio.run(go())


def test_pulse_coalesces_reasons():
    async def go():
        p = Pulse()
        p.fire("a"); p.fire("b"); p.fire("a")
        assert await p.wait() == {"a", "b"}
        assert await p.wait(timeout=0.01) == {"timeout"}
    asyncio.run(go())


# ---------------------------------------------------------------- perception
def _screen(button_xy, w=640, h=400, label="Submit"):
    img = np.full((h, w), 235, np.uint8)
    cv2.putText(img, "Toolbar", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, 40, 2)
    x, y = button_xy
    cv2.rectangle(img, (x - 60, y - 22), (x + 60, y + 22), 60, -1)
    cv2.putText(img, label, (x - 45, y + 8), cv2.FONT_HERSHEY_SIMPLEX, 0.7, 250, 2)
    return img


def test_anchor_unchanged_relocated_and_lost():
    a = _screen((300, 200))
    r = anchor(a, a.copy(), 300, 200)
    assert r.ok and r.how == "unchanged"
    b = _screen((300, 290))                  # layout shift down 90 px
    r = anchor(a, b, 300, 200)
    assert r.ok and r.how == "relocated" and abs(r.x - 300) <= 2 and abs(r.y - 290) <= 2
    c = np.full_like(a, 235)                 # target vanished
    r = anchor(a, c, 300, 200)
    assert not r.ok


def test_anchor_refuses_ambiguous_matches():
    a = _screen((300, 200), label="Item")
    b = _screen((150, 120), label="Item")
    b2 = _screen((450, 300), label="Item")
    b = np.minimum(b, b2)                     # two identical candidates
    r = anchor(a, b, 300, 200)
    assert not r.ok


def test_thumbnail_diff_and_model_image():
    a = _screen((300, 200))
    b = _screen((300, 290))
    ja = cv2.imencode(".jpg", a)[1].tobytes()
    jb = cv2.imencode(".jpg", b)[1].tobytes()
    assert diff(thumbnail(ja), thumbnail(ja), 640, 400).score == 0.0
    ch = diff(thumbnail(ja), thumbnail(jb), 640, 400)
    assert ch.score > 0.01 and ch.bbox is not None
    big = cv2.imencode(".jpg", cv2.resize(a, (1280, 800)))[1].tobytes()
    img, w, h = model_image(big, 768)
    assert (w, h) == (768, 480) and img[:2] == b"\xff\xd8"
