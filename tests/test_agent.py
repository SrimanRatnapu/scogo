"""Scheduling tests for StreamingAgent with a fake screen and a fake model."""
import asyncio

import cv2
import numpy as np

from rtcua.agent import AgentConfig, StreamingAgent
from rtcua.stt.scripted import ScriptedSpeech
from rtcua.types import Frame, now


class FakeEnv:
    width, height = 640, 400

    def __init__(self):
        img = np.full((400, 640, 3), 230, np.uint8)
        cv2.rectangle(img, (250, 180), (390, 220), (40, 120, 40), -1)
        self.jpeg = cv2.imencode(".jpg", img)[1].tobytes()
        self.clicks = []

    async def frames(self):
        yield Frame(1, now(), self.jpeg, self.width, self.height)
        await asyncio.Event().wait()          # static screen: no more frames

    async def click(self, x, y):
        self.clicks.append((x, y, now()))


class FakeModel:
    """Answers 'C 500 500' after `delay` seconds, or 'W' when told to."""
    name = "fake"

    def __init__(self, delay=0.3, answers=None):
        self.delay, self.answers, self.calls = delay, list(answers or []), []

    async def warm(self):
        pass

    async def close(self):
        pass

    async def stream(self, req, result):
        self.calls.append((now(), req.transcript))
        result.t_start = now()
        try:
            await asyncio.sleep(self.delay)
        except asyncio.CancelledError:
            # closing a real HTTP stream takes a few round trips through the loop
            await asyncio.shield(asyncio.sleep(0.02))
            raise
        text = (self.answers.pop(0) if self.answers else "C 500 500") + "\n"
        result.t_first_token = now()
        result.text = text
        yield text


async def _run(agent, speech, seconds):
    stop = asyncio.Event()
    task = asyncio.create_task(agent.run(stop))
    await asyncio.sleep(0.05)
    speech.begin()
    await asyncio.sleep(seconds)
    stop.set()
    await task


def test_superseded_speculation_is_replaced_immediately():
    """'click the submit' starts a speculative request; the next content word
    cancels it.  The replacement must start right away, not on some later event."""
    async def go():
        env, model = FakeEnv(), FakeModel(delay=0.6)
        speech = ScriptedSpeech("click the submit report now", words_ms=250, endpoint_ms=300)
        speech.start_t = None
        agent = StreamingAgent(env, model, speech, AgentConfig())
        await _run(agent, speech, 2.5)
        tl = agent.timeline
        cancels = [e for e in tl if e["kind"] == "req_cancel"]
        assert cancels, "expected the speculative request to be cancelled"
        c = cancels[0]
        nxt = [e for e in tl if e["kind"] == "req_start" and e["t"] > c["t"]]
        assert nxt and nxt[0]["t"] - c["t"] < 0.15, "replacement request was delayed"
        assert env.clicks, "the agent should still click"
    asyncio.run(go())


def test_wait_answer_is_retried_quickly_on_a_static_screen():
    """If the model says W while nothing on screen changes, the agent must look
    again after a short backoff instead of the full heartbeat."""
    async def go():
        env, model = FakeEnv(), FakeModel(delay=0.1, answers=["W"])
        speech = ScriptedSpeech("click the button", words_ms=150, endpoint_ms=200)
        speech.start_t = None
        agent = StreamingAgent(env, model, speech, AgentConfig(heartbeat_s=5.0))
        await _run(agent, speech, 2.0)
        waits = [e for e in agent.timeline if e["kind"] == "action" and e["outcome"] == "wait"]
        assert waits
        later = [t for t, _ in model.calls if t > waits[0]["t"]]
        assert later and later[0] - waits[0]["t"] < 1.2, "W was not retried before the heartbeat"
        assert env.clicks
    asyncio.run(go())
