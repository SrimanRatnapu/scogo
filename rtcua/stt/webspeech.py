"""Live speech from the browser's Web Speech API (Chrome, Edge, Safari).

A tiny aiohttp server on localhost serves one page (inline below).  The page
runs `webkitSpeechRecognition` (continuous, interim results) plus its own
energy VAD on the microphone, and streams everything over a WebSocket:

    page -> server   {"type": "partial", "text": "click the sub", "since_voice_ms": 40}
                     {"type": "final",   "text": "click the submit button", "since_voice_ms": 620}
                     {"type": "vad",     "on": true}
    server -> page   {"type": "status",  "line": "+1.234s action C 512 640 executed"}

Why a separate energy VAD: the recogniser's `onspeechend` arrives hundreds of
ms after the user stops talking, and the agent's commit gate (act only once
the user paused) needs the pause *now*.  30 ms RMS frames against an adaptive
noise floor, 60 ms onset, 150 ms hangover.

Timing: the browser and this process have different clocks, so the page sends
*ages* ("the last voiced audio frame was 40 ms ago") instead of timestamps;
the server turns them into rtcua-clock times on receipt (websocket transit on
localhost is well under a millisecond).

Utterances: every final result closes the current utterance; the next partial
starts a new one (utterance_id + 1).  The page also has a text box so the demo
works without a microphone: typing sends word-by-word partials, Enter sends
the final.
"""
from __future__ import annotations

import asyncio
import json
from collections import deque
from typing import AsyncIterator, Optional

from aiohttp import WSMsgType, web

from ..types import now
from .base import SttEvent


class WebSpeechSource:
    def __init__(self, host: str = "127.0.0.1", port: int = 8765, lang: str = "en-US",
                 status_history: int = 200) -> None:
        self.host, self.port, self.lang = host, port, lang
        self._queue: asyncio.Queue[SttEvent] = asyncio.Queue()   # unbounded: speech must never be dropped
        self._sockets: set[web.WebSocketResponse] = set()
        self._history: deque[str] = deque(maxlen=status_history)  # replayed to pages that (re)connect
        self._runner: Optional[web.AppRunner] = None
        self._uid = 1                 # current utterance id
        self._text = ""               # transcript of the current utterance so far
        self._vad = False
        self.messages = 0

    # ---------------------------------------------------------------- server
    @property
    def url(self) -> str:
        return f"http://{self.host}:{self.port}/"

    async def start(self) -> None:
        if self._runner is not None:
            return
        app = web.Application()
        app.router.add_get("/", self._page)
        app.router.add_get("/ws", self._ws)
        self._runner = web.AppRunner(app, access_log=None)
        await self._runner.setup()
        site = web.TCPSite(self._runner, self.host, self.port)
        await site.start()
        self.port = self._runner.addresses[0][1]          # resolves port=0 to the bound port

    async def close(self) -> None:
        for ws in list(self._sockets):
            await ws.close()
        if self._runner is not None:
            await self._runner.cleanup()
            self._runner = None

    async def _page(self, request: web.Request) -> web.Response:
        return web.Response(text=PAGE.replace("__LANG__", json.dumps(self.lang)), content_type="text/html")

    async def _ws(self, request: web.Request) -> web.WebSocketResponse:
        ws = web.WebSocketResponse(heartbeat=20)
        await ws.prepare(request)
        self._sockets.add(ws)
        try:
            for line in self._history:
                await ws.send_json({"type": "status", "line": line})
            async for msg in ws:
                if msg.type != WSMsgType.TEXT:
                    continue
                try:
                    self._handle(json.loads(msg.data))
                except (ValueError, TypeError, KeyError, AttributeError) as e:
                    await ws.send_json({"type": "status", "line": f"bad message: {e!r}"})
        finally:
            self._sockets.discard(ws)
        return ws

    # ------------------------------------------------------------ protocol
    def _handle(self, m: dict) -> None:
        """Translate one page message into SttEvents (on the event-loop thread)."""
        t = now()
        self.messages += 1
        kind = m.get("type")
        if kind == "vad":
            on = bool(m["on"])
            if on != self._vad:
                self._vad = on
                self._queue.put_nowait(SttEvent(self._uid, self._text, False, t, None, vad=on))
            return
        if kind not in ("partial", "final"):
            return
        text = " ".join(str(m.get("text", "")).split())
        # age of the last voiced audio -> when the last word ended, on our clock
        since = m.get("since_voice_ms")
        speech_end_t = t - float(since) / 1000 if since is not None else t
        final = kind == "final"
        if not text:
            if final and self._text:          # empty final closes the utterance with what we have
                text = self._text
            else:
                return
        if not final and text == self._text:
            return                             # recogniser repeats itself; nothing new
        first = not self._text
        self._text = text
        self._queue.put_nowait(SttEvent(self._uid, text, final, t, speech_end_t))
        if first and not final and not self._vad:
            # The recogniser lagged past the end of speech: VAD already went off
            # while this utterance had no words, so the tracker ignored it.
            # Repeat it now, or the commit gate would wait for the final.
            self._queue.put_nowait(SttEvent(self._uid, text, False, t, speech_end_t, vad=False))
        if final:
            self._uid += 1
            self._text = ""

    # --------------------------------------------------------------- API
    async def events(self) -> AsyncIterator[SttEvent]:
        await self.start()
        while True:
            yield await self._queue.get()

    async def status(self, line: str) -> None:
        """Push one line to the status log of every connected page."""
        self._history.append(line)
        dead = []
        for ws in list(self._sockets):
            try:
                await ws.send_json({"type": "status", "line": line})
            except (ConnectionError, RuntimeError):
                dead.append(ws)
        for ws in dead:
            self._sockets.discard(ws)


PAGE = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><title>rtcua - live speech</title>
<meta name="viewport" content="width=device-width,initial-scale=1">
<style>
  :root { color-scheme: light dark; --fg:#1f2328; --mute:#6e7781; --bg:#fff; --panel:#f6f8fa; --line:#d0d7de; --acc:#0969da; }
  @media (prefers-color-scheme: dark) { :root { --fg:#e6edf3; --mute:#8d96a0; --bg:#0d1117; --panel:#161b22; --line:#30363d; --acc:#4493f8; } }
  * { box-sizing: border-box; }
  body { margin: 0; font: 15px/1.45 system-ui, -apple-system, Segoe UI, sans-serif; color: var(--fg); background: var(--bg); }
  main { max-width: 880px; margin: 0 auto; padding: 20px; display: grid; gap: 14px; }
  header { display: flex; align-items: center; gap: 12px; flex-wrap: wrap; }
  h1 { font-size: 17px; margin: 0 auto 0 0; }
  button { font: inherit; padding: 7px 14px; border-radius: 6px; border: 1px solid var(--line); background: var(--panel); color: var(--fg); cursor: pointer; }
  button.on { background: var(--acc); border-color: var(--acc); color: #fff; }
  .pill { display: inline-flex; align-items: center; gap: 6px; color: var(--mute); font-size: 13px; }
  .dot { width: 10px; height: 10px; border-radius: 50%; background: var(--line); }
  .dot.on { background: #2da44e; box-shadow: 0 0 0 3px #2da44e33; }
  .meter { width: 90px; height: 6px; border-radius: 3px; background: var(--panel); border: 1px solid var(--line); overflow: hidden; }
  .meter > i { display: block; height: 100%; width: 0; background: var(--acc); }
  section { border: 1px solid var(--line); border-radius: 8px; background: var(--panel); }
  section > h2 { margin: 0; padding: 8px 12px; font-size: 12px; text-transform: uppercase; letter-spacing: .04em; color: var(--mute); border-bottom: 1px solid var(--line); }
  #transcript { padding: 10px 12px; min-height: 84px; max-height: 220px; overflow: auto; font-size: 18px; }
  #transcript .final { display: block; }
  #transcript .interim { color: var(--mute); }
  #typed { width: 100%; font: inherit; font-size: 17px; padding: 9px 12px; border: 1px solid var(--line); border-radius: 8px; background: var(--bg); color: var(--fg); }
  #log { margin: 0; padding: 10px 12px; height: 300px; overflow: auto; font: 12.5px/1.5 ui-monospace, SFMono-Regular, Menlo, monospace; white-space: pre-wrap; }
  .hint { color: var(--mute); font-size: 13px; margin: 0; }
</style></head>
<body><main>
  <header>
    <h1>rtcua live</h1>
    <span class="pill"><span id="conn" class="dot"></span><span id="connText">connecting</span></span>
    <span class="pill"><span id="vad" class="dot"></span>voice <span class="meter"><i id="level"></i></span></span>
    <button id="mic">Start microphone</button>
  </header>
  <p class="hint" id="hint">Speak a command (Chrome, Edge or Safari), or type one below and press Enter.</p>
  <section><h2>Transcript</h2><div id="transcript"></div></section>
  <input id="typed" placeholder="Type a command, e.g. click the submit button (Enter to send)" autocomplete="off">
  <section><h2>Agent</h2><pre id="log"></pre></section>
</main>
<script>
(() => {
  'use strict';
  const LANG = __LANG__;
  const $ = id => document.getElementById(id);
  const logEl = $('log'), trEl = $('transcript');

  // ------------------------------------------------------------ socket
  let ws = null, queue = [];
  function connect() {
    ws = new WebSocket((location.protocol === 'https:' ? 'wss://' : 'ws://') + location.host + '/ws');
    ws.onopen = () => { $('conn').classList.add('on'); $('connText').textContent = 'connected'; queue.splice(0).forEach(m => ws.send(m)); };
    ws.onclose = () => { $('conn').classList.remove('on'); $('connText').textContent = 'reconnecting'; setTimeout(connect, 1000); };
    ws.onmessage = ev => {
      const m = JSON.parse(ev.data);
      if (m.type === 'status') {
        const stick = logEl.scrollTop + logEl.clientHeight >= logEl.scrollHeight - 4;
        logEl.textContent += m.line + '\n';
        if (logEl.textContent.length > 60000) logEl.textContent = logEl.textContent.slice(-40000);
        if (stick) logEl.scrollTop = logEl.scrollHeight;
      }
    };
  }
  function send(obj) {
    const s = JSON.stringify(obj);
    if (ws && ws.readyState === 1) ws.send(s); else queue.push(s);
  }
  connect();

  // ------------------------------------------------------- transcript UI
  let interimSpan = null;
  function showInterim(text) {
    if (!interimSpan) { interimSpan = document.createElement('span'); interimSpan.className = 'interim'; trEl.append(interimSpan); }
    interimSpan.textContent = text;
    trEl.scrollTop = trEl.scrollHeight;
  }
  function showFinal(text) {
    if (interimSpan) { interimSpan.remove(); interimSpan = null; }
    const d = document.createElement('span'); d.className = 'final'; d.textContent = text; trEl.append(d);
    trEl.scrollTop = trEl.scrollHeight;
  }

  // ------------------------------------------------------------- VAD
  // Two sources: the energy VAD below (fast) and the recogniser's
  // onspeechstart/onspeechend (slow, used alone only if there is no mic stream).
  let vadOn = false, energyRunning = false, lastVoice = 0;
  function setVad(on) {
    if (on === vadOn) return;
    vadOn = on; $('vad').classList.toggle('on', on);
    send({ type: 'vad', on });
  }
  function sinceVoice() { return lastVoice ? Math.max(0, Math.round(performance.now() - lastVoice)) : 0; }

  const FRAME_MS = 30, ONSET_FRAMES = 2, HANGOVER_MS = 150;
  let noiseDb = -60, voicedRun = 0;
  function onEnergyFrame(rms) {
    const db = 20 * Math.log10(rms + 1e-9);
    // adaptive noise floor: falls fast, rises slowly (so speech does not drag it up)
    noiseDb = db < noiseDb ? noiseDb + (db - noiseDb) * 0.3 : noiseDb + (db - noiseDb) * 0.01;
    const voiced = db > Math.max(noiseDb + 12, -55);
    $('level').style.width = Math.max(0, Math.min(100, (db + 70) * 1.6)) + '%';
    const t = performance.now();
    if (voiced) {
      voicedRun++; lastVoice = t;
      if (voicedRun >= ONSET_FRAMES) setVad(true);
    } else {
      voicedRun = 0;
      if (vadOn && t - lastVoice >= HANGOVER_MS) setVad(false);
    }
  }

  const WORKLET = `
    class Rms extends AudioWorkletProcessor {
      constructor(o) { super(); this.n = Math.round(sampleRate * o.processorOptions.frameMs / 1000); this.acc = 0; this.k = 0; }
      process(inputs) {
        const ch = inputs[0] && inputs[0][0];
        if (ch) for (let i = 0; i < ch.length; i++) {
          this.acc += ch[i] * ch[i];
          if (++this.k >= this.n) { this.port.postMessage(Math.sqrt(this.acc / this.k)); this.acc = 0; this.k = 0; }
        }
        return true;
      }
    }
    registerProcessor('rms', Rms);`;

  let audioCtx = null, stream = null;
  async function startEnergyVad() {
    stream = await navigator.mediaDevices.getUserMedia({ audio: { echoCancellation: true, noiseSuppression: true } });
    audioCtx = new AudioContext();
    const url = URL.createObjectURL(new Blob([WORKLET], { type: 'application/javascript' }));
    await audioCtx.audioWorklet.addModule(url);
    const node = new AudioWorkletNode(audioCtx, 'rms', { processorOptions: { frameMs: FRAME_MS } });
    node.port.onmessage = e => onEnergyFrame(e.data);
    audioCtx.createMediaStreamSource(stream).connect(node);   // not connected to the speakers
    energyRunning = true;
  }
  function stopEnergyVad() {
    energyRunning = false;
    if (stream) stream.getTracks().forEach(t => t.stop());
    if (audioCtx) audioCtx.close();
    stream = audioCtx = null;
    setVad(false);
  }

  // --------------------------------------------------- speech recognition
  const SR = window.SpeechRecognition || window.webkitSpeechRecognition;
  let rec = null, listening = false;
  function startRecognition() {
    rec = new SR();
    rec.lang = LANG; rec.continuous = true; rec.interimResults = true; rec.maxAlternatives = 1;
    rec.onresult = e => {
      let interim = '';
      for (let i = e.resultIndex; i < e.results.length; i++) {
        const r = e.results[i], text = r[0].transcript.trim();
        if (r.isFinal) { if (text) { send({ type: 'final', text, since_voice_ms: sinceVoice() }); showFinal(text); } }
        else interim += ' ' + text;
      }
      interim = interim.trim();
      if (interim) { send({ type: 'partial', text: interim, since_voice_ms: sinceVoice() }); showInterim(interim); }
    };
    rec.onspeechstart = () => setVad(true);
    rec.onspeechend = () => { if (!energyRunning) setVad(false); };
    rec.onerror = e => { if (e.error !== 'no-speech' && e.error !== 'aborted') $('hint').textContent = 'Speech recognition error: ' + e.error; };
    rec.onend = () => { if (listening) { try { rec.start(); } catch (_) { setTimeout(startRecognition, 250); } } };  // Chrome stops after silence
    rec.start();
  }
  $('mic').onclick = async () => {
    if (listening) {
      listening = false; $('mic').classList.remove('on'); $('mic').textContent = 'Start microphone';
      if (rec) rec.abort(); stopEnergyVad();
      return;
    }
    if (!SR) { $('hint').textContent = 'This browser has no Web Speech API (use Chrome, Edge or Safari) - typing still works.'; return; }
    listening = true; $('mic').classList.add('on'); $('mic').textContent = 'Stop microphone';
    try { await startEnergyVad(); } catch (err) { $('hint').textContent = 'No energy VAD (' + err.message + '); using the recogniser\'s speech events.'; }
    startRecognition();
  };

  // ---------------------------------------------------------- typed input
  // Behaves like a recogniser: a partial per completed word, final on Enter.
  const typed = $('typed');
  let sentWords = 0, typingTimer = null;
  typed.addEventListener('input', () => {
    lastVoice = performance.now();
    if (!vadOn) setVad(true);
    clearTimeout(typingTimer);
    typingTimer = setTimeout(() => setVad(false), 1000);   // a typing pause counts as a speech pause
    const v = typed.value;
    const done = v.split(/\s+/).filter(Boolean);
    if (!/\s$/.test(v)) done.pop();                        // last word still being typed
    if (done.length !== sentWords) {
      sentWords = done.length;
      if (done.length) { send({ type: 'partial', text: done.join(' '), since_voice_ms: 0 }); showInterim(done.join(' ')); }
    }
  });
  typed.addEventListener('keydown', e => {
    if (e.key !== 'Enter') return;
    const text = typed.value.trim();
    if (!text) return;
    clearTimeout(typingTimer);
    setVad(false);                                         // like speech: the pause comes before the endpoint
    send({ type: 'final', text, since_voice_ms: sinceVoice() });
    showFinal(text);
    typed.value = ''; sentWords = 0;
  });
})();
</script>
</body></html>
"""
