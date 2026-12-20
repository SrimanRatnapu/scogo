"""Gemini via its OpenAI-compatible streaming endpoint.

Latency choices (none of them change the model):
* one persistent HTTP/2 connection, opened and warmed before the first request
  and kept alive with cheap pings, so no request ever pays DNS + TCP + TLS;
* server-sent-event streaming, so the first action can execute while the rest
  of the answer is still being generated;
* minimal thinking budget (`reasoning_effort`), terse output format;
* static system prompt first so the provider's implicit prefix cache can hit.

Auth: the key is sent as `Authorization: Bearer <key>`.  In the cloud sandbox
the egress proxy injects it; locally set GEMINI_API_KEY.
"""
from __future__ import annotations

import asyncio
import base64
import json
import os
import re
from typing import AsyncIterator, Optional

import httpx

from ..protocol import BASELINE_SYSTEM_PROMPT, SYSTEM_PROMPT
from ..types import now
from .base import InferRequest, StreamResult, build_user_text, image_tokens

BASE = "https://generativelanguage.googleapis.com/v1beta/openai"


def _retry_after(r: httpx.Response, body: bytes) -> Optional[float]:
    """Server-requested back-off: Retry-After header or google.rpc.RetryInfo."""
    if r.headers.get("retry-after", "").replace(".", "", 1).isdigit():
        return float(r.headers["retry-after"])
    m = re.search(rb'"retryDelay":\s*"([0-9.]+)s"', body)
    if m:
        return float(m.group(1))
    return 2.0 if r.status_code in (429, 503) else None


class GeminiBackend:
    def __init__(self, model: str = "gemini-3.5-flash-lite", reasoning_effort: Optional[str] = "none",
                 persistent: bool = True, keepalive_s: float = 15.0, temperature: float = 0.0,
                 max_tokens: int = 120) -> None:
        self.name = f"gemini:{model}"
        self.model = model
        self.reasoning_effort = reasoning_effort
        self.persistent = persistent
        self.keepalive_s = keepalive_s
        self.temperature = temperature
        self.max_tokens = max_tokens
        key = os.environ.get("GEMINI_API_KEY") or "proxy-injected"
        self.headers = {"Authorization": f"Bearer {key}"}
        self._client: Optional[httpx.AsyncClient] = None
        self._ka_task: Optional[asyncio.Task] = None

    def _new_client(self) -> httpx.AsyncClient:
        return httpx.AsyncClient(http2=True, timeout=httpx.Timeout(30.0, connect=10.0),
                                 headers=self.headers,
                                 limits=httpx.Limits(max_keepalive_connections=4, keepalive_expiry=120))

    async def warm(self) -> None:
        if not self.persistent:
            return
        self._client = self._new_client()
        await self._client.get(f"{BASE}/models")          # TLS + HTTP/2 handshake now, not later
        self._ka_task = asyncio.create_task(self._keepalive())

    async def _keepalive(self) -> None:
        while True:
            await asyncio.sleep(self.keepalive_s)
            try:
                await self._client.get(f"{BASE}/models")   # type: ignore[union-attr]
            except Exception:
                pass

    def _body(self, req: InferRequest) -> dict:
        b64 = base64.b64encode(req.image_jpeg).decode()
        system = req.system_prompt or (BASELINE_SYSTEM_PROMPT if req.verbose else SYSTEM_PROMPT)
        user_text = build_user_text(req)
        if req.verbose:
            user_text = f"User request: \"{req.transcript}\"\nPrevious actions:\n" + ("\n".join(req.history) or "(none)")
        body = {
            "model": self.model,
            "stream": True,
            "stream_options": {"include_usage": True},
            "temperature": self.temperature,
            "max_tokens": self.max_tokens if not req.verbose else 400,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": [
                    {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}},
                    {"type": "text", "text": user_text},
                ]},
            ],
        }
        if self.reasoning_effort:
            body["reasoning_effort"] = self.reasoning_effort
        return body

    async def stream(self, req: InferRequest, result: StreamResult) -> AsyncIterator[str]:
        result.t_start = now()
        result.usage.image_tokens = image_tokens(req.image_w, req.image_h)
        client = self._client if self.persistent and self._client else self._new_client()
        own = client is not self._client
        try:
            async with client.stream("POST", f"{BASE}/chat/completions", json=self._body(req)) as r:
                if r.status_code != 200:
                    body = await r.aread()
                    result.error = f"HTTP {r.status_code}: {body[:300]!r}"
                    result.retry_after_s = _retry_after(r, body)
                    return
                async for line in r.aiter_lines():
                    if not line.startswith("data: "):
                        continue
                    data = line[6:]
                    if data == "[DONE]":
                        break
                    d = json.loads(data)
                    if d.get("usage"):
                        u = d["usage"]
                        result.usage.input_tokens = u.get("prompt_tokens", 0)
                        result.usage.output_tokens = u.get("completion_tokens", 0)
                        result.usage.cached_tokens = (u.get("prompt_tokens_details") or {}).get("cached_tokens", 0) or 0
                    for ch in d.get("choices", []):
                        delta = (ch.get("delta") or {}).get("content") or ""
                        if delta:
                            if result.t_first_token is None:
                                result.t_first_token = now()
                            result.text += delta
                            yield delta
        except (asyncio.CancelledError, GeneratorExit):
            result.usage.cancelled = True
            raise
        finally:
            result.t_end = now()
            if own:
                await client.aclose()

    async def close(self) -> None:
        if self._ka_task:
            self._ka_task.cancel()
        if self._client:
            await self._client.aclose()
