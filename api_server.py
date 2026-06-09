from __future__ import annotations

import asyncio
import json
from typing import Any

import aiohttp
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, StreamingResponse
from pydantic import BaseModel, Field

from perf_tester.benchmark import build_chat_payload, iter_sse_data_lines
from perf_tester.constants import REQUEST_TIMEOUT_SECONDS


class StreamChatRequest(BaseModel):
    base_url: str = Field(..., description="OpenAI-compatible API base URL")
    api_key: str = Field(..., description="Bearer token")
    model: str = Field(..., description="Model ID")
    prompt: str = Field("", description="Used when messages is empty")
    messages: list[dict[str, Any]] | None = Field(default=None, description="OpenAI chat messages")
    temperature: float = Field(0.0, description="Sampling temperature")
    extra_payload: dict[str, Any] | None = Field(default=None, description="Additional payload fields")


app = FastAPI(title="LLM Stream Proxy", version="0.1.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health")
async def health() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/playground", response_class=HTMLResponse)
async def playground() -> str:
        return """
<!doctype html>
<html lang="zh-CN">
<head>
    <meta charset="UTF-8" />
    <meta name="viewport" content="width=device-width, initial-scale=1.0" />
    <title>LLM Stream Playground</title>
    <style>
        body { font-family: sans-serif; margin: 24px; max-width: 960px; }
        .row { margin-bottom: 10px; }
        input, textarea { width: 100%; padding: 8px; box-sizing: border-box; }
        button { padding: 8px 16px; }
        pre { white-space: pre-wrap; background: #f6f8fa; padding: 12px; border-radius: 8px; min-height: 120px; }
    </style>
</head>
<body>
    <h2>LLM Stream Playground</h2>
    <p>该页面由浏览器直接请求 <code>/proxy/chat/stream</code>，可在 DevTools Network 中看到流式响应。</p>
    <div class="row"><label>Base URL</label><input id="baseUrl" placeholder="https://your-api-host" /></div>
    <div class="row"><label>API Key</label><input id="apiKey" type="password" placeholder="sk-xxx" /></div>
    <div class="row"><label>Model</label><input id="model" placeholder="your-model" /></div>
    <div class="row"><label>Prompt</label><textarea id="prompt" rows="4">你好，请用三句话介绍你自己。</textarea></div>
    <div class="row"><button id="sendBtn">发送（流式）</button></div>
    <h3>流式输出</h3>
    <pre id="output"></pre>

    <script>
        const output = document.getElementById('output');
        const sendBtn = document.getElementById('sendBtn');

        sendBtn.addEventListener('click', async () => {
            output.textContent = '';
            const payload = {
                base_url: document.getElementById('baseUrl').value.trim(),
                api_key: document.getElementById('apiKey').value.trim(),
                model: document.getElementById('model').value.trim(),
                prompt: document.getElementById('prompt').value,
            };

            const resp = await fetch('/proxy/chat/stream', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify(payload),
            });

            if (!resp.ok || !resp.body) {
                output.textContent = `request failed: HTTP ${resp.status}`;
                return;
            }

            const decoder = new TextDecoder();
            const reader = resp.body.getReader();
            let buffer = '';

            while (true) {
                const { value, done } = await reader.read();
                if (done) break;
                buffer += decoder.decode(value, { stream: true });

                const events = buffer.split('\n\n');
                buffer = events.pop() || '';

                for (const eventChunk of events) {
                    const line = eventChunk.split('\n').find(l => l.startsWith('data:'));
                    if (!line) continue;
                    const data = line.slice(5).trim();
                    if (data === '[DONE]') {
                        output.textContent += '\n\n[DONE]';
                        continue;
                    }
                    try {
                        const obj = JSON.parse(data);
                        const delta = obj?.choices?.[0]?.delta?.content;
                        if (typeof delta === 'string') {
                            output.textContent += delta;
                        }
                    } catch (_err) {
                        // Ignore malformed chunks.
                    }
                }
            }
        });
    </script>
</body>
</html>
"""


@app.post("/proxy/chat/stream")
async def proxy_chat_stream(request: StreamChatRequest) -> StreamingResponse:
    base_url = request.base_url.strip().rstrip("/")
    api_key = request.api_key.strip()
    if not base_url:
        async def invalid_base_url():
            yield "event: error\ndata: {\"error\":\"base_url is required\"}\n\n"
        return StreamingResponse(invalid_base_url(), media_type="text/event-stream")
    if not api_key:
        async def invalid_api_key():
            yield "event: error\ndata: {\"error\":\"api_key is required\"}\n\n"
        return StreamingResponse(invalid_api_key(), media_type="text/event-stream")

    if request.messages:
        messages = request.messages
    else:
        messages = [{"role": "user", "content": request.prompt}]

    payload: dict[str, Any] = build_chat_payload(
        model=request.model,
        prompt=request.prompt,
        temperature=request.temperature,
        include_reasoning_controls=True,
        messages=messages,
    )
    if request.extra_payload:
        payload.update(request.extra_payload)

    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }
    timeout = aiohttp.ClientTimeout(total=REQUEST_TIMEOUT_SECONDS, sock_read=REQUEST_TIMEOUT_SECONDS)

    async def event_generator():
        try:
            async with aiohttp.ClientSession(timeout=timeout) as session:
                async with session.post(f"{base_url}/v1/chat/completions", headers=headers, json=payload) as response:
                    if response.status >= 400:
                        error_text = await response.text()
                        error_payload = {
                            "status": response.status,
                            "error": error_text[:1000],
                        }
                        yield f"event: error\ndata: {json.dumps(error_payload, ensure_ascii=False)}\n\n"
                        return

                    async for line in iter_sse_data_lines(response):
                        stripped = line.strip()
                        if not stripped or not stripped.startswith("data:"):
                            continue
                        data = stripped[5:].strip()
                        if data == "[DONE]":
                            yield "data: [DONE]\n\n"
                            return

                        try:
                            parsed = json.loads(data)
                            yield f"data: {json.dumps(parsed, ensure_ascii=False)}\n\n"
                        except json.JSONDecodeError:
                            continue
        except asyncio.TimeoutError:
            yield "event: error\ndata: {\"error\":\"upstream timeout\"}\n\n"
        except aiohttp.ClientError as exc:
            yield f"event: error\ndata: {json.dumps({'error': str(exc)}, ensure_ascii=False)}\n\n"
        except Exception as exc:  # pragma: no cover
            yield f"event: error\ndata: {json.dumps({'error': str(exc)}, ensure_ascii=False)}\n\n"

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )