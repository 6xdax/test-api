from __future__ import annotations

import asyncio
from typing import Callable

import aiohttp

from .benchmark import run_single_request
from .constants import REQUEST_TIMEOUT_SECONDS
from .models import RequestMetrics


async def run_chat_stream(
    base_url: str,
    api_key: str,
    model: str,
    prompt: str,
    stream_callback: Callable[[str], None] | None = None,
) -> RequestMetrics:
    timeout = aiohttp.ClientTimeout(total=REQUEST_TIMEOUT_SECONDS, sock_read=REQUEST_TIMEOUT_SECONDS)
    connector = aiohttp.TCPConnector(limit=0, ttl_dns_cache=300)

    async with aiohttp.ClientSession(timeout=timeout, connector=connector) as session:
        semaphore = asyncio.Semaphore(1)
        return await run_single_request(
            session=session,
            semaphore=semaphore,
            base_url=base_url,
            api_key=api_key,
            model=model,
            prompt=prompt,
            concurrent=1,
            request_index=1,
            scenario="chat",
            stream_callback=stream_callback,
        )