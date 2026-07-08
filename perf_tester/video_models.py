from __future__ import annotations

import asyncio
import json
import time
from typing import Any

import aiohttp

from .constants import REQUEST_TIMEOUT_SECONDS


def _normalize_headers(headers: dict[str, Any] | None) -> dict[str, str]:
    if not headers:
        return {}
    return {str(key): str(value) for key, value in headers.items() if str(key).strip()}


async def request_video_json(
    method: str,
    url: str,
    headers: dict[str, str] | None = None,
    payload: Any | None = None,
) -> dict[str, Any]:
    normalized_method = method.strip().upper() or "POST"
    normalized_url = url.strip()
    if not normalized_url:
        raise ValueError("请求 URL 不能为空")

    timeout = aiohttp.ClientTimeout(total=REQUEST_TIMEOUT_SECONDS, sock_read=REQUEST_TIMEOUT_SECONDS)
    normalized_headers = _normalize_headers(headers)
    async with aiohttp.ClientSession(timeout=timeout) as session:
        async with session.request(
            normalized_method,
            normalized_url,
            headers=normalized_headers,
            json=payload if normalized_method not in {"GET", "DELETE"} else None,
        ) as response:
            text = await response.text()
            if response.status >= 400:
                raise RuntimeError(f"HTTP {response.status} - {text[:500]}")
            try:
                parsed = json.loads(text)
            except json.JSONDecodeError:
                parsed = {"raw_text": text}
            if isinstance(parsed, dict):
                parsed["_http_status"] = response.status
                return parsed
            return {"data": parsed, "_http_status": response.status}


async def request_video_json_concurrently(
    method: str,
    url: str,
    headers: dict[str, str] | None,
    payload: Any | None,
    concurrent: int,
) -> list[dict[str, Any]]:
    if concurrent < 1:
        raise ValueError("并发数必须大于 0")

    normalized_method = method.strip().upper() or "POST"
    normalized_url = url.strip()
    if not normalized_url:
        raise ValueError("请求 URL 不能为空")

    timeout = aiohttp.ClientTimeout(total=REQUEST_TIMEOUT_SECONDS, sock_read=REQUEST_TIMEOUT_SECONDS)
    normalized_headers = _normalize_headers(headers)

    async def request_one(index: int, session: aiohttp.ClientSession) -> dict[str, Any]:
        task_started_at = time.time()
        started_at = time.perf_counter()
        row: dict[str, Any] = {
            "request_index": index,
            "task_started_at": task_started_at,
            "task_id": "",
            "create_status": "CREATING",
            "status": "",
            "progress": "",
            "result_url": "",
            "create_elapsed": None,
            "poll_elapsed": None,
            "error": "",
            "create_response": {},
            "query_response": {},
            "create_request": {
                "method": normalized_method,
                "url": normalized_url,
                "headers": normalized_headers,
                "payload": payload,
            },
        }
        try:
            async with session.request(
                normalized_method,
                normalized_url,
                headers=normalized_headers,
                json=payload if normalized_method not in {"GET", "DELETE"} else None,
            ) as response:
                text = await response.text()
                row["create_elapsed"] = round(time.perf_counter() - started_at, 3)
                if response.status >= 400:
                    row["create_status"] = "FAILED"
                    row["error"] = f"HTTP {response.status} - {text[:500]}"
                    return row
                try:
                    parsed = json.loads(text)
                except json.JSONDecodeError:
                    parsed = {"raw_text": text}
                if isinstance(parsed, dict):
                    parsed["_http_status"] = response.status
                    row["create_response"] = parsed
                else:
                    row["create_response"] = {"data": parsed, "_http_status": response.status}
                row["create_status"] = "CREATED"
                row["status"] = "SUBMITTED"
                row["progress"] = "0%"
                return row
        except Exception as exc:
            row["create_elapsed"] = round(time.perf_counter() - started_at, 3)
            row["create_status"] = "FAILED"
            row["error"] = str(exc)
            return row

    async with aiohttp.ClientSession(timeout=timeout) as session:
        return await asyncio.gather(*(request_one(index, session) for index in range(1, concurrent + 1)))


async def query_video_json_concurrently(
    requests: list[dict[str, Any]],
) -> dict[str, dict[str, Any]]:
    timeout = aiohttp.ClientTimeout(total=REQUEST_TIMEOUT_SECONDS, sock_read=REQUEST_TIMEOUT_SECONDS)

    async def query_one(item: dict[str, Any], session: aiohttp.ClientSession) -> tuple[str, dict[str, Any]]:
        task_id = str(item.get("task_id") or "")
        method = str(item.get("method") or "GET").strip().upper()
        url = str(item.get("url") or "").strip()
        headers = item.get("headers") if isinstance(item.get("headers"), dict) else {}
        normalized_headers = _normalize_headers(headers)
        payload = item.get("payload")
        request_info = {
            "method": method,
            "url": url,
            "headers": normalized_headers,
            "payload": payload,
        }
        if not url:
            return task_id, {"error": "轮询 URL 不能为空", "_request": request_info}
        started_at = time.perf_counter()
        try:
            async with session.request(
                method,
                url,
                headers=normalized_headers,
                json=payload if method not in {"GET", "DELETE"} else None,
            ) as response:
                text = await response.text()
                elapsed = round(time.perf_counter() - started_at, 3)
                if response.status >= 400:
                    return task_id, {
                        "error": f"HTTP {response.status} - {text[:500]}",
                        "poll_elapsed": elapsed,
                        "_request": request_info,
                    }
                try:
                    parsed = json.loads(text)
                except json.JSONDecodeError:
                    parsed = {"raw_text": text}
                if isinstance(parsed, dict):
                    parsed["_http_status"] = response.status
                    parsed["_poll_elapsed"] = elapsed
                    parsed["_request"] = request_info
                    return task_id, parsed
                return task_id, {
                    "data": parsed,
                    "_http_status": response.status,
                    "_poll_elapsed": elapsed,
                    "_request": request_info,
                }
        except Exception as exc:
            return task_id, {
                "error": str(exc),
                "poll_elapsed": round(time.perf_counter() - started_at, 3),
                "_request": request_info,
            }

    async with aiohttp.ClientSession(timeout=timeout) as session:
        pairs = await asyncio.gather(*(query_one(item, session) for item in requests))
    return dict(pairs)
