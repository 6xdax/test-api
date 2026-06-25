from __future__ import annotations

import asyncio
import json
import time
from typing import Any

import aiohttp

from .constants import REQUEST_TIMEOUT_SECONDS


def _normalize_base_url(base_url: str) -> str:
    value = base_url.strip().rstrip("/")
    if not value:
        raise ValueError("Base URL 不能为空")
    return value


def _build_headers(api_key: str) -> dict[str, str]:
    if not api_key.strip():
        raise ValueError("API Key 不能为空")
    return {
        "Authorization": f"Bearer {api_key.strip()}",
        "Content-Type": "application/json",
    }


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


async def create_video_task(
    base_url: str,
    api_key: str,
    payload: dict[str, Any],
) -> dict[str, Any]:
    timeout = aiohttp.ClientTimeout(total=REQUEST_TIMEOUT_SECONDS, sock_read=REQUEST_TIMEOUT_SECONDS)
    async with aiohttp.ClientSession(timeout=timeout) as session:
        async with session.post(
            f"{_normalize_base_url(base_url)}/v1/video/generations",
            headers=_build_headers(api_key),
            json=payload,
        ) as response:
            text = await response.text()
            if response.status >= 400:
                raise RuntimeError(f"创建视频任务失败: HTTP {response.status} - {text[:500]}")
            try:
                return json.loads(text)
            except json.JSONDecodeError:
                raise RuntimeError(f"创建任务接口返回非 JSON: {text[:500]}")


async def create_video_tasks_concurrently(
    base_url: str,
    api_key: str,
    payload: dict[str, Any],
    concurrent: int,
) -> list[dict[str, Any]]:
    if concurrent < 1:
        raise ValueError("并发数必须大于 0")

    timeout = aiohttp.ClientTimeout(total=REQUEST_TIMEOUT_SECONDS, sock_read=REQUEST_TIMEOUT_SECONDS)
    normalized_base_url = _normalize_base_url(base_url)
    headers = _build_headers(api_key)

    async def create_one(index: int, session: aiohttp.ClientSession) -> dict[str, Any]:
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
                "method": "POST",
                "url": f"{normalized_base_url}/v1/video/generations",
                "headers": headers,
                "payload": payload,
            },
        }
        try:
            async with session.post(
                f"{normalized_base_url}/v1/video/generations",
                headers=headers,
                json=dict(payload),
            ) as response:
                text = await response.text()
                row["create_elapsed"] = round(time.perf_counter() - started_at, 3)
                if response.status >= 400:
                    row["create_status"] = "FAILED"
                    row["error"] = f"HTTP {response.status} - {text[:500]}"
                    return row
                try:
                    created = json.loads(text)
                except json.JSONDecodeError:
                    row["create_status"] = "FAILED"
                    row["error"] = f"创建任务接口返回非 JSON: {text[:500]}"
                    return row
                row["create_response"] = created
                row["task_id"] = parse_task_id(created)
                row["create_status"] = "CREATED"
                row["status"] = "SUBMITTED"
                row["progress"] = "0%"
                if not row["task_id"]:
                    row["error"] = "未解析到 task_id"
                return row
        except Exception as exc:
            row["create_elapsed"] = round(time.perf_counter() - started_at, 3)
            row["create_status"] = "FAILED"
            row["error"] = str(exc)
            return row

    async with aiohttp.ClientSession(timeout=timeout) as session:
        return await asyncio.gather(*(create_one(index, session) for index in range(1, concurrent + 1)))


async def query_video_task(base_url: str, api_key: str, task_id: str) -> dict[str, Any]:
    if not task_id.strip():
        raise ValueError("task_id 不能为空")
    timeout = aiohttp.ClientTimeout(total=REQUEST_TIMEOUT_SECONDS, sock_read=REQUEST_TIMEOUT_SECONDS)
    async with aiohttp.ClientSession(timeout=timeout) as session:
        async with session.get(
            f"{_normalize_base_url(base_url)}/v1/video/generations/{task_id.strip()}",
            headers=_build_headers(api_key),
        ) as response:
            text = await response.text()
            if response.status >= 400:
                raise RuntimeError(f"查询视频任务失败: HTTP {response.status} - {text[:500]}")
            try:
                return json.loads(text)
            except json.JSONDecodeError:
                raise RuntimeError(f"查询任务接口返回非 JSON: {text[:500]}")


async def query_video_tasks_concurrently(
    base_url: str,
    api_key: str,
    task_ids: list[str],
) -> dict[str, dict[str, Any]]:
    timeout = aiohttp.ClientTimeout(total=REQUEST_TIMEOUT_SECONDS, sock_read=REQUEST_TIMEOUT_SECONDS)
    normalized_base_url = _normalize_base_url(base_url)
    headers = _build_headers(api_key)

    async def query_one(task_id: str, session: aiohttp.ClientSession) -> tuple[str, dict[str, Any]]:
        request_info = {
            "method": "GET",
            "url": f"{normalized_base_url}/v1/video/generations/{task_id.strip()}",
            "headers": headers,
            "payload": None,
        }
        if not task_id.strip():
            return task_id, {"error": "task_id 不能为空", "_request": request_info}
        started_at = time.perf_counter()
        try:
            async with session.get(
                str(request_info["url"]),
                headers=headers,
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
                    payload = json.loads(text)
                except json.JSONDecodeError:
                    return task_id, {
                        "error": f"查询任务接口返回非 JSON: {text[:500]}",
                        "poll_elapsed": elapsed,
                        "_request": request_info,
                    }
                payload["_poll_elapsed"] = elapsed
                payload["_request"] = request_info
                return task_id, payload
        except Exception as exc:
            return task_id, {
                "error": str(exc),
                "poll_elapsed": round(time.perf_counter() - started_at, 3),
                "_request": request_info,
            }

    async with aiohttp.ClientSession(timeout=timeout) as session:
        pairs = await asyncio.gather(*(query_one(task_id, session) for task_id in task_ids))
    return dict(pairs)


def parse_task_id(payload: dict[str, Any]) -> str:
    data = payload.get("data")
    if isinstance(data, dict):
        task_id = data.get("task_id")
        if isinstance(task_id, str):
            return task_id
    task_id = payload.get("task_id")
    return task_id if isinstance(task_id, str) else ""


def parse_task_info(payload: dict[str, Any]) -> dict[str, str]:
    data = payload.get("data") if isinstance(payload.get("data"), dict) else {}
    task_id = data.get("task_id") if isinstance(data.get("task_id"), str) else ""
    status = data.get("status") if isinstance(data.get("status"), str) else ""
    progress = data.get("progress") if isinstance(data.get("progress"), str) else ""
    result_url = data.get("result_url") if isinstance(data.get("result_url"), str) else ""
    return {
        "task_id": task_id,
        "status": status,
        "progress": progress,
        "result_url": result_url,
    }
