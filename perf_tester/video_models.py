from __future__ import annotations

import json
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