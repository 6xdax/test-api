from __future__ import annotations

import base64
import json
from pathlib import Path
from typing import Any

import aiohttp

from .constants import REQUEST_TIMEOUT_SECONDS


def _normalize_base_url(base_url: str) -> str:
    normalized = base_url.strip().rstrip("/")
    if not normalized:
        raise ValueError("Base URL 不能为空")
    return normalized


def _build_auth_headers(api_key: str) -> dict[str, str]:
    if not api_key.strip():
        raise ValueError("API Key 不能为空")
    return {"Authorization": f"Bearer {api_key.strip()}"}


async def _post_json(
    base_url: str,
    api_key: str,
    endpoint: str,
    payload: dict[str, Any],
) -> dict[str, Any]:
    timeout = aiohttp.ClientTimeout(total=REQUEST_TIMEOUT_SECONDS, sock_read=REQUEST_TIMEOUT_SECONDS)
    headers = _build_auth_headers(api_key)
    headers["Content-Type"] = "application/json"
    async with aiohttp.ClientSession(timeout=timeout) as session:
        async with session.post(f"{_normalize_base_url(base_url)}{endpoint}", headers=headers, json=payload) as response:
            text = await response.text()
            if response.status >= 400:
                raise RuntimeError(f"请求失败: HTTP {response.status} - {text[:500]}")
            try:
                return json.loads(text)
            except json.JSONDecodeError:
                raise RuntimeError(f"响应不是合法 JSON: {text[:500]}")


async def generate_image(
    base_url: str,
    api_key: str,
    model: str,
    prompt: str,
    n: int = 1,
    size: str = "1024x1024",
    quality: str | None = None,
    background: str | None = None,
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "model": model,
        "prompt": prompt,
        "n": n,
        "size": size,
    }
    if quality:
        payload["quality"] = quality
    if background:
        payload["background"] = background
    return await _post_json(base_url, api_key, "/v1/images/generations", payload)


async def edit_images(
    base_url: str,
    api_key: str,
    model: str,
    prompt: str,
    image_paths: list[str],
    n: int = 1,
    size: str = "1024x1024",
) -> dict[str, Any]:
    if not image_paths:
        raise ValueError("至少需要上传一张图片")

    timeout = aiohttp.ClientTimeout(total=REQUEST_TIMEOUT_SECONDS, sock_read=REQUEST_TIMEOUT_SECONDS)
    headers = _build_auth_headers(api_key)
    form = aiohttp.FormData()
    form.add_field("model", model)
    form.add_field("prompt", prompt)
    form.add_field("n", str(n))
    form.add_field("size", size)

    opened_files: list[Any] = []
    try:
        for index, image_path in enumerate(image_paths):
            path = Path(image_path).expanduser().resolve()
            if not path.exists() or not path.is_file():
                raise ValueError(f"图片不存在: {image_path}")
            file_obj = path.open("rb")
            opened_files.append(file_obj)
            field_name = "image" if len(image_paths) == 1 else "image[]"
            content_type = "image/png"
            lower_name = path.name.lower()
            if lower_name.endswith(".jpg") or lower_name.endswith(".jpeg"):
                content_type = "image/jpeg"
            elif lower_name.endswith(".webp"):
                content_type = "image/webp"
            elif lower_name.endswith(".gif"):
                content_type = "image/gif"
            form.add_field(
                field_name,
                file_obj,
                filename=path.name,
                content_type=content_type,
            )

        async with aiohttp.ClientSession(timeout=timeout) as session:
            async with session.post(
                f"{_normalize_base_url(base_url)}/v1/images/edits",
                headers=headers,
                data=form,
            ) as response:
                text = await response.text()
                if response.status >= 400:
                    raise RuntimeError(f"请求失败: HTTP {response.status} - {text[:500]}")
                try:
                    return json.loads(text)
                except json.JSONDecodeError:
                    raise RuntimeError(f"响应不是合法 JSON: {text[:500]}")
    finally:
        for handle in opened_files:
            handle.close()


async def chat_generate_image(
    base_url: str,
    api_key: str,
    model: str,
    prompt: str,
    size: str = "1024x1024",
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "modalities": ["text", "image"],
        "size": size,
    }
    return await _post_json(base_url, api_key, "/v1/chat/completions", payload)


async def chat_generate_image_with_reference(
    base_url: str,
    api_key: str,
    model: str,
    prompt: str,
    image_url: str,
    detail: str = "high",
    size: str = "1024x1024",
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "model": model,
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": image_url,
                            "detail": detail,
                        },
                    },
                ],
            }
        ],
        "modalities": ["text", "image"],
        "size": size,
    }
    return await _post_json(base_url, api_key, "/v1/chat/completions", payload)


def extract_image_outputs(payload: Any) -> list[dict[str, str]]:
    outputs: list[dict[str, str]] = []

    def walk(node: Any) -> None:
        if isinstance(node, dict):
            if isinstance(node.get("url"), str) and node["url"].strip():
                outputs.append({"type": "url", "value": node["url"].strip()})
            if isinstance(node.get("b64_json"), str) and node["b64_json"].strip():
                outputs.append({"type": "b64_json", "value": node["b64_json"].strip()})
            for value in node.values():
                walk(value)
        elif isinstance(node, list):
            for item in node:
                walk(item)

    walk(payload)

    unique: list[dict[str, str]] = []
    seen: set[tuple[str, str]] = set()
    for item in outputs:
        key = (item["type"], item["value"])
        if key in seen:
            continue
        seen.add(key)
        unique.append(item)
    return unique


def decode_b64_image(raw_value: str) -> bytes:
    return base64.b64decode(raw_value)