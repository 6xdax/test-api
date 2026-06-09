from __future__ import annotations

import asyncio
import json
import re
import time
from typing import Any, Callable

import aiohttp

from .constants import REQUEST_TIMEOUT_SECONDS
from .metrics import finalize_metrics
from .models import RequestMetrics
from .storage import utc_now_iso


def build_reasoning_controls(model: str) -> dict[str, Any]:
    model_lower = model.lower()
    controls: dict[str, Any] = {}

    # OpenAI reasoning-style models: request minimal reasoning effort.
    if any(tag in model_lower for tag in ["gpt", "o1", "o3", "o4"]):
        controls["reasoning_effort"] = "minimal"

    # Qwen/QwQ family commonly supports turning off thinking explicitly.
    if any(tag in model_lower for tag in ["qwen", "qwq"]):
        controls["enable_thinking"] = False

    # Claude family: some gateways expose structured thinking controls.
    if "claude" in model_lower:
        controls["thinking"] = {"type": "disabled"}

    # Gemini family: many gateways support budget style controls.
    if "gemini" in model_lower:
        controls["thinking_budget"] = 0

    # DeepSeek reasoning endpoints often map to reasoning flags.
    if "deepseek" in model_lower or "reasoner" in model_lower:
        controls.setdefault("reasoning_effort", "minimal")
        controls.setdefault("enable_thinking", False)

    return controls


def build_chat_payload(
    model: str,
    prompt: str,
    temperature: float = 0.0,
    include_reasoning_controls: bool = True,
    messages: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    final_messages = messages if messages is not None else [{"role": "user", "content": prompt}]
    payload: dict[str, Any] = {
        "model": model,
        "messages": final_messages,
        "stream": True,
        "stream_options": {"include_usage": True},
        "temperature": temperature,
    }
    if include_reasoning_controls:
        payload.update(build_reasoning_controls(model))
    return payload


def should_retry_without_reasoning_controls(error_text: str) -> bool:
    lower = error_text.lower()
    patterns = [
        r"unknown.*(reason|think)",
        r"unsupported.*(reason|think)",
        r"invalid.*(reason|think)",
        r"unrecognized.*(reason|think)",
        r"extra fields?.*(reason|think)",
    ]
    return any(re.search(pattern, lower) for pattern in patterns)


async def fetch_models(base_url: str, api_key: str) -> list[str]:
    catalog = await fetch_models_catalog(base_url, api_key)
    return catalog["all"]


def _extract_lower_tokens(value: Any) -> set[str]:
    tokens: set[str] = set()
    if isinstance(value, str):
        for raw in re.split(r"[,|/;\s]+", value.lower()):
            item = raw.strip()
            if item:
                tokens.add(item)
    elif isinstance(value, list):
        for item in value:
            if isinstance(item, str):
                token = item.strip().lower()
                if token:
                    tokens.add(token)
    return tokens


def _classify_model_item(item: dict[str, Any]) -> set[str]:
    categories: set[str] = set()
    tags = _extract_lower_tokens(item.get("tags"))
    endpoint_types = _extract_lower_tokens(item.get("supported_endpoint_types"))

    is_image = "image" in tags or "image-generation" in endpoint_types
    is_video = "video" in tags or "video-generation" in endpoint_types or "video-fetch" in endpoint_types
    is_text_tag = "text" in tags
    is_openai_endpoint = "openai" in endpoint_types

    if is_image:
        categories.add("image")

    if is_video:
        categories.add("video")

    # tags 优先于 endpoint 类型：已明确是图像/视频时，不再因为 openai endpoint 被归入 text。
    if is_text_tag or (is_openai_endpoint and not is_image and not is_video):
        categories.add("text")

    # 回退：部分网关仅通过 endpoint 类型暴露 chat/completions 能力。
    if not categories and any(token in endpoint_types for token in ["chat", "chat-completions", "completions"]):
        categories.add("text")

    if not categories:
        categories.add("unknown")

    return categories


async def fetch_models_catalog(base_url: str, api_key: str) -> dict[str, list[str]]:
    normalized_base_url = base_url.strip().rstrip("/")
    if not normalized_base_url:
        raise ValueError("Base URL 不能为空")
    if not api_key.strip():
        raise ValueError("API Key 不能为空")

    timeout = aiohttp.ClientTimeout(total=REQUEST_TIMEOUT_SECONDS)
    headers = {
        "Authorization": f"Bearer {api_key.strip()}",
        "Content-Type": "application/json",
    }
    async with aiohttp.ClientSession(timeout=timeout) as session:
        async with session.get(f"{normalized_base_url}/v1/models", headers=headers) as response:
            response_text = await response.text()
            if response.status >= 400:
                raise RuntimeError(f"拉取模型失败: HTTP {response.status} - {response_text[:500]}")
            payload = json.loads(response_text)
            items = [item for item in payload.get("data", []) if isinstance(item, dict) and item.get("id")]
            models = sorted([str(item["id"]) for item in items])
            if not items:
                raise RuntimeError("接口返回成功，但未解析到任何模型")

            text_models: list[str] = []
            image_models: list[str] = []
            video_models: list[str] = []
            unknown_models: list[str] = []

            for item in items:
                model_id = str(item["id"])
                categories = _classify_model_item(item)
                if "text" in categories:
                    text_models.append(model_id)
                if "image" in categories:
                    image_models.append(model_id)
                if "video" in categories:
                    video_models.append(model_id)
                if "unknown" in categories:
                    unknown_models.append(model_id)

            return {
                "all": sorted(models),
                "text": sorted(set(text_models)),
                "image": sorted(set(image_models)),
                "video": sorted(set(video_models)),
                "unknown": sorted(set(unknown_models)),
            }


async def iter_sse_data_lines(response: aiohttp.ClientResponse):
    buffer = ""
    async for raw_chunk in response.content.iter_chunked(4096):
        buffer += raw_chunk.decode("utf-8", errors="ignore")
        while "\n" in buffer:
            line, buffer = buffer.split("\n", 1)
            yield line.rstrip("\r")
    if buffer.strip():
        yield buffer.rstrip("\r")


async def run_single_request(
    session: aiohttp.ClientSession,
    semaphore: asyncio.Semaphore,
    base_url: str,
    api_key: str,
    model: str,
    prompt: str,
    concurrent: int,
    request_index: int,
    scenario: str = "benchmark",
    stream_callback: Callable[[str], None] | None = None,
) -> RequestMetrics:
    headers = {
        "Authorization": f"Bearer {api_key.strip()}",
        "Content-Type": "application/json",
    }
    payload = build_chat_payload(model=model, prompt=prompt, temperature=0.0, include_reasoning_controls=True)

    timestamp = utc_now_iso()
    start_at = utc_now_iso()
    first_token_at = ""
    async with semaphore:
        start_time = time.perf_counter()
        token_times: list[float] = []
        output_fragments: list[str] = []
        completion_tokens: int | None = None

        try:
            attempted_without_controls = False
            while True:
                async with session.post(
                    f"{base_url.rstrip('/')}/v1/chat/completions",
                    headers=headers,
                    json=payload,
                ) as response:
                    if response.status >= 400:
                        error_text = await response.text()
                        if (
                            response.status == 400
                            and not attempted_without_controls
                            and should_retry_without_reasoning_controls(error_text)
                        ):
                            payload = build_chat_payload(
                                model=model,
                                prompt=prompt,
                                temperature=0.0,
                                include_reasoning_controls=False,
                            )
                            attempted_without_controls = True
                            continue
                        end_time = time.perf_counter()
                        end_at = utc_now_iso()
                        return finalize_metrics(
                            timestamp=timestamp,
                            base_url=base_url.rstrip("/"),
                            model=model,
                            concurrent=concurrent,
                            request_index=request_index,
                            scenario=scenario,
                            status="http_error",
                            start_time=start_time,
                            first_token_time=None,
                            end_time=end_time,
                            token_times=token_times,
                            generated_text="",
                            input_text=prompt,
                            completion_tokens=None,
                            error=f"HTTP {response.status}: {error_text[:500]}",
                            start_at=start_at,
                            first_token_at=first_token_at,
                            end_at=end_at,
                        )

                    async for line in iter_sse_data_lines(response):
                        stripped = line.strip()
                        if not stripped or not stripped.startswith("data:"):
                            continue
                        data = stripped[5:].strip()
                        if data == "[DONE]":
                            end_time = time.perf_counter()
                            end_at = utc_now_iso()
                            return finalize_metrics(
                                timestamp=timestamp,
                                base_url=base_url.rstrip("/"),
                                model=model,
                                concurrent=concurrent,
                                request_index=request_index,
                                scenario=scenario,
                                status="success" if token_times else "no_token",
                                start_time=start_time,
                                first_token_time=token_times[0] if token_times else None,
                                end_time=end_time,
                                token_times=token_times,
                                generated_text="".join(output_fragments),
                                input_text=prompt,
                                completion_tokens=completion_tokens,
                                error="" if token_times else "流结束，但没有收到任何有效 token",
                                start_at=start_at,
                                first_token_at=first_token_at,
                                end_at=end_at,
                            )

                        try:
                            payload_json = json.loads(data)
                        except json.JSONDecodeError:
                            continue

                        usage = payload_json.get("usage") or {}
                        if isinstance(usage, dict) and usage.get("completion_tokens") is not None:
                            completion_tokens = int(usage["completion_tokens"])

                        choices = payload_json.get("choices") or []
                        if not choices:
                            continue
                        delta = choices[0].get("delta") or {}
                        content = delta.get("content")
                        if isinstance(content, list):
                            content = "".join(item.get("text", "") for item in content if isinstance(item, dict))
                        if isinstance(content, str) and content:
                            if not first_token_at:
                                first_token_at = utc_now_iso()
                            token_times.append(time.perf_counter())
                            output_fragments.append(content)
                            if stream_callback is not None:
                                stream_callback(content)

                    end_time = time.perf_counter()
                    end_at = utc_now_iso()
                    return finalize_metrics(
                        timestamp=timestamp,
                        base_url=base_url.rstrip("/"),
                        model=model,
                        concurrent=concurrent,
                        request_index=request_index,
                        scenario=scenario,
                        status="success" if token_times else "no_token",
                        start_time=start_time,
                        first_token_time=token_times[0] if token_times else None,
                        end_time=end_time,
                        token_times=token_times,
                        generated_text="".join(output_fragments),
                        input_text=prompt,
                        completion_tokens=completion_tokens,
                        error="" if token_times else "连接正常结束，但没有出现 data: [DONE] 或有效 token",
                        start_at=start_at,
                        first_token_at=first_token_at,
                        end_at=end_at,
                    )
        except asyncio.TimeoutError:
            end_time = time.perf_counter()
            end_at = utc_now_iso()
            return finalize_metrics(
                timestamp=timestamp,
                base_url=base_url.rstrip("/"),
                model=model,
                concurrent=concurrent,
                request_index=request_index,
                scenario=scenario,
                status="timeout",
                start_time=start_time,
                first_token_time=None,
                end_time=end_time,
                token_times=token_times,
                generated_text="".join(output_fragments),
                input_text=prompt,
                completion_tokens=completion_tokens,
                error="请求超时",
                start_at=start_at,
                first_token_at=first_token_at,
                end_at=end_at,
            )
        except aiohttp.ClientError as exc:
            end_time = time.perf_counter()
            end_at = utc_now_iso()
            return finalize_metrics(
                timestamp=timestamp,
                base_url=base_url.rstrip("/"),
                model=model,
                concurrent=concurrent,
                request_index=request_index,
                scenario=scenario,
                status="client_error",
                start_time=start_time,
                first_token_time=None,
                end_time=end_time,
                token_times=token_times,
                generated_text="".join(output_fragments),
                input_text=prompt,
                completion_tokens=completion_tokens,
                error=f"网络错误: {exc}",
                start_at=start_at,
                first_token_at=first_token_at,
                end_at=end_at,
            )
        except Exception as exc:  # pragma: no cover - defensive for arbitrary API incompatibility.
            end_time = time.perf_counter()
            end_at = utc_now_iso()
            return finalize_metrics(
                timestamp=timestamp,
                base_url=base_url.rstrip("/"),
                model=model,
                concurrent=concurrent,
                request_index=request_index,
                scenario=scenario,
                status="exception",
                start_time=start_time,
                first_token_time=None,
                end_time=end_time,
                token_times=token_times,
                generated_text="".join(output_fragments),
                input_text=prompt,
                completion_tokens=completion_tokens,
                error=str(exc),
                start_at=start_at,
                first_token_at=first_token_at,
                end_at=end_at,
            )


async def run_benchmark(
    base_url: str,
    api_key: str,
    selected_models: list[str],
    concurrent: int,
    repeat_count: int,
    prompt: str,
) -> list[RequestMetrics]:
    timeout = aiohttp.ClientTimeout(total=REQUEST_TIMEOUT_SECONDS, sock_read=REQUEST_TIMEOUT_SECONDS)
    connector = aiohttp.TCPConnector(limit=0, ttl_dns_cache=300)
    all_results: list[RequestMetrics] = []

    async with aiohttp.ClientSession(timeout=timeout, connector=connector) as session:
        for model in selected_models:
            semaphore = asyncio.Semaphore(concurrent)
            total_requests = concurrent * repeat_count
            tasks = [
                asyncio.create_task(
                    run_single_request(
                        session=session,
                        semaphore=semaphore,
                        base_url=base_url,
                        api_key=api_key,
                        model=model,
                        prompt=prompt,
                        concurrent=concurrent,
                        request_index=index + 1,
                    )
                )
                for index in range(total_requests)
            ]
            model_results = await asyncio.gather(*tasks)
            all_results.extend(model_results)
    return all_results