from __future__ import annotations

import asyncio
import json
import re
import time
from typing import Any

import aiohttp
import pandas as pd
import streamlit as st

from .constants import APP_DIR, REQUEST_TIMEOUT_SECONDS
from .datasets import (
    TestCase,
    case_metadata,
    default_case,
    evaluate_expected_checks,
    render_payload_template,
)
from .image_models import decode_b64_image, extract_image_outputs
from .provider_templates import dumps_json, render_template, template_names
from .storage import append_result_rows, utc_now_iso
from .ui_task_history import (
    now_compact,
    render_artifact_browser,
    render_task_history,
    save_image_outputs_to_local,
    save_task_history,
)


OPENAI_IMAGE_CREATE_URL = "https://api.openai.com/v1/images/generations"
OPENAI_IMAGE_DEFAULT_BODY = {
    "model": "gpt-image-1",
    "prompt": "Draw an orange cat playing guitar on the moon.",
    "size": "1024x1024",
    "n": 1,
}


def _default_image_headers(api_key: str) -> dict[str, str]:
    token = api_key.strip() or "YOUR_API_KEY"
    return {
        "Authorization": f"Bearer {token}",
        "Content-Type": "application/json",
    }


def _default_image_url(base_url: str) -> str:
    normalized = base_url.strip().rstrip("/")
    if not normalized:
        return OPENAI_IMAGE_CREATE_URL
    return f"{normalized}/v1/images/generations"


def _apply_generic_image_defaults(base_url: str, api_key: str) -> None:
    st.session_state["generic_image_method"] = "POST"
    st.session_state["generic_image_url"] = _default_image_url(base_url)
    st.session_state["generic_image_headers_json"] = json.dumps(
        _default_image_headers(api_key),
        ensure_ascii=False,
        indent=2,
    )
    st.session_state["generic_image_body_json"] = json.dumps(OPENAI_IMAGE_DEFAULT_BODY, ensure_ascii=False, indent=2)


def _ensure_generic_image_defaults(base_url: str, api_key: str) -> None:
    if "generic_image_url" not in st.session_state:
        _apply_generic_image_defaults(base_url, api_key)
        st.session_state["generic_image_last_base_url"] = base_url.strip().rstrip("/")
        return
    # Base URL 变化时直接重新生成请求 URL，避免字符串替换导致路径重复累积
    last_base = st.session_state.get("generic_image_last_base_url", "")
    current_base = base_url.strip().rstrip("/")
    if current_base and current_base != last_base:
        st.session_state["generic_image_url"] = _default_image_url(base_url)
        st.session_state["generic_image_last_base_url"] = current_base
    if api_key.strip():
        current = str(st.session_state.get("generic_image_headers_json", ""))
        if "Bearer YOUR_API_KEY" in current:
            st.session_state["generic_image_headers_json"] = current.replace(
                "Bearer YOUR_API_KEY",
                f"Bearer {api_key.strip()}",
            )


def _strip_json_comments(raw_text: str) -> str:
    without_block_comments = re.sub(r"/\*.*?\*/", "", raw_text, flags=re.DOTALL)
    result_lines: list[str] = []
    for line in without_block_comments.splitlines():
        in_string = False
        escaped = False
        cut_at: int | None = None
        for index, char in enumerate(line):
            if escaped:
                escaped = False
                continue
            if char == "\\":
                escaped = True
                continue
            if char == '"':
                in_string = not in_string
                continue
            if not in_string and char == "/" and index + 1 < len(line) and line[index + 1] == "/":
                cut_at = index
                break
        result_lines.append(line[:cut_at] if cut_at is not None else line)
    return "\n".join(result_lines)


def _parse_json_object(raw_text: str, label: str) -> dict[str, object]:
    text = _strip_json_comments(raw_text).strip()
    if not text:
        return {}
    parsed = json.loads(text)
    if not isinstance(parsed, dict):
        raise ValueError(f"{label} 必须是 JSON 对象")
    return parsed


def _parse_json_value(raw_text: str, label: str) -> object | None:
    text = _strip_json_comments(raw_text).strip()
    if not text:
        return None
    try:
        return json.loads(text)
    except json.JSONDecodeError as exc:
        raise ValueError(f"{label} JSON 解析失败: {exc}") from exc


def _textarea_height(raw_text: str, min_height: int = 96, max_height: int = 520) -> int:
    lines = raw_text.splitlines() or [""]
    visual_lines = 0
    for line in lines:
        visual_lines += max(1, (len(line) // 96) + 1)
    return max(min_height, min(max_height, visual_lines * 22 + 42))


def _dynamic_text_area(label: str, key: str, default: str, min_height: int = 96, max_height: int = 520) -> str:
    if key not in st.session_state:
        st.session_state[key] = default
    current = str(st.session_state.get(key, ""))
    return st.text_area(
        label,
        key=key,
        height=_textarea_height(current, min_height=min_height, max_height=max_height),
    )


async def _request_image_json(
    method: str,
    url: str,
    headers: dict[str, object] | None,
    payload: Any | None,
) -> dict[str, Any]:
    normalized_method = method.strip().upper() or "POST"
    normalized_url = url.strip()
    if not normalized_url:
        raise ValueError("请求 URL 不能为空")
    normalized_headers = {str(key): str(value) for key, value in (headers or {}).items() if str(key).strip()}

    timeout = aiohttp.ClientTimeout(total=REQUEST_TIMEOUT_SECONDS, sock_read=REQUEST_TIMEOUT_SECONDS)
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


async def _run_generic_image_requests(
    method: str,
    url: str,
    headers: dict[str, object] | None,
    payload: Any | None,
    concurrent: int,
    repeat_count: int,
    case_id: str,
    case_name: str,
    case_tags: str,
) -> tuple[list[dict[str, Any]], object | None, list[dict[str, str]]]:
    if concurrent < 1:
        raise ValueError("并发数必须大于 0")
    if repeat_count < 1:
        raise ValueError("测试轮数必须大于 0")

    normalized_method = method.strip().upper() or "POST"
    normalized_url = url.strip()
    if not normalized_url:
        raise ValueError("请求 URL 不能为空")
    normalized_headers = {str(key): str(value) for key, value in (headers or {}).items() if str(key).strip()}
    model = _extract_model(payload)
    input_text = ""
    if isinstance(payload, dict) and isinstance(payload.get("prompt"), str):
        input_text = payload["prompt"]
    elif payload is not None:
        input_text = json.dumps(payload, ensure_ascii=False)

    timeout = aiohttp.ClientTimeout(total=REQUEST_TIMEOUT_SECONDS, sock_read=REQUEST_TIMEOUT_SECONDS)
    connector = aiohttp.TCPConnector(limit=0, ttl_dns_cache=300)
    semaphore = asyncio.Semaphore(concurrent)
    preview_response: object | None = None
    preview_outputs: list[dict[str, str]] = []

    async def request_one(index: int, session: aiohttp.ClientSession) -> dict[str, Any]:
        nonlocal preview_response, preview_outputs
        timestamp = utc_now_iso()
        start_at = utc_now_iso()
        started_at = time.perf_counter()
        async with semaphore:
            try:
                async with session.request(
                    normalized_method,
                    normalized_url,
                    headers=normalized_headers,
                    json=payload if normalized_method not in {"GET", "DELETE"} else None,
                ) as response:
                    text = await response.text()
                    total_time = round(time.perf_counter() - started_at, 6)
                    end_at = utc_now_iso()
                    if response.status >= 400:
                        parsed_error = {"error": f"HTTP {response.status}", "raw_text": text[:4000]}
                        if preview_response is None:
                            preview_response = parsed_error
                        return {
                            "response_payload": parsed_error,
                            "outputs": [],
                            "result_row": {
                                "timestamp": timestamp,
                                "source": "image",
                                "provider": "Generic HTTP",
                                "base_url": normalized_url,
                                "model": model,
                                "case_id": case_id,
                                "case_name": case_name,
                                "case_tags": case_tags,
                                "status": "http_error",
                                "total_time": total_time,
                                "output_count": 0,
                                "total_tokens": 0,
                                "scenario": "generic_image",
                                "concurrent": concurrent,
                                "request_index": index,
                                "input_text": input_text,
                                "output_text": "",
                                "error": f"HTTP {response.status}: {text[:500]}",
                                "start_at": start_at,
                                "end_at": end_at,
                            },
                        }
                    try:
                        parsed: object = json.loads(text)
                    except json.JSONDecodeError:
                        parsed = {"raw_text": text}
                    if isinstance(parsed, dict):
                        parsed["_http_status"] = response.status
                        response_payload: object = parsed
                    else:
                        response_payload = {"data": parsed, "_http_status": response.status}
                    outputs = extract_image_outputs(response_payload)
                    if preview_response is None:
                        preview_response = response_payload
                        preview_outputs = outputs
                    return {
                        "response_payload": response_payload,
                        "outputs": outputs,
                        "result_row": {
                            "timestamp": timestamp,
                            "source": "image",
                            "provider": "Generic HTTP",
                            "base_url": normalized_url,
                            "model": model,
                            "case_id": case_id,
                            "case_name": case_name,
                            "case_tags": case_tags,
                            "status": "success",
                            "total_time": total_time,
                            "output_count": len(outputs),
                            "total_tokens": 0,
                            "scenario": "generic_image",
                            "concurrent": concurrent,
                            "request_index": index,
                            "input_text": input_text,
                            "output_text": json.dumps(response_payload, ensure_ascii=False)[:4000],
                            "error": "",
                            "start_at": start_at,
                            "end_at": end_at,
                        },
                    }
            except Exception as exc:
                total_time = round(time.perf_counter() - started_at, 6)
                end_at = utc_now_iso()
                return {
                    "response_payload": {"error": str(exc)},
                    "outputs": [],
                    "result_row": {
                        "timestamp": timestamp,
                        "source": "image",
                        "provider": "Generic HTTP",
                        "base_url": normalized_url,
                        "model": model,
                        "case_id": case_id,
                        "case_name": case_name,
                        "case_tags": case_tags,
                        "status": "error",
                        "total_time": total_time,
                        "output_count": 0,
                        "total_tokens": 0,
                        "scenario": "generic_image",
                        "concurrent": concurrent,
                        "request_index": index,
                        "input_text": input_text,
                        "output_text": "",
                        "error": str(exc),
                        "start_at": start_at,
                        "end_at": end_at,
                    },
                }

    total_requests = concurrent * repeat_count
    async with aiohttp.ClientSession(timeout=timeout, connector=connector) as session:
        rows = await asyncio.gather(*(request_one(index, session) for index in range(1, total_requests + 1)))
    return rows, preview_response, preview_outputs


def _render_image_outputs(outputs: list[dict[str, str]]) -> None:
    if not outputs:
        st.warning("未在响应中解析到图片 URL 或 b64_json 字段。")
        return

    preview_width = 420
    st.caption(f"解析到 {len(outputs)} 个图片输出")
    for index, item in enumerate(outputs, start=1):
        if item["type"] == "url":
            st.markdown(f"{index}. {item['value']}")
            st.image(item["value"], caption=f"Image {index}", width=preview_width)
        elif item["type"] == "b64_json":
            try:
                image_bytes = decode_b64_image(item["value"])
                st.image(image_bytes, caption=f"Image {index} (b64)", width=preview_width)
            except Exception as exc:
                st.error(f"第 {index} 张 base64 图片解码失败: {exc}")


def _extract_model(payload: object) -> str:
    if isinstance(payload, dict) and isinstance(payload.get("model"), str) and payload["model"].strip():
        return payload["model"].strip()
    return "custom"


def render_image_module(base_url: str, api_key: str, available_models: list[str], model_catalog: dict[str, list[str]]) -> None:
    st.subheader("图像模型测试")
    st.caption("通用 HTTP 图像任务测试，支持任意 JSON 图像接口、响应预览、状态历史和本地产物浏览。")

    _ensure_generic_image_defaults(base_url, api_key)

    if available_models:
        preferred = model_catalog.get("image", []) if isinstance(model_catalog, dict) else []
        model_hint = preferred[0] if preferred else available_models[0]
        st.caption(f"当前模型缓存可参考: {model_hint}")

    if st.button("一键填充 OpenAI 图像默认参数", width="stretch", key="fill_generic_image_defaults_btn"):
        _apply_generic_image_defaults(base_url, api_key)
        st.rerun()

    template_options = template_names("image")
    if template_options:
        provider_col, apply_col = st.columns([2, 1])
        with provider_col:
            selected_template = st.selectbox("供应商模板", options=template_options, key="generic_image_provider_template")
        with apply_col:
            st.write("")
            if st.button("应用模板", width="stretch", key="apply_image_provider_template_btn"):
                preferred = model_catalog.get("image", []) if isinstance(model_catalog, dict) else []
                template = render_template(
                    selected_template,
                    base_url=base_url,
                    api_key=api_key,
                    model=(preferred[0] if preferred else "gpt-image-1"),
                    prompt=OPENAI_IMAGE_DEFAULT_BODY["prompt"],
                )
                st.session_state["generic_image_method"] = str(template.get("method", "POST"))
                st.session_state["generic_image_url"] = str(template.get("url", _default_image_url(base_url)))
                st.session_state["generic_image_headers_json"] = dumps_json(template.get("headers", {}))
                st.session_state["generic_image_body_json"] = dumps_json(template.get("body", {}))
                st.rerun()

    st.caption("JSON 输入支持 `//` 和 `/* ... */` 注释；输入框会根据当前内容自动调整高度。")

    method_col, url_col = st.columns([1, 3])
    with method_col:
        method = st.selectbox(
            "请求 Method",
            options=["POST", "PUT", "PATCH", "GET"],
            key="generic_image_method",
        )
    with url_col:
        url = _dynamic_text_area(
            "请求 URL",
            "generic_image_url",
            _default_image_url(base_url),
            min_height=68,
            max_height=160,
        ).strip()

    headers_text = _dynamic_text_area(
        "请求 Headers (JSON object)",
        "generic_image_headers_json",
        json.dumps(_default_image_headers(api_key), ensure_ascii=False, indent=2),
        min_height=100,
        max_height=320,
    )
    default_body_text = json.dumps(OPENAI_IMAGE_DEFAULT_BODY, ensure_ascii=False, indent=2)
    st.session_state.setdefault("generic_image_body_json", default_body_text)
    body_text = _dynamic_text_area(
        "请求 Body (JSON)",
        "generic_image_body_json",
        default_body_text,
        min_height=160,
        max_height=620,
    )

    run_col1, run_col2 = st.columns(2)
    with run_col1:
        concurrent = st.number_input(
            "Concurrent Requests",
            min_value=1,
            max_value=1000,
            value=1,
            step=1,
            key="generic_image_concurrent",
        )
    with run_col2:
        repeat_count = st.number_input(
            "Repeat Count",
            min_value=1,
            max_value=1000,
            value=1,
            step=1,
            key="generic_image_repeat_count",
        )
    estimated_image_requests = int(concurrent) * int(repeat_count)
    confirm_large_image_run = True
    if estimated_image_requests > 100:
        st.warning(f"本次每个用例会发送 {estimated_image_requests} 个图像请求，请确认供应商限流和费用风险。")
        confirm_large_image_run = st.checkbox("确认执行大批量图像请求", key="confirm_large_image_run")

    if st.button("开始图像测试", type="primary", width="stretch", key="generic_image_request_btn"):
        if not confirm_large_image_run:
            st.error("请先确认执行大批量图像请求。")
            return
        try:
            headers = _parse_json_object(headers_text, "请求 Headers")
            body = _parse_json_value(body_text, "请求 Body")
        except Exception as exc:
            st.error(str(exc))
            return

        try:
            with st.spinner("正在执行图像接口测试..."):
                prompt = body.get("prompt", "") if isinstance(body, dict) else ""
                cases = [default_case("image", str(prompt or ""))]
                all_rows: list[dict[str, Any]] = []
                preview_response: object | None = None
                preview_outputs: list[dict[str, str]] = []
                case_by_request: dict[int, TestCase] = {}
                for case in cases:
                    case_body = render_payload_template(body_text, case, _extract_model(body))
                    rows, current_preview, current_outputs = asyncio.run(
                        _run_generic_image_requests(
                            method=method,
                            url=url,
                            headers=headers,
                            payload=case_body,
                            concurrent=int(concurrent),
                            repeat_count=int(repeat_count),
                            **case_metadata(case),
                        )
                    )
                    start_index = len(all_rows) + 1
                    all_rows.extend(rows)
                    for offset in range(len(rows)):
                        case_by_request[start_index + offset] = case
                    if preview_response is None:
                        preview_response = current_preview
                        preview_outputs = current_outputs
        except Exception as exc:
            st.error(f"图像请求失败: {exc}")
            return

        model = _extract_model(body)
        persisted_rows: list[dict[str, Any]] = []
        saved_count = 0
        for item in all_rows:
            result_row = dict(item.get("result_row") or {})
            result_index = len(persisted_rows) + 1
            result_case = case_by_request.get(result_index, default_case("image", ""))
            response_payload = item.get("response_payload")
            outputs = item.get("outputs") if isinstance(item.get("outputs"), list) else []
            generated_task_id = f"image_{now_compact()}_{result_row.get('request_index', '')}"
            all_urls, local_paths = save_image_outputs_to_local(
                outputs=outputs,
                provider="Generic HTTP",
                model=model,
                task_id=generated_task_id,
            )
            saved_count += len(local_paths)
            first_url = next((str(output["value"]) for output in outputs if output.get("type") == "url" and output.get("value")), "")
            result_row["artifact_paths"] = "|".join(local_paths)
            check_status, check_error = evaluate_expected_checks(
                result_case,
                output_text=str(result_row.get("output_text") or ""),
                output_count=len(outputs),
                payload=response_payload,
            )
            result_row["check_status"] = check_status
            result_row["check_error"] = check_error
            if check_status == "fail" and result_row.get("status") == "success":
                result_row["status"] = "check_failed"
            persisted_rows.append(result_row)
            save_task_history(
                source="image",
                provider="Generic HTTP",
                workflow="Generic",
                base_url=url,
                model=model,
                payload=response_payload,
                task_id=generated_task_id,
                status="SUCCESS" if result_row.get("status") == "success" else str(result_row.get("status") or "ERROR"),
                progress="100%" if result_row.get("status") == "success" else "",
                duration_seconds=result_row.get("total_time") if isinstance(result_row.get("total_time"), (int, float)) else None,
                result_url=first_url,
                result_urls="|".join(all_urls),
                artifact_paths="|".join(local_paths),
                error=str(result_row.get("error") or ""),
            )

        append_result_rows(persisted_rows)
        st.session_state["generic_image_response"] = json.dumps(preview_response or {}, ensure_ascii=False, indent=2)
        success_count = sum(1 for row in persisted_rows if row.get("status") == "success")
        st.success(f"图像测试完成：成功 {success_count} / 总数 {len(persisted_rows)}")
        if saved_count:
            st.caption(f"已保存本地产物 {saved_count} 个，目录: {APP_DIR / 'artifacts'}")
        _render_image_outputs(preview_outputs)

    with st.expander("图像接口原始响应 JSON"):
        raw_response = st.session_state.get("generic_image_response", "")
        if raw_response:
            st.code(raw_response, language="json")
        else:
            st.caption("尚未执行图像请求。")

    with st.expander("图像任务状态历史列表（本地）"):
        render_task_history("image")

    with st.expander("图像产物文件浏览器"):
        render_artifact_browser("image")
