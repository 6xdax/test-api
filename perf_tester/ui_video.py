from __future__ import annotations

import asyncio
import json
import re
import time

import pandas as pd
import streamlit as st

from .datasets import (
    case_metadata,
    default_case,
    evaluate_expected_checks,
    render_payload_template,
)
from .provider_templates import dumps_json, render_template, template_names
from .ui_task_history import render_artifact_browser, render_task_history, save_task_history, save_video_result_to_local
from .storage import append_result_rows, append_video_request_log, utc_now_iso
from .video_models import (
    query_video_json_concurrently,
    request_video_json,
    request_video_json_concurrently,
)


TOKENROUTER_API_BASE = "https://api.tokenrouter.com"
TOKENROUTER_CREATE_URL = f"{TOKENROUTER_API_BASE}/v1/video/generations"
TOKENROUTER_POLL_URL_TEMPLATE = f"{TOKENROUTER_CREATE_URL}/{{task_id}}"
TOKENROUTER_DEFAULT_BODY = {
    "model": "dreamina-seedance-2-0-260128",
    "prompt": "写实风格，晴朗的蓝天之下，一大片白色的雏菊花田，镜头逐渐拉近，最终定格在一朵雏菊花的特写上，花瓣上有几颗晶莹的露珠",
    "metadata": {
      "duration": 5,
      "resolution": "720p"
    }
  }
TOKENROUTER_DEFAULT_TERMINAL_STATUSES = "SUCCESS,SUCCEEDED,FAILURE,FAILED,CANCELLED,CANCELED"
UNLIMITED_POLL_SENTINEL = 1_000_000
MAX_POLL_DURATION_SECONDS = 30 * 60
KNOWN_TERMINAL_STATUSES = {"SUCCESS", "SUCCEEDED", "COMPLETED", "COMPLETE", "DONE", "FAILURE", "FAILED", "ERROR", "CANCELLED", "CANCELED"}


def _tokenrouter_default_headers(api_key: str) -> dict[str, str]:
    token = api_key.strip() or "YOUR_API_KEY"
    return {
        "Authorization": f"Bearer {token}",
        "Content-Type": "application/json",
    }


def _apply_tokenrouter_generic_defaults(api_key: str) -> None:
    st.session_state["generic_video_create_method"] = "POST"
    st.session_state["generic_video_create_url"] = TOKENROUTER_CREATE_URL
    st.session_state["generic_video_headers_json"] = json.dumps(
        _tokenrouter_default_headers(api_key),
        ensure_ascii=False,
        indent=2,
    )
    st.session_state["generic_video_body_json"] = json.dumps(TOKENROUTER_DEFAULT_BODY, ensure_ascii=False, indent=2)
    st.session_state["generic_video_task_id_path"] = "task_id"
    st.session_state["generic_video_status_path"] = "data.status"
    st.session_state["generic_video_progress_path"] = "data.progress"
    st.session_state["generic_video_result_url_path"] = "data.result_url"
    st.session_state["generic_video_poll_method"] = "GET"
    st.session_state["generic_video_poll_url_template"] = TOKENROUTER_POLL_URL_TEMPLATE
    st.session_state["generic_video_poll_headers_json"] = json.dumps(
        _tokenrouter_default_headers(api_key),
        ensure_ascii=False,
        indent=2,
    )
    st.session_state["generic_video_poll_body_json"] = ""
    st.session_state["generic_video_auto_poll"] = True
    st.session_state["generic_video_poll_interval"] = 3
    st.session_state["generic_video_poll_times"] = 0
    st.session_state["generic_video_terminal_statuses"] = TOKENROUTER_DEFAULT_TERMINAL_STATUSES
    st.session_state["generic_video_concurrent_auto_poll"] = True
    st.session_state["generic_video_concurrent_poll_interval"] = 3
    st.session_state["generic_video_concurrent_poll_times"] = 0


def _default_video_create_url(base_url: str) -> str:
    normalized = base_url.strip().rstrip("/")
    if not normalized:
        return TOKENROUTER_CREATE_URL
    return f"{normalized}/v1/video/generations"


def _default_video_poll_url_template(base_url: str) -> str:
    return f"{_default_video_create_url(base_url)}/{{task_id}}"


def _ensure_tokenrouter_generic_defaults(api_key: str, base_url: str = "") -> None:
    old_body = '{\n  "model": "your-video-model",\n  "prompt": "A cinematic video prompt"\n}'
    if "generic_video_create_url" not in st.session_state:
        _apply_tokenrouter_generic_defaults(api_key)
        st.session_state["generic_video_last_base_url"] = base_url.strip().rstrip("/")
        return
    if st.session_state.get("generic_video_body_json") == old_body:
        _apply_tokenrouter_generic_defaults(api_key)
        st.session_state["generic_video_last_base_url"] = base_url.strip().rstrip("/")
        return
    # Base URL 变化时直接重新生成创建 URL 和轮询 URL 模板，避免字符串替换导致路径重复累积
    last_base = st.session_state.get("generic_video_last_base_url", "")
    current_base = base_url.strip().rstrip("/")
    if current_base and current_base != last_base:
        st.session_state["generic_video_create_url"] = _default_video_create_url(base_url)
        st.session_state["generic_video_poll_url_template"] = _default_video_poll_url_template(base_url)
        st.session_state["generic_video_last_base_url"] = current_base
    defaults: dict[str, object] = {
        "generic_video_task_id_path": "task_id",
        "generic_video_status_path": "data.status",
        "generic_video_progress_path": "data.progress",
        "generic_video_result_url_path": "data.result_url",
        "generic_video_auto_poll": True,
        "generic_video_poll_interval": 3,
        "generic_video_poll_times": 0,
        "generic_video_terminal_statuses": TOKENROUTER_DEFAULT_TERMINAL_STATUSES,
        "generic_video_concurrent_auto_poll": True,
        "generic_video_concurrent_poll_interval": 3,
        "generic_video_concurrent_poll_times": 0,
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value
    if api_key.strip():
        for key in ["generic_video_headers_json", "generic_video_poll_headers_json"]:
            current = str(st.session_state.get(key, ""))
            if "Bearer YOUR_API_KEY" in current:
                st.session_state[key] = current.replace("Bearer YOUR_API_KEY", f"Bearer {api_key.strip()}")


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


def _dynamic_text_area(label: str, key: str, default: str = "", min_height: int = 96, max_height: int = 520) -> str:
    if key not in st.session_state:
        st.session_state[key] = default
    current = str(st.session_state.get(key, ""))
    return st.text_area(
        label,
        key=key,
        height=_textarea_height(current, min_height=min_height, max_height=max_height),
    )


def _get_by_path(payload: object, path: str) -> object:
    current = payload
    normalized = path.strip()
    if not normalized:
        return ""
    for raw_part in normalized.replace("[", ".").replace("]", "").split("."):
        part = raw_part.strip()
        if not part:
            continue
        if isinstance(current, dict):
            current = current.get(part, "")
        elif isinstance(current, list) and part.isdigit():
            index = int(part)
            current = current[index] if 0 <= index < len(current) else ""
        else:
            return ""
    return current


def _path_value_as_text(payload: object, path: str) -> str:
    value = _get_by_path(payload, path)
    if value is None:
        return ""
    if isinstance(value, (dict, list)):
        return json.dumps(value, ensure_ascii=False)
    return str(value)


def _extract_generic_task_info(
    payload: object,
    task_id_path: str,
    status_path: str,
    progress_path: str,
    result_url_path: str,
) -> dict[str, str]:
    return {
        "task_id": _path_value_as_text(payload, task_id_path),
        "status": _path_value_as_text(payload, status_path),
        "progress": _path_value_as_text(payload, progress_path),
        "result_url": _path_value_as_text(payload, result_url_path),
    }


def _extract_model_from_payload(payload: object) -> str:
    if isinstance(payload, dict) and isinstance(payload.get("model"), str) and payload["model"].strip():
        return payload["model"].strip()
    return "custom"


def _render_response_json(raw_value: object) -> str:
    return json.dumps(raw_value, ensure_ascii=False, indent=2)


def _log_video_request(**row: object) -> None:
    try:
        append_video_request_log(dict(row))
    except Exception as exc:
        st.warning(f"视频请求日志写入失败: {exc}")


def _compact_response_preview(raw_value: object, max_chars: int = 220) -> str:
    if not raw_value:
        return ""
    text = json.dumps(raw_value, ensure_ascii=False, separators=(",", ":"))
    if len(text) <= max_chars:
        return text
    return f"{text[:max_chars]}..."


def _render_concurrency_poll_responses(rows: list[dict[str, object]], title: str) -> None:
    available_rows = [row for row in rows if row.get("query_response")]
    if not available_rows:
        return
    st.markdown(title)
    for row in available_rows:
        task_id = str(row.get("task_id") or "")
        label = f"{title} #{row.get('request_index', '')} {task_id or 'unknown task'}"
        with st.expander(label, expanded=False):
            st.code(_render_response_json(row.get("query_response")), language="json")


def _render_generic_video_module(base_url: str, api_key: str) -> None:
    st.caption("默认按 TokenRouter 视频接口填充，也可手动改成任意异步视频生成 HTTP 接口。字段路径支持 `data.task_id` 或 `data.items[0].url` 这类写法。")

    _ensure_tokenrouter_generic_defaults(api_key, base_url)

    if st.button("一键填充 TokenRouter 默认参数", width="stretch", key="fill_tokenrouter_video_defaults_btn"):
        _apply_tokenrouter_generic_defaults(api_key)
        st.rerun()

    template_options = template_names("video")
    if template_options:
        provider_col, apply_col = st.columns([2, 1])
        with provider_col:
            selected_template = st.selectbox("供应商模板", options=template_options, key="generic_video_provider_template")
        with apply_col:
            st.write("")
            if st.button("应用模板", width="stretch", key="apply_video_provider_template_btn"):
                template = render_template(
                    selected_template,
                    base_url=base_url,
                    api_key=api_key,
                    model=str(TOKENROUTER_DEFAULT_BODY["model"]),
                    prompt=str(TOKENROUTER_DEFAULT_BODY["prompt"]),
                )
                st.session_state["generic_video_create_method"] = str(template.get("create_method", "POST"))
                st.session_state["generic_video_create_url"] = str(template.get("create_url", TOKENROUTER_CREATE_URL))
                st.session_state["generic_video_headers_json"] = dumps_json(template.get("headers", {}))
                st.session_state["generic_video_body_json"] = dumps_json(template.get("body", {}))
                st.session_state["generic_video_task_id_path"] = str(template.get("task_id_path", "task_id"))
                st.session_state["generic_video_status_path"] = str(template.get("status_path", "data.status"))
                st.session_state["generic_video_progress_path"] = str(template.get("progress_path", "data.progress"))
                st.session_state["generic_video_result_url_path"] = str(template.get("result_url_path", "data.result_url"))
                st.session_state["generic_video_poll_method"] = str(template.get("poll_method", "GET"))
                st.session_state["generic_video_poll_url_template"] = str(template.get("poll_url_template", TOKENROUTER_POLL_URL_TEMPLATE))
                st.session_state["generic_video_poll_headers_json"] = dumps_json(template.get("headers", {}))
                st.session_state["generic_video_terminal_statuses"] = str(template.get("terminal_statuses", TOKENROUTER_DEFAULT_TERMINAL_STATUSES))
                st.rerun()

    st.caption("JSON 输入支持 `//` 和 `/* ... */` 注释；最大轮询次数填 0 表示不限制。")

    create_method_col, create_url_col = st.columns([1, 3])
    with create_method_col:
        create_method = st.selectbox(
            "创建 Method",
            options=["POST", "PUT", "PATCH", "GET"],
            key="generic_video_create_method",
        )
    with create_url_col:
        create_url = _dynamic_text_area(
            "创建请求 URL",
            "generic_video_create_url",
            TOKENROUTER_CREATE_URL,
            min_height=68,
            max_height=160,
        ).strip()

    headers_text = _dynamic_text_area(
        "创建请求 Headers (JSON object)",
        "generic_video_headers_json",
        json.dumps(_tokenrouter_default_headers(api_key), ensure_ascii=False, indent=2),
        min_height=100,
        max_height=320,
    )
    default_body_text = json.dumps(TOKENROUTER_DEFAULT_BODY, ensure_ascii=False, indent=2)
    st.session_state.setdefault("generic_video_body_json", default_body_text)
    body_text = _dynamic_text_area(
        "创建请求 Body (JSON)",
        "generic_video_body_json",
        default_body_text,
        min_height=160,
        max_height=620,
    )

    field_col1, field_col2, field_col3, field_col4 = st.columns(4)
    with field_col1:
        task_id_path = st.text_input("task_id 路径", key="generic_video_task_id_path")
    with field_col2:
        status_path = st.text_input("status 路径", key="generic_video_status_path")
    with field_col3:
        progress_path = st.text_input("progress 路径", key="generic_video_progress_path")
    with field_col4:
        result_url_path = st.text_input("result_url 路径", key="generic_video_result_url_path")

    poll_method_col, poll_url_col = st.columns([1, 3])
    with poll_method_col:
        poll_method = st.selectbox(
            "轮询 Method",
            options=["GET", "POST", "PUT", "PATCH"],
            key="generic_video_poll_method",
        )
    with poll_url_col:
        poll_url_template = _dynamic_text_area(
            "轮询 URL 模板",
            "generic_video_poll_url_template",
            TOKENROUTER_POLL_URL_TEMPLATE,
            min_height=68,
            max_height=160,
        ).strip()

    poll_headers_text = _dynamic_text_area(
        "轮询 Headers (JSON object)",
        "generic_video_poll_headers_json",
        json.dumps(_tokenrouter_default_headers(api_key), ensure_ascii=False, indent=2),
        min_height=100,
        max_height=320,
    )
    poll_body_text = _dynamic_text_area(
        "轮询 Body 模板 (JSON，可选，支持 {task_id})",
        "generic_video_poll_body_json",
        "",
        min_height=88,
        max_height=420,
    )

    poll_col, interval_col, max_col, terminal_col = st.columns([1, 1, 1, 2])
    with poll_col:
        auto_poll = st.checkbox("创建后自动轮询", key="generic_video_auto_poll")
    with interval_col:
        poll_interval = st.number_input("轮询间隔(秒)", min_value=1, max_value=60, step=1, key="generic_video_poll_interval")
    with max_col:
        poll_times = st.number_input("最大轮询次数(0=不限制)", min_value=0, max_value=10000, step=1, key="generic_video_poll_times")
    with terminal_col:
        terminal_statuses_text = st.text_input(
            "结束状态(逗号分隔)",
            key="generic_video_terminal_statuses",
        )

    action_col, query_col = st.columns(2)
    with action_col:
        if st.button("发送创建请求", type="primary", width="stretch", key="generic_video_create_btn"):
            try:
                headers = _parse_json_object(headers_text, "创建请求 Headers")
                body = _parse_json_value(body_text, "创建请求 Body")
            except Exception as exc:
                st.error(str(exc))
                return
            prompt = body.get("prompt", "") if isinstance(body, dict) else ""
            cases = [default_case("video", str(prompt or ""))]
            created_count = 0
            for index, case in enumerate(cases, start=1):
                case_body = render_payload_template(body_text, case, _extract_model_from_payload(body))
                create_request = {
                    "method": create_method,
                    "url": create_url,
                    "headers": headers,
                    "payload": case_body,
                }
                try:
                    started_at = time.perf_counter()
                    created = asyncio.run(request_video_json(create_method, create_url, headers, case_body))
                    create_elapsed = round(time.perf_counter() - started_at, 3)
                except Exception as exc:
                    _log_video_request(
                        mode="generic",
                        phase="create",
                        provider="Generic HTTP",
                        workflow="Generic",
                        request=create_request,
                        response=None,
                        elapsed_seconds=None,
                        error=str(exc),
                    )
                    st.error(f"创建请求失败: {exc}")
                    continue

                st.session_state["generic_video_create_response"] = _render_response_json(created)
                info = _extract_generic_task_info(created, task_id_path, status_path, progress_path, result_url_path)
                _log_video_request(
                    mode="generic",
                    phase="create",
                    provider="Generic HTTP",
                    workflow="Generic",
                    task_id=info["task_id"],
                    status=info["status"] or "SUBMITTED",
                    request=create_request,
                    response=created,
                    elapsed_seconds=create_elapsed,
                    error="",
                )
                if info["task_id"]:
                    st.session_state["generic_video_task_id"] = info["task_id"]
                    created_count += 1
                else:
                    st.warning(f"第 {index} 条创建成功，但未按路径解析到 task_id。")

                save_task_history(
                    source="video",
                    provider="Generic HTTP",
                    workflow="Generic",
                    base_url=create_url,
                    model=_extract_model_from_payload(case_body),
                    payload=created,
                    task_id=info["task_id"],
                    status=info["status"] or "SUBMITTED",
                    progress=info["progress"],
                    duration_seconds=create_elapsed,
                    result_url=info["result_url"],
                    result_urls=info["result_url"],
                )
                output_preview = _compact_response_preview(created, max_chars=4000)
                check_status, check_error = evaluate_expected_checks(
                    case,
                    output_text=output_preview,
                    output_count=1 if info["result_url"] else 0,
                    payload=created,
                )
                row_status = "success" if info["task_id"] else "no_task_id"
                if check_status == "fail" and row_status == "success":
                    row_status = "check_failed"
                append_result_rows(
                    [
                        {
                            "timestamp": utc_now_iso(),
                            "source": "video",
                            "provider": "Generic HTTP",
                            "base_url": create_url,
                            "model": _extract_model_from_payload(case_body),
                            **case_metadata(case),
                            "status": row_status,
                            "total_time": create_elapsed,
                            "create_time": create_elapsed,
                            "terminal_status": info["status"] or "SUBMITTED",
                            "output_count": 1 if info["result_url"] else 0,
                            "total_tokens": 0,
                            "scenario": "generic_video_create",
                            "concurrent": 1,
                            "request_index": index,
                            "input_text": json.dumps(case_body, ensure_ascii=False) if case_body is not None else "",
                            "output_text": output_preview,
                            "check_status": check_status,
                            "check_error": check_error,
                            "error": "" if info["task_id"] else "创建成功，但未按路径解析到 task_id",
                            "start_at": utc_now_iso(),
                            "end_at": utc_now_iso(),
                        }
                    ]
                )

                if auto_poll and info["task_id"]:
                    _poll_generic_video_task(
                        task_id=info["task_id"],
                        poll_method=poll_method,
                        poll_url_template=poll_url_template,
                        poll_headers_text=poll_headers_text,
                        poll_body_text=poll_body_text,
                        task_id_path=task_id_path,
                        status_path=status_path,
                        progress_path=progress_path,
                        result_url_path=result_url_path,
                        terminal_statuses_text=terminal_statuses_text,
                        poll_interval=int(poll_interval),
                        poll_times=_normalize_poll_times(poll_times),
                        model=_extract_model_from_payload(case_body),
                        status_sink=None,
                    )
            st.success(f"创建完成：成功解析 task_id {created_count} / 总数 {len(cases)}")

    with query_col:
        st.text_input("task_id", key="generic_video_task_id")
        if st.button("手动轮询一次", width="stretch", key="generic_video_query_btn"):
            task_id = st.session_state.get("generic_video_task_id", "").strip()
            if not task_id:
                st.error("请先输入 task_id")
                return
            _poll_generic_video_task(
                task_id=task_id,
                poll_method=poll_method,
                poll_url_template=poll_url_template,
                poll_headers_text=poll_headers_text,
                poll_body_text=poll_body_text,
                task_id_path=task_id_path,
                status_path=status_path,
                progress_path=progress_path,
                result_url_path=result_url_path,
                terminal_statuses_text=terminal_statuses_text,
                poll_interval=0,
                poll_times=1,
                model="custom",
                status_sink=None,
            )

    with st.expander("通用并发测试", expanded=False):
        concurrent_col, concurrent_poll_col, concurrent_interval_col, concurrent_times_col = st.columns(4)
        with concurrent_col:
            concurrent = st.number_input("并发数", min_value=1, max_value=100, value=3, step=1, key="generic_video_concurrent")
        with concurrent_poll_col:
            concurrent_auto_poll = st.checkbox("并发创建后轮询", key="generic_video_concurrent_auto_poll")
        with concurrent_interval_col:
            concurrent_poll_interval = st.number_input(
                "并发轮询间隔(秒)",
                min_value=1,
                max_value=60,
                step=1,
                key="generic_video_concurrent_poll_interval",
            )
        with concurrent_times_col:
            concurrent_poll_times = st.number_input(
                "并发最大轮询次数(0=不限制)",
                min_value=0,
                max_value=10000,
                step=1,
                key="generic_video_concurrent_poll_times",
            )

        status_placeholder = st.empty()
        count_placeholder = st.empty()
        response_placeholder = st.empty()
        if st.button("开始通用并发测试", type="primary", width="stretch", key="generic_video_concurrent_btn"):
            try:
                headers = _parse_json_object(headers_text, "创建请求 Headers")
                body = _parse_json_value(body_text, "创建请求 Body")
            except Exception as exc:
                st.error(str(exc))
                return

            with st.spinner("正在并发发送创建请求..."):
                rows = asyncio.run(
                    request_video_json_concurrently(create_method, create_url, headers, body, int(concurrent))
                )

            _refresh_total_elapsed(rows)
            for row in rows:
                created_payload = row.get("create_response") if isinstance(row.get("create_response"), dict) else {}
                info = _extract_generic_task_info(created_payload, task_id_path, status_path, progress_path, result_url_path)
                row["task_id"] = info["task_id"]
                row["status"] = info["status"] or row.get("status", "")
                row["progress"] = info["progress"] or row.get("progress", "")
                row["result_url"] = info["result_url"]
                _log_video_request(
                    mode="generic",
                    phase="create",
                    provider="Generic HTTP",
                    workflow="Generic / Concurrency",
                    request_index=row.get("request_index", ""),
                    task_id=info["task_id"],
                    status=str(row.get("status") or row.get("create_status") or ""),
                    progress=str(row.get("progress") or ""),
                    request=row.get("create_request", {}),
                    response=created_payload,
                    elapsed_seconds=row.get("create_elapsed"),
                    total_elapsed_seconds=row.get("total_elapsed_seconds"),
                    error=str(row.get("error") or ""),
                )
                history_task_id = info["task_id"] or f"generic_video_concurrency_{int(time.time())}_{row.get('request_index', '')}"
                save_task_history(
                    source="video",
                    provider="Generic HTTP",
                    workflow="Generic / Concurrency",
                    base_url=create_url,
                    model="custom",
                    payload=created_payload,
                    task_id=history_task_id,
                    status=str(row.get("status") or row.get("create_status") or ""),
                    progress=str(row.get("progress") or ""),
                    duration_seconds=row.get("create_elapsed") if isinstance(row.get("create_elapsed"), (int, float)) else None,
                    result_url=str(row.get("result_url") or ""),
                    result_urls=str(row.get("result_url") or ""),
                    error=str(row.get("error") or ""),
                )
                append_result_rows(
                    [
                        {
                            "timestamp": utc_now_iso(),
                            "source": "video",
                            "provider": "Generic HTTP",
                            "base_url": create_url,
                            "model": "custom",
                            "status": "success" if row.get("create_status") == "CREATED" else "error",
                            "total_time": row.get("create_elapsed"),
                            "create_time": row.get("create_elapsed"),
                            "terminal_status": str(row.get("status") or row.get("create_status") or ""),
                            "output_count": 1 if row.get("result_url") else 0,
                            "total_tokens": 0,
                            "scenario": "generic_video_create",
                            "concurrent": int(concurrent),
                            "request_index": row.get("request_index", ""),
                            "input_text": json.dumps(body, ensure_ascii=False) if body is not None else "",
                            "output_text": _compact_response_preview(created_payload, max_chars=4000),
                            "error": str(row.get("error") or ""),
                            "start_at": utc_now_iso(),
                            "end_at": utc_now_iso(),
                        }
                    ]
                )

            st.session_state["generic_video_concurrency_rows"] = rows
            status_placeholder.dataframe(_video_concurrency_status_rows(rows), width="stretch", hide_index=True)
            _render_status_counts(rows, count_placeholder)

            if concurrent_auto_poll:
                _poll_generic_video_rows(
                    rows=rows,
                    poll_method=poll_method,
                    poll_url_template=poll_url_template,
                    poll_headers_text=poll_headers_text,
                    poll_body_text=poll_body_text,
                    task_id_path=task_id_path,
                    status_path=status_path,
                    progress_path=progress_path,
                    result_url_path=result_url_path,
                    terminal_statuses_text=terminal_statuses_text,
                    poll_interval=int(concurrent_poll_interval),
                    poll_times=_normalize_poll_times(concurrent_poll_times),
                    status_placeholder=status_placeholder,
                    count_placeholder=count_placeholder,
                    response_placeholder=response_placeholder,
                )

            completed = sum(1 for row in rows if _is_terminal_success(str(row.get("status") or "")))
            failed = sum(1 for row in rows if _is_terminal_failure(str(row.get("status") or "")) or bool(row.get("error")))
            status_summary = ", ".join(f"{item['status']}={item['count']}" for item in _status_counts(rows))
            st.success(f"通用并发测试完成：成功 {completed} / 失败 {failed} / 总数 {len(rows)} | {status_summary}")

        if st.button("手动轮询所有任务一次", width="stretch", key="generic_video_concurrent_poll_once_btn"):
            rows = st.session_state.get("generic_video_concurrency_rows", [])
            if not rows:
                st.warning("暂无并发任务可轮询。")
            else:
                _poll_generic_video_rows(
                    rows=rows,
                    poll_method=poll_method,
                    poll_url_template=poll_url_template,
                    poll_headers_text=poll_headers_text,
                    poll_body_text=poll_body_text,
                    task_id_path=task_id_path,
                    status_path=status_path,
                    progress_path=progress_path,
                    result_url_path=result_url_path,
                    terminal_statuses_text=terminal_statuses_text,
                    poll_interval=0,
                    poll_times=1,
                    status_placeholder=status_placeholder,
                    count_placeholder=count_placeholder,
                    response_placeholder=response_placeholder,
                    include_terminal=True,
                )

        existing_rows = st.session_state.get("generic_video_concurrency_rows", [])
        if existing_rows:
            status_placeholder.dataframe(_video_concurrency_status_rows(existing_rows), width="stretch", hide_index=True)
            _render_status_counts(existing_rows, count_placeholder)
            with response_placeholder.container():
                _render_concurrency_poll_responses(existing_rows, "最近并发轮询返回参数")

    with st.expander("通用创建响应 JSON"):
        raw = st.session_state.get("generic_video_create_response", "")
        st.code(raw, language="json") if raw else st.caption("尚未发送创建请求。")

    with st.expander("通用轮询响应 JSON"):
        raw = st.session_state.get("generic_video_query_response", "")
        st.code(raw, language="json") if raw else st.caption("尚未轮询任务。")

    with st.expander("视频任务状态历史列表（本地）"):
        render_task_history("video")

    with st.expander("视频产物文件浏览器"):
        render_artifact_browser("video")


def _terminal_statuses(raw_text: str) -> set[str]:
    return {item.strip().upper() for item in raw_text.split(",") if item.strip()}


def _is_terminal_success(status: str) -> bool:
    return status.strip().upper() in {"SUCCESS", "SUCCEEDED", "COMPLETED", "COMPLETE", "DONE"}


def _is_terminal_failure(status: str) -> bool:
    return status.strip().upper() in {"FAILURE", "FAILED", "ERROR", "CANCELLED", "CANCELED"}


def _render_template(raw_text: str, task_id: str) -> str:
    return raw_text.replace("{task_id}", task_id)


def _normalize_poll_times(raw_value: int | float) -> int:
    value = int(raw_value)
    return UNLIMITED_POLL_SENTINEL if value <= 0 else value


def _poll_body_from_template(raw_text: str, task_id: str) -> object | None:
    rendered = _render_template(raw_text, task_id).strip()
    if not rendered:
        return None
    return _parse_json_value(rendered, "轮询 Body")


def _poll_generic_video_task(
    task_id: str,
    poll_method: str,
    poll_url_template: str,
    poll_headers_text: str,
    poll_body_text: str,
    task_id_path: str,
    status_path: str,
    progress_path: str,
    result_url_path: str,
    terminal_statuses_text: str,
    poll_interval: int,
    poll_times: int,
    model: str,
    status_sink: object | None,
) -> None:
    terminal_statuses = _terminal_statuses(terminal_statuses_text)
    status_placeholder = status_sink if status_sink is not None else st.empty()
    response_placeholder = st.empty()
    loop_started_at = time.monotonic()
    for index in range(poll_times):
        if time.monotonic() - loop_started_at > MAX_POLL_DURATION_SECONDS:
            status_placeholder.warning("轮询已达到 30 分钟保护上限，自动停止。")
            break
        if poll_interval > 0 and index > 0:
            time.sleep(poll_interval)
        poll_request: dict[str, object] = {}
        try:
            poll_headers = _parse_json_object(poll_headers_text, "轮询 Headers")
            poll_body = _poll_body_from_template(poll_body_text, task_id)
            poll_request = {
                "method": poll_method,
                "url": _render_template(poll_url_template, task_id),
                "headers": poll_headers,
                "payload": poll_body,
            }
            started_at = time.perf_counter()
            queried = asyncio.run(
                request_video_json(
                    poll_method,
                    str(poll_request["url"]),
                    poll_headers,
                    poll_body,
                )
            )
            poll_elapsed = round(time.perf_counter() - started_at, 3)
        except Exception as exc:
            _log_video_request(
                mode="generic",
                phase="poll",
                provider="Generic HTTP",
                workflow="Generic",
                task_id=task_id,
                request=poll_request,
                response=None,
                elapsed_seconds=None,
                error=str(exc),
            )
            status_placeholder.error(f"轮询失败: {exc}")
            return

        st.session_state["generic_video_query_response"] = _render_response_json(queried)
        info = _extract_generic_task_info(queried, task_id_path, status_path, progress_path, result_url_path)
        effective_task_id = info["task_id"] or task_id
        _log_video_request(
            mode="generic",
            phase="poll",
            provider="Generic HTTP",
            workflow="Generic",
            task_id=effective_task_id,
            status=info["status"],
            progress=info["progress"],
            request=poll_request,
            response=queried,
            elapsed_seconds=poll_elapsed,
            error="",
        )
        artifact_path = ""
        if _is_terminal_success(info["status"]) and info["result_url"]:
            artifact_path = save_video_result_to_local(
                provider="Generic HTTP",
                model=model,
                task_id=effective_task_id,
                result_url=info["result_url"],
            )
        save_task_history(
            source="video",
            provider="Generic HTTP",
            workflow="Generic",
            base_url=poll_url_template,
            model=model,
            payload=queried,
            task_id=effective_task_id,
            status=info["status"],
            progress=info["progress"],
            duration_seconds=poll_elapsed,
            result_url=info["result_url"],
            result_urls=info["result_url"],
            artifact_paths=artifact_path,
        )
        append_result_rows(
            [
                {
                    "timestamp": utc_now_iso(),
                    "source": "video",
                    "provider": "Generic HTTP",
                    "base_url": poll_url_template,
                    "model": model,
                    "status": "success" if _is_terminal_success(info["status"]) else "running",
                    "total_time": poll_elapsed,
                    "poll_count": index + 1,
                    "terminal_status": info["status"],
                    "output_count": 1 if info["result_url"] else 0,
                    "total_tokens": 0,
                    "scenario": "generic_video_poll",
                    "concurrent": 1,
                    "request_index": index + 1,
                    "input_text": task_id,
                    "output_text": _compact_response_preview(queried, max_chars=4000),
                    "artifact_paths": artifact_path,
                    "error": "",
                    "start_at": utc_now_iso(),
                    "end_at": utc_now_iso(),
                }
            ]
        )
        message = f"轮询状态: {info['status'] or 'UNKNOWN'} | 进度: {info['progress'] or 'N/A'}"
        status_placeholder.info(message)
        response_placeholder.code(_render_response_json(queried), language="json")
        if info["status"].upper() in terminal_statuses:
            break


def _poll_generic_video_rows(
    rows: list[dict[str, object]],
    poll_method: str,
    poll_url_template: str,
    poll_headers_text: str,
    poll_body_text: str,
    task_id_path: str,
    status_path: str,
    progress_path: str,
    result_url_path: str,
    terminal_statuses_text: str,
    poll_interval: int,
    poll_times: int,
    status_placeholder: object,
    count_placeholder: object | None = None,
    response_placeholder: object | None = None,
    include_terminal: bool = False,
) -> None:
    terminal_statuses = _terminal_statuses(terminal_statuses_text)
    try:
        poll_headers = _parse_json_object(poll_headers_text, "轮询 Headers")
    except Exception as exc:
        st.error(str(exc))
        return

    loop_started_at = time.monotonic()
    for _ in range(poll_times):
        if time.monotonic() - loop_started_at > MAX_POLL_DURATION_SECONDS:
            st.warning("并发轮询已达到 30 分钟保护上限，自动停止。")
            break
        active_rows = [
            row
            for row in rows
            if str(row.get("task_id") or "").strip()
            and (include_terminal or str(row.get("status") or "").strip().upper() not in terminal_statuses)
        ]
        if not active_rows:
            break
        if poll_interval > 0:
            time.sleep(poll_interval)

        requests: list[dict[str, object]] = []
        for row in active_rows:
            task_id = str(row.get("task_id") or "")
            try:
                poll_body = _poll_body_from_template(poll_body_text, task_id)
            except Exception as exc:
                row["error"] = str(exc)
                continue
            requests.append(
                {
                    "task_id": task_id,
                    "method": poll_method,
                    "url": _render_template(poll_url_template, task_id),
                    "headers": poll_headers,
                    "payload": poll_body,
                }
            )

        queried_by_task_id = asyncio.run(query_video_json_concurrently(requests))
        for row in rows:
            task_id = str(row.get("task_id") or "")
            if task_id not in queried_by_task_id:
                continue
            queried = queried_by_task_id[task_id]
            if "error" in queried:
                row["error"] = str(queried.get("error") or "")
                row["poll_elapsed"] = queried.get("poll_elapsed", "")
                row["status"] = "QUERY_FAILED"
                row["query_response"] = queried
                row["poll_response"] = _compact_response_preview(queried)
                _refresh_total_elapsed([row])
                _log_video_request(
                    mode="generic",
                    phase="poll",
                    provider="Generic HTTP",
                    workflow="Generic / Concurrency",
                    request_index=row.get("request_index", ""),
                    task_id=task_id,
                    status="QUERY_FAILED",
                    request=queried.get("_request", {}),
                    response=queried,
                    elapsed_seconds=queried.get("poll_elapsed"),
                    total_elapsed_seconds=row.get("total_elapsed_seconds"),
                    error=str(queried.get("error") or ""),
                )
                continue

            row["query_response"] = queried
            row["poll_response"] = _compact_response_preview(queried)
            row["poll_elapsed"] = queried.get("_poll_elapsed", "")
            info = _extract_generic_task_info(queried, task_id_path, status_path, progress_path, result_url_path)
            row["status"] = info["status"]
            row["progress"] = info["progress"]
            row["result_url"] = info["result_url"]
            _refresh_total_elapsed([row])
            _log_video_request(
                mode="generic",
                phase="poll",
                provider="Generic HTTP",
                workflow="Generic / Concurrency",
                request_index=row.get("request_index", ""),
                task_id=task_id,
                status=info["status"],
                progress=info["progress"],
                request=queried.get("_request", {}),
                response=queried,
                elapsed_seconds=row.get("poll_elapsed"),
                total_elapsed_seconds=row.get("total_elapsed_seconds"),
                error="",
            )

            artifact_path = ""
            if _is_terminal_success(info["status"]) and info["result_url"]:
                artifact_path = save_video_result_to_local(
                    provider="Generic HTTP",
                    model="custom",
                    task_id=task_id,
                    result_url=info["result_url"],
                )
            save_task_history(
                source="video",
                provider="Generic HTTP",
                workflow="Generic / Concurrency",
                base_url=poll_url_template,
                model="custom",
                payload=queried,
                task_id=task_id,
                status=info["status"],
                progress=info["progress"],
                duration_seconds=row.get("poll_elapsed") if isinstance(row.get("poll_elapsed"), (int, float)) else None,
                result_url=info["result_url"],
                result_urls=info["result_url"],
                artifact_paths=artifact_path,
                error=str(row.get("error") or ""),
            )
            append_result_rows(
                [
                    {
                        "timestamp": utc_now_iso(),
                        "source": "video",
                        "provider": "Generic HTTP",
                        "base_url": poll_url_template,
                        "model": "custom",
                        "status": "success" if _is_terminal_success(info["status"]) else "running",
                        "total_time": row.get("total_elapsed_seconds") or row.get("poll_elapsed"),
                        "poll_count": "",
                        "terminal_status": info["status"],
                        "output_count": 1 if info["result_url"] else 0,
                        "total_tokens": 0,
                        "scenario": "generic_video_poll",
                        "concurrent": len(rows),
                        "request_index": row.get("request_index", ""),
                        "input_text": task_id,
                        "output_text": _compact_response_preview(queried, max_chars=4000),
                        "artifact_paths": artifact_path,
                        "error": str(row.get("error") or ""),
                        "start_at": utc_now_iso(),
                        "end_at": utc_now_iso(),
                    }
                ]
            )

        st.session_state["generic_video_concurrency_rows"] = rows
        status_placeholder.dataframe(_video_concurrency_status_rows(rows), width="stretch", hide_index=True)
        _render_status_counts(rows, count_placeholder)
        if response_placeholder is not None:
            with response_placeholder.container():
                _render_concurrency_poll_responses(rows, "最近并发轮询返回参数")


def _refresh_total_elapsed(rows: list[dict[str, object]]) -> None:
    now = time.time()
    for row in rows:
        status = str(row.get("status") or row.get("create_status") or "").strip().upper()
        if row.get("error") and not status:
            status = "ERROR"
        is_terminal = status in KNOWN_TERMINAL_STATUSES
        if is_terminal and row.get("total_elapsed_finalized"):
            continue

        started_at = row.get("task_started_at")
        if isinstance(started_at, (int, float)):
            row["total_elapsed_seconds"] = round(max(0.0, now - float(started_at)), 3)
        elif isinstance(row.get("create_elapsed"), (int, float)):
            row["total_elapsed_seconds"] = row.get("create_elapsed")

        if is_terminal:
            row["total_elapsed_finalized"] = True


def _video_concurrency_status_rows(rows: list[dict[str, object]]) -> list[dict[str, object]]:
    _refresh_total_elapsed(rows)
    return [
        {
            "#": row.get("request_index", ""),
            "task_id": row.get("task_id", ""),
            "创建": row.get("create_status", ""),
            "状态": row.get("status", ""),
            "进度": row.get("progress", ""),
            "总耗时(s)": row.get("total_elapsed_seconds", ""),
            "创建耗时(s)": row.get("create_elapsed", ""),
            "查询耗时(s)": row.get("poll_elapsed", ""),
            "轮询返回": row.get("poll_response", ""),
            "result_url": row.get("result_url", ""),
            "错误": row.get("error", ""),
        }
        for row in rows
    ]


def _status_bucket(row: dict[str, object]) -> str:
    status = str(row.get("status") or "").strip()
    if status:
        return status.upper()
    create_status = str(row.get("create_status") or "").strip()
    if create_status:
        return create_status.upper()
    if row.get("error"):
        return "ERROR"
    return "UNKNOWN"


def _status_counts(rows: list[dict[str, object]]) -> list[dict[str, object]]:
    counts: dict[str, int] = {}
    for row in rows:
        bucket = _status_bucket(row)
        counts[bucket] = counts.get(bucket, 0) + 1
    return [{"status": status, "count": count} for status, count in sorted(counts.items())]


def _render_status_counts(rows: list[dict[str, object]], placeholder: object | None = None) -> None:
    if not rows:
        return
    counts = _status_counts(rows)
    if placeholder is None:
        st.dataframe(counts, width="stretch", hide_index=True)
        return
    with placeholder.container():
        st.caption("Status 数量统计")
        st.dataframe(counts, width="stretch", hide_index=True)


def render_video_module(base_url: str, api_key: str, available_models: list[str], model_catalog: dict[str, list[str]]) -> None:
    st.subheader("视频模型测试")
    st.caption("通用 HTTP 视频任务测试，支持异步创建、轮询、并发、状态历史和本地产物浏览。")

    _render_generic_video_module(base_url, api_key)
