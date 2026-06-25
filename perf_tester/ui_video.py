from __future__ import annotations

import asyncio
import json
import re
import time

import streamlit as st

from .ui_task_history import render_artifact_browser, render_task_history, save_task_history, save_video_result_to_local
from .storage import append_video_request_log
from .video_models import (
    create_video_task,
    create_video_tasks_concurrently,
    parse_task_id,
    parse_task_info,
    query_video_task,
    query_video_tasks_concurrently,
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


def _ensure_tokenrouter_generic_defaults(api_key: str) -> None:
    old_body = '{\n  "model": "your-video-model",\n  "prompt": "A cinematic video prompt"\n}'
    if "generic_video_create_url" not in st.session_state:
        _apply_tokenrouter_generic_defaults(api_key)
        return
    if st.session_state.get("generic_video_body_json") == old_body:
        _apply_tokenrouter_generic_defaults(api_key)
        return
    defaults: dict[str, object] = {
        "generic_video_task_id_path": "data.task_id",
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


def _apply_video_official_example(provider: str, workflow: str) -> None:
    if provider == "Hailuo" and workflow == "Text to Video":
        st.session_state["video_model_select"] = "MiniMax-Hailuo-2.3"
        st.session_state["video_prompt"] = "A white fox running across a snowy field, cinematic motion and soft lighting"
        st.session_state["video_size"] = "768P"
        st.session_state["video_duration"] = 6
        st.session_state["video_metadata_json"] = "{}"
    elif provider == "Hailuo" and workflow == "Image to Video":
        st.session_state["video_model_select"] = "I2V-01"
        st.session_state["video_prompt"] = "A subtle blink, gentle head movement, and a slow push-in camera"
        st.session_state["video_first_frame_image"] = "https://example.com/source.png"
        st.session_state["video_size"] = "768P"
        st.session_state["video_duration"] = 6
        st.session_state["video_metadata_json"] = "{}"
    elif provider == "Kling" and workflow == "Text to Video":
        st.session_state["video_model_select"] = "kling-v3"
        st.session_state["video_prompt"] = "A silver robot walking through a rainy neon alley"
        st.session_state["video_size"] = "720P"
        st.session_state["video_duration"] = 5
        st.session_state["video_metadata_json"] = '{\n  "mode": "pro",\n  "aspect_ratio": "16:9",\n  "sound": "on",\n  "negative_prompt": "blurry, low quality"\n}'
    elif provider == "Kling" and workflow == "Image to Video":
        st.session_state["video_model_select"] = "kling-v2-6"
        st.session_state["video_prompt"] = "The girl smiles slightly and the camera slowly pushes in"
        st.session_state["video_image"] = "https://example.com/portrait.png"
        st.session_state["video_size"] = "720P"
        st.session_state["video_duration"] = 5
        st.session_state["video_metadata_json"] = '{\n  "mode": "pro",\n  "sound": "off",\n  "negative_prompt": "flicker, blur"\n}'
    elif provider == "Seedance" and workflow == "Text to Video":
        st.session_state["video_model_select"] = "doubao-seedance-1-0-lite-t2v"
        st.session_state["video_prompt"] = "A vintage sports car driving along a coastal road at sunset"
        st.session_state["video_size"] = "1080P"
        st.session_state["video_duration"] = 5
        st.session_state["video_metadata_json"] = '{\n  "duration": 5,\n  "resolution": "1080p",\n  "ratio": "16:9",\n  "generate_audio": true\n}'
    elif provider == "Seedance" and workflow == "Image to Video":
        st.session_state["video_model_select"] = "doubao-seedance-1-0-lite-i2v"
        st.session_state["video_prompt"] = "The subject looks up toward the camera while hair moves gently in the wind"
        st.session_state["video_images_text"] = "https://example.com/input-image.png"
        st.session_state["video_size"] = "720P"
        st.session_state["video_duration"] = 5
        st.session_state["video_metadata_json"] = '{\n  "duration": 5,\n  "resolution": "720p",\n  "ratio": "9:16"\n}'
    elif provider == "Seedance" and workflow == "Seedance Multimodal":
        st.session_state["video_model_select"] = "dreamina-seedance-2-0-260128"
        st.session_state["video_prompt"] = "Use the first-person POV framing from [Video 1] throughout, and use [Audio 1] as the background music throughout. First-person POV fruit tea promotional ad."
        st.session_state["video_images_text"] = "https://ark-doc.tos-ap-southeast-1.bytepluses.com/doc_image/r2v_tea_pic1.jpg\nhttps://ark-doc.tos-ap-southeast-1.bytepluses.com/doc_image/r2v_tea_pic2.jpg"
        st.session_state["video_audios_text"] = "https://ark-doc.tos-ap-southeast-1.bytepluses.com/doc_audio/r2v_tea_audio1.mp3"
        st.session_state["video_videos_text"] = "https://ark-doc.tos-ap-southeast-1.bytepluses.com/doc_video/r2v_tea_video1.mp4"
        st.session_state["video_size"] = "1080P"
        st.session_state["video_duration"] = 10
        st.session_state["video_metadata_json"] = '{\n  "duration": 10,\n  "resolution": "1080p"\n}'
    elif provider == "Happyhorse" and workflow == "Text to Video":
        st.session_state["video_model_select"] = "happyhorse-1.0-t2v"
        st.session_state["video_prompt"] = "An astronaut cat dances on the moon, sci-fi style, high definition."
        st.session_state["video_size"] = "1920*1080"
        st.session_state["video_duration"] = 5
        st.session_state["video_metadata_json"] = "{}"
    elif provider == "Happyhorse" and workflow == "Image to Video":
        st.session_state["video_model_select"] = "happyhorse-1.0-i2v"
        st.session_state["video_prompt"] = "Make the cat in the picture move naturally and smoothly."
        st.session_state["video_input_reference"] = "https://example.com/images/cat.png"
        st.session_state["video_size"] = "720P"
        st.session_state["video_duration"] = 5
        st.session_state["video_metadata_json"] = "{}"


def _split_url_lines(raw_text: str) -> list[str]:
    return [line.strip() for line in raw_text.splitlines() if line.strip()]


def _parse_metadata_json(raw_text: str) -> dict[str, object]:
    text = raw_text.strip()
    if not text:
        return {}
    parsed = json.loads(text)
    if not isinstance(parsed, dict):
        raise ValueError("metadata 必须是 JSON 对象")
    return parsed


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
    st.markdown("#### 通用 HTTP 视频任务测试")
    st.caption("默认按 TokenRouter 视频接口填充，也可手动改成任意异步视频生成 HTTP 接口。字段路径支持 `data.task_id` 或 `data.items[0].url` 这类写法。")

    _ensure_tokenrouter_generic_defaults(api_key)

    if st.button("一键填充 TokenRouter 默认参数", width="stretch", key="fill_tokenrouter_video_defaults_btn"):
        _apply_tokenrouter_generic_defaults(api_key)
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
        create_url = st.text_input("创建请求 URL", key="generic_video_create_url")

    headers_text = st.text_area("创建请求 Headers (JSON object)", height=120, key="generic_video_headers_json")
    body_text = st.text_area("创建请求 Body (JSON)", height=180, key="generic_video_body_json")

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
        poll_url_template = st.text_input("轮询 URL 模板", key="generic_video_poll_url_template")

    poll_headers_text = st.text_area("轮询 Headers (JSON object)", height=100, key="generic_video_poll_headers_json")
    poll_body_text = st.text_area(
        "轮询 Body 模板 (JSON，可选，支持 {task_id})",
        height=100,
        key="generic_video_poll_body_json",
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

            create_request = {
                "method": create_method,
                "url": create_url,
                "headers": headers,
                "payload": body,
            }
            try:
                started_at = time.perf_counter()
                created = asyncio.run(request_video_json(create_method, create_url, headers, body))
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
                return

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
                st.success(f"创建成功，task_id: {info['task_id']}")
            else:
                st.warning("创建成功，但未按路径解析到 task_id。")

            save_task_history(
                source="video",
                provider="Generic HTTP",
                workflow="Generic",
                base_url=create_url,
                model="custom",
                payload=created,
                task_id=info["task_id"],
                status=info["status"] or "SUBMITTED",
                progress=info["progress"],
                duration_seconds=create_elapsed,
                result_url=info["result_url"],
                result_urls=info["result_url"],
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
                    model="custom",
                    status_sink=None,
                )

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
    for index in range(poll_times):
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

    for _ in range(poll_times):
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

        st.session_state["generic_video_concurrency_rows"] = rows
        status_placeholder.dataframe(_video_concurrency_status_rows(rows), width="stretch", hide_index=True)
        _render_status_counts(rows, count_placeholder)
        if response_placeholder is not None:
            with response_placeholder.container():
                _render_concurrency_poll_responses(rows, "最近并发轮询返回参数")


def _poll_compatible_video_rows(
    rows: list[dict[str, object]],
    base_url: str,
    api_key: str,
    provider: str,
    workflow: str,
    model: str,
    poll_interval: int,
    poll_times: int,
    status_placeholder: object,
    count_placeholder: object | None = None,
    response_placeholder: object | None = None,
    include_terminal: bool = False,
) -> None:
    terminal_status = {"SUCCESS", "SUCCEEDED", "FAILURE", "FAILED", "CANCELLED", "CANCELED"}
    for _ in range(poll_times):
        active_task_ids = [
            str(row.get("task_id") or "")
            for row in rows
            if str(row.get("task_id") or "").strip()
            and (include_terminal or str(row.get("status") or "").upper() not in terminal_status)
        ]
        if not active_task_ids:
            break
        if poll_interval > 0:
            time.sleep(poll_interval)

        queried_by_task_id = asyncio.run(
            query_video_tasks_concurrently(base_url=base_url, api_key=api_key, task_ids=active_task_ids)
        )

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
                    mode="openai_compatible",
                    phase="poll",
                    provider=provider,
                    workflow=f"{workflow} / Concurrency",
                    model=model,
                    request_index=row.get("request_index", ""),
                    task_id=task_id,
                    status="QUERY_FAILED",
                    request=queried.get("_request", {}),
                    response=queried,
                    elapsed_seconds=queried.get("poll_elapsed"),
                    total_elapsed_seconds=row.get("total_elapsed_seconds"),
                    error=str(queried.get("error") or ""),
                )
                save_task_history(
                    source="video",
                    provider=provider,
                    workflow=f"{workflow} / Concurrency",
                    base_url=base_url,
                    model=model,
                    task_id=task_id,
                    status="QUERY_FAILED",
                    duration_seconds=queried.get("poll_elapsed") if isinstance(queried.get("poll_elapsed"), (int, float)) else None,
                    error=str(row.get("error") or ""),
                )
                continue

            row["query_response"] = queried
            row["poll_response"] = _compact_response_preview(queried)
            row["poll_elapsed"] = queried.get("_poll_elapsed", "")
            info = parse_task_info(queried)
            row["status"] = info.get("status", "")
            row["progress"] = info.get("progress", "")
            row["result_url"] = info.get("result_url", "")
            _refresh_total_elapsed([row])
            _log_video_request(
                mode="openai_compatible",
                phase="poll",
                provider=provider,
                workflow=f"{workflow} / Concurrency",
                model=model,
                request_index=row.get("request_index", ""),
                task_id=task_id,
                status=info.get("status", ""),
                progress=info.get("progress", ""),
                request=queried.get("_request", {}),
                response=queried,
                elapsed_seconds=row.get("poll_elapsed"),
                total_elapsed_seconds=row.get("total_elapsed_seconds"),
                error="",
            )

            duration_seconds = _extract_video_generation_duration_seconds(queried)
            if duration_seconds is None and isinstance(row.get("poll_elapsed"), (int, float)):
                duration_seconds = float(row["poll_elapsed"])

            artifact_path = ""
            if (info.get("status") or "").upper() in {"SUCCESS", "SUCCEEDED"} and info.get("result_url"):
                artifact_path = save_video_result_to_local(
                    provider=provider,
                    model=model,
                    task_id=task_id,
                    result_url=str(info.get("result_url", "")),
                )
            save_task_history(
                source="video",
                provider=provider,
                workflow=f"{workflow} / Concurrency",
                base_url=base_url,
                model=model,
                payload=queried,
                task_id=task_id,
                status=info.get("status", ""),
                progress=info.get("progress", ""),
                duration_seconds=duration_seconds,
                result_url=info.get("result_url", ""),
                result_urls=info.get("result_url", ""),
                artifact_paths=artifact_path,
                error=str(row.get("error") or ""),
            )

        st.session_state["video_concurrency_rows"] = rows
        status_placeholder.dataframe(_video_concurrency_status_rows(rows), width="stretch", hide_index=True)
        _render_status_counts(rows, count_placeholder)
        if response_placeholder is not None:
            with response_placeholder.container():
                _render_concurrency_poll_responses(rows, "最近并发轮询返回参数")


def _extract_video_generation_duration_seconds(payload: object) -> float | None:
    if not isinstance(payload, dict):
        return None
    data = payload.get("data")
    if not isinstance(data, dict):
        return None
    created_at = data.get("created_at")
    updated_at = data.get("updated_at")
    if isinstance(created_at, (int, float)) and isinstance(updated_at, (int, float)) and updated_at >= created_at:
        return round(float(updated_at - created_at), 3)
    return None


def _build_video_payload(
    selected_model: str,
    prompt: str,
    size: str,
    duration: int,
    metadata_input: str,
    image_input: str,
    first_frame_image: str,
    input_reference: str,
    images_text: str,
    audios_text: str,
    videos_text: str,
) -> dict[str, object]:
    metadata = _parse_metadata_json(metadata_input)
    payload: dict[str, object] = {
        "model": selected_model,
        "prompt": prompt,
        "size": size,
        "duration": int(duration),
    }

    if metadata:
        payload["metadata"] = metadata
    if image_input.strip():
        payload["image"] = image_input.strip()
    if first_frame_image.strip():
        payload["first_frame_image"] = first_frame_image.strip()
    if input_reference.strip():
        payload["input_reference"] = input_reference.strip()

    images = _split_url_lines(images_text)
    audios = _split_url_lines(audios_text)
    videos = _split_url_lines(videos_text)
    if images:
        payload["images"] = images
    if audios:
        payload["audios"] = audios
    if videos:
        payload["videos"] = videos
    return payload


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
    st.caption("支持通用 HTTP 视频任务测试，也保留 OpenAI 兼容视频接口快捷测试。")

    _render_generic_video_module(base_url, api_key)

    st.divider()
    st.markdown("#### OpenAI 兼容快捷模式")
    st.caption("默认使用 POST /v1/video/generations 与 GET /v1/video/generations/{task_id}。")

    provider = st.selectbox(
        "Provider",
        options=["Kling", "Hailuo", "Seedance", "Happyhorse", "Custom"],
        key="video_provider",
    )

    default_models = {
        "Kling": ["kling-v3", "kling-v2-6"],
        "Hailuo": ["MiniMax-Hailuo-2.3", "I2V-01"],
        "Seedance": ["doubao-seedance-1-0-lite-t2v", "doubao-seedance-1-0-lite-i2v", "dreamina-seedance-2-0-260128"],
        "Happyhorse": ["happyhorse-1.0-t2v", "happyhorse-1.0-i2v"],
        "Custom": [],
    }

    workflow = st.radio(
        "工作流",
        options=["Text to Video", "Image to Video", "Seedance Multimodal"],
        key="video_workflow",
    )

    if st.button("一键填充官方示例参数", width="stretch", key="fill_video_example_btn"):
        _apply_video_official_example(provider, workflow)
        st.rerun()

    preferred_video_models = model_catalog.get("video", []) if isinstance(model_catalog, dict) else []
    model_options = preferred_video_models[:] if preferred_video_models else (available_models[:] if available_models else [])
    for candidate in default_models.get(provider, []):
        if candidate not in model_options:
            model_options.append(candidate)
    if not model_options:
        model_options = ["kling-v3"]

    selected_model = st.selectbox("视频模型", options=model_options, key="video_model_select")
    prompt = st.text_area(
        "视频 Prompt",
        height=110,
        key="video_prompt",
    )

    size = st.text_input("size", key="video_size")
    duration = st.number_input("duration (seconds)", min_value=1, max_value=30, step=1, key="video_duration")

    image_input = st.text_input("image (Kling 常用)", key="video_image")
    first_frame_image = st.text_input("first_frame_image (Hailuo 常用)", key="video_first_frame_image")
    input_reference = st.text_input("input_reference (Happyhorse 常用)", key="video_input_reference")

    images_text = st.text_area(
        "images (Seedance 等，多行 URL)",
        height=80,
        key="video_images_text",
    )
    audios_text = st.text_area("audios (多行 URL)", height=60, key="video_audios_text")
    videos_text = st.text_area("videos (多行 URL)", height=60, key="video_videos_text")

    default_metadata = {
        "Kling": '{\n  "mode": "pro",\n  "aspect_ratio": "16:9",\n  "sound": "on"\n}',
        "Hailuo": "{}",
        "Seedance": '{\n  "duration": 5,\n  "resolution": "720p",\n  "ratio": "16:9"\n}',
        "Happyhorse": "{}",
        "Custom": "{}",
    }
    if not st.session_state.get("video_metadata_json", "").strip():
        st.session_state["video_metadata_json"] = default_metadata.get(provider, "{}")
    metadata_input = st.text_area(
        "metadata (JSON object)",
        height=140,
        key="video_metadata_json",
    )

    poll_col, interval_col, max_col = st.columns([1, 1, 1])
    with poll_col:
        auto_poll = st.checkbox("创建后自动轮询", key="video_auto_poll")
    with interval_col:
        poll_interval = st.number_input("轮询间隔(秒)", min_value=1, max_value=30, step=1, key="video_poll_interval")
    with max_col:
        poll_times = st.number_input("最大轮询次数(0=不限制)", min_value=0, max_value=10000, step=1, key="video_poll_times")

    create_col, query_col = st.columns(2)

    with create_col:
        if st.button("创建视频任务", type="primary", width="stretch", key="create_video_task_btn"):
            if not base_url.strip():
                st.error("请先填写 Base URL")
                return
            if not api_key.strip():
                st.error("请先填写 API Key")
                return
            if not selected_model.strip():
                st.error("视频模型不能为空")
                return
            if not prompt.strip():
                st.error("Prompt 不能为空")
                return

            try:
                payload = _build_video_payload(
                    selected_model=selected_model,
                    prompt=prompt,
                    size=size,
                    duration=int(duration),
                    metadata_input=metadata_input,
                    image_input=image_input,
                    first_frame_image=first_frame_image,
                    input_reference=input_reference,
                    images_text=images_text,
                    audios_text=audios_text,
                    videos_text=videos_text,
                )
            except Exception as exc:
                st.error(f"metadata JSON 解析失败: {exc}")
                return

            create_request = {
                "method": "POST",
                "url": f"{base_url.strip().rstrip('/')}/v1/video/generations",
                "headers": {
                    "Authorization": f"Bearer {api_key.strip()}",
                    "Content-Type": "application/json",
                },
                "payload": payload,
            }
            with st.spinner("正在创建视频任务..."):
                try:
                    started_at = time.perf_counter()
                    created = asyncio.run(create_video_task(base_url=base_url, api_key=api_key, payload=payload))
                    create_elapsed = round(time.perf_counter() - started_at, 3)
                except Exception as exc:
                    _log_video_request(
                        mode="openai_compatible",
                        phase="create",
                        provider=provider,
                        workflow=workflow,
                        model=selected_model,
                        request=create_request,
                        response=None,
                        elapsed_seconds=None,
                        error=str(exc),
                    )
                    st.error(f"创建失败: {exc}")
                    return

            st.session_state["video_create_response"] = json.dumps(created, ensure_ascii=False, indent=2)
            task_id = parse_task_id(created)
            _log_video_request(
                mode="openai_compatible",
                phase="create",
                provider=provider,
                workflow=workflow,
                model=selected_model,
                task_id=task_id,
                status="SUBMITTED",
                progress="0%",
                request=create_request,
                response=created,
                elapsed_seconds=create_elapsed,
                error="",
            )
            if task_id:
                st.session_state["video_task_id"] = task_id
                st.success(f"创建成功，task_id: {task_id}")
            else:
                st.warning("创建成功，但未解析到 task_id，请查看原始响应。")

            save_task_history(
                source="video",
                provider=provider,
                workflow=workflow,
                base_url=base_url,
                model=selected_model,
                payload=created,
                task_id=task_id,
                status="SUBMITTED",
                progress="0%",
                duration_seconds=create_elapsed,
            )

            if auto_poll and task_id:
                terminal_status = {"SUCCESS", "FAILURE"}
                current_payload = {}
                poll_status_placeholder = st.empty()
                poll_response_placeholder = st.empty()
                for _ in range(_normalize_poll_times(poll_times)):
                    poll_request = {
                        "method": "GET",
                        "url": f"{base_url.strip().rstrip('/')}/v1/video/generations/{task_id}",
                        "headers": {
                            "Authorization": f"Bearer {api_key.strip()}",
                            "Content-Type": "application/json",
                        },
                        "payload": None,
                    }
                    try:
                        poll_started = time.perf_counter()
                        current_payload = asyncio.run(query_video_task(base_url=base_url, api_key=api_key, task_id=task_id))
                        poll_elapsed = round(time.perf_counter() - poll_started, 3)
                    except Exception as exc:
                        _log_video_request(
                            mode="openai_compatible",
                            phase="poll",
                            provider=provider,
                            workflow=workflow,
                            model=selected_model,
                            task_id=task_id,
                            request=poll_request,
                            response=None,
                            elapsed_seconds=None,
                            error=str(exc),
                        )
                        poll_status_placeholder.error(f"自动轮询失败: {exc}")
                        break
                    st.session_state["video_query_response"] = json.dumps(current_payload, ensure_ascii=False, indent=2)
                    info = parse_task_info(current_payload)
                    _log_video_request(
                        mode="openai_compatible",
                        phase="poll",
                        provider=provider,
                        workflow=workflow,
                        model=selected_model,
                        task_id=task_id,
                        status=info.get("status", ""),
                        progress=info.get("progress", ""),
                        request=poll_request,
                        response=current_payload,
                        elapsed_seconds=poll_elapsed,
                        error="",
                    )
                    duration_seconds = _extract_video_generation_duration_seconds(current_payload) or poll_elapsed
                    artifact_path = ""
                    if (info.get("status") or "").upper() in {"SUCCESS", "SUCCEEDED"} and info.get("result_url"):
                        artifact_path = save_video_result_to_local(
                            provider=provider,
                            model=selected_model,
                            task_id=task_id,
                            result_url=str(info.get("result_url", "")),
                        )
                    save_task_history(
                        source="video",
                        provider=provider,
                        workflow=workflow,
                        base_url=base_url,
                        model=selected_model,
                        payload=current_payload,
                        task_id=task_id,
                        status=info.get("status", ""),
                        progress=info.get("progress", ""),
                        duration_seconds=duration_seconds,
                        result_url=info.get("result_url", ""),
                        result_urls=info.get("result_url", ""),
                        artifact_paths=artifact_path,
                    )
                    poll_status_placeholder.info(f"轮询状态: {info.get('status') or 'UNKNOWN'} | 进度: {info.get('progress') or 'N/A'}")
                    poll_response_placeholder.code(json.dumps(current_payload, ensure_ascii=False, indent=2), language="json")
                    if (info.get("status") or "").upper() in terminal_status:
                        break
                    time.sleep(int(poll_interval))

    with query_col:
        st.text_input("task_id", key="video_task_id")
        if st.button("查询视频任务", width="stretch", key="query_video_task_btn"):
            if not base_url.strip():
                st.error("请先填写 Base URL")
                return
            if not api_key.strip():
                st.error("请先填写 API Key")
                return
            task_id = st.session_state.get("video_task_id", "").strip()
            if not task_id:
                st.error("请先输入 task_id")
                return

            query_request = {
                "method": "GET",
                "url": f"{base_url.strip().rstrip('/')}/v1/video/generations/{task_id}",
                "headers": {
                    "Authorization": f"Bearer {api_key.strip()}",
                    "Content-Type": "application/json",
                },
                "payload": None,
            }
            with st.spinner("正在查询任务..."):
                try:
                    query_started = time.perf_counter()
                    queried = asyncio.run(query_video_task(base_url=base_url, api_key=api_key, task_id=task_id))
                    query_elapsed = round(time.perf_counter() - query_started, 3)
                except Exception as exc:
                    _log_video_request(
                        mode="openai_compatible",
                        phase="poll",
                        provider=provider,
                        workflow=workflow,
                        model=selected_model,
                        task_id=task_id,
                        request=query_request,
                        response=None,
                        elapsed_seconds=None,
                        error=str(exc),
                    )
                    st.error(f"查询失败: {exc}")
                    return
            st.session_state["video_query_response"] = json.dumps(queried, ensure_ascii=False, indent=2)
            info = parse_task_info(queried)
            _log_video_request(
                mode="openai_compatible",
                phase="poll",
                provider=provider,
                workflow=workflow,
                model=selected_model,
                task_id=task_id,
                status=info.get("status", ""),
                progress=info.get("progress", ""),
                request=query_request,
                response=queried,
                elapsed_seconds=query_elapsed,
                error="",
            )
            duration_seconds = _extract_video_generation_duration_seconds(queried) or query_elapsed
            artifact_path = ""
            if (info.get("status") or "").upper() in {"SUCCESS", "SUCCEEDED"} and info.get("result_url"):
                artifact_path = save_video_result_to_local(
                    provider=provider,
                    model=selected_model,
                    task_id=task_id,
                    result_url=str(info.get("result_url", "")),
                )
            save_task_history(
                source="video",
                provider=provider,
                workflow=workflow,
                base_url=base_url,
                model=selected_model,
                payload=queried,
                task_id=task_id,
                status=info.get("status", ""),
                progress=info.get("progress", ""),
                duration_seconds=duration_seconds,
                result_url=info.get("result_url", ""),
                result_urls=info.get("result_url", ""),
                artifact_paths=artifact_path,
            )
            if info.get("status"):
                st.success(f"状态: {info['status']} | 进度: {info.get('progress') or 'N/A'}")
            if info.get("result_url"):
                st.markdown(f"result_url: {info['result_url']}")

    with st.expander("视频并发测试", expanded=False):
        st.caption("使用当前表单参数并发创建多个视频任务，并可并发轮询展示每个任务状态。")
        concurrency_col, poll_toggle_col, poll_interval_col, poll_times_col = st.columns([1, 1, 1, 1])
        with concurrency_col:
            video_concurrent = st.number_input(
                "并发数",
                min_value=1,
                max_value=50,
                value=3,
                step=1,
                key="video_concurrent_count",
            )
        with poll_toggle_col:
            concurrency_auto_poll = st.checkbox("并发创建后轮询", value=True, key="video_concurrent_auto_poll")
        with poll_interval_col:
            concurrency_poll_interval = st.number_input(
                "并发轮询间隔(秒)",
                min_value=1,
                max_value=60,
                value=5,
                step=1,
                key="video_concurrent_poll_interval",
            )
        with poll_times_col:
            concurrency_poll_times = st.number_input(
                "并发最大轮询次数(0=不限制)",
                min_value=0,
                max_value=10000,
                step=1,
                key="video_concurrent_poll_times",
            )

        status_placeholder = st.empty()
        count_placeholder = st.empty()
        response_placeholder = st.empty()
        if st.button("开始视频并发测试", type="primary", width="stretch", key="start_video_concurrency_btn"):
            if not base_url.strip():
                st.error("请先填写 Base URL")
                return
            if not api_key.strip():
                st.error("请先填写 API Key")
                return
            if not selected_model.strip():
                st.error("视频模型不能为空")
                return
            if not prompt.strip():
                st.error("Prompt 不能为空")
                return

            try:
                payload = _build_video_payload(
                    selected_model=selected_model,
                    prompt=prompt,
                    size=size,
                    duration=int(duration),
                    metadata_input=metadata_input,
                    image_input=image_input,
                    first_frame_image=first_frame_image,
                    input_reference=input_reference,
                    images_text=images_text,
                    audios_text=audios_text,
                    videos_text=videos_text,
                )
            except Exception as exc:
                st.error(f"metadata JSON 解析失败: {exc}")
                return

            terminal_status = {"SUCCESS", "SUCCEEDED", "FAILURE", "FAILED", "CANCELLED", "CANCELED"}
            with st.spinner("正在并发创建视频任务..."):
                rows = asyncio.run(
                    create_video_tasks_concurrently(
                        base_url=base_url,
                        api_key=api_key,
                        payload=payload,
                        concurrent=int(video_concurrent),
                    )
                )

            _refresh_total_elapsed(rows)
            for row in rows:
                task_id = str(row.get("task_id") or "")
                _log_video_request(
                    mode="openai_compatible",
                    phase="create",
                    provider=provider,
                    workflow=f"{workflow} / Concurrency",
                    model=selected_model,
                    request_index=row.get("request_index", ""),
                    task_id=task_id,
                    status=str(row.get("status") or row.get("create_status") or ""),
                    progress=str(row.get("progress") or ""),
                    request=row.get("create_request", {}),
                    response=row.get("create_response") if isinstance(row.get("create_response"), dict) else {},
                    elapsed_seconds=row.get("create_elapsed"),
                    total_elapsed_seconds=row.get("total_elapsed_seconds"),
                    error=str(row.get("error") or ""),
                )
                history_task_id = task_id or f"video_concurrency_{int(time.time())}_{row.get('request_index', '')}"
                save_task_history(
                    source="video",
                    provider=provider,
                    workflow=f"{workflow} / Concurrency",
                    base_url=base_url,
                    model=selected_model,
                    payload=row.get("create_response") if isinstance(row.get("create_response"), dict) else None,
                    task_id=history_task_id,
                    status=str(row.get("status") or row.get("create_status") or ""),
                    progress=str(row.get("progress") or ""),
                    duration_seconds=row.get("create_elapsed") if isinstance(row.get("create_elapsed"), (int, float)) else None,
                    error=str(row.get("error") or ""),
                )

            st.session_state["video_concurrency_rows"] = rows
            status_placeholder.dataframe(_video_concurrency_status_rows(rows), width="stretch", hide_index=True)
            _render_status_counts(rows, count_placeholder)

            if concurrency_auto_poll:
                for _ in range(_normalize_poll_times(concurrency_poll_times)):
                    active_task_ids = [
                        str(row.get("task_id") or "")
                        for row in rows
                        if str(row.get("task_id") or "").strip()
                        and str(row.get("status") or "").upper() not in terminal_status
                    ]
                    if not active_task_ids:
                        break

                    time.sleep(int(concurrency_poll_interval))
                    queried_by_task_id = asyncio.run(
                        query_video_tasks_concurrently(base_url=base_url, api_key=api_key, task_ids=active_task_ids)
                    )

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
                                mode="openai_compatible",
                                phase="poll",
                                provider=provider,
                                workflow=f"{workflow} / Concurrency",
                                model=selected_model,
                                request_index=row.get("request_index", ""),
                                task_id=task_id,
                                status="QUERY_FAILED",
                                request=queried.get("_request", {}),
                                response=queried,
                                elapsed_seconds=queried.get("poll_elapsed"),
                                total_elapsed_seconds=row.get("total_elapsed_seconds"),
                                error=str(queried.get("error") or ""),
                            )
                            save_task_history(
                                source="video",
                                provider=provider,
                                workflow=f"{workflow} / Concurrency",
                                base_url=base_url,
                                model=selected_model,
                                task_id=task_id,
                                status="QUERY_FAILED",
                                duration_seconds=queried.get("poll_elapsed")
                                if isinstance(queried.get("poll_elapsed"), (int, float))
                                else None,
                                error=str(row.get("error") or ""),
                            )
                            continue

                        row["query_response"] = queried
                        row["poll_response"] = _compact_response_preview(queried)
                        row["poll_elapsed"] = queried.get("_poll_elapsed", "")
                        info = parse_task_info(queried)
                        row["status"] = info.get("status", "")
                        row["progress"] = info.get("progress", "")
                        row["result_url"] = info.get("result_url", "")
                        _refresh_total_elapsed([row])
                        _log_video_request(
                            mode="openai_compatible",
                            phase="poll",
                            provider=provider,
                            workflow=f"{workflow} / Concurrency",
                            model=selected_model,
                            request_index=row.get("request_index", ""),
                            task_id=task_id,
                            status=info.get("status", ""),
                            progress=info.get("progress", ""),
                            request=queried.get("_request", {}),
                            response=queried,
                            elapsed_seconds=row.get("poll_elapsed"),
                            total_elapsed_seconds=row.get("total_elapsed_seconds"),
                            error="",
                        )

                        duration_seconds = _extract_video_generation_duration_seconds(queried)
                        if duration_seconds is None and isinstance(row.get("poll_elapsed"), (int, float)):
                            duration_seconds = float(row["poll_elapsed"])

                        artifact_path = ""
                        if (info.get("status") or "").upper() in {"SUCCESS", "SUCCEEDED"} and info.get("result_url"):
                            artifact_path = save_video_result_to_local(
                                provider=provider,
                                model=selected_model,
                                task_id=task_id,
                                result_url=str(info.get("result_url", "")),
                            )
                        save_task_history(
                            source="video",
                            provider=provider,
                            workflow=f"{workflow} / Concurrency",
                            base_url=base_url,
                            model=selected_model,
                            payload=queried,
                            task_id=task_id,
                            status=info.get("status", ""),
                            progress=info.get("progress", ""),
                            duration_seconds=duration_seconds,
                            result_url=info.get("result_url", ""),
                            result_urls=info.get("result_url", ""),
                            artifact_paths=artifact_path,
                            error=str(row.get("error") or ""),
                        )

                    st.session_state["video_concurrency_rows"] = rows
                    status_placeholder.dataframe(_video_concurrency_status_rows(rows), width="stretch", hide_index=True)
                    _render_status_counts(rows, count_placeholder)
                    with response_placeholder.container():
                        _render_concurrency_poll_responses(rows, "最近并发轮询返回参数")

            completed = sum(1 for row in rows if str(row.get("status") or "").upper() in {"SUCCESS", "SUCCEEDED"})
            failed = sum(
                1
                for row in rows
                if str(row.get("status") or row.get("create_status") or "").upper() in {"FAILURE", "FAILED"}
                or bool(row.get("error"))
            )
            status_summary = ", ".join(f"{item['status']}={item['count']}" for item in _status_counts(rows))
            st.success(f"并发测试已完成：成功 {completed} / 失败 {failed} / 总数 {len(rows)} | {status_summary}")

        if st.button("手动轮询所有任务一次", width="stretch", key="video_concurrent_poll_once_btn"):
            rows = st.session_state.get("video_concurrency_rows", [])
            if not rows:
                st.warning("暂无并发任务可轮询。")
            else:
                _poll_compatible_video_rows(
                    rows=rows,
                    base_url=base_url,
                    api_key=api_key,
                    provider=provider,
                    workflow=workflow,
                    model=selected_model,
                    poll_interval=0,
                    poll_times=1,
                    status_placeholder=status_placeholder,
                    count_placeholder=count_placeholder,
                    response_placeholder=response_placeholder,
                    include_terminal=True,
                )

        existing_rows = st.session_state.get("video_concurrency_rows", [])
        if existing_rows:
            status_placeholder.dataframe(_video_concurrency_status_rows(existing_rows), width="stretch", hide_index=True)
            _render_status_counts(existing_rows, count_placeholder)
            with response_placeholder.container():
                _render_concurrency_poll_responses(existing_rows, "最近并发轮询返回参数")

    with st.expander("创建任务原始响应 JSON"):
        create_raw = st.session_state.get("video_create_response", "")
        if create_raw:
            st.code(create_raw, language="json")
        else:
            st.caption("尚未创建任务。")

    with st.expander("查询任务原始响应 JSON"):
        query_raw = st.session_state.get("video_query_response", "")
        if query_raw:
            st.code(query_raw, language="json")
        else:
            st.caption("尚未查询任务。")

    with st.expander("视频任务状态历史列表（本地）"):
        render_task_history("video")

    with st.expander("视频产物文件浏览器"):
        render_artifact_browser("video")
