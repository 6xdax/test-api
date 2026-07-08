from __future__ import annotations

import asyncio
import json
import re
import time
from typing import Any

import aiohttp
import altair as alt
import pandas as pd
import streamlit as st

from .benchmark import fetch_models_catalog
from .constants import DEFAULT_PROMPT, HISTORY_CSV, REQUEST_TIMEOUT_SECONDS, RESULTS_CSV, RESULT_COLUMNS
from .datasets import (
    case_metadata,
    default_case,
    evaluate_expected_checks,
    render_payload_template,
)
from .models import RequestMetrics
from .provider_templates import dumps_json, render_template, template_names
from .storage import (
    append_results,
    append_result_rows,
    delete_result_by_row_index,
    load_history_df,
    load_history_for_base_url,
    load_results_df,
    request_metrics_to_result_rows,
    save_history,
    utc_now_iso,
)


def maybe_apply_cached_history(base_url: str) -> None:
    normalized = base_url.strip().rstrip("/")
    if not normalized:
        return
    if st.session_state.get("history_loaded_for") == normalized:
        return

    cached = load_history_for_base_url(normalized)
    if not cached:
        return

    cached_catalog = cached.get("model_catalog") if isinstance(cached, dict) else {}
    if isinstance(cached_catalog, dict):
        st.session_state["model_catalog"] = cached_catalog

    st.session_state["api_key_input"] = cached["api_key"]
    all_models = cached_catalog.get("all", []) if isinstance(cached_catalog, dict) else cached["model_list"]
    text_models = cached_catalog.get("text", []) if isinstance(cached_catalog, dict) else []
    st.session_state["available_models"] = all_models or cached["model_list"]

    restored_selected = [model for model in cached["selected_models"] if model in (text_models or all_models)]
    if not restored_selected and text_models:
        restored_selected = text_models[: min(3, len(text_models))]
    st.session_state["selected_models"] = restored_selected
    st.session_state["history_loaded_for"] = normalized
    st.session_state["history_hint"] = f"已加载 {normalized} 最近一次成功测试配置，时间: {cached['updated_at']}"


def render_history_hint() -> None:
    hint = st.session_state.get("history_hint")
    if hint:
        st.caption(hint)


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


def _default_text_url(base_url: str) -> str:
    normalized = base_url.strip().rstrip("/")
    if not normalized:
        return "https://api.openai.com/v1/chat/completions"
    return f"{normalized}/v1/chat/completions"


def _default_text_headers(api_key: str) -> dict[str, str]:
    token = api_key.strip() or "YOUR_API_KEY"
    return {
        "Authorization": f"Bearer {token}",
        "Content-Type": "application/json",
    }


def _default_text_body(model: str = "") -> dict[str, object]:
    return {
        "model": model or "gpt-4.1-mini",
        "messages": [{"role": "user", "content": DEFAULT_PROMPT}],
        "temperature": 0,
        "reasoning_effort": "none",
        "stream": True,
    }


def _apply_generic_text_defaults(base_url: str, api_key: str, model: str = "") -> None:
    st.session_state["generic_text_method"] = "POST"
    st.session_state["generic_text_url"] = _default_text_url(base_url)
    st.session_state["generic_text_headers_json"] = json.dumps(
        _default_text_headers(api_key),
        ensure_ascii=False,
        indent=2,
    )
    st.session_state["generic_text_body_json"] = json.dumps(_default_text_body(model), ensure_ascii=False, indent=2)


def _ensure_generic_text_defaults(base_url: str, api_key: str, model: str = "") -> None:
    if "generic_text_url" not in st.session_state:
        _apply_generic_text_defaults(base_url, api_key, model)
        st.session_state["generic_text_last_base_url"] = base_url.strip().rstrip("/")
        return
    # Base URL 变化时直接重新生成请求 URL，避免字符串替换导致路径重复累积
    last_base = st.session_state.get("generic_text_last_base_url", "")
    current_base = base_url.strip().rstrip("/")
    if current_base and current_base != last_base:
        st.session_state["generic_text_url"] = _default_text_url(base_url)
        st.session_state["generic_text_last_base_url"] = current_base
    if api_key.strip():
        current = str(st.session_state.get("generic_text_headers_json", ""))
        if "Bearer YOUR_API_KEY" in current:
            st.session_state["generic_text_headers_json"] = current.replace(
                "Bearer YOUR_API_KEY",
                f"Bearer {api_key.strip()}",
            )


def _extract_text_model(payload: object) -> str:
    if isinstance(payload, dict) and isinstance(payload.get("model"), str) and payload["model"].strip():
        return payload["model"].strip()
    return "custom"


def _extract_text_input(payload: object) -> str:
    if not isinstance(payload, dict):
        return ""
    messages = payload.get("messages")
    if isinstance(messages, list) and messages:
        last = messages[-1]
        if isinstance(last, dict):
            content = last.get("content")
            if isinstance(content, str):
                return content
            return json.dumps(content, ensure_ascii=False)
    prompt = payload.get("prompt")
    if isinstance(prompt, str):
        return prompt
    return json.dumps(payload, ensure_ascii=False)


def _extract_text_output(payload: object) -> str:
    if not isinstance(payload, dict):
        return json.dumps(payload, ensure_ascii=False)
    choices = payload.get("choices")
    if isinstance(choices, list) and choices:
        first = choices[0]
        if isinstance(first, dict):
            message = first.get("message")
            if isinstance(message, dict) and isinstance(message.get("content"), str):
                return message["content"]
            text = first.get("text")
            if isinstance(text, str):
                return text
            delta = first.get("delta")
            if isinstance(delta, dict) and isinstance(delta.get("content"), str):
                return delta["content"]
    return json.dumps(payload, ensure_ascii=False)[:4000]


def _extract_total_tokens(payload: object) -> int:
    if isinstance(payload, dict):
        usage = payload.get("usage")
        if isinstance(usage, dict) and isinstance(usage.get("total_tokens"), (int, float)):
            return int(usage["total_tokens"])
    return 0


def _is_stream_response(payload: object, response: aiohttp.ClientResponse) -> bool:
    if isinstance(payload, dict) and payload.get("stream") is True:
        return True
    content_type = response.headers.get("Content-Type", "")
    return "text/event-stream" in content_type


async def _handle_stream_response(
    response: aiohttp.ClientResponse,
    *,
    index: int,
    model: str,
    input_text: str,
    concurrent: int,
    started_at: float,
    timestamp: str,
    start_at: str,
) -> RequestMetrics:
    """逐行读取 SSE 流，计算 TTFT / ITL / 输出文本 / usage。"""
    output_parts: list[str] = []
    itl_values: list[float] = []
    ttft: float | None = None
    first_token_at: str = ""
    total_tokens = 0
    last_token_time: float | None = None
    usage_payload: dict[str, object] | None = None
    raw_chunks: list[str] = []

    async for raw_line in response.content:
        line = raw_line.decode("utf-8", errors="replace").rstrip("\r\n")
        if not line:
            continue
        if line.startswith("data:"):
            data_str = line[5:].strip()
            if data_str == "[DONE]":
                break
            try:
                chunk = json.loads(data_str)
            except json.JSONDecodeError:
                raw_chunks.append(data_str)
                continue
            raw_chunks.append(data_str)
            if isinstance(chunk, dict):
                usage = chunk.get("usage")
                if isinstance(usage, dict):
                    usage_payload = usage
                choices = chunk.get("choices")
                if isinstance(choices, list) and choices:
                    delta = choices[0].get("delta") if isinstance(choices[0], dict) else None
                    content = ""
                    if isinstance(delta, dict):
                        content = delta.get("content") or ""
                    if content:
                        now = time.perf_counter()
                        if ttft is None:
                            ttft = round(now - started_at, 6)
                            first_token_at = utc_now_iso()
                        else:
                            itl_values.append(round(now - last_token_time, 6))
                        last_token_time = now
                        output_parts.append(content)

    total_time = round(time.perf_counter() - started_at, 6)
    end_at = utc_now_iso()
    output_text = "".join(output_parts)
    if usage_payload is not None:
        total_tokens = _extract_total_tokens(usage_payload)
    if total_tokens == 0 and output_text:
        total_tokens = len(output_text)

    itl_avg = round(sum(itl_values) / len(itl_values), 6) if itl_values else None
    itl_p50 = round(sorted(itl_values)[len(itl_values) // 2], 6) if itl_values else None
    itl_p99 = round(sorted(itl_values)[int(len(itl_values) * 0.99)], 6) if itl_values else None
    tpot = round(total_time / len(output_parts), 6) if output_parts else None

    status = "success" if response.status < 400 else "http_error"
    error = ""
    if response.status >= 400:
        error = f"HTTP {response.status}: {''.join(raw_chunks)[:500]}"

    return RequestMetrics(
        timestamp=timestamp,
        base_url=str(response.url),
        model=model,
        concurrent=concurrent,
        request_index=index,
        scenario="generic_text",
        status=status,
        ttft=ttft,
        tpot=tpot,
        total_time=total_time,
        total_tokens=total_tokens,
        itl_avg=itl_avg,
        itl_p50=itl_p50,
        itl_p99=itl_p99,
        itl_values=itl_values,
        input_text=input_text,
        output_text=output_text,
        error=error,
        start_at=start_at,
        first_token_at=first_token_at,
        end_at=end_at,
    )


async def _run_generic_text_requests(
    method: str,
    url: str,
    headers: dict[str, object],
    payload: object | None,
    concurrent: int,
    repeat_count: int,
) -> tuple[list[RequestMetrics], object | None]:
    if concurrent < 1:
        raise ValueError("并发数必须大于 0")
    if repeat_count < 1:
        raise ValueError("测试轮数必须大于 0")

    normalized_method = method.strip().upper() or "POST"
    normalized_url = url.strip()
    normalized_headers = {str(key): str(value) for key, value in headers.items() if str(key).strip()}
    model = _extract_text_model(payload)
    input_text = _extract_text_input(payload)
    timeout = aiohttp.ClientTimeout(total=REQUEST_TIMEOUT_SECONDS, sock_read=REQUEST_TIMEOUT_SECONDS)
    connector = aiohttp.TCPConnector(limit=0, ttl_dns_cache=300)
    semaphore = asyncio.Semaphore(concurrent)
    preview_response: object | None = None

    async def request_one(index: int, session: aiohttp.ClientSession) -> RequestMetrics:
        nonlocal preview_response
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
                    is_stream = _is_stream_response(payload, response)
                    if is_stream:
                        result = await _handle_stream_response(
                            response,
                            index=index,
                            model=model,
                            input_text=input_text,
                            concurrent=concurrent,
                            started_at=started_at,
                            timestamp=timestamp,
                            start_at=start_at,
                        )
                        if preview_response is None:
                            preview_response = {"output": result.output_text, "total_tokens": result.total_tokens}
                        return result
                    text = await response.text()
                    total_time = round(time.perf_counter() - started_at, 6)
                    end_at = utc_now_iso()
                    if response.status >= 400:
                        if preview_response is None:
                            preview_response = {"error": f"HTTP {response.status}", "raw_text": text[:4000]}
                        return RequestMetrics(
                            timestamp=timestamp,
                            base_url=normalized_url,
                            model=model,
                            concurrent=concurrent,
                            request_index=index,
                            scenario="generic_text",
                            status="http_error",
                            ttft=None,
                            tpot=None,
                            total_time=total_time,
                            total_tokens=0,
                            itl_avg=None,
                            itl_p50=None,
                            itl_p99=None,
                            input_text=input_text,
                            output_text="",
                            error=f"HTTP {response.status}: {text[:500]}",
                            start_at=start_at,
                            first_token_at="",
                            end_at=end_at,
                        )
                    try:
                        parsed: object = json.loads(text)
                    except json.JSONDecodeError:
                        parsed = {"raw_text": text}
                    if preview_response is None:
                        preview_response = parsed
                    return RequestMetrics(
                        timestamp=timestamp,
                        base_url=normalized_url,
                        model=model,
                        concurrent=concurrent,
                        request_index=index,
                        scenario="generic_text",
                        status="success",
                        ttft=None,
                        tpot=None,
                        total_time=total_time,
                        total_tokens=_extract_total_tokens(parsed),
                        itl_avg=None,
                        itl_p50=None,
                        itl_p99=None,
                        input_text=input_text,
                        output_text=_extract_text_output(parsed),
                        error="",
                        start_at=start_at,
                        first_token_at="",
                        end_at=end_at,
                    )
            except Exception as exc:
                total_time = round(time.perf_counter() - started_at, 6)
                return RequestMetrics(
                    timestamp=timestamp,
                    base_url=normalized_url,
                    model=model,
                    concurrent=concurrent,
                    request_index=index,
                    scenario="generic_text",
                    status="error",
                    ttft=None,
                    tpot=None,
                    total_time=total_time,
                    total_tokens=0,
                    itl_avg=None,
                    itl_p50=None,
                    itl_p99=None,
                    input_text=input_text,
                    output_text="",
                    error=str(exc),
                    start_at=start_at,
                    first_token_at="",
                    end_at=utc_now_iso(),
                )

    total_requests = concurrent * repeat_count
    async with aiohttp.ClientSession(timeout=timeout, connector=connector) as session:
        results = await asyncio.gather(*(request_one(index, session) for index in range(1, total_requests + 1)))
    return results, preview_response


def format_time_columns(frame: pd.DataFrame) -> pd.DataFrame:
    if frame.empty:
        return frame
    display = frame.copy()
    for column in ["timestamp", "start_at", "first_token_at", "end_at"]:
        if column not in display.columns:
            continue
        parsed = pd.to_datetime(display[column], errors="coerce", utc=True)
        formatted = parsed.dt.strftime("%Y-%m-%d %H:%M:%S.%f").str.slice(stop=-3)
        display[column] = formatted.where(parsed.notna(), display[column])
    return display


def normalize_base_url_for_label(raw_url: object) -> str:
    value = str(raw_url or "").strip().rstrip("/")
    value = re.sub(r"^https?://", "", value, flags=re.IGNORECASE)
    value = re.sub(r"^com[./-]*", "", value, flags=re.IGNORECASE)
    value = re.sub(r"\.com(?=[:/]|$)", "", value, flags=re.IGNORECASE)
    return value


def add_token_rate_column(frame: pd.DataFrame) -> pd.DataFrame:
    if frame.empty:
        return frame
    display = frame.copy()
    if "token/s" in display.columns:
        display["token/s"] = pd.to_numeric(display["token/s"], errors="coerce")
    if "total_tokens" in display.columns and "total_time" in display.columns:
        total_tokens = pd.to_numeric(display["total_tokens"], errors="coerce")
        total_time = pd.to_numeric(display["total_time"], errors="coerce")
        converted = total_tokens / total_time
        converted = converted.where(total_time > 0)
        if "token/s" in display.columns:
            display["token/s"] = display["token/s"].where(display["token/s"].notna(), converted)
        else:
            display["token/s"] = converted
    return display


def align_results_columns(frame: pd.DataFrame) -> pd.DataFrame:
    if frame.empty:
        return frame
    aligned = frame.copy()
    for column in RESULT_COLUMNS:
        if column not in aligned.columns:
            aligned[column] = None
    return aligned.reindex(columns=RESULT_COLUMNS)


def summarize_from_results_df(frame: pd.DataFrame) -> pd.DataFrame:
    if frame.empty or "model" not in frame.columns or "base_url" not in frame.columns:
        return pd.DataFrame()

    source = add_token_rate_column(frame.copy())
    for column in ["ttft", "token/s", "total_time"]:
        if column in source.columns:
            source[column] = pd.to_numeric(source[column], errors="coerce")

    source["base_url_clean"] = source["base_url"].apply(normalize_base_url_for_label)
    source["Model | Base URL"] = source["model"].astype(str) + " | " + source["base_url_clean"].astype(str)
    source["is_success"] = source["status"].eq("success") if "status" in source.columns else False

    rows: list[dict[str, object]] = []
    for key, group in source.groupby("Model | Base URL", sort=True):
        success_group = group[group["is_success"]]

        def avg(field: str) -> float | None:
            series = pd.to_numeric(success_group.get(field), errors="coerce").dropna()
            return float(series.mean()) if not series.empty else None

        def p(field: str, q: float) -> float | None:
            series = pd.to_numeric(success_group.get(field), errors="coerce").dropna()
            return float(series.quantile(q)) if not series.empty else None

        success_rate = (float(success_group.shape[0]) / float(group.shape[0]) * 100.0) if group.shape[0] else 0.0
        rows.append(
            {
                "Model | Base URL": key,
                "Requests": int(group.shape[0]),
                "Success Rate (%)": success_rate,
                "TTFT Avg": avg("ttft"),
                "TTFT P50": p("ttft", 0.50),
                "TTFT P99": p("ttft", 0.99),
                "Token/s Avg": avg("token/s"),
                "Token/s P50": p("token/s", 0.50),
                "Token/s P99": p("token/s", 0.99),
                "Total Time Avg": avg("total_time"),
                "Total Time P50": p("total_time", 0.50),
                "Total Time P99": p("total_time", 0.99),
            }
        )

    return pd.DataFrame(rows)


def render_summary() -> None:
    st.subheader("汇总报告")
    summary_df = st.session_state.get("summary_df", pd.DataFrame())
    if summary_df.empty:
        raw_results_df = st.session_state.get("raw_results_df", pd.DataFrame())
        if not raw_results_df.empty:
            summary_df = summarize_from_results_df(raw_results_df)

    if summary_df.empty:
        st.info("完成一次压测后，这里会展示按模型聚合的 Avg / P50 / P99 / Success Rate 指标。")
        return

    display_df = summary_df.copy()
    for column in display_df.columns:
        if column == "Model | Base URL":
            continue
        display_df[column] = display_df[column].apply(
            lambda value: round(float(value), 4) if pd.notna(value) and isinstance(value, (int, float)) else value
        )
    st.dataframe(display_df, width="stretch")


def render_charts() -> None:
    st.subheader("图表分析")
    persisted_df = load_results_df()
    if persisted_df.empty:
        st.info("perf_test_results.csv 暂无数据。图表仅基于该 CSV 绘制，请先产生或导入测试记录。")
        return

    chart_df = persisted_df.copy()
    for column in ["ttft", "tpot", "token/s", "total_time", "total_tokens", "request_index"]:
        if column in chart_df.columns:
            chart_df[column] = pd.to_numeric(chart_df[column], errors="coerce")

    def chart_height(row_count: int) -> int:
        # 让长模型名有足够空间显示，避免轴标签被挤压省略。
        return max(300, min(1200, row_count * 30))

    if "model" in chart_df.columns and "status" in chart_df.columns and "base_url" in chart_df.columns:
        success_rate_df = chart_df.copy()
        success_rate_df["base_url_clean"] = success_rate_df["base_url"].apply(normalize_base_url_for_label)
        success_rate_df["base_model"] = (
            success_rate_df["model"].astype(str) + " | " + success_rate_df["base_url_clean"].astype(str)
        )
        success_rate = (
            success_rate_df.assign(success=success_rate_df["status"].eq("success").astype(float))
            .groupby(["base_url_clean", "model", "base_model"], as_index=False)["success"]
            .mean()
        )
        if not success_rate.empty:
            success_rate["success"] = success_rate["success"] * 100
            st.caption("按 base_url + 模型统计的成功率（%）")
            success_chart = (
                alt.Chart(success_rate)
                .mark_bar()
                .encode(
                    x=alt.X("success:Q", title="成功率 (%)"),
                    y=alt.Y(
                        "base_model:N",
                        title="模型 | Base URL",
                        sort="-x",
                        axis=alt.Axis(labelLimit=1200),
                    ),
                    tooltip=["base_model:N", alt.Tooltip("success:Q", format=".2f")],
                )
                .properties(height=chart_height(len(success_rate)))
            )
            st.altair_chart(success_chart, width="stretch")

    success_df = chart_df[chart_df.get("status").eq("success")] if "status" in chart_df.columns else pd.DataFrame()
    if not success_df.empty and "model" in success_df.columns and "base_url" in success_df.columns:
        success_df = success_df.copy()
        success_df["base_url_clean"] = success_df["base_url"].apply(normalize_base_url_for_label)
        success_df["base_model"] = success_df["model"].astype(str) + " | " + success_df["base_url_clean"].astype(str)

        if "ttft" in success_df.columns:
            ttft_by_model = success_df.groupby(["base_url_clean", "model", "base_model"], as_index=False)["ttft"].mean()
            st.caption("按 base_url + 模型统计的平均 TTFT")
            ttft_chart = (
                alt.Chart(ttft_by_model)
                .mark_bar()
                .encode(
                    x=alt.X("ttft:Q", title="TTFT (秒)"),
                    y=alt.Y(
                        "base_model:N",
                        title="模型 | Base URL",
                        sort="-x",
                        axis=alt.Axis(labelLimit=1200),
                    ),
                    tooltip=["base_model:N", alt.Tooltip("ttft:Q", format=".4f")],
                )
                .properties(height=chart_height(len(ttft_by_model)))
            )
            st.altair_chart(ttft_chart, width="stretch")

    if not success_df.empty and "model" in success_df.columns and "base_url" in success_df.columns:
        speed_source = success_df.copy()
        speed_source["base_url_clean"] = speed_source["base_url"].apply(normalize_base_url_for_label)
        speed_source["base_model"] = speed_source["model"].astype(str) + " | " + speed_source["base_url_clean"].astype(str)
        speed_source = add_token_rate_column(speed_source)
        speed_source["token/s"] = pd.to_numeric(speed_source.get("token/s"), errors="coerce")
        speed_source = speed_source[speed_source["token/s"] > 0]
        speed_by_model = speed_source.groupby(["base_url_clean", "model", "base_model"], as_index=False)["token/s"].mean()
        if not speed_by_model.empty:
            st.caption("按 base_url + 模型统计的平均生成速率（token/s）")
            speed_chart = (
                alt.Chart(speed_by_model)
                .mark_bar()
                .encode(
                    x=alt.X("token/s:Q", title="生成速率 (token/s)"),
                    y=alt.Y(
                        "base_model:N",
                        title="模型 | Base URL",
                        sort="-x",
                        axis=alt.Axis(labelLimit=1200),
                    ),
                    tooltip=["base_model:N", alt.Tooltip("token/s:Q", format=".3f")],
                )
                .properties(height=chart_height(len(speed_by_model)))
            )
            st.altair_chart(speed_chart, width="stretch")


def render_persisted_results() -> None:
    with st.expander("本地 CSV 文件"):
        st.write(f"history_config.csv: {HISTORY_CSV}")
        st.write(f"perf_test_results.csv: {RESULTS_CSV}")
        if not RESULTS_CSV.exists():
            return

        persisted_df = load_results_df().reset_index(drop=True)
        if persisted_df.empty:
            st.caption("目前没有可删除的历史结果。")
            return

        display_df = format_time_columns(persisted_df)
        st.write("历史结果（可按行删除）")
        st.dataframe(align_results_columns(add_token_rate_column(display_df)).tail(200), width="stretch")

        options = [
            f"#{idx} | {row.get('timestamp', '')} | {row.get('model', '')} | {row.get('status', '')}"
            for idx, row in persisted_df.iterrows()
        ]
        selected_label = st.selectbox("选择要删除的测试记录", options=options, key="delete_result_option")
        selected_index = int(selected_label.split("|", 1)[0].replace("#", "").strip())

        if st.button("删除选中记录", type="secondary", width="stretch"):
            deleted = delete_result_by_row_index(selected_index)
            if deleted:
                st.success(f"已删除第 {selected_index} 条记录")
                st.rerun()
            else:
                st.error("删除失败：记录不存在或已被修改")



def render_text_module() -> None:
    st.subheader("文本模型测试")
    history_df = load_history_df()
    known_urls = sorted(history_df["base_url"].dropna().astype(str).unique().tolist()) if not history_df.empty else []
    config_col, params_col = st.columns([1.1, 1.3])

    with config_col:
        st.markdown("#### 连接配置")
        if known_urls:
            history_options = [""] + known_urls
            current_history_url = st.session_state.get("history_base_url_select", "")
            selected_index = history_options.index(current_history_url) if current_history_url in history_options else 0
            selected_url = st.selectbox(
                "历史 Base URL",
                options=history_options,
                index=selected_index,
                key="history_base_url_select",
            )
            if selected_url and selected_url != st.session_state.get("base_url_input", ""):
                st.session_state["base_url_input"] = selected_url

        base_url = st.text_input(
            "Base URL",
            key="base_url_input",
            placeholder="https://your-api-host",
            help="输入兼容 OpenAI API 的服务地址，不需要手动补 /v1。",
        )

        maybe_apply_cached_history(base_url)
        api_key = st.text_input("API Key", key="api_key_input", type="password")
        persist_api_key = st.checkbox(
            "保存 API Key 到本地历史",
            value=False,
            key="persist_api_key_history",
            help="默认不保存 API Key；勾选后会明文写入 history_config.csv，仅建议在受控本地环境使用。",
        )
        render_history_hint()

        if st.button("拉取模型", width="stretch"):
            try:
                with st.spinner("正在异步拉取模型列表..."):
                    catalog = asyncio.run(fetch_models_catalog(base_url, api_key))
                st.session_state["model_catalog"] = catalog
                st.session_state["available_models"] = catalog.get("all", [])
                if not st.session_state.get("selected_models"):
                    preferred = catalog.get("text", []) or catalog.get("all", [])
                    st.session_state["selected_models"] = preferred[: min(3, len(preferred))]

                save_history(
                    base_url=base_url,
                    api_key=api_key,
                    models=catalog.get("all", []),
                    selected_models=st.session_state.get("selected_models", []),
                    model_catalog=catalog,
                    persist_api_key=bool(persist_api_key),
                )

                st.success(
                    f"成功拉取 {len(catalog.get('all', []))} 个模型"
                    f"（Text: {len(catalog.get('text', []))}, Image: {len(catalog.get('image', []))}, Video: {len(catalog.get('video', []))}）"
                )
            except Exception as exc:
                st.error(str(exc))

        catalog = st.session_state.get("model_catalog", {"all": [], "text": [], "image": [], "video": [], "unknown": []})
        available_models = catalog.get("text", []) or st.session_state.get("available_models", [])
        model_search_keyword = st.text_input(
            "模型搜索",
            key="model_search_keyword",
            placeholder="输入模型名关键词过滤可选模型",
            help="不会影响已选中的模型；仅用于过滤展示列表。",
        ).strip()
        filtered_models = [
            model
            for model in available_models
            if (not model_search_keyword) or (model_search_keyword.lower() in model.lower())
        ]
        current_selected = [model for model in st.session_state.get("selected_models", []) if model in available_models]
        model_options = list(dict.fromkeys(current_selected + filtered_models))
        if available_models:
            st.caption(f"模型总数: {len(available_models)}，当前匹配: {len(filtered_models)}")

        selected_models = st.multiselect(
            "选择要测试的模型",
            options=model_options,
            key="selected_models",
            help="支持同时选择多个模型，测试结果会按模型汇总。",
        )

    with params_col:
        st.markdown("#### 通用 HTTP 文本测试")
        default_model = selected_models[0] if selected_models else ""
        _ensure_generic_text_defaults(base_url, api_key, default_model)

        if st.button("一键填充 OpenAI Chat 默认参数", width="stretch", key="fill_generic_text_defaults_btn"):
            _apply_generic_text_defaults(base_url, api_key, default_model)
            st.rerun()

        template_options = template_names("text")
        if template_options:
            provider_col, apply_col = st.columns([2, 1])
            with provider_col:
                selected_template = st.selectbox("供应商模板", options=template_options, key="generic_text_provider_template")
            with apply_col:
                st.write("")
                if st.button("应用模板", width="stretch", key="apply_text_provider_template_btn"):
                    template = render_template(
                        selected_template,
                        base_url=base_url,
                        api_key=api_key,
                        model=default_model or "gpt-4.1-mini",
                        prompt=DEFAULT_PROMPT,
                    )
                    st.session_state["generic_text_method"] = str(template.get("method", "POST"))
                    st.session_state["generic_text_url"] = str(template.get("url", _default_text_url(base_url)))
                    st.session_state["generic_text_headers_json"] = dumps_json(template.get("headers", {}))
                    st.session_state["generic_text_body_json"] = dumps_json(template.get("body", {}))
                    st.rerun()

        st.caption("默认按 OpenAI `/v1/chat/completions` 填充；Method、URL、Headers、Body 都可手动改。JSON 输入支持 `//` 和 `/* ... */` 注释。")

        method_col, url_col = st.columns([1, 3])
        with method_col:
            method = st.selectbox(
                "请求 Method",
                options=["POST", "PUT", "PATCH", "GET"],
                key="generic_text_method",
            )
        with url_col:
            url = _dynamic_text_area(
                "请求 URL",
                "generic_text_url",
                _default_text_url(base_url),
                min_height=68,
                max_height=160,
            ).strip()

        headers_text = _dynamic_text_area(
            "请求 Headers (JSON object)",
            "generic_text_headers_json",
            json.dumps(_default_text_headers(api_key), ensure_ascii=False, indent=2),
            min_height=100,
            max_height=320,
        )
        default_body_text = json.dumps(_default_text_body(default_model), ensure_ascii=False, indent=2)
        st.session_state.setdefault("generic_text_body_json", default_body_text)
        body_text = _dynamic_text_area(
            "请求 Body (JSON)",
            "generic_text_body_json",
            default_body_text,
            min_height=180,
            max_height=680,
        )

        run_col1, run_col2 = st.columns(2)
        with run_col1:
            concurrent = st.number_input(
                "Concurrent Requests",
                min_value=1,
                max_value=10000,
                value=1,
                step=1,
                key="generic_text_concurrent",
                help="每轮同时发起的请求数。",
            )
        with run_col2:
            repeat_count = st.number_input(
                "Repeat Count",
                min_value=1,
                max_value=10000,
                value=1,
                step=1,
                key="generic_text_repeat_count",
                help="轮数。总请求数 = Concurrent Requests × Repeat Count。",
            )
        estimated_text_requests = int(concurrent) * int(repeat_count)
        confirm_large_text_run = True
        if estimated_text_requests > 1000:
            st.warning(f"本次每个用例会发送 {estimated_text_requests} 个请求，请确认供应商限流和费用风险。")
            confirm_large_text_run = st.checkbox("确认执行大批量文本请求", key="confirm_large_text_run")

        if st.button("发送通用文本请求", type="primary", width="stretch", key="generic_text_run_btn"):
            if not confirm_large_text_run:
                st.error("请先确认执行大批量文本请求。")
                return
            try:
                headers = _parse_json_object(headers_text, "请求 Headers")
                body = _parse_json_value(body_text, "请求 Body")
            except Exception as exc:
                st.error(str(exc))
                return
            if not url:
                st.error("请求 URL 不能为空")
                return

            try:
                with st.spinner("正在执行通用 HTTP 文本测试..."):
                    cases = [default_case("text", _extract_text_input(body))]
                    all_results: list[RequestMetrics] = []
                    persisted_rows: list[dict[str, object]] = []
                    preview_response: object | None = None
                    for case in cases:
                        case_body = render_payload_template(body_text, case, _extract_text_model(body))
                        results, current_preview = asyncio.run(
                            _run_generic_text_requests(
                                method=method,
                                url=url,
                                headers=headers,
                                payload=case_body,
                                concurrent=int(concurrent),
                                repeat_count=int(repeat_count),
                            )
                        )
                        all_results.extend(results)
                        case_rows = request_metrics_to_result_rows(
                            results,
                            source="text",
                            provider="Generic HTTP",
                            **case_metadata(case),
                        )
                        for row in case_rows:
                            check_status, check_error = evaluate_expected_checks(
                                case,
                                output_text=str(row.get("output_text") or ""),
                            )
                            row["check_status"] = check_status
                            row["check_error"] = check_error
                            if check_status == "fail" and row.get("status") == "success":
                                row["status"] = "check_failed"
                        persisted_rows.extend(case_rows)
                        if preview_response is None:
                            preview_response = current_preview
            except Exception as exc:
                st.error(f"通用文本请求失败: {exc}")
                return

            if persisted_rows:
                append_result_rows(persisted_rows)
            else:
                append_results(all_results)
            if any(item.status == "success" for item in all_results):
                models_for_history = st.session_state.get("available_models", []) or [_extract_text_model(body)]
                save_history(
                    base_url=base_url or url,
                    api_key=api_key,
                    models=models_for_history,
                    selected_models=[_extract_text_model(body)],
                    model_catalog=st.session_state.get("model_catalog", {}),
                    persist_api_key=bool(persist_api_key),
                )
            raw_df = pd.DataFrame(persisted_rows or [row.__dict__ for row in all_results])
            st.session_state["raw_results_df"] = raw_df
            st.session_state["summary_df"] = summarize_from_results_df(raw_df)
            st.session_state["generic_text_response"] = json.dumps(preview_response or {}, ensure_ascii=False, indent=2)
            success_count = sum(1 for item in all_results if item.status == "success")
            st.success(f"通用文本测试完成：成功 {success_count} / 总数 {len(all_results)}")

        with st.expander("通用文本响应 JSON"):
            raw_response = st.session_state.get("generic_text_response", "")
            if raw_response:
                st.code(raw_response, language="json")
            else:
                st.caption("尚未发送通用文本请求。")

    st.divider()
    render_summary()

    st.divider()
    st.markdown("#### 图表与历史分析")
    render_charts()
    render_persisted_results()
