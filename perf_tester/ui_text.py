from __future__ import annotations

import asyncio
import re

import altair as alt
import pandas as pd
import streamlit as st

from .benchmark import fetch_models_catalog, run_benchmark
from .chat import run_chat_stream
from .constants import DEFAULT_PROMPT, HISTORY_CSV, RESULTS_CSV, RESULT_COLUMNS
from .storage import (
    append_results,
    delete_result_by_row_index,
    load_history_df,
    load_history_for_base_url,
    load_results_df,
    save_history,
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


def validate_inputs(base_url: str, api_key: str, models: list[str], prompt: str, concurrent: int, repeat_count: int) -> list[str]:
    errors: list[str] = []
    if not base_url.strip():
        errors.append("请填写 Base URL")
    if not api_key.strip():
        errors.append("请填写 API Key")
    if not models:
        errors.append("请至少选择一个模型")
    if not prompt.strip():
        errors.append("Prompt 不能为空")
    if concurrent <= 0:
        errors.append("并发数必须大于 0")
    if repeat_count <= 0:
        errors.append("测试轮数必须大于 0")
    return errors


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



def render_chat_module(base_url: str, api_key: str, available_models: list[str]) -> None:
    st.subheader("对话测试（流式）")
    if not available_models:
        st.info("请先点击“拉取模型”，再进行流式对话测试。")
        return

    chat_search_keyword = st.text_input(
        "对话模型搜索",
        key="chat_model_search_keyword",
        placeholder="输入模型名关键词，例如 qwen / gpt / deepseek",
    ).strip()
    filtered_chat_models = [
        model
        for model in available_models
        if (not chat_search_keyword) or (chat_search_keyword.lower() in model.lower())
    ]
    current_model = st.session_state.get("chat_model_select", "")
    if current_model and current_model not in filtered_chat_models and current_model in available_models:
        filtered_chat_models = [current_model] + filtered_chat_models
    if not filtered_chat_models:
        st.warning("没有匹配的对话模型，请调整搜索关键词。")
        return
    if current_model not in filtered_chat_models:
        st.session_state["chat_model_select"] = filtered_chat_models[0]

    chat_model = st.selectbox("对话模型", options=filtered_chat_models, key="chat_model_select")
    chat_prompt = st.text_area("对话输入", key="chat_prompt", height=120)
    stream_placeholder = st.empty()

    if st.button("发送对话", width="stretch"):
        if not base_url.strip():
            st.error("请先填写 Base URL")
            return
        if not api_key.strip():
            st.error("请先填写 API Key")
            return
        if not chat_prompt.strip():
            st.error("对话输入不能为空")
            return

        chunks: list[str] = []

        def on_token(chunk: str) -> None:
            chunks.append(chunk)
            stream_placeholder.markdown("".join(chunks))

        with st.spinner("正在流式生成回复..."):
            result = asyncio.run(
                run_chat_stream(
                    base_url=base_url.strip().rstrip("/"),
                    api_key=api_key,
                    model=chat_model,
                    prompt=chat_prompt,
                    stream_callback=on_token,
                )
            )

        if result.status != "success":
            st.error(f"对话请求失败: {result.error or result.status}")
        else:
            st.success("对话完成")

        append_results([result])
        latest_df = load_results_df().tail(200)
        st.session_state["raw_results_df"] = latest_df
        st.session_state["chat_output"] = "".join(chunks)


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
        st.markdown("#### 压测参数")
        concurrent = st.number_input(
            "Concurrent Requests",
            min_value=1,
            max_value=10000,
            value=1,
            step=1,
            help="每轮同时发起的请求数。",
        )
        repeat_count = st.number_input(
            "Repeat Count",
            min_value=1,
            max_value=10000,
            value=1,
            step=1,
            help="轮数。每个模型总请求数 = Concurrent Requests × Repeat Count。",
        )
        prompt = st.text_area("Prompt", value=DEFAULT_PROMPT, height=180)

        if st.button("开始压测", type="primary", width="stretch"):
            validation_errors = validate_inputs(base_url, api_key, selected_models, prompt, int(concurrent), int(repeat_count))
            if validation_errors:
                for error in validation_errors:
                    st.error(error)
            else:
                try:
                    with st.spinner("正在执行异步流式压测..."):
                        results = asyncio.run(
                            run_benchmark(
                                base_url=base_url.strip().rstrip("/"),
                                api_key=api_key,
                                selected_models=selected_models,
                                concurrent=int(concurrent),
                                repeat_count=int(repeat_count),
                                prompt=prompt,
                            )
                        )
                    append_results(results)
                    if any(item.status == "success" for item in results):
                        save_history(
                            base_url=base_url,
                            api_key=api_key,
                            models=st.session_state.get("available_models", []) or selected_models,
                            selected_models=selected_models,
                            model_catalog=st.session_state.get("model_catalog", {}),
                        )
                    raw_df = pd.DataFrame([row.__dict__ for row in results])
                    st.session_state["raw_results_df"] = raw_df
                    st.session_state["summary_df"] = summarize_from_results_df(raw_df)
                    st.success("压测完成")
                except Exception as exc:
                    st.error(f"压测执行失败: {exc}")
                    st.caption("提示: 若本轮已有请求成功，明细可能已写入 perf_test_results.csv。")

        render_chat_module(base_url=base_url, api_key=api_key, available_models=available_models)

    st.divider()
    render_summary()

    st.divider()
    st.markdown("#### 图表与历史分析")
    render_charts()
    render_persisted_results()
