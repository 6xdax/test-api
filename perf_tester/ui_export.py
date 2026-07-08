"""报告导出模块：支持单个 base URL 测试结果导出和多个 base URL 对比分析导出。"""
from __future__ import annotations

import io
import zipfile

import altair as alt
import pandas as pd
import streamlit as st

from .storage import load_results_df
from .ui_text import (
    add_token_rate_column,
    format_time_columns,
    normalize_base_url_for_label,
    summarize_from_results_df,
)


# ---------------------------------------------------------------------------
# 内部工具函数
# ---------------------------------------------------------------------------

def _df_to_csv_bytes(frame: pd.DataFrame) -> bytes:
    return frame.to_csv(index=False).encode("utf-8")


def _build_report_zip(files: dict[str, pd.DataFrame]) -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, mode="w", compression=zipfile.ZIP_DEFLATED) as zf:
        for filename, frame in files.items():
            zf.writestr(filename, _df_to_csv_bytes(frame))
    buffer.seek(0)
    return buffer.getvalue()


def _build_model_summary(frame: pd.DataFrame) -> pd.DataFrame:
    """按 source + base_url + model 聚合多模态性能指标。"""
    if frame.empty:
        return pd.DataFrame()

    source = add_token_rate_column(frame.copy())
    if "source" not in source.columns:
        source["source"] = "text"
    for col in ["ttft", "token/s", "total_time", "create_time", "output_count", "poll_count"]:
        if col in source.columns:
            source[col] = pd.to_numeric(source[col], errors="coerce")

    source["base_url_clean"] = source["base_url"].apply(normalize_base_url_for_label)
    source["is_success"] = source["status"].eq("success") if "status" in source.columns else False

    rows: list[dict[str, object]] = []
    for (source_name, base_url_clean, model), group in source.groupby(["source", "base_url_clean", "model"], sort=True):
        success_group = group[group["is_success"]]

        def avg(field: str) -> float | None:
            s = pd.to_numeric(success_group.get(field), errors="coerce").dropna()
            return float(s.mean()) if not s.empty else None

        def pct(field: str, q: float) -> float | None:
            s = pd.to_numeric(success_group.get(field), errors="coerce").dropna()
            return float(s.quantile(q)) if not s.empty else None

        total = int(group.shape[0])
        success_count = int(success_group.shape[0])
        success_rate = success_count / total * 100.0 if total else 0.0
        rows.append(
            {
                "Source": str(source_name),
                "Base URL": base_url_clean,
                "Model": str(model),
                "Requests": total,
                "Success": success_count,
                "Success Rate (%)": round(success_rate, 2),
                "TTFT Avg": avg("ttft"),
                "TTFT P50": pct("ttft", 0.50),
                "TTFT P99": pct("ttft", 0.99),
                "Token/s Avg": avg("token/s"),
                "Token/s P50": pct("token/s", 0.50),
                "Token/s P99": pct("token/s", 0.99),
                "Total Time Avg": avg("total_time"),
                "Total Time P50": pct("total_time", 0.50),
                "Total Time P99": pct("total_time", 0.99),
                "Create Time Avg": avg("create_time"),
                "Create Time P50": pct("create_time", 0.50),
                "Create Time P99": pct("create_time", 0.99),
                "Output Count Avg": avg("output_count"),
            }
        )
    return pd.DataFrame(rows)


def _build_failure_samples(frame: pd.DataFrame) -> pd.DataFrame:
    if frame.empty or "status" not in frame.columns:
        return pd.DataFrame()
    failed = frame[~frame["status"].astype(str).eq("success")].copy()
    columns = [
        "timestamp",
        "source",
        "base_url",
        "model",
        "case_id",
        "case_name",
        "status",
        "scenario",
        "error",
    ]
    for column in columns:
        if column not in failed.columns:
            failed[column] = ""
    return failed[columns]


def _round_df(frame: pd.DataFrame) -> pd.DataFrame:
    """对数值列保留 4 位小数，便于展示。"""
    display = frame.copy()
    for col in display.columns:
        display[col] = display[col].apply(
            lambda v: round(float(v), 4) if pd.notna(v) and isinstance(v, (int, float)) else v
        )
    return display


# ---------------------------------------------------------------------------
# 图表
# ---------------------------------------------------------------------------

def _render_comparison_charts(summary_df: pd.DataFrame) -> None:
    """在多 URL 对比模式下绘制关键指标对比柱状图。"""
    if summary_df.empty:
        return

    summary_df = summary_df.copy()
    if "Source" not in summary_df.columns:
        summary_df["Source"] = "text"
    summary_df["Model | Base URL"] = (
        summary_df["Source"].astype(str)
        + " | "
        + summary_df["Model"].astype(str)
        + " | "
        + summary_df["Base URL"].astype(str)
    )

    def chart_height(row_count: int) -> int:
        # 为长模型名预留空间，降低标签被截断为省略号的概率。
        return max(300, min(1200, row_count * 30))

    for metric, title, fmt in [
        ("Success Rate (%)", "成功率 (%)", ".2f"),
        ("TTFT Avg", "TTFT 平均值（秒）", ".4f"),
        ("Token/s Avg", "生成速率平均值（token/s）", ".3f"),
        ("Total Time Avg", "总耗时平均值（秒）", ".4f"),
        ("Create Time Avg", "创建接口耗时平均值（秒）", ".4f"),
        ("Output Count Avg", "平均产物数量", ".2f"),
    ]:
        if metric not in summary_df.columns:
            continue
        plot_df = summary_df[["Model | Base URL", "Base URL", "Source", metric]].dropna(subset=[metric]).copy()
        if plot_df.empty:
            continue
        plot_df[metric] = pd.to_numeric(plot_df[metric], errors="coerce")
        st.caption(title)
        chart = (
            alt.Chart(plot_df)
            .mark_bar()
            .encode(
                x=alt.X(f"{metric}:Q", title=title),
                y=alt.Y(
                    "Model | Base URL:N",
                    title="模型 | Base URL",
                    sort="-x",
                    axis=alt.Axis(labelLimit=1200),
                ),
                color=alt.Color("Source:N", legend=alt.Legend(title="Source")),
                tooltip=["Model | Base URL:N", alt.Tooltip(f"{metric}:Q", format=fmt)],
            )
            .properties(height=chart_height(len(plot_df)))
        )
        st.altair_chart(chart, width="stretch")


# ---------------------------------------------------------------------------
# 单 base URL 导出
# ---------------------------------------------------------------------------

def _render_single_url_export(all_df: pd.DataFrame, base_urls: list[str]) -> None:
    selected_url = st.selectbox("选择 Base URL", options=base_urls, key="export_single_url")
    detail_df = all_df[all_df["base_url"] == selected_url].copy()

    model_summary_df = _build_model_summary(detail_df)
    failure_df = _build_failure_samples(detail_df)

    st.caption("预览：模型汇总")
    if not model_summary_df.empty:
        st.dataframe(_round_df(model_summary_df), width="stretch")
    else:
        st.info("该 Base URL 暂无有效数据。")

    if detail_df.empty:
        return

    display_detail = format_time_columns(add_token_rate_column(detail_df))
    st.caption("预览：明细（最近 200 条）")
    st.dataframe(display_detail.tail(200), width="stretch")

    url_label = normalize_base_url_for_label(selected_url).replace("/", "_").replace(":", "_")
    zip_bytes = _build_report_zip(
        {
            "detail.csv": detail_df,
            "model_summary.csv": model_summary_df,
            "failure_samples.csv": failure_df,
        }
    )
    st.download_button(
        label="导出报告 (ZIP)",
        data=zip_bytes,
        file_name=f"perf_report_{url_label}.zip",
        mime="application/zip",
        key="download_single_url_zip",
    )


# ---------------------------------------------------------------------------
# 多 base URL 对比导出
# ---------------------------------------------------------------------------

def _render_multi_url_export(all_df: pd.DataFrame, base_urls: list[str]) -> None:
    selected_urls = st.multiselect(
        "选择要对比的 Base URL（可多选）",
        options=base_urls,
        default=base_urls[:2] if len(base_urls) >= 2 else base_urls,
        key="export_multi_urls",
    )
    if not selected_urls:
        st.info("请至少选择一个 Base URL。")
        return

    detail_df = all_df[all_df["base_url"].isin(selected_urls)].copy()
    comparison_df = _build_model_summary(detail_df)
    failure_df = _build_failure_samples(detail_df)

    st.caption("预览：多 Base URL 对比汇总")
    if not comparison_df.empty:
        st.dataframe(_round_df(comparison_df), width="stretch")
        _render_comparison_charts(comparison_df)
    else:
        st.info("所选 Base URL 暂无有效数据。")
        return

    zip_bytes = _build_report_zip(
        {
            "detail.csv": detail_df,
            "comparison_summary.csv": comparison_df,
            "failure_samples.csv": failure_df,
        }
    )
    st.download_button(
        label="导出对比报告 (ZIP)",
        data=zip_bytes,
        file_name="perf_comparison_report.zip",
        mime="application/zip",
        key="download_multi_url_zip",
    )


# ---------------------------------------------------------------------------
# 入口
# ---------------------------------------------------------------------------

def render_export_module() -> None:
    """报告导出主入口，嵌入 Streamlit Tab 中调用。"""
    st.subheader("报告导出")
    st.write("基于 perf_test_results.csv 生成压测报告，支持单 Base URL 导出及多 Base URL 横向对比。")

    all_df = load_results_df()
    if all_df.empty:
        st.info("perf_test_results.csv 暂无数据，请先执行压测。")
        return

    if "base_url" not in all_df.columns:
        st.error("数据文件缺少 base_url 列，无法导出。")
        return

    all_df["base_url"] = all_df["base_url"].astype(str).str.strip().str.rstrip("/")
    if "source" not in all_df.columns:
        all_df["source"] = "text"
    source_options = sorted(all_df["source"].fillna("text").astype(str).replace("", "text").unique().tolist())
    selected_sources = st.multiselect(
        "选择模态",
        options=source_options,
        default=source_options,
        key="export_sources",
    )
    if not selected_sources:
        st.info("请至少选择一个模态。")
        return
    all_df = all_df[all_df["source"].astype(str).isin(selected_sources)].copy()
    base_urls = sorted(all_df["base_url"].dropna().unique().tolist())
    if not base_urls:
        st.warning("未找到任何 Base URL 数据。")
        return

    mode = st.radio(
        "导出模式",
        options=["单个 Base URL", "多个 Base URL 对比"],
        horizontal=True,
        key="export_mode_perf",
    )

    if mode == "单个 Base URL":
        _render_single_url_export(all_df, base_urls)
    else:
        _render_multi_url_export(all_df, base_urls)
