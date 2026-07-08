from __future__ import annotations

import re
from datetime import datetime
from pathlib import Path
from urllib.parse import urlparse
from urllib.request import urlopen

import streamlit as st

from .constants import APP_DIR
from .image_models import decode_b64_image
from .storage import load_task_history_df, upsert_task_history


def _extract_task_like_fields(payload: object) -> dict[str, str]:
    result = {"task_id": "", "status": "", "progress": "", "result_url": ""}

    def walk(node: object) -> None:
        if isinstance(node, dict):
            for key in ["task_id", "status", "progress", "result_url"]:
                value = node.get(key)
                if isinstance(value, str) and value.strip() and not result[key]:
                    result[key] = value.strip()
            for value in node.values():
                walk(value)
        elif isinstance(node, list):
            for item in node:
                walk(item)

    walk(payload)
    return result


def now_compact() -> str:
    return datetime.utcnow().strftime("%Y%m%d%H%M%S")


def _safe_name(raw: str, fallback: str) -> str:
    value = (raw or "").strip()
    if not value:
        value = fallback
    return re.sub(r"[^a-zA-Z0-9._-]+", "_", value).strip("_") or fallback


def _download_binary(url: str, timeout: int = 30, retries: int = 2) -> bytes:
    last_error: Exception | None = None
    for _ in range(max(1, retries + 1)):
        try:
            with urlopen(url, timeout=timeout) as response:
                return response.read()
        except Exception as exc:
            last_error = exc
    if last_error is not None:
        raise last_error
    raise RuntimeError("下载失败")


def _artifact_root(source: str) -> Path:
    root = APP_DIR / "artifacts" / _safe_name(source, "unknown")
    root.mkdir(parents=True, exist_ok=True)
    return root


def save_image_outputs_to_local(outputs: list[dict[str, str]], provider: str, model: str, task_id: str) -> tuple[list[str], list[str]]:
    urls: list[str] = []
    local_paths: list[str] = []
    target_dir = _artifact_root("image") / _safe_name(provider, "provider") / _safe_name(model, "model")
    target_dir.mkdir(parents=True, exist_ok=True)

    for index, item in enumerate(outputs, start=1):
        output_type = str(item.get("type", "")).strip()
        value = str(item.get("value", "")).strip()
        if not value:
            continue

        if output_type == "url":
            urls.append(value)
            suffix = Path(urlparse(value).path).suffix or ".bin"
            file_name = f"{_safe_name(task_id, 'image')}_{index}{suffix}"
            file_path = target_dir / file_name
            try:
                content = _download_binary(value)
                file_path.write_bytes(content)
                local_paths.append(str(file_path))
            except Exception:
                continue
        elif output_type == "b64_json":
            file_name = f"{_safe_name(task_id, 'image')}_{index}.png"
            file_path = target_dir / file_name
            try:
                file_path.write_bytes(decode_b64_image(value))
                local_paths.append(str(file_path))
            except Exception:
                continue

    return urls, local_paths


def save_video_result_to_local(provider: str, model: str, task_id: str, result_url: str) -> str:
    if not result_url.strip():
        return ""
    target_dir = _artifact_root("video") / _safe_name(provider, "provider") / _safe_name(model, "model")
    target_dir.mkdir(parents=True, exist_ok=True)
    suffix = Path(urlparse(result_url).path).suffix or ".mp4"
    file_path = target_dir / f"{_safe_name(task_id, 'video')}{suffix}"
    if file_path.exists():
        return str(file_path)
    try:
        file_path.write_bytes(_download_binary(result_url))
        return str(file_path)
    except Exception:
        return ""


def save_task_history(
    source: str,
    provider: str,
    workflow: str,
    base_url: str,
    model: str,
    payload: object | None = None,
    task_id: str = "",
    status: str = "",
    progress: str = "",
    duration_seconds: float | None = None,
    result_url: str = "",
    result_urls: str = "",
    artifact_paths: str = "",
    error: str = "",
) -> None:
    extracted = _extract_task_like_fields(payload) if payload is not None else {
        "task_id": "",
        "status": "",
        "progress": "",
        "result_url": "",
    }

    final_task_id = task_id or extracted.get("task_id", "")
    final_status = status or extracted.get("status", "")
    final_progress = progress or extracted.get("progress", "")
    final_result_url = result_url or extracted.get("result_url", "")
    if not final_task_id:
        final_task_id = f"{source}_{now_compact()}"

    upsert_task_history(
        {
            "timestamp": datetime.utcnow().isoformat(),
            "source": source,
            "provider": provider,
            "workflow": workflow,
            "base_url": base_url.strip().rstrip("/"),
            "model": model,
            "task_id": final_task_id,
            "status": final_status,
            "progress": final_progress,
            "duration_seconds": duration_seconds,
            "result_url": final_result_url,
            "result_urls": result_urls,
            "artifact_paths": artifact_paths,
            "error": error,
        }
    )


def render_task_history(source: str) -> None:
    history_df = load_task_history_df()
    if history_df.empty:
        st.caption("暂无任务历史记录。")
        return

    filtered = history_df[history_df["source"].astype(str) == source].copy()
    if filtered.empty:
        st.caption("当前模块暂无历史记录。")
        return

    st.dataframe(filtered.sort_values("timestamp", ascending=False).head(200), width="stretch")


def _split_artifact_paths(raw_value: object) -> list[str]:
    text = str(raw_value or "").strip()
    if not text:
        return []
    return [item.strip() for item in text.split("|") if item.strip()]


def _format_file_size(size_bytes: int) -> str:
    value = float(size_bytes)
    for unit in ["B", "KB", "MB", "GB"]:
        if value < 1024 or unit == "GB":
            return f"{value:.1f} {unit}" if unit != "B" else f"{int(value)} {unit}"
        value /= 1024
    return f"{size_bytes} B"


def _render_local_artifact_preview(path_value: str, preview_width: int | None, show_video_preview: bool) -> None:
    file_path = Path(path_value)
    if not file_path.exists() or not file_path.is_file():
        st.warning(f"文件不存在: {path_value}")
        return

    stat = file_path.stat()
    modified_at = datetime.fromtimestamp(stat.st_mtime).strftime("%Y-%m-%d %H:%M:%S")
    st.caption(f"{file_path.name} | {_format_file_size(stat.st_size)} | {modified_at}")

    suffix = file_path.suffix.lower()
    if suffix in {".png", ".jpg", ".jpeg", ".webp", ".gif"}:
        st.image(str(file_path), caption=file_path.name, width=preview_width)
        return

    if suffix in {".mp4", ".mov", ".webm", ".m4v"}:
        if not show_video_preview:
            st.caption("视频预览已关闭，可在上方切换后再加载。")
            return
        try:
            st.video(file_path.read_bytes())
        except Exception:
            st.video(str(file_path))
        return

    st.info(f"暂不支持预览该格式: {file_path.name}")


def render_artifact_browser(source: str) -> None:
    st.subheader("产物文件浏览器")
    history_df = load_task_history_df()
    if history_df.empty:
        st.info("暂无任务历史。")
        return

    scoped = history_df[history_df.get("source", "").astype(str) == source].copy()
    if scoped.empty:
        st.info("当前模块暂无可浏览任务。")
        return

    scoped["artifact_paths"] = scoped.get("artifact_paths", "").astype(str)
    scoped = scoped[scoped["artifact_paths"].str.strip() != ""]
    if scoped.empty:
        st.info("当前模块暂无已保存本地产物。")
        return

    scoped = scoped.sort_values("timestamp", ascending=False)
    option_labels = [
        f"{row.get('timestamp', '')} | {row.get('provider', '')} | {row.get('model', '')} | {row.get('task_id', '')}"
        for _, row in scoped.iterrows()
    ]

    selected_label = st.selectbox(
        "选择任务",
        options=option_labels,
        key=f"artifact_select_{source}",
    )
    selected_row = scoped.iloc[option_labels.index(selected_label)]

    st.caption(
        f"状态: {selected_row.get('status', '')} | 耗时(s): {selected_row.get('duration_seconds', '')} | result_url: {selected_row.get('result_url', '')}"
    )

    paths = _split_artifact_paths(selected_row.get("artifact_paths", ""))
    if not paths:
        st.info("该任务没有可用本地文件路径。")
        return

    size_options = {
        "小 (240px)": 240,
        "中 (420px)": 420,
        "大 (720px)": 720,
        "自适应": None,
    }
    control_col, video_col = st.columns([1, 1])
    with control_col:
        selected_size = st.selectbox(
            "预览尺寸",
            options=list(size_options.keys()),
            index=1,
            key=f"artifact_preview_size_{source}",
        )
    with video_col:
        show_video_preview = st.checkbox(
            "加载视频预览",
            value=False,
            key=f"artifact_video_preview_{source}",
        )

    st.caption(f"本地产物数量: {len(paths)}")
    for index, path_value in enumerate(paths, start=1):
        st.markdown(f"{index}. {path_value}")
        with st.expander(f"预览 {index}", expanded=index == 1):
            _render_local_artifact_preview(path_value, size_options[selected_size], show_video_preview)
