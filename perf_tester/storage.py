from __future__ import annotations

import csv
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

from .constants import (
    HISTORY_COLUMNS,
    HISTORY_CSV,
    RESULTS_CSV,
    RESULT_COLUMNS,
    TASK_HISTORY_COLUMNS,
    TASK_HISTORY_CSV,
    VIDEO_REQUEST_LOG_JSONL,
)
from .models import RequestMetrics


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def ensure_csv_file(path: Path, columns: list[str]) -> None:
    if path.exists():
        return
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()


def load_history_df() -> pd.DataFrame:
    ensure_csv_file(HISTORY_CSV, HISTORY_COLUMNS)
    _ensure_history_schema()
    try:
        return pd.read_csv(HISTORY_CSV)
    except pd.errors.EmptyDataError:
        return pd.DataFrame(columns=HISTORY_COLUMNS)


def load_results_df() -> pd.DataFrame:
    ensure_csv_file(RESULTS_CSV, RESULT_COLUMNS)
    _ensure_results_schema()
    try:
        return pd.read_csv(RESULTS_CSV)
    except pd.errors.EmptyDataError:
        return pd.DataFrame(columns=RESULT_COLUMNS)


def load_task_history_df() -> pd.DataFrame:
    ensure_csv_file(TASK_HISTORY_CSV, TASK_HISTORY_COLUMNS)
    _ensure_task_history_schema()
    try:
        return pd.read_csv(TASK_HISTORY_CSV, dtype=str, keep_default_na=False)
    except pd.errors.EmptyDataError:
        return pd.DataFrame(columns=TASK_HISTORY_COLUMNS)


def delete_result_by_row_index(row_index: int) -> bool:
    ensure_csv_file(RESULTS_CSV, RESULT_COLUMNS)
    _ensure_results_schema()
    frame = load_results_df()
    if frame.empty:
        return False
    if row_index < 0 or row_index >= len(frame):
        return False
    frame = frame.drop(index=row_index).reset_index(drop=True)
    frame.to_csv(RESULTS_CSV, index=False)
    return True


def save_history(
    base_url: str,
    api_key: str,
    models: list[str],
    selected_models: list[str],
    model_catalog: dict[str, list[str]] | None = None,
    persist_api_key: bool = False,
) -> None:
    history_df = load_history_df()
    normalized_base_url = base_url.rstrip("/")
    normalized_catalog = _normalize_model_catalog(model_catalog, models)
    new_row = pd.DataFrame(
        [
            {
                "base_url": normalized_base_url,
                "api_key": api_key if persist_api_key else "",
                "model_list": json.dumps(models, ensure_ascii=False),
                "selected_models": json.dumps(selected_models, ensure_ascii=False),
                "model_catalog": json.dumps(normalized_catalog, ensure_ascii=False),
                "updated_at": utc_now_iso(),
            }
        ]
    )
    history_df = history_df[history_df["base_url"] != normalized_base_url]
    history_df = pd.concat([history_df, new_row], ignore_index=True)
    history_df.to_csv(HISTORY_CSV, index=False)


def append_results(rows: list[RequestMetrics]) -> None:
    ensure_csv_file(RESULTS_CSV, RESULT_COLUMNS)
    _ensure_results_schema()
    if not rows:
        return
    frame = pd.DataFrame(
        [
            {
                "timestamp": row.timestamp,
                "source": "text",
                "provider": "Generic HTTP",
                "base_url": row.base_url,
                "model": row.model,
                "case_id": "",
                "case_name": "",
                "case_tags": "",
                "status": row.status,
                "ttft": row.ttft,
                "tpot": row.tpot,
                "token/s": (row.total_tokens / row.total_time)
                if (row.total_time is not None and row.total_time > 0 and row.total_tokens is not None)
                else None,
                "total_time": row.total_time,
                "create_time": None,
                "poll_count": None,
                "terminal_status": "",
                "output_count": None,
                "total_tokens": row.total_tokens,
                "scenario": row.scenario,
                "concurrent": row.concurrent,
                "request_index": row.request_index,
                "input_text": row.input_text,
                "output_text": row.output_text,
                "artifact_paths": "",
                "error": row.error,
                "start_at": row.start_at,
                "first_token_at": row.first_token_at,
                "end_at": row.end_at,
            }
            for row in rows
        ]
    )
    frame = frame.reindex(columns=RESULT_COLUMNS)
    frame.to_csv(RESULTS_CSV, mode="a", index=False, header=False)


def append_result_rows(rows: list[dict[str, Any]]) -> None:
    ensure_csv_file(RESULTS_CSV, RESULT_COLUMNS)
    _ensure_results_schema()
    if not rows:
        return
    normalized_rows: list[dict[str, Any]] = []
    for row in rows:
        normalized = {column: row.get(column, None) for column in RESULT_COLUMNS}
        normalized["timestamp"] = normalized.get("timestamp") or utc_now_iso()
        normalized_rows.append(normalized)
    frame = pd.DataFrame(normalized_rows).reindex(columns=RESULT_COLUMNS)
    frame.to_csv(RESULTS_CSV, mode="a", index=False, header=False)


def request_metrics_to_result_rows(
    rows: list[RequestMetrics],
    *,
    source: str = "text",
    provider: str = "Generic HTTP",
    case_id: str = "",
    case_name: str = "",
    case_tags: str = "",
) -> list[dict[str, Any]]:
    result_rows: list[dict[str, Any]] = []
    for row in rows:
        result_rows.append(
            {
                "timestamp": row.timestamp,
                "source": source,
                "provider": provider,
                "base_url": row.base_url,
                "model": row.model,
                "case_id": case_id,
                "case_name": case_name,
                "case_tags": case_tags,
                "status": row.status,
                "ttft": row.ttft,
                "tpot": row.tpot,
                "token/s": (row.total_tokens / row.total_time)
                if (row.total_time is not None and row.total_time > 0 and row.total_tokens is not None)
                else None,
                "total_time": row.total_time,
                "total_tokens": row.total_tokens,
                "scenario": row.scenario,
                "concurrent": row.concurrent,
                "request_index": row.request_index,
                "input_text": row.input_text,
                "output_text": row.output_text,
                "error": row.error,
                "start_at": row.start_at,
                "first_token_at": row.first_token_at,
                "end_at": row.end_at,
            }
        )
    return result_rows


def append_video_request_log(row: dict[str, Any]) -> None:
    VIDEO_REQUEST_LOG_JSONL.parent.mkdir(parents=True, exist_ok=True)
    normalized = {
        "timestamp": row.get("timestamp") or utc_now_iso(),
        **{key: value for key, value in row.items() if key != "timestamp"},
    }
    with VIDEO_REQUEST_LOG_JSONL.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(_redact_sensitive_values(normalized), ensure_ascii=False, default=str) + "\n")


def upsert_task_history(row: dict[str, Any]) -> None:
    ensure_csv_file(TASK_HISTORY_CSV, TASK_HISTORY_COLUMNS)
    _ensure_task_history_schema()
    frame = load_task_history_df()
    frame = frame.reindex(columns=TASK_HISTORY_COLUMNS).fillna("").astype("object")

    normalized = {column: row.get(column, "") for column in TASK_HISTORY_COLUMNS}
    normalized["timestamp"] = str(normalized.get("timestamp") or utc_now_iso())
    normalized["task_id"] = str(normalized.get("task_id") or "")
    for column in TASK_HISTORY_COLUMNS:
        if column in {"duration_seconds"}:
            value = normalized.get(column, "")
            normalized[column] = "" if value is None else value
            continue
        normalized[column] = str(normalized.get(column, "") or "")

    if normalized["task_id"]:
        matched = frame[frame["task_id"].astype(str) == normalized["task_id"]]
        if not matched.empty:
            idx = int(matched.index[-1])
            for key, value in normalized.items():
                frame.at[idx, key] = value
            frame.to_csv(TASK_HISTORY_CSV, index=False)
            return

    frame = pd.concat([frame, pd.DataFrame([normalized])], ignore_index=True)
    frame = frame.reindex(columns=TASK_HISTORY_COLUMNS)
    frame.to_csv(TASK_HISTORY_CSV, index=False)


def load_history_for_base_url(base_url: str) -> dict[str, Any] | None:
    normalized = base_url.strip().rstrip("/")
    if not normalized:
        return None
    history_df = load_history_df()
    matched = history_df[history_df["base_url"] == normalized]
    if matched.empty:
        return None
    record = matched.sort_values("updated_at", ascending=False).iloc[0]
    model_list = safe_json_loads(record.get("model_list", "[]"), fallback=[])
    selected_models = safe_json_loads(record.get("selected_models", "[]"), fallback=[])
    raw_catalog = safe_json_loads(record.get("model_catalog", ""), fallback={})
    model_catalog = _normalize_model_catalog(raw_catalog, model_list)
    return {
        "api_key": str(record.get("api_key", "") or ""),
        "model_list": model_list,
        "selected_models": selected_models,
        "model_catalog": model_catalog,
        "updated_at": str(record.get("updated_at", "") or ""),
    }


def safe_json_loads(raw_value: Any, fallback: Any) -> Any:
    if not isinstance(raw_value, str) or not raw_value:
        return fallback
    try:
        return json.loads(raw_value)
    except json.JSONDecodeError:
        return fallback


def _redact_sensitive_values(value: Any) -> Any:
    sensitive_keys = {"authorization", "api_key", "apikey", "x-api-key", "token", "access_token"}
    if isinstance(value, dict):
        redacted: dict[str, Any] = {}
        for key, item in value.items():
            key_text = str(key)
            if key_text.lower() in sensitive_keys:
                redacted[key] = "***REDACTED***"
            else:
                redacted[key] = _redact_sensitive_values(item)
        return redacted
    if isinstance(value, list):
        return [_redact_sensitive_values(item) for item in value]
    return value


def _ensure_results_schema() -> None:
    try:
        existing = pd.read_csv(RESULTS_CSV)
    except pd.errors.EmptyDataError:
        pd.DataFrame(columns=RESULT_COLUMNS).to_csv(RESULTS_CSV, index=False)
        return
    except FileNotFoundError:
        pd.DataFrame(columns=RESULT_COLUMNS).to_csv(RESULTS_CSV, index=False)
        return

    missing_columns = [column for column in RESULT_COLUMNS if column not in existing.columns]
    if not missing_columns and list(existing.columns) == RESULT_COLUMNS:
        return

    for column in missing_columns:
        existing[column] = None
    existing = existing.reindex(columns=RESULT_COLUMNS)
    existing.to_csv(RESULTS_CSV, index=False)


def _ensure_history_schema() -> None:
    try:
        existing = pd.read_csv(HISTORY_CSV)
    except pd.errors.EmptyDataError:
        pd.DataFrame(columns=HISTORY_COLUMNS).to_csv(HISTORY_CSV, index=False)
        return
    except FileNotFoundError:
        pd.DataFrame(columns=HISTORY_COLUMNS).to_csv(HISTORY_CSV, index=False)
        return

    missing_columns = [column for column in HISTORY_COLUMNS if column not in existing.columns]
    if not missing_columns and list(existing.columns) == HISTORY_COLUMNS:
        return

    for column in missing_columns:
        existing[column] = None
    existing = existing.reindex(columns=HISTORY_COLUMNS)
    existing.to_csv(HISTORY_CSV, index=False)


def _ensure_task_history_schema() -> None:
    try:
        existing = pd.read_csv(TASK_HISTORY_CSV)
    except pd.errors.EmptyDataError:
        pd.DataFrame(columns=TASK_HISTORY_COLUMNS).to_csv(TASK_HISTORY_CSV, index=False)
        return
    except FileNotFoundError:
        pd.DataFrame(columns=TASK_HISTORY_COLUMNS).to_csv(TASK_HISTORY_CSV, index=False)
        return

    missing_columns = [column for column in TASK_HISTORY_COLUMNS if column not in existing.columns]
    if not missing_columns and list(existing.columns) == TASK_HISTORY_COLUMNS:
        return

    for column in missing_columns:
        existing[column] = None
    existing = existing.reindex(columns=TASK_HISTORY_COLUMNS)
    existing.to_csv(TASK_HISTORY_CSV, index=False)


def _normalize_model_catalog(raw_catalog: Any, all_models: list[str]) -> dict[str, list[str]]:
    empty = {"all": [], "text": [], "image": [], "video": [], "unknown": []}
    if not isinstance(all_models, list):
        all_models = []
    all_models = [str(model) for model in all_models if isinstance(model, str) and model.strip()]

    if isinstance(raw_catalog, dict):
        merged = empty.copy()
        for key in merged:
            value = raw_catalog.get(key, [])
            if isinstance(value, list):
                merged[key] = sorted(set([str(item) for item in value if isinstance(item, str) and item.strip()]))
        if not merged["all"]:
            merged["all"] = sorted(set(all_models))
        if not merged["text"] and not merged["image"] and not merged["video"] and merged["all"]:
            inferred = _infer_model_catalog(merged["all"])
            merged["text"] = inferred["text"]
            merged["image"] = inferred["image"]
            merged["video"] = inferred["video"]
            merged["unknown"] = inferred["unknown"]
        return merged

    # 兼容旧历史：没有 tags 时，用模型名做简单推断。
    return _infer_model_catalog(all_models)


def _infer_model_catalog(all_models: list[str]) -> dict[str, list[str]]:
    text_models: list[str] = []
    image_models: list[str] = []
    video_models: list[str] = []
    for model in all_models:
        lower = model.lower()
        if any(token in lower for token in ["image", "dall-e", "flux", "midjourney", "gpt-5-image"]):
            image_models.append(model)
        elif any(token in lower for token in ["video", "seedance", "kling", "hailuo", "happyhorse", "i2v", "t2v"]):
            video_models.append(model)
        else:
            text_models.append(model)

    unknown_models = [
        model
        for model in all_models
        if model not in text_models and model not in image_models and model not in video_models
    ]

    return {
        "all": sorted(set(all_models)),
        "text": sorted(set(text_models)),
        "image": sorted(set(image_models)),
        "video": sorted(set(video_models)),
        "unknown": sorted(set(unknown_models)),
    }
