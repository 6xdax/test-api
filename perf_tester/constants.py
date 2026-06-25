from pathlib import Path


APP_DIR = Path(__file__).resolve().parent.parent
HISTORY_CSV = APP_DIR / "history_config.csv"
RESULTS_CSV = APP_DIR / "perf_test_results.csv"
TASK_HISTORY_CSV = APP_DIR / "task_status_history.csv"
VIDEO_REQUEST_LOG_JSONL = APP_DIR / "video_request_logs.jsonl"
DEFAULT_PROMPT = "你是什么模型"
REQUEST_TIMEOUT_SECONDS = 180

HISTORY_COLUMNS = ["base_url", "api_key", "model_list", "selected_models", "model_catalog", "updated_at"]
RESULT_COLUMNS = [
    "timestamp",
    "base_url",
    "model",
    "status",
    "ttft",
    "tpot",
    "token/s",
    "total_time",
    "total_tokens",
    "scenario",
    "concurrent",
    "request_index",
    "input_text",
    "output_text",
    "error",
    "start_at",
    "first_token_at",
    "end_at",
]

TASK_HISTORY_COLUMNS = [
    "timestamp",
    "source",
    "provider",
    "workflow",
    "base_url",
    "model",
    "task_id",
    "status",
    "progress",
    "duration_seconds",
    "result_url",
    "result_urls",
    "artifact_paths",
    "error",
]
