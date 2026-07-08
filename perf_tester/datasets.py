from __future__ import annotations

import csv
import json
from copy import deepcopy
from dataclasses import dataclass
from io import StringIO
from pathlib import Path
from typing import Any

from .constants import DATASETS_DIR
from .http_utils import parse_json_value, strip_json_comments

DATASET_TYPES = ("text", "image", "video")
DATASET_TYPE_LABELS = {
    "text": "文本",
    "image": "图像",
    "video": "视频",
}


@dataclass(frozen=True)
class TestCase:
    type: str
    case_id: str
    case_name: str
    prompt: str
    messages: object | None
    model_params: dict[str, Any]
    tags: str
    expected_checks: object | None
    raw: dict[str, Any]

    def variables(self) -> dict[str, str]:
        variables = {
            "type": self.type,
            "case_id": self.case_id,
            "case_name": self.case_name,
            "prompt": self.prompt,
            "tags": self.tags,
        }
        for key, value in self.raw.items():
            if value is None:
                variables[key] = ""
            elif isinstance(value, str):
                variables[key] = value
            else:
                variables[key] = json.dumps(value, ensure_ascii=False)
        return variables


def parse_cases(raw_text: str, default_type: str = "") -> list[TestCase]:
    text = raw_text.strip()
    if not text:
        return []
    if text.startswith("["):
        payload = json.loads(text)
        if not isinstance(payload, list):
            raise ValueError("测试集 JSON 必须是数组")
        return [_case_from_mapping(item, default_type) for item in payload if isinstance(item, dict)]
    if text.startswith("{"):
        return [_case_from_mapping(json.loads(line), default_type) for line in text.splitlines() if line.strip()]
    return _parse_csv_cases(text, default_type)


def parse_uploaded_cases(content: bytes, filename: str, default_type: str = "") -> list[TestCase]:
    text = content.decode("utf-8-sig")
    if filename.lower().endswith(".jsonl"):
        return [_case_from_mapping(json.loads(line), default_type) for line in text.splitlines() if line.strip()]
    return parse_cases(text, default_type=default_type)


def load_dataset_file(path: Path, default_type: str = "") -> list[TestCase]:
    return parse_uploaded_cases(path.read_bytes(), path.name, default_type=default_type)


def dataset_type_filename(source_type: str) -> str:
    normalized = source_type.strip().lower()
    if normalized not in DATASET_TYPES:
        normalized = "text"
    return f"{normalized}_cases.csv"


def dataset_path_for_type(source_type: str) -> Path:
    return DATASETS_DIR / dataset_type_filename(source_type)


def list_dataset_files(source_type: str = "") -> list[Path]:
    DATASETS_DIR.mkdir(parents=True, exist_ok=True)
    normalized = source_type.strip().lower()
    if normalized:
        path = dataset_path_for_type(normalized)
        return [path] if path.exists() and path.is_file() else []
    return sorted(
        path
        for path in DATASETS_DIR.iterdir()
        if path.is_file() and path.suffix.lower() in {".csv", ".json", ".jsonl"}
    )


def save_dataset_csv(filename: str, rows: list[dict[str, Any]]) -> Path:
    DATASETS_DIR.mkdir(parents=True, exist_ok=True)
    safe_name = _safe_dataset_filename(filename)
    if not safe_name.lower().endswith(".csv"):
        safe_name += ".csv"
    path = DATASETS_DIR / safe_name
    fieldnames = _fieldnames_for_rows(rows)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({field: _cell_to_text(row.get(field, "")) for field in fieldnames})
    return path


def cases_to_rows(cases: list[TestCase]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for case in cases:
        row = dict(case.raw)
        row.setdefault("type", case.type)
        row.setdefault("case_id", case.case_id)
        row.setdefault("case_name", case.case_name)
        row.setdefault("prompt", case.prompt)
        row.setdefault("tags", case.tags)
        if case.messages is not None:
            row.setdefault("messages", case.messages)
        if case.model_params:
            row.setdefault("model_params", case.model_params)
        if case.expected_checks:
            row.setdefault("expected_checks", case.expected_checks)
        rows.append(row)
    return rows


def filter_cases(cases: list[TestCase], source_type: str) -> list[TestCase]:
    normalized = source_type.strip().lower()
    return [case for case in cases if not case.type or case.type == normalized]


def apply_case_to_payload(payload: object | None, case: TestCase, model: str = "") -> object | None:
    rendered = _render_template(deepcopy(payload), {**case.variables(), "model": model})
    if not isinstance(rendered, dict):
        return rendered

    if model:
        rendered["model"] = model
    if case.messages is not None:
        rendered["messages"] = _render_template(deepcopy(case.messages), {**case.variables(), "model": model})
    elif case.prompt:
        _set_prompt(rendered, case.prompt)
    if case.model_params:
        rendered = _deep_merge(rendered, _render_template(deepcopy(case.model_params), {**case.variables(), "model": model}))
    return rendered


def render_payload_template(template_text: str, case: TestCase, model: str = "") -> object | None:
    rendered_text = _render_text_template(template_text, {**case.variables(), "model": model})
    text = strip_json_comments(rendered_text).strip()
    if not text:
        return None
    return json.loads(text)


def case_metadata(case: TestCase) -> dict[str, str]:
    return {
        "case_id": case.case_id,
        "case_name": case.case_name,
        "case_tags": case.tags,
    }


def evaluate_expected_checks(case: TestCase, *, output_text: str = "", output_count: int | None = None, payload: object | None = None) -> tuple[str, str]:
    checks = case.expected_checks
    if not checks:
        return "", ""
    if not isinstance(checks, dict):
        return "fail", "expected_checks 必须是 JSON 对象"

    errors: list[str] = []
    contains = checks.get("contains")
    if isinstance(contains, str) and contains not in output_text:
        errors.append(f"输出不包含: {contains}")
    if isinstance(contains, list):
        for item in contains:
            text = str(item)
            if text not in output_text:
                errors.append(f"输出不包含: {text}")

    not_contains = checks.get("not_contains")
    if isinstance(not_contains, str) and not_contains in output_text:
        errors.append(f"输出不应包含: {not_contains}")
    if isinstance(not_contains, list):
        for item in not_contains:
            text = str(item)
            if text in output_text:
                errors.append(f"输出不应包含: {text}")

    min_length = checks.get("min_length")
    if isinstance(min_length, (int, float)) and len(output_text) < int(min_length):
        errors.append(f"输出长度小于 {int(min_length)}")

    min_outputs = checks.get("min_outputs")
    if isinstance(min_outputs, (int, float)) and (output_count or 0) < int(min_outputs):
        errors.append(f"产物数量小于 {int(min_outputs)}")

    required_paths = checks.get("required_paths")
    if isinstance(required_paths, str):
        required_paths = [required_paths]
    if isinstance(required_paths, list):
        from .http_utils import get_by_path

        for path in required_paths:
            value = get_by_path(payload, str(path))
            if value is None or value == "":
                errors.append(f"缺少字段路径: {path}")

    return ("fail", "; ".join(errors)) if errors else ("pass", "")


def default_case(source_type: str, prompt: str = "") -> TestCase:
    return TestCase(
        type=source_type,
        case_id="",
        case_name="",
        prompt=prompt,
        messages=None,
        model_params={},
        tags="",
        expected_checks=None,
        raw={},
    )


def _parse_csv_cases(text: str, default_type: str) -> list[TestCase]:
    reader = csv.DictReader(StringIO(text))
    if not reader.fieldnames:
        raise ValueError("测试集 CSV 缺少表头")
    return [_case_from_mapping(row, default_type) for row in reader]


def _case_from_mapping(item: dict[str, Any], default_type: str) -> TestCase:
    case_type = str(item.get("type") or item.get("source") or default_type or "").strip().lower()
    case_id = str(item.get("case_id") or item.get("id") or "").strip()
    case_name = str(item.get("case_name") or item.get("name") or "").strip()
    prompt = str(item.get("prompt") or "").strip()
    tags = str(item.get("tags") or item.get("case_tags") or "").strip()
    messages = _parse_optional_json(item.get("messages"), "messages")
    model_params = _parse_optional_json(item.get("model_params"), "model_params")
    expected_checks = _parse_optional_json(item.get("expected_checks"), "expected_checks")
    if model_params is None:
        model_params = {}
    if not isinstance(model_params, dict):
        raise ValueError(f"{case_id or case_name or '测试用例'} 的 model_params 必须是 JSON 对象")
    return TestCase(
        type=case_type,
        case_id=case_id,
        case_name=case_name,
        prompt=prompt,
        messages=messages,
        model_params=model_params,
        tags=tags,
        expected_checks=expected_checks,
        raw=dict(item),
    )


def _parse_optional_json(value: Any, label: str) -> object | None:
    if value is None:
        return None
    if isinstance(value, float) and str(value) == "nan":
        return None
    if isinstance(value, (dict, list)):
        return value
    text = str(value).strip()
    if not text:
        return None
    return parse_json_value(text, label)


def _render_template(value: object, variables: dict[str, str]) -> object:
    if isinstance(value, str):
        rendered = value
        for key, item in variables.items():
            rendered = rendered.replace("{" + key + "}", item)
        return rendered
    if isinstance(value, list):
        return [_render_template(item, variables) for item in value]
    if isinstance(value, dict):
        return {key: _render_template(item, variables) for key, item in value.items()}
    return value


def _render_text_template(raw_text: str, variables: dict[str, str]) -> str:
    rendered = raw_text
    for key, value in variables.items():
        rendered = rendered.replace("{{" + key + "}}", value)
        rendered = rendered.replace("{" + key + "}", value)
    return rendered


def _set_prompt(payload: dict[str, Any], prompt: str) -> None:
    if isinstance(payload.get("messages"), list) and payload["messages"]:
        for message in reversed(payload["messages"]):
            if isinstance(message, dict) and message.get("role") == "user":
                message["content"] = prompt
                return
        last = payload["messages"][-1]
        if isinstance(last, dict):
            last["content"] = prompt
            return
    if "prompt" in payload:
        payload["prompt"] = prompt
        return
    payload["prompt"] = prompt


def _deep_merge(base: dict[str, Any], override: object) -> dict[str, Any]:
    if not isinstance(override, dict):
        return base
    for key, value in override.items():
        if isinstance(base.get(key), dict) and isinstance(value, dict):
            base[key] = _deep_merge(base[key], value)
        else:
            base[key] = value
    return base


def _safe_dataset_filename(filename: str) -> str:
    value = (filename or "dataset.csv").strip().replace("\\", "/").split("/")[-1]
    keep = []
    for char in value:
        keep.append(char if char.isalnum() or char in {"-", "_", "."} else "_")
    return "".join(keep).strip("._") or "dataset.csv"


def _fieldnames_for_rows(rows: list[dict[str, Any]]) -> list[str]:
    preferred = ["type", "case_id", "case_name", "prompt", "tags", "messages", "model_params", "expected_checks"]
    fields: list[str] = []
    for field in preferred:
        if any(field in row for row in rows):
            fields.append(field)
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(str(key))
    return fields or preferred[:5]


def _cell_to_text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, (dict, list)):
        return json.dumps(value, ensure_ascii=False)
    return str(value)
