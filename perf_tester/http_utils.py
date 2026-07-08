from __future__ import annotations

import json
import re
from typing import Any


def strip_json_comments(raw_text: str) -> str:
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


def parse_json_object(raw_text: str, label: str) -> dict[str, object]:
    text = strip_json_comments(raw_text).strip()
    if not text:
        return {}
    parsed = json.loads(text)
    if not isinstance(parsed, dict):
        raise ValueError(f"{label} 必须是 JSON 对象")
    return parsed


def parse_json_value(raw_text: str, label: str) -> object | None:
    text = strip_json_comments(raw_text).strip()
    if not text:
        return None
    try:
        return json.loads(text)
    except json.JSONDecodeError as exc:
        raise ValueError(f"{label} JSON 解析失败: {exc}") from exc


def normalize_headers(headers: dict[str, Any] | None) -> dict[str, str]:
    if not headers:
        return {}
    return {str(key): str(value) for key, value in headers.items() if str(key).strip()}


def get_by_path(payload: object, path: str) -> object:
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


def path_value_as_text(payload: object, path: str) -> str:
    value = get_by_path(payload, path)
    if value is None:
        return ""
    if isinstance(value, (dict, list)):
        return json.dumps(value, ensure_ascii=False)
    return str(value)
