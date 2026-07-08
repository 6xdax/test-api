from __future__ import annotations

import base64
from typing import Any


def extract_image_outputs(payload: Any) -> list[dict[str, str]]:
    outputs: list[dict[str, str]] = []

    def walk(node: Any) -> None:
        if isinstance(node, dict):
            if isinstance(node.get("url"), str) and node["url"].strip():
                outputs.append({"type": "url", "value": node["url"].strip()})
            if isinstance(node.get("b64_json"), str) and node["b64_json"].strip():
                outputs.append({"type": "b64_json", "value": node["b64_json"].strip()})
            for value in node.values():
                walk(value)
        elif isinstance(node, list):
            for item in node:
                walk(item)

    walk(payload)

    unique: list[dict[str, str]] = []
    seen: set[tuple[str, str]] = set()
    for item in outputs:
        key = (item["type"], item["value"])
        if key in seen:
            continue
        seen.add(key)
        unique.append(item)
    return unique


def decode_b64_image(raw_value: str) -> bytes:
    return base64.b64decode(raw_value)
