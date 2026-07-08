from __future__ import annotations

import json
from copy import deepcopy
from pathlib import Path
from typing import Any

from .constants import APP_DIR


PROVIDER_TEMPLATES: dict[str, dict[str, Any]] = {
    "OpenAI Text": {
        "source": "text",
        "method": "POST",
        "url": "{base_url}/v1/chat/completions",
        "headers": {"Authorization": "Bearer {api_key}", "Content-Type": "application/json"},
        "body": {
            "model": "{model}",
            "messages": [{"role": "user", "content": "{prompt}"}],
            "temperature": 0,
            "stream": True,
        },
    },
    "OpenAI Image": {
        "source": "image",
        "method": "POST",
        "url": "{base_url}/v1/images/generations",
        "headers": {"Authorization": "Bearer {api_key}", "Content-Type": "application/json"},
        "body": {
            "model": "{model}",
            "prompt": "{prompt}",
            "size": "1024x1024",
            "n": 1,
        },
    },
    "TokenRouter Video": {
        "source": "video",
        "create_method": "POST",
        "create_url": "https://api.tokenrouter.com/v1/video/generations",
        "headers": {"Authorization": "Bearer {api_key}", "Content-Type": "application/json"},
        "body": {
            "model": "{model}",
            "prompt": "{prompt}",
            "metadata": {"duration": 5, "resolution": "720p"},
        },
        "task_id_path": "task_id",
        "status_path": "data.status",
        "progress_path": "data.progress",
        "result_url_path": "data.result_url",
        "poll_method": "GET",
        "poll_url_template": "https://api.tokenrouter.com/v1/video/generations/{task_id}",
        "terminal_statuses": "SUCCESS,SUCCEEDED,FAILURE,FAILED,CANCELLED,CANCELED",
    },
}


def template_names(source: str) -> list[str]:
    normalized = source.strip().lower()
    templates = load_provider_templates()
    return [name for name, template in templates.items() if template.get("source") == normalized]


def render_template(name: str, *, base_url: str, api_key: str, model: str, prompt: str) -> dict[str, Any]:
    templates = load_provider_templates()
    if name not in templates:
        raise ValueError(f"未知供应商模板: {name}")
    variables = {
        "base_url": (base_url.strip().rstrip("/") or "https://api.openai.com"),
        "api_key": api_key.strip() or "YOUR_API_KEY",
        "model": model.strip() or "your-model",
        "prompt": prompt,
    }
    return _render(deepcopy(templates[name]), variables)


def load_provider_templates() -> dict[str, dict[str, Any]]:
    templates = {name: deepcopy(value) for name, value in PROVIDER_TEMPLATES.items()}
    providers_dir = APP_DIR / "providers"
    if not providers_dir.exists():
        return templates
    for path in sorted(providers_dir.glob("*.json")):
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            continue
        if isinstance(payload, dict):
            templates.setdefault(path.stem.replace("_", " ").title(), payload)
    return templates


def dumps_json(value: object) -> str:
    return json.dumps(value, ensure_ascii=False, indent=2)


def _render(value: object, variables: dict[str, str]) -> object:
    if isinstance(value, str):
        rendered = value
        for key, item in variables.items():
            rendered = rendered.replace("{" + key + "}", item)
        return rendered
    if isinstance(value, list):
        return [_render(item, variables) for item in value]
    if isinstance(value, dict):
        return {key: _render(item, variables) for key, item in value.items()}
    return value
