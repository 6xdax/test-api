#!/usr/bin/env python3
import json
import urllib.request
import urllib.error
from pathlib import Path
from datetime import datetime, timezone
from zoneinfo import ZoneInfo

AUTH_PATH = Path.home() / ".codex" / "auth.json"
URL = "https://chatgpt.com/backend-api/wham/rate-limit-reset-credits"
BJ_TZ = ZoneInfo("Asia/Shanghai")

ISSUE_KEYS = [
    "issued_at", "issuedAt",
    "granted_at", "grantedAt",
    "created_at", "createdAt",
    "available_at", "availableAt",
    "starts_at", "startsAt",
]

EXPIRE_KEYS = [
    "expires_at", "expiresAt",
    "expire_at", "expireAt",
    "expiration_time", "expirationTime",
    "expired_at", "expiredAt",
    "ends_at", "endsAt",
]


def parse_time(value):
    if value is None:
        return None

    if isinstance(value, (int, float)):
        # 兼容秒级 / 毫秒级时间戳
        if value > 10_000_000_000:
            value = value / 1000
        return datetime.fromtimestamp(value, tz=timezone.utc).astimezone(BJ_TZ)

    if isinstance(value, str):
        s = value.strip()
        if not s:
            return None

        if s.endswith("Z"):
            s = s[:-1] + "+00:00"

        try:
            dt = datetime.fromisoformat(s)
        except ValueError:
            return None

        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)

        return dt.astimezone(BJ_TZ)

    return None


def find_first_time(obj, keys):
    for key in keys:
        if key in obj:
            dt = parse_time(obj.get(key))
            if dt:
                return dt
    return None


def walk(obj):
    if isinstance(obj, dict):
        issued = find_first_time(obj, ISSUE_KEYS)
        expires = find_first_time(obj, EXPIRE_KEYS)

        if issued and expires:
            yield issued, expires

        for value in obj.values():
            yield from walk(value)

    elif isinstance(obj, list):
        for item in obj:
            yield from walk(item)


def main():
    auth = json.loads(AUTH_PATH.read_text(encoding="utf-8"))
    access_token = auth.get("tokens", {}).get("access_token")

    if not access_token:
        print("没有在 ~/.codex/auth.json 里找到 tokens.access_token")
        return

    req = urllib.request.Request(
        URL,
        headers={
            "Authorization": f"Bearer {access_token}",
            "Accept": "application/json",
        },
        method="GET",
    )

    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            body = resp.read().decode("utf-8")
            data = json.loads(body)

    except urllib.error.HTTPError as e:
        if e.code == 401:
            print("401：凭证失效，或者 Authorization header 没带对。")
        else:
            print(f"请求失败：HTTP {e.code}")
        return

    except Exception as e:
        print(f"请求失败：{type(e).__name__}")
        return

    cards = list(walk(data))

    if not cards:
        print("请求成功，但没有识别到重置卡的发放时间和过期时间。")
        return

    # 去重，避免嵌套结构重复命中
    seen = set()
    unique_cards = []
    for issued, expires in cards:
        key = (issued.isoformat(), expires.isoformat())
        if key not in seen:
            seen.add(key)
            unique_cards.append((issued, expires))

    for i, (issued, expires) in enumerate(unique_cards, start=1):
        print(f"重置卡 {i}")
        print(f"发放时间：{issued.strftime('%Y-%m-%d %H:%M:%S')} 北京时间")
        print(f"过期时间：{expires.strftime('%Y-%m-%d %H:%M:%S')} 北京时间")
        print()


if __name__ == "__main__":
    main()