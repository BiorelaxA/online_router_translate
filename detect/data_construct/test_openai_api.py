#!/usr/bin/env python3
"""Send a minimal chat-completions request to test API access and quota."""

from __future__ import annotations

import argparse
import json
import os
import socket
import sys
import urllib.error
import urllib.request
from typing import Any


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--base-url",
        default=os.getenv("OPENAI_BASE_URL", "https://yibuapi.com/v1"),
        help="OpenAI-compatible API base URL (default: OPENAI_BASE_URL)",
    )
    parser.add_argument(
        "--model",
        default=os.getenv("OPENAI_MODEL", "claude-fable-5"),
        help="Model name (default: OPENAI_MODEL or gpt-5)",
    )
    parser.add_argument(
        "--api-key-env",
        default="OPENAI_API_KEY",
        help="Name of the environment variable containing the API key",
    )
    parser.add_argument("--timeout", type=float, default=30.0)
    return parser


def error_details(raw: str) -> tuple[str, str]:
    """Extract an OpenAI-style error code and message when possible."""
    try:
        payload = json.loads(raw)
    except json.JSONDecodeError:
        return "", raw.strip()
    error = payload.get("error", {}) if isinstance(payload, dict) else {}
    if not isinstance(error, dict):
        return "", raw.strip()
    return str(error.get("code") or ""), str(error.get("message") or raw).strip()


def explain_http_error(status: int, code: str, message: str) -> str:
    combined = f"{code} {message}".casefold()
    if "quota" in combined or "insufficient_user_quota" in combined:
        return "账户额度不足，当前 API Key 无法完成模型请求。"
    if status in (401, 403):
        return "鉴权或访问权限失败，请检查 API Key、账户状态和模型权限。"
    if status == 404 or "model_not_found" in combined:
        return "接口地址或模型名称不正确。"
    if status == 429:
        return "请求被限流；若错误信息包含 quota，则是额度不足，否则稍后重试。"
    return "API 返回了错误响应。"


def extract_content(payload: dict[str, Any]) -> str:
    choices = payload.get("choices") or []
    if not choices or not isinstance(choices[0], dict):
        raise ValueError("响应中没有 choices")
    message = choices[0].get("message") or {}
    content = message.get("content") if isinstance(message, dict) else None
    if not isinstance(content, str) or not content.strip():
        raise ValueError("响应中没有有效的 assistant content")
    return content.strip()


def main() -> int:
    args = build_parser().parse_args()
    api_key = os.getenv(args.api_key_env)
    if not api_key:
        print(f"失败：环境变量 {args.api_key_env} 未设置。", file=sys.stderr)
        print(f'请先执行：export {args.api_key_env}="你的 API Key"', file=sys.stderr)
        return 2

    url = args.base_url.rstrip("/") + "/chat/completions"
    body = {
        "model": args.model,
        "messages": [{"role": "user", "content": "Reply with exactly: OK"}],
    }
    request = urllib.request.Request(
        url,
        data=json.dumps(body).encode("utf-8"),
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
            "Accept": "application/json",
            "User-Agent": "openai-quota-test/1.0",
        },
        method="POST",
    )

    print(f"正在测试：{url}")
    print(f"模型：{args.model}")
    try:
        with urllib.request.urlopen(request, timeout=args.timeout) as response:
            raw = response.read().decode("utf-8", errors="replace")
            print(raw)
        payload = json.loads(raw)
        content = extract_content(payload)
    except urllib.error.HTTPError as exc:
        raw = exc.read().decode("utf-8", errors="replace")[:2000]
        code, message = error_details(raw)
        print(raw)
        print(f"测试失败：HTTP {exc.code}", file=sys.stderr)
        if code:
            print(f"错误代码：{code}", file=sys.stderr)
        print(f"原因判断：{explain_http_error(exc.code, code, message)}", file=sys.stderr)
        print(f"接口信息：{message}", file=sys.stderr)
        return 1
    except (urllib.error.URLError, TimeoutError, socket.timeout) as exc:
        print(f"测试失败：无法连接 API（{exc}）", file=sys.stderr)
        return 1
    except (json.JSONDecodeError, ValueError) as exc:
        print(f"测试失败：API 响应格式异常（{exc}）", file=sys.stderr)
        return 1

    print("测试成功：API Key 有效，并且当前账户可以完成模型请求。")
    print(f"模型回复：{content}")
    usage = payload.get("usage")
    if isinstance(usage, dict):
        print("Token 用量：" + json.dumps(usage, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
