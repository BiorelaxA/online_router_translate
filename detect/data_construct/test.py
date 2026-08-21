#!/usr/bin/env python3
"""Use Yibu's Google Serp API from the command line.

Example:
    export YIBU_API_KEY="sk-..."
    python detect/data_construct/test.py "一步 API"
"""

import argparse
import json
import os
import sys
import urllib.error
import urllib.parse
import urllib.request
from typing import Any, Dict, Optional


SEARCH_URL = "https://yibuapi.com/serpapi/search"


def google_search(
    query: str,
    api_key: str,
    *,
    location: Optional[str] = None,
    google_domain: str = "google.com",
    gl: Optional[str] = None,
    hl: Optional[str] = None,
    start: int = 0,
    num: Optional[int] = None,
    timeout: float = 60.0,
) -> Dict[str, Any]:
    """Search Google through Yibu and return the decoded JSON response."""
    params: Dict[str, Any] = {
        "api_key": api_key,
        "q": query,
        "engine": "google",
        "google_domain": google_domain,
        "output": "json",
    }
    optional_params = {
        "location": location,
        "gl": gl,
        "hl": hl,
        "start": start if start else None,
        "num": num,
    }
    params.update(
        {key: value for key, value in optional_params.items() if value is not None}
    )

    url = f"{SEARCH_URL}?{urllib.parse.urlencode(params)}"
    request = urllib.request.Request(
        url,
        headers={
            "Authorization": f"Bearer {api_key}",
            "Accept": "application/json",
            "User-Agent": "python-yibu-google-search/1.0",
        },
        method="GET",
    )

    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            raw_response = response.read().decode("utf-8")
    except urllib.error.HTTPError as exc:
        error_body = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(
            f"Yibu search returned HTTP {exc.code}: {error_body}"
        ) from exc
    except urllib.error.URLError as exc:
        raise RuntimeError(f"Could not connect to Yibu search API: {exc.reason}") from exc

    try:
        result = json.loads(raw_response)
    except json.JSONDecodeError as exc:
        raise RuntimeError(
            f"Yibu search returned invalid JSON: {raw_response[:500]}"
        ) from exc

    if not isinstance(result, dict):
        raise RuntimeError("Yibu search returned an unexpected JSON response")
    return result


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Search Google through Yibu's Serp API."
    )
    parser.add_argument("query", help="Google search query")
    parser.add_argument(
        "--api-key",
        default=os.environ.get("YIBU_API_KEY"),
        help="Yibu API key (default: YIBU_API_KEY environment variable)",
    )
    parser.add_argument("--location", help="Search location, for example 'China'")
    parser.add_argument("--google-domain", default="google.com")
    parser.add_argument("--gl", help="Two-letter result country code, for example cn")
    parser.add_argument("--hl", help="Two-letter Google interface language, for example zh-cn")
    parser.add_argument("--start", type=int, default=0, help="Result offset")
    parser.add_argument("--num", type=int, help="Requested number of results")
    parser.add_argument("--timeout", type=float, default=60.0)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if not args.api_key:
        print(
            "Error: set YIBU_API_KEY or pass --api-key.",
            file=sys.stderr,
        )
        return 2
    if args.start < 0:
        print("Error: --start cannot be negative.", file=sys.stderr)
        return 2
    if args.num is not None and args.num <= 0:
        print("Error: --num must be greater than zero.", file=sys.stderr)
        return 2

    try:
        result = google_search(
            args.query,
            args.api_key,
            location=args.location,
            google_domain=args.google_domain,
            gl=args.gl,
            hl=args.hl,
            start=args.start,
            num=args.num,
            timeout=args.timeout,
        )
    except RuntimeError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
