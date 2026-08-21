from __future__ import annotations

import json
import re
from typing import Any


def extract_json(text: str) -> Any:
    """Decode JSON even when a model wraps it in prose or a markdown fence."""
    cleaned = re.sub(r"^\s*```(?:json)?\s*|\s*```\s*$", "", text.strip(), flags=re.I)
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        pass
    starts = [(cleaned.find("["), "[", "]"), (cleaned.find("{"), "{", "}")]
    starts = sorted(item for item in starts if item[0] >= 0)
    for start, opening, closing in starts:
        depth = 0
        in_string = False
        escaped = False
        for index in range(start, len(cleaned)):
            char = cleaned[index]
            if in_string:
                if escaped:
                    escaped = False
                elif char == "\\":
                    escaped = True
                elif char == '"':
                    in_string = False
                continue
            if char == '"':
                in_string = True
            elif char == opening:
                depth += 1
            elif char == closing:
                depth -= 1
                if depth == 0:
                    return json.loads(cleaned[start : index + 1])
    raise ValueError("model response does not contain valid JSON")
