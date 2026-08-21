#!/usr/bin/env python3
"""Copy gpt5_reference_translation into slang-KB.json."""

from __future__ import annotations

import argparse
import json
import os
import tempfile
from pathlib import Path
from typing import Any


SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_SOURCE = SCRIPT_DIR / "slang_testset_online_en_zh_lora_gpt5.json"
DEFAULT_TARGET = SCRIPT_DIR / "slang-KB.json"
FIELD_NAME = "gpt5_reference_translation"
MATCH_FIELDS = ("idiom", "sentence")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=f"Copy {FIELD_NAME!r} from the GPT-5 dataset to slang-KB.json."
    )
    parser.add_argument(
        "--source",
        type=Path,
        default=DEFAULT_SOURCE,
        help=f"source JSON file (default: {DEFAULT_SOURCE})",
    )
    parser.add_argument(
        "--target",
        type=Path,
        default=DEFAULT_TARGET,
        help=f"target JSON file to update (default: {DEFAULT_TARGET})",
    )
    return parser.parse_args()


def load_json_array(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as file:
        data = json.load(file)

    if not isinstance(data, list) or not all(isinstance(item, dict) for item in data):
        raise ValueError(f"{path} must contain a JSON array of objects")
    return data


def validate_alignment(
    source: list[dict[str, Any]], target: list[dict[str, Any]]
) -> None:
    if len(source) != len(target):
        raise ValueError(
            f"record count mismatch: source has {len(source)}, target has {len(target)}"
        )

    for index, (source_item, target_item) in enumerate(zip(source, target)):
        for match_field in MATCH_FIELDS:
            if source_item.get(match_field) != target_item.get(match_field):
                raise ValueError(
                    f"record {index} does not match on {match_field!r}: "
                    f"source={source_item.get(match_field)!r}, "
                    f"target={target_item.get(match_field)!r}"
                )
        if FIELD_NAME not in source_item:
            raise ValueError(f"source record {index} is missing {FIELD_NAME!r}")


def write_json_atomically(path: Path, data: list[dict[str, Any]]) -> None:
    temp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as temp_file:
            temp_path = Path(temp_file.name)
            json.dump(data, temp_file, ensure_ascii=False, indent=2)
            temp_file.write("\n")
            temp_file.flush()
            os.fsync(temp_file.fileno())
        temp_path.replace(path)
    except Exception:
        if temp_path is not None:
            temp_path.unlink(missing_ok=True)
        raise


def main() -> None:
    args = parse_args()
    source_path = args.source.resolve()
    target_path = args.target.resolve()

    source = load_json_array(source_path)
    target = load_json_array(target_path)
    validate_alignment(source, target)

    for source_item, target_item in zip(source, target):
        target_item[FIELD_NAME] = source_item[FIELD_NAME]

    write_json_atomically(target_path, target)
    print(f"Copied {FIELD_NAME!r} for {len(target)} records into {target_path}")


if __name__ == "__main__":
    main()
