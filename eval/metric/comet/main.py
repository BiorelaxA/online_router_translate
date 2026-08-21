import argparse
import datetime
import json
import re
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_INPUT = PROJECT_ROOT / "eval/translate/Cot_eval_new.json"
DEFAULT_MODEL = (PROJECT_ROOT / "../../Models/wmt22-comet-da/checkpoints/model.ckpt").resolve()
DEFAULT_RESULT_DIR = PROJECT_ROOT / "eval/metric/comet/result"

SOURCE_KEY = "sentence"
REFERENCE_KEY = "reference"
SUPPORTED_LABELS = ("Figurative", "Without_Idiom")


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Score translations with COMET. --target may be a top-level JSON field "
            "(for example cot_result) or a translation candidate ID (for example c0)."
        )
    )
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT, help="Input JSON file")
    parser.add_argument(
        "--target",
        default="cot_result",
        help="Top-level translation field or translation_candidates candidate_id (default: cot_result)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Result text file (default: result/<input_stem>_<target>.txt)",
    )
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL, help="COMET checkpoint path")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--gpus", type=int, default=1)
    return parser.parse_args()


def extract_final_translation(text):
    """Extract the last Final Translation; leave plain translations unchanged."""
    if not isinstance(text, str):
        raise TypeError(f"Expected translation to be str, got {type(text).__name__}")

    marker = re.compile(
        r"\*{0,3}\s*Final\s+Translation\s*\*{0,3}\s*:?[ \t]*",
        re.IGNORECASE,
    )
    matches = list(marker.finditer(text))
    if matches:
        text = text[matches[-1].end():]

    translation = text.strip()
    if not translation:
        raise ValueError("Final translation is empty")
    return translation


def get_target_translation(entry, target, entry_index):
    """Read a top-level translation field or a candidate such as c0."""
    if target in entry:
        value = entry[target]
        try:
            return extract_final_translation(value)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"Record {entry_index}: invalid top-level translation field {target!r}: {exc}"
            ) from exc

    candidate_id = target.removeprefix("candidate:")
    for candidate in entry.get("translation_candidates", []):
        if candidate.get("candidate_id") == candidate_id:
            try:
                return extract_final_translation(candidate.get("translation"))
            except (TypeError, ValueError) as exc:
                raise ValueError(
                    f"Record {entry_index}: invalid translation for candidate {candidate_id!r}: {exc}"
                ) from exc

    raise ValueError(
        f"Record {entry_index}: target {target!r} is neither a top-level field nor an existing "
        "translation candidate ID"
    )


def build_comet_inputs(data, target):
    grouped = {label: [] for label in SUPPORTED_LABELS}

    for index, entry in enumerate(data):
        label = entry.get("label")
        if label not in grouped:
            raise ValueError(
                f"Record {index}: unsupported or missing label {label!r}; "
                f"expected one of {SUPPORTED_LABELS}"
            )

        try:
            sample = {
                "src": entry[SOURCE_KEY],
                "mt": get_target_translation(entry, target, index),
                "ref": entry[REFERENCE_KEY],
            }
        except KeyError as exc:
            raise ValueError(f"Record {index}: missing required field {exc.args[0]!r}") from exc
        grouped[label].append(sample)

    return grouped


def predict_score(model, samples, label, batch_size, gpus):
    if not samples:
        print(f"Skipping {label}: no samples")
        return None
    output = model.predict(samples, batch_size=batch_size, gpus=gpus)
    if output is None:
        raise RuntimeError(f"COMET returned no prediction output for non-empty group {label!r}")
    return output.system_score


def format_score(score):
    return "N/A (no samples)" if score is None else str(score)


def main():
    args = parse_args()
    if args.batch_size <= 0:
        raise ValueError("--batch-size must be greater than zero")
    if args.gpus < 0:
        raise ValueError("--gpus cannot be negative")

    with args.input.open("r", encoding="utf-8") as file:
        data = json.load(file)
    if not isinstance(data, list) or not data:
        raise ValueError(f"Input must be a non-empty JSON list: {args.input}")

    grouped = build_comet_inputs(data, args.target)
    all_samples = [sample for label in SUPPORTED_LABELS for sample in grouped[label]]

    # Import only when scoring so `python main.py --help` does not initialize COMET.
    from comet import load_from_checkpoint

    model = load_from_checkpoint(str(args.model))
    scores = {
        "Avg": predict_score(model, all_samples, "Avg", args.batch_size, args.gpus),
        "Figurative": predict_score(
            model, grouped["Figurative"], "Figurative", args.batch_size, args.gpus
        ),
        "Without_Idiom": predict_score(
            model, grouped["Without_Idiom"], "Without_Idiom", args.batch_size, args.gpus
        ),
    }

    for label, score in scores.items():
        print(f"{label}: {format_score(score)}")

    safe_target = re.sub(r"[^A-Za-z0-9_.-]+", "_", args.target)
    output_file = args.output or DEFAULT_RESULT_DIR / f"{args.input.stem}_{safe_target}.txt"
    output_file.parent.mkdir(parents=True, exist_ok=True)
    current_time = datetime.datetime.now().strftime("%Y-%m-%d %H:%M")
    with output_file.open("a", encoding="utf-8") as file:
        file.write(f"{current_time}\n")
        file.write(f"INPUT: {args.input}\n")
        file.write(f"TARGET: {args.target}\n")
        for label, score in scores.items():
            file.write(f"LABEL: {label}\n")
            file.write(f"comet score: {format_score(score)}\n")
        file.write("\n")

    print(f"Results appended to: {output_file}")


if __name__ == "__main__":
    main()
