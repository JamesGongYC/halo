"""Where a model's answers to xor compose tasks go wrong, read from answer files: which boolean function of the two
pattern detections the written hidden and readout weights compute, whether the two conv filters are the oracle's, and
the reward. Run from the repository root:
    python -m scripts.environments.weight_programming.xor_report --answers <dir> --splits <dir> [--out f.json]"""

import argparse
import itertools
import json
from pathlib import Path

import numpy as np

from scripts.environments.weight_programming.answer_breakdown import (
    format_breakdown,
    group_rewards,
    load_answer_rows,
)
from scripts.environments.weight_programming.tasks import (
    TaskSpec,
    build_oracle_weights,
    find_weights_json,
    score_response,
    validate_weights,
)
from scripts.environments.weight_programming.tiny_cnn import WeightFormatError

# Class of the readout on (fA, fB) = (0, 0), (0, 1), (1, 0), (1, 1).
OP_NAMES = {
    (0, 0, 0, 1): "and",
    (0, 1, 1, 1): "or",
    (0, 1, 1, 0): "xor",
    (1, 0, 0, 1): "xnor",
    (0, 0, 1, 0): "A and not B",
    (0, 1, 0, 0): "B and not A",
    (0, 0, 1, 1): "A",
    (0, 1, 0, 1): "B",
    (1, 1, 0, 0): "not A",
    (1, 0, 1, 0): "not B",
    (1, 1, 1, 0): "nand",
    (1, 0, 0, 0): "nor",
    (1, 0, 1, 1): "A or not B",
    (1, 1, 0, 1): "B or not A",
    (0, 0, 0, 0): "always 0",
    (1, 1, 1, 1): "always 1",
}


def compute_op(weights: dict[str, np.ndarray], swapped: bool) -> str:
    """Name of the boolean function of (fA, fB) in {0,1}^2 that ``weights``' hidden and readout layers compute on binary
    features, class 1 iff logit 1 exceeds logit 0; ``swapped`` says channel 0 detects pattern B, so the features
    enter in the order (fB, fA)."""
    table = []
    for f_a, f_b in itertools.product((0, 1), repeat=2):
        features = np.array([f_b, f_a] if swapped else [f_a, f_b], dtype=float)
        hidden = np.maximum(weights["hid_w"] @ features + weights["hid_b"], 0.0)
        logits = weights["out_w"] @ hidden + weights["out_b"]
        table.append(int(logits[1] > logits[0]))
    return OP_NAMES[tuple(table)]


def classify_filters(weights: dict[str, np.ndarray], oracle: dict[str, np.ndarray]) -> tuple[str, bool]:
    """``filters`` class of the two conv channels against the oracle's (``right``, ``signs_right_bias_wrong`` or
    ``signs_wrong``), and whether the channels come in the swapped order."""
    signs, wanted = np.sign(weights["conv_w"]), np.sign(oracle["conv_w"])
    if np.array_equal(signs, wanted):
        order = slice(None)
    elif np.array_equal(signs, wanted[::-1]):
        order = slice(None, None, -1)
    else:
        return "signs_wrong", False
    swapped = order.step == -1
    return ("right" if np.allclose(weights["conv_b"][order], oracle["conv_b"]) else "signs_right_bias_wrong"), swapped


def build_row(record: dict, response: str) -> dict:
    """``op``, ``filters`` and reward of one answer to an xor compose record."""
    spec = TaskSpec.from_json(record["task"])
    reward = score_response(spec, response)["reward"]
    raw = find_weights_json(response)
    try:
        weights = validate_weights(raw, spec.arch) if raw is not None else None
    except WeightFormatError:
        weights = None
    if weights is None:
        return {"op": "unparsed", "filters": "unparsed", "reward": reward}
    oracle = {name: np.asarray(value, dtype=float) for name, value in build_oracle_weights(spec).items()}
    filters, swapped = classify_filters(weights, oracle)
    return {"op": compute_op(weights, swapped), "filters": filters, "reward": reward}


def is_xor_record(record: dict) -> bool:
    return record["family"] == "compose" and TaskSpec.from_json(record["task"]).params["op"] == "xor"


def build_report(rows: list[dict]) -> dict:
    """Answer count and mean reward, the breakdown by ``op``, by ``filters`` and by (``op``, ``filters``) pair
    (keyed ``op | filters``), and the per-answer rows."""
    return {
        "answers": len(rows),
        "reward": round(float(np.mean([row["reward"] for row in rows])), 4),
        "by_op": group_rewards(rows, lambda row: row["op"]),
        "by_filters": group_rewards(rows, lambda row: row["filters"]),
        "by_pair": group_rewards(rows, lambda row: f"{row['op']} | {row['filters']}"),
        "rows": rows,
    }


def format_table(report: dict) -> str:
    return format_breakdown(
        report, "xor answers", (("op", "by_op"), ("filters", "by_filters"), ("op | filters", "by_pair"))
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--answers", type=Path, required=True, help="directory of <slug>__<split>__s<k>.jsonl files")
    parser.add_argument("--splits", type=Path, required=True, help="directory of <split>.jsonl")
    parser.add_argument("--model-slug", help="the model of the answer files when the directory holds several")
    parser.add_argument("--out", type=Path, help="write the full report with per-answer rows to this JSON file")
    args = parser.parse_args()
    rows = load_answer_rows(args.answers, args.splits, args.model_slug, is_xor_record, build_row, "xor compose")
    report = build_report(rows)
    if args.out is not None:
        args.out.write_text(json.dumps(report, indent=2) + "\n")
    print(format_table(report))


if __name__ == "__main__":
    main()
