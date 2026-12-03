"""Where a model's answers to dark_motif tasks go wrong, read from answer files: which kernel cells its reasoning puts
the positive weight on against the pattern's '.' and '#' cells, whether its JSON follows that reasoning, and the reward.
Run from the repository root:
    python -m scripts.environments.weight_programming.dark_motif_report --answers <dir> --splits <dir> [--out f.json]"""

import argparse
import json
import re
from pathlib import Path

import numpy as np

from scripts.environments.weight_programming.generation import load_split_records, read_answer_files
from scripts.environments.weight_programming.tasks import (
    TaskSpec,
    build_mask,
    build_oracle_weights,
    find_weights_json,
    score_response,
    validate_weights,
)
from scripts.environments.weight_programming.tiny_cnn import WeightFormatError

POSITIVE = r"\+?\d+(?:\.\d+)?"
CELL_LIST = r"((?:\(\d+, \d+\)(?:, )?)*)"
# Per derivation format: the cell list of each label, and the sentence naming the label that gets the positive weight.
FORMATS = (
    (
        re.compile(rf"Must-be-(\w+) cells: {CELL_LIST}"),
        re.compile(rf"Weight {POSITIVE} on the \d+ must-be-(\w+) cells"),
    ),
    (
        re.compile(rf"the '(.)' cells \(must be [^)]*\) are {CELL_LIST}"),
        re.compile(rf"Weight {POSITIVE} on the \d+ '(.)' cells"),
    ),
)
CELL = re.compile(r"\((\d+), (\d+)\)")


def _cells(text: str, kernel: int) -> frozenset[tuple[int, int]]:
    return frozenset((int(r), int(c)) for r, c in CELL.findall(text) if int(r) < kernel and int(c) < kernel)


def find_reasoning_cells(response: str, kernel: int) -> tuple[frozenset, frozenset] | None:
    """The cells the reasoning gives the positive weight and the cells of its other listed sets, inside the ``kernel`` square;
    ``None`` without both a positive-weight sentence and the cell list it names."""
    for list_pattern, plus_pattern in FORMATS:
        lists = {label: _cells(body, kernel) for label, body in list_pattern.findall(response)}
        plus = plus_pattern.search(response)
        if plus and plus.group(1) in lists:
            others = [cells for label, cells in lists.items() if label != plus.group(1)]
            return lists[plus.group(1)], frozenset().union(*others)
    return None


def classify_reasoning(plus: frozenset | None, dots: frozenset, hashes: frozenset) -> dict:
    """``reasoning`` class of the positive-weight set against the pattern's '.' and '#' cells; ``cells_off`` adds the size of the
    symmetric difference with the nearer set and which set that is."""
    if plus is None:
        return {"reasoning": "no_reasoning"}
    if plus == dots:
        return {"reasoning": "right"}
    if plus == hashes:
        return {"reasoning": "polarity_wrong"}
    nearer, target = min((("'.'", dots), ("'#'", hashes)), key=lambda option: len(plus ^ option[1]))
    return {"reasoning": "cells_off", "cells_off_by": len(plus ^ target), "nearer": nearer}


def classify_weights(spec: TaskSpec, response: str, stated: np.ndarray | None) -> dict:
    """``weights`` class of the JSON in ``response`` against the sign pattern ``stated`` by its reasoning, and the
    number of kernel cells whose sign differs from the oracle's."""
    raw = find_weights_json(response)
    try:
        weights = validate_weights(raw, spec.arch) if raw is not None else None
    except WeightFormatError:
        weights = None
    if weights is None:
        return {"weights": "unparsed"}
    signs = np.sign(weights["conv_w"][0, 0])
    oracle = np.sign(np.asarray(build_oracle_weights(spec)["conv_w"])[0, 0])
    follows = (
        "no_reasoning"
        if stated is None
        else "follows_reasoning"
        if np.array_equal(signs, stated)
        else "differs_from_reasoning"
    )
    return {"weights": follows, "wrong_sign_cells": int(np.sum(signs != oracle))}


def build_row(record: dict, response: str) -> dict:
    """Classes and reward of one answer to a dark_motif record."""
    spec = TaskSpec.from_json(record["task"])
    kernel = spec.arch.kernel
    mask = build_mask(spec.params, kernel)
    dots = frozenset((int(r), int(c)) for r, c in np.argwhere(mask == -1))
    hashes = frozenset((int(r), int(c)) for r, c in np.argwhere(mask == 1))
    found = find_reasoning_cells(response, kernel)
    stated = None
    if found is not None:
        stated = np.zeros((kernel, kernel))
        for cells, sign in zip(found, (1.0, -1.0), strict=True):
            for cell in cells:
                stated[cell] = sign
    return {
        **classify_reasoning(None if found is None else found[0], dots, hashes),
        **classify_weights(spec, response, stated),
        "reward": score_response(spec, response)["reward"],
    }


def load_dark_motif_rows(answers: Path, splits: Path, slug: str | None) -> list[dict]:
    """One row per dark_motif record and sample over every split in ``splits`` that holds such records and has
    answer files in ``answers``; raises when no split qualifies, and when a record has no answer in a sample."""
    names = sorted(path.stem for path in splits.glob("*.jsonl"))
    names = [name for name in names if any(answers.glob(f"*__{name}__s*.jsonl"))]
    rows = []
    for split, records in load_split_records(splits, names).items():
        dark = [record for record in records if record["family"] == "dark_motif"]
        if not dark:
            continue
        for sample, responses in enumerate(read_answer_files(answers, split, slug)):
            missing = [record["id"] for record in dark if record["id"] not in responses]
            if missing:
                raise ValueError(
                    f"split {split} sample {sample}: no answer for {len(missing)} records, e.g. {missing[:3]}"
                )
            rows.extend(
                {"id": record["id"], "split": split, "sample": sample, **build_row(record, responses[record["id"]])}
                for record in dark
            )
    if not rows:
        raise ValueError(f"no split in {splits} with dark_motif records has answer files in {answers}")
    return rows


def _group(rows: list[dict], key) -> dict:
    groups: dict[str, list[float]] = {}
    for row in rows:
        groups.setdefault(key(row), []).append(row["reward"])
    return {
        name: {
            "n": len(rewards),
            "share": round(len(rewards) / len(rows), 4),
            "reward": round(float(np.mean(rewards)), 4),
        }
        for name, rewards in sorted(groups.items(), key=lambda item: -len(item[1]))
    }


def build_report(rows: list[dict]) -> dict:
    """Answer count and mean reward, the breakdown by ``reasoning`` and by (``reasoning``, ``weights``) pair
    (keyed ``reasoning | weights``), and the per-answer rows."""
    return {
        "answers": len(rows),
        "reward": round(float(np.mean([row["reward"] for row in rows])), 4),
        "by_reasoning": _group(rows, lambda row: row["reasoning"]),
        "by_pair": _group(rows, lambda row: f"{row['reasoning']} | {row['weights']}"),
        "rows": rows,
    }


def format_table(report: dict) -> str:
    lines = [f"{report['answers']} dark_motif answers, mean reward {report['reward']:.3f}"]
    for title, key in (("reasoning", "by_reasoning"), ("reasoning | weights", "by_pair")):
        lines.append(f"\n{title:<42} {'n':>5} {'share':>6} {'reward':>7}")
        for name, stats in report[key].items():
            lines.append(f"{name:<42} {stats['n']:>5} {stats['share']:>6.1%} {stats['reward']:>7.3f}")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--answers", type=Path, required=True, help="directory of <slug>__<split>__s<k>.jsonl files")
    parser.add_argument("--splits", type=Path, required=True, help="directory of <split>.jsonl")
    parser.add_argument("--model-slug", help="the model of the answer files when the directory holds several")
    parser.add_argument("--out", type=Path, help="write the full report with per-answer rows to this JSON file")
    args = parser.parse_args()
    report = build_report(load_dark_motif_rows(args.answers, args.splits, args.model_slug))
    if args.out is not None:
        args.out.write_text(json.dumps(report, indent=2) + "\n")
    print(format_table(report))


if __name__ == "__main__":
    main()
