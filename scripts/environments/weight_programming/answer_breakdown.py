"""Per-answer class breakdowns read from answer files: the rows of every record a report selects, and their grouping
by class with mean reward."""

from collections.abc import Callable
from pathlib import Path

import numpy as np

from scripts.environments.weight_programming.generation import load_split_records, read_answer_files


def load_answer_rows(
    answers: Path,
    splits: Path,
    slug: str | None,
    select: Callable[[dict], bool],
    build_row: Callable[[dict, str], dict],
    kind: str,
) -> list[dict]:
    """One row per selected record and sample over every split in ``splits`` that holds such records and has answer
    files in ``answers``; ``build_row(record, response)`` classifies one answer. Raises when no split qualifies
    (``kind`` names the records), and when a record has no answer in a sample."""
    names = sorted(path.stem for path in splits.glob("*.jsonl"))
    names = [name for name in names if any(answers.glob(f"*__{name}__s*.jsonl"))]
    rows = []
    for split, records in load_split_records(splits, names).items():
        selected = [record for record in records if select(record)]
        if not selected:
            continue
        for sample, responses in enumerate(read_answer_files(answers, split, slug)):
            missing = [record["id"] for record in selected if record["id"] not in responses]
            if missing:
                raise ValueError(
                    f"split {split} sample {sample}: no answer for {len(missing)} records, e.g. {missing[:3]}"
                )
            rows.extend(
                {"id": record["id"], "split": split, "sample": sample, **build_row(record, responses[record["id"]])}
                for record in selected
            )
    if not rows:
        raise ValueError(f"no split in {splits} with {kind} records has answer files in {answers}")
    return rows


def group_rewards(rows: list[dict], key: Callable[[dict], str]) -> dict:
    """Count, share of ``rows`` and mean ``reward`` per ``key(row)`` class, the largest class first."""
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


def format_breakdown(report: dict, noun: str, sections: tuple[tuple[str, str], ...]) -> str:
    """A header line of ``report``'s answer count and mean reward, then one table per (title, report key) in
    ``sections``."""
    lines = [f"{report['answers']} {noun}, mean reward {report['reward']:.3f}"]
    for title, key in sections:
        lines.append(f"\n{title:<42} {'n':>5} {'share':>6} {'reward':>7}")
        for name, stats in report[key].items():
            lines.append(f"{name:<42} {stats['n']:>5} {stats['share']:>6.1%} {stats['reward']:>7.3f}")
    return "\n".join(lines)
