"""Step-by-step derivations of the oracle weights of a weight-programming task, as SFT rows (system, user, assistant)
that end in the weights JSON. Every row is scored with the environment's own scorer and must reach reward 1.0.
Run from the repository root:
    python -m scripts.environments.weight_programming.derivations --splits <dir> --split train --out <file.jsonl>"""

import argparse
import json
import random
import re
from pathlib import Path

import numpy as np

from scripts.environments.weight_programming.splits import SPLITS
from scripts.environments.weight_programming.tasks import (
    COLORS,
    SYSTEM_PROMPT,
    TaskSpec,
    build_mask,
    score_response,
)

MODES = ("derivation", "json-only")
SFT_SPLITS = ("train", "val")
HELD_OUT_FAMILIES = ("dark_motif",)
HELD_OUT_OPS = ("xor",)
_RULES = {
    "vertical": "column {mid}, rows 0 to {last}",
    "horizontal": "row {mid}, columns 0 to {last}",
    "diagonal": "cells (i, i) for i = 0 to {last}",
    "antidiagonal": "cells (i, {last}-i) for i = 0 to {last}",
}
_KERNEL_BLOCK = re.compile(r"^conv_w\[(\d+)\]\[(\d+)\]:[^\n]*\n((?:\[[^\n]*\]\n?)+)", re.MULTILINE)
_OP_READOUT = {
    "and": ("hA + hB", "1.5"),
    "or": ("hA + hB", "0.5"),
    "and_not": ("hA - hB", "0.5"),
    "xor": ("hA + hB", "0.5"),
}


def _say(rng: random.Random, *options: str) -> str:
    return options[rng.randrange(len(options))]


def _cells(mask: np.ndarray) -> str:
    return ", ".join(f"({r}, {c})" for r, c in zip(*np.nonzero(mask), strict=True))


def _positions_line(spec: TaskSpec) -> str:
    arch = spec.arch
    side = arch.size - arch.kernel + 1
    return f"The valid {arch.kernel}x{arch.kernel} convolution on a {arch.size}x{arch.size} image has ({arch.size}-{arch.kernel}+1)^2 = {side}^2 = {side * side} positions."


def _filter_lines(
    primitive: dict, spec: TaskSpec, name: str | None, rng: random.Random, dark: bool = False
) -> list[str]:
    """The matched filter of one pattern: the cells it names, its +2/-2 weights, its bias and why a match gives 1."""
    k, mid = spec.arch.kernel, spec.arch.kernel // 2
    mask = build_mask(primitive, k)
    on, off = int((mask == 1).sum()), int((mask == -1).sum())
    who = f"{name}: " if name else ""
    if primitive["kind"] == "line":
        length = primitive["length"]
        rule = _RULES[primitive["orientation"]].format(mid=mid, last=length - 1)
        lines = [
            f"{who}a {primitive['orientation']} run of {length} lit pixels covers window cells {_cells(mask == 1)} ({rule})."
        ]
        lines.append(f"Weight 2 on those {on} cells, 0 on every other cell.")
        violation = "a run cell is off"
    elif dark:
        lines = [
            f"{who}the '#' cells (must be dark, pixel 0) are {_cells(mask == 1)}; the '.' cells (must be light, pixel 1) are {_cells(mask == -1)}."
        ]
        lines.append(f"Weight -2 on the {on} dark cells, +2 on the {off} light cells, 0 elsewhere.")
        violation = "a dark cell is light or a light cell is dark"
    else:
        lines = [
            f"{who}the '#' cells (must be on) are {_cells(mask == 1)}; the '.' cells (must be off) are {_cells(mask == -1)}."
        ]
        lines.append(f"Weight 2 on the {on} '#' cells, -2 on the {off} '.' cells, 0 elsewhere.")
        violation = "a '#' cell is off or a '.' cell is lit"
    if primitive["kind"] == "motif" and k > 3:
        lines.append(f"The pattern fills the top-left 3x3 of the {k}x{k} window; the rest of the window is 0.")
    count = off if dark else on
    bias = 1 - 2 * count
    lines.append(f"Bias{f' for {name}' if name else ''}: 1 - 2*{count} = {bias}.")
    lines.append(
        _say(
            rng,
            f"A full match sums to 2*{count} + ({bias}) = 1, so ReLU gives 1. Each violation ({violation}) lowers the sum by 2, so the sum is at most -1 and ReLU gives 0.",
            f"With every cell right the sum is 2*{count} + ({bias}) = 1 and ReLU keeps 1. Any violation ({violation}) costs 2, leaving at most -1, which ReLU turns into 0.",
        )
    )
    return lines


def _single_pattern(spec: TaskSpec, rng: random.Random) -> list[str]:
    arch = spec.arch
    dark = spec.family == "dark_motif"
    thing = f"the {spec.params['orientation']} run" if spec.family == "line" else "the pattern"
    lines = [
        _say(
            rng,
            "Step 1: one matched filter detects the pattern.",
            "Step 1: write one filter that fires on the pattern.",
        )
    ]
    lines += _filter_lines(spec.params, spec, None, rng, dark)
    lines += [
        "Step 2: pooling and readout.",
        _positions_line(spec),
        f"Max pool keeps the largest output, so the feature f is 1 if some window holds {thing}, else 0. The empty border ring of {arch.kernel - 1} pixels keeps every placement fully inside some window.",
        _say(
            rng,
            "Readout: class 0 logit = 0*f + 0.5 = 0.5, class 1 logit = 1*f + 0 = f. With f = 1, class 1 wins (1 > 0.5). With f = 0, class 0 wins (0 < 0.5).",
            "Class 0 gets the constant 0.5 (out_w row 0 = [0], out_b 0.5). Class 1 gets f (out_w row 1 = [1], out_b 0). It wins exactly when f = 1.",
        ),
    ]
    return lines


def _count(spec: TaskSpec, rng: random.Random) -> list[str]:
    k, mid, n = spec.arch.kernel, spec.arch.kernel // 2, spec.params["n"]
    positions = spec.arch.conv_positions
    return [
        "Step 1: read each pixel through the centre tap.",
        _positions_line(spec),
        f"Weight 1 at the centre ({mid}, {mid}) of the {k}x{k} window, 0 elsewhere, bias 0. Each position outputs the pixel at its window centre, so ReLU changes nothing.",
        f"The empty border ring of {k - 1} pixels holds no lit pixel, so every lit pixel is the centre of exactly one window. The conv outputs sum to the lit count.",
        "Step 2: average pool and readout.",
        f"Average pool over {positions} positions gives f = count/{positions}.",
        _say(
            rng,
            f"Class 1 logit = {positions}*f + 0 = count. Class 0 logit = {n} + 0.5 = {n + 0.5}. Class 1 wins iff count > {n + 0.5}, which for whole numbers means count > {n}.",
            f"Set out_w row 1 = [{positions}], so class 1 logit = {positions}*f = count. Set out_b[0] = {n} + 0.5 = {n + 0.5} for class 0. Class 1 wins iff count > {n}.",
        ),
    ]


def _color(spec: TaskSpec, rng: random.Random) -> list[str]:
    a, b = spec.params["a"], spec.params["b"]
    ia, ib = COLORS.index(a), COLORS.index(b)
    k, mid = spec.arch.kernel, spec.arch.kernel // 2
    positions = spec.arch.conv_positions
    return [
        "Step 1: read each pixel through the centre tap, in two channels.",
        _positions_line(spec),
        f"Input channels are red 0, green 1, blue 2. Here a = {a} is channel {ia} and b = {b} is channel {ib}.",
        f"Output channel 0: conv_w[0][{ia}][{mid}][{mid}] = 1 and conv_w[0][{ib}][{mid}][{mid}] = -1. Output channel 1 is the reverse: conv_w[1][{ia}][{mid}][{mid}] = -1 and conv_w[1][{ib}][{mid}][{mid}] = 1. Every other conv weight and both conv biases are 0.",
        f"On a {a} pixel the outputs are (1, -1), so ReLU gives (1, 0). On a {b} pixel they are (-1, 1), so ReLU gives (0, 1). On an empty pixel or the third colour both are 0.",
        f"Each lit pixel is the centre of exactly one window, because the empty border ring is {k - 1} pixels wide. So channel 0 counts {a} pixels and channel 1 counts {b} pixels.",
        "Step 2: average pool and readout.",
        f"Average pool over {positions} positions gives f0 = count_{a}/{positions} and f1 = count_{b}/{positions}.",
        _say(
            rng,
            f"Class 1 logit = {positions}*f0 - {positions}*f1 - 0.5 = count_{a} - count_{b} - 0.5. Class 0 logit = 0. Class 1 wins iff count_{a} - count_{b} > 0.5, so only when {a} is strictly more. A tie gives -0.5 < 0, so class 0.",
            f"Set out_w row 1 = [{positions}, -{positions}] and out_b[1] = -0.5, so class 1 logit = count_{a} - count_{b} - 0.5, against 0 for class 0. Class 1 needs count_{a} - count_{b} >= 1, and a tie stays class 0.",
        ),
    ]


def _compose(spec: TaskSpec, rng: random.Random, weights: dict) -> list[str]:
    op = spec.params["op"]
    hid, out_w, out_b = weights["hid_w"], weights["out_w"], weights["out_b"]
    lines = ["Step 1: one matched filter per pattern, each with its own bias."]
    for name, key in (("A", "a"), ("B", "b")):
        lines += _filter_lines(spec.params[key], spec, name, rng)
    lines += [
        "Step 2: pooling.",
        _positions_line(spec),
        "Max pool gives fA and fB, each 1 if that pattern appears somewhere and 0 if not. The empty border ring keeps every placement inside some window.",
        "Step 3: hidden layer and readout.",
    ]
    if op == "xor":
        lines.append(
            "Hidden layer: hA = ReLU(fA - fB) and hB = ReLU(fB - fA), so exactly one of them is 1 when the patterns differ."
        )
    else:
        lines.append("Hidden layer is the identity: hA = ReLU(fA) = fA and hB = ReLU(fB) = fB.")
    expression, bar = _OP_READOUT[op]
    lines.append(f"Class 1 logit = {expression}. Class 0 logit = {bar}. Class 1 wins iff {expression} > {bar}.")
    lines.append("Check all four cases:")
    for fa in (0, 1):
        for fb in (0, 1):
            h = np.maximum(np.array(hid) @ np.array([fa, fb]), 0.0)
            one = float(np.array(out_w)[1] @ h + out_b[1])
            zero = float(np.array(out_w)[0] @ h + out_b[0])
            lines.append(
                f"fA={fa}, fB={fb}: hA={int(h[0])}, hB={int(h[1])}, class 1 = {one:g}, class 0 = {zero:g}, so class {int(one > zero)}."
            )
    return lines


def _reject_held_out(spec: TaskSpec) -> None:
    if spec.family in HELD_OUT_FAMILIES or spec.params.get("op") in HELD_OUT_OPS:
        raise ValueError(
            f"family {spec.family!r} / op {spec.params.get('op')!r} is held out of SFT; pass allow_held_out to build it"
        )


def _format_number(value: float) -> str:
    return str(int(value)) if float(value).is_integer() else repr(float(value))


def _format_tensor(value, depth: int) -> str:
    if not isinstance(value, list):
        return _format_number(value)
    if not value or not isinstance(value[0], list):
        return "[" + ", ".join(_format_number(v) for v in value) + "]"
    inner = "  " * (depth + 1)
    rows = ",\n".join(inner + _format_tensor(v, depth + 1) for v in value)
    return f"[\n{rows}\n{'  ' * depth}]"


def format_weights(weights: dict) -> str:
    """The weights JSON laid out as a person writes it: each last-axis row on one line, every enclosing list
    bracketed on its own lines, two spaces per level; integral numbers carry no decimal point."""
    body = ",\n".join(f'  "{name}": {_format_tensor(value, 1)}' for name, value in weights.items())
    return "{\n" + body + "\n}"


def _kernel_section(spec: TaskSpec, weights: dict) -> str:
    """Every conv kernel as its own labelled block in the JSON's order, then each other tensor on one line."""
    arch = spec.arch
    lines = ["Weights as they appear in the JSON:"]
    for o, out_kernels in enumerate(weights["conv_w"]):
        for c, kernel in enumerate(out_kernels):
            who = f" (pattern {'AB'[o]})" if arch.channels == 2 and arch.in_channels == 1 else ""
            where = f"input channel {c}" + (f" ({COLORS[c]})" if arch.in_channels == 3 else "")
            lines.append(f"conv_w[{o}][{c}]: output channel {o}{who}, {where}:")
            lines += [_format_tensor(row, 0) for row in kernel]
    for name, value in weights.items():
        if name == "conv_w":
            continue
        if name.endswith("_w"):
            lines.append(f"{name} rows: " + " then ".join(_format_tensor(row, 0) for row in value))
        else:
            lines.append(f"{name}: {_format_tensor(value, 0)}")
    return "\n".join(lines)


def parse_kernel_blocks(text: str) -> list[tuple[int, int, list[list[float]]]]:
    """The ``(o, c, kernel)`` of every ``conv_w[o][c]`` block of a derivation, in the order written."""
    return [
        (int(o), int(c), [json.loads(row) for row in rows.splitlines()]) for o, c, rows in _KERNEL_BLOCK.findall(text)
    ]


def verify_kernel_blocks(record_id: str, text: str, weights: dict) -> None:
    expected = [(o, c, kernel) for o, kernels in enumerate(weights["conv_w"]) for c, kernel in enumerate(kernels)]
    if parse_kernel_blocks(text) != expected:
        raise ValueError(f"{record_id}: the conv_w blocks of the derivation differ from the oracle's kernels")


def build_derivation(spec: TaskSpec, row_id: str, weights: dict, allow_held_out: bool = False) -> str:
    """The reasoning that derives ``weights`` for ``spec``, with wording picked from ``row_id``; raises on a
    held-out family or op unless ``allow_held_out``."""
    if not allow_held_out:
        _reject_held_out(spec)
    rng = random.Random(row_id)
    if spec.family == "count":
        lines = _count(spec, rng)
    elif spec.family == "color":
        lines = _color(spec, rng)
    elif spec.family == "compose":
        lines = _compose(spec, rng, weights)
    else:
        lines = _single_pattern(spec, rng)
    return "\n".join(lines) + "\n\n" + _kernel_section(spec, weights)


def build_row(record: dict, mode: str, allow_held_out: bool = False) -> dict:
    """One SFT row for a split record; raises if the assistant turn does not score reward 1.0."""
    spec = TaskSpec.from_json(record["task"])
    weights = json.loads(record["oracle_weights"])
    block = f"```json\n{format_weights(weights)}\n```"
    if mode == "json-only":
        answer = block
    else:
        derivation = build_derivation(spec, record["id"], weights, allow_held_out)
        verify_kernel_blocks(record["id"], derivation, weights)
        answer = f"{derivation}\n\n{block}"
    result = score_response(spec, answer)
    if result["reward"] != 1.0:
        raise ValueError(f"{record['id']}: the assistant turn scores {result}, expected reward 1.0")
    return {
        "id": record["id"],
        "family": record["family"],
        "axis": record["axis"],
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": record["prompt"]},
            {"role": "assistant", "content": answer},
        ],
    }


def _read_split(splits: Path, split: str) -> list[dict]:
    return [json.loads(line) for line in (splits / f"{split}.jsonl").read_text().splitlines()]


def select_records(records: list[dict], per_family: int | None, limit: int | None, seed: int) -> list[dict]:
    """A seeded shuffle of ``records``, at most ``per_family`` of each family, then the first ``limit``."""
    shuffled = list(records)
    random.Random(seed).shuffle(shuffled)
    kept, taken = [], {}
    for record in shuffled:
        if per_family is not None and taken.get(record["family"], 0) >= per_family:
            continue
        taken[record["family"]] = taken.get(record["family"], 0) + 1
        kept.append(record)
    return kept[:limit]


def reject_overlap(rows: list[dict], splits: Path, split: str) -> int:
    """Raises if a row's user prompt equals a prompt of another split in ``splits``; returns how many prompts
    of other splits were compared."""
    other = set()
    for name in SPLITS:
        if name != split and (splits / f"{name}.jsonl").exists():
            other.update(r["prompt"] for r in _read_split(splits, name))
    clash = [r["id"] for r in rows if r["messages"][1]["content"] in other]
    if clash:
        raise ValueError(f"{len(clash)} prompts also appear in another split, e.g. {clash[:3]}")
    return len(other)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--splits", type=Path, required=True, help="directory written by splits.py")
    parser.add_argument("--split", default="train", choices=SFT_SPLITS)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--mode", default="derivation", choices=MODES)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--per-family", type=int, default=None)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--allow-ood", action="store_true", help="derive held-out families too; never used for SFT")
    args = parser.parse_args()

    records = select_records(_read_split(args.splits, args.split), args.per_family, args.limit, args.seed)
    rows = [build_row(record, args.mode, args.allow_ood) for record in records]
    compared = reject_overlap(rows, args.splits, args.split)
    args.out.write_text("".join(json.dumps(row) + "\n" for row in rows))
    counts = {}
    for row in rows:
        counts[row["family"]] = counts.get(row["family"], 0) + 1
    mean = sum(len(row["messages"][2]["content"]) for row in rows) / len(rows)
    print(f"{len(rows)} rows, all reward 1.0; no prompt equals any of {compared} prompts of other splits")
    print(f"rows per family: {dict(sorted(counts.items()))}; mean assistant length {mean:.0f} characters")


if __name__ == "__main__":
    main()
