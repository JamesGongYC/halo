"""Step-by-step derivations of the weights of a weight-programming task, as SFT rows (system, user, assistant)
that end in the weights JSON. Every row is scored with the environment's own scorer and must reach reward 1.0.
Run from the repository root:
    python -m scripts.environments.weight_programming.derivations --splits <dir> --out <file.jsonl>"""

import argparse
import json
import random
import re
from collections import Counter
from dataclasses import replace
from pathlib import Path
from typing import NamedTuple

import numpy as np

from scripts.environments.weight_programming.splits import SPLITS, network_split
from scripts.environments.weight_programming.tasks import (
    COLORS,
    COUNT_BIN_FAMILIES,
    OP_TEXT,
    SYSTEM_PROMPT,
    Symbols,
    TaskSpec,
    build_detector_weights,
    build_legend,
    build_mask,
    build_oracle_weights,
    build_prompt,
    compose_op_value,
    count_thresholds,
    score_response,
)

MODES = ("derivation", "json-only")
COMPOSE_STEPS = ("named", "truth-table")
FILTER_STEPS = ("cells", "rows")
LINE_STEPS = ("rule", "rows")
COLOR_STEPS = ("plain", "unused", "roles")
# The only splits SFT rows may come from: every other split is for selection or scoring.
TRAINING_SPLITS = ("train", "train-arch", "train-color-count")
HELD_OUT_FAMILIES = ("dark_motif",)
HELD_OUT_OPS = ("xor", "nor", "xnor")
SYMBOL_FAMILIES = ("line", "motif", "count", "compose")
# (symbol for 1, symbol for 0): never '#' for 0 or '.' for 1, the held-out dark_motif binding.
SYMBOL_PAIRS = (("X", "."), ("1", "0"), ("@", "-"), ("o", "."), ("#", "-"), ("*", "_"), ("X", "-"), ("#", "_"))
_RULES = {
    "vertical": "column {mid}, rows 0 to {last}",
    "horizontal": "row {mid}, columns 0 to {last}",
    "diagonal": "cells (i, i) for i = 0 to {last}",
    "antidiagonal": "cells (i, {last}-i) for i = 0 to {last}",
}
_KERNEL_BLOCK = re.compile(r"^conv_w\[(\d+)\]\[(\d+)\]:[^\n]*\n((?:\[[^\n]*\]\n?)+)", re.MULTILINE)
_LEGEND_SYMBOL = re.compile(r"'(.)' for[^01']*([01])")
# One hidden unit per conjunction: its hid_w row, its hid_b, and the ReLU it computes.
_UNIT_ROWS = {
    "A and B": ([1.0, 1.0], -1.0, "ReLU(fA + fB - 1)"),
    "A and not B": ([1.0, -1.0], 0.0, "ReLU(fA - fB)"),
    "A": ([1.0, 0.0], 0.0, "ReLU(fA)"),
    "B": ([0.0, 1.0], 0.0, "ReLU(fB)"),
}
OP_UNITS = {"and": ("A and B",), "or": ("A", "B"), "and_not": ("A and not B",)}
_OP_FORMULA = {
    "and": 'The rule is "A and B", one conjunction.',
    "or": 'The rule "A or B" is "A" or "B", two conjunctions that are each one pattern.',
    "and_not": 'The rule is "A and not B", one conjunction.',
}


# The pooled features a family's construction needs; every other family needs one.
_FEATURES = {"color": 2, "color3": 2, "compose": 2}
_CASES = ((0, 0), (0, 1), (1, 0), (1, 1))
_CASE_TEXT = {
    (0, 0): "neither A nor B appears",
    (0, 1): "B appears and A does not",
    (1, 0): "A appears and B does not",
    (1, 1): "both A and B appear",
}


class _TableUnit(NamedTuple):
    hid_w: list[float]
    hid_b: float
    cases: tuple[tuple[int, int], ...]
    name: str | None


def _say(rng: random.Random, *options: str) -> str:
    return options[rng.randrange(len(options))]


def _cells(mask: np.ndarray) -> str:
    return ", ".join(f"({r}, {c})" for r, c in zip(*np.nonzero(mask), strict=True))


def _positions_line(spec: TaskSpec) -> str:
    arch = spec.arch
    side = arch.size - arch.kernel + 1
    return f"The valid {arch.kernel}x{arch.kernel} convolution on a {arch.size}x{arch.size} image has ({arch.size}-{arch.kernel}+1)^2 = {side}^2 = {side * side} positions."


def _join(items: list[str]) -> str:
    return items[0] if len(items) == 1 else ", ".join(items[:-1]) + " and " + items[-1]


def _plural(n: int, word: str) -> str:
    return f"{n} {word}" + ("" if n == 1 else "s")


def _network_lines(spec: TaskSpec, features: int, units: int, what: str) -> list[str]:
    """The network the prompt describes, read off, against the ``features`` pooled features and ``units`` hidden units
    the construction needs for ``what``; whatever it does not need is named spare."""
    arch = spec.arch
    hidden = f"a hidden layer of {arch.hidden} units" if arch.hidden else "no hidden layer"
    needs = _plural(features, "feature") + (f" and {_plural(units, 'hidden unit')}" if arch.hidden else "")
    spare = [f"conv channel {c}" for c in range(features, arch.channels)]
    spare += [f"hidden unit {u + 1}" for u in range(units, arch.hidden)] if arch.hidden else []
    verdict = f"{_join(spare)} {'is' if len(spare) == 1 else 'are'} spare" if spare else "no part of it is spare"
    return [
        f"Network: the prompt gives {_plural(arch.channels, 'conv channel')}, {'max' if arch.pool == 'max' else 'average'} "
        f"pool, {hidden} and {arch.classes} logits. This task needs {needs} ({what}), so {verdict}."
    ]


def _spare_channel_lines(spec: TaskSpec, features: int) -> list[str]:
    spare = list(range(features, spec.arch.channels))
    if not spare:
        return []
    weights = _join([f"conv_w[{c}]" for c in spare])
    biases = _join([f"conv_b[{c}]" for c in spare])
    return [
        f"Spare conv channel{'s' if len(spare) > 1 else ''} {_join(list(map(str, spare)))}: every weight in {weights} and "
        f"the bias {biases} is 0, so the output is 0 at every position, ReLU keeps 0 and the pooled feature is 0."
    ]


def _hidden_lines(spec: TaskSpec, names: list[str], weights: dict) -> list[str]:
    """Each used feature copied through one hidden unit and the spare units zeroed; empty without a hidden layer."""
    if not spec.arch.hidden:
        return []
    hid_w = weights["hid_w"]
    copies = "; ".join(
        f"unit {i + 1} copies {name}: hid_w row {_format_tensor(hid_w[i], 0)}, hid_b 0, h{i + 1} = ReLU({name}) = {name}"
        for i, name in enumerate(names)
    )
    lines = [f"Hidden layer: {copies}. ReLU changes nothing, because a pooled feature is never negative."]
    lines += [
        f"Unit {i + 1} is spare: hid_w row {_format_tensor(hid_w[i], 0)}, hid_b 0, and its out_w column is 0."
        for i in range(len(names), spec.arch.hidden)
    ]
    return lines


def _readers(spec: TaskSpec, names: list[str]) -> list[str]:
    """What the readout reads: the hidden units when there are any, else the pooled features."""
    return [f"h{i + 1}" for i in range(len(names))] if spec.arch.hidden else names


def _symbol_value(legend: str, symbol: str) -> int:
    """The pixel value the legend gives to ``symbol``."""
    return {s: int(value) for s, value in _LEGEND_SYMBOL.findall(legend)}[symbol]


def _legend_filter(mask: np.ndarray, legend: str, symbols: Symbols) -> tuple[np.ndarray, np.ndarray]:
    """The must-be-1 and must-be-0 cell masks of a pattern drawn with ``symbols.on`` on its ``mask == 1`` cells and
    ``symbols.off`` on the rest, read through the legend."""
    drawn_on, drawn_off = mask == 1, mask == -1
    return (drawn_on, drawn_off) if _symbol_value(legend, symbols.on) == 1 else (drawn_off, drawn_on)


def _legend_kernel(primitive: dict, spec: TaskSpec, symbols: Symbols | None) -> tuple[np.ndarray, float]:
    """Weight +2 on the must-be-1 cells, -2 on the must-be-0 cells, 0 elsewhere, and bias 1 - 2 * (number of must-be-1)."""
    mask = build_mask(primitive, spec.arch.kernel)
    must_one, must_zero = _legend_filter(mask, build_legend(spec, symbols), symbols or Symbols())
    return 2.0 * must_one - 2.0 * must_zero, 1.0 - 2.0 * float(must_one.sum())


def _row_lines(
    primitive: dict, k: int, name: str | None, legend: str, shown: Symbols, kernel: np.ndarray
) -> list[str]:
    """A motif's pattern quoted row by row as the prompt draws it, each row read through the legend into its cells
    and kernel row, then the rows of the window below the pattern; raises if a kernel row differs from ``kernel``,
    the filter the weights carry."""
    value = {shown.on: _symbol_value(legend, shown.on), shown.off: _symbol_value(legend, shown.off)}
    subject = f"pattern {name}" if name else "the pattern"
    meaning = f"'{shown.on}' = {value[shown.on]}, '{shown.off}' = {value[shown.off]}"
    lines = []
    for r, drawn in enumerate(shown.render_bits(primitive["bits"]).split("\n")):
        cells = [value[char] for char in drawn]
        row = [2.0 if cell else -2.0 for cell in cells] + [0.0] * (k - len(cells))
        if row != kernel[r].tolist():
            raise ValueError(f"row {r} of {subject} reads as kernel row {row}, the filter has {kernel[r].tolist()}")
        must = ", ".join(map(str, cells))
        lines.append(
            f'Row {r} of {subject} is "{drawn}": {meaning}, so the cells must be {must} and the kernel row is {_format_tensor(row, 0)}.'
        )
    if k > 3:
        below = "row 3 is" if k == 4 else f"rows 3 to {k - 1} are"
        lines.append(
            f"The pattern fills the top-left 3x3 of the {k}x{k} window, so each of those rows gets 0s in its other columns, "
            f"and {below} below it, all-zero kernel rows {_format_tensor([0.0] * k, 0)}."
        )
    return lines


def _line_sentence(primitive: dict, k: int, must_one: np.ndarray) -> str:
    """A line's cells with the run's length and the window's size as two separate numbers."""
    length, last = primitive["length"], primitive["length"] - 1
    mid = f"{k} // 2 = {k // 2}"
    where = {
        "vertical": f"the window is {k}x{k}, so its middle column is {mid}; the run has {length} cells, so they are (i, {k // 2})",
        "horizontal": f"the window is {k}x{k}, so its middle row is {mid}; the run has {length} cells, so they are ({k // 2}, i)",
        "diagonal": f"the run has {length} cells, so they are (i, i)",
        "antidiagonal": f"the run has {length} cells, so they are (i, {length}-1-i) = (i, {last}-i)",
    }[primitive["orientation"]]
    return f"{where} for i = 0 to {last}: {_cells(must_one)}."


def _line_row_lines(k: int, name: str | None, kernel: np.ndarray, must_one: np.ndarray) -> list[str]:
    """One line per kernel row, naming the run's cells in that row; raises if a written row differs from ``kernel``,
    the filter the weights carry."""
    subject = f" of pattern {name}" if name else ""
    lines = []
    for r in range(k):
        columns = np.nonzero(must_one[r])[0].tolist()
        row = [2.0 if c in columns else 0.0 for c in range(k)]
        if row != kernel[r].tolist():
            raise ValueError(f"row {r}{subject} reads as kernel row {row}, the filter has {kernel[r].tolist()}")
        if columns:
            plural = "s are" if len(columns) > 1 else " is"
            cells = f"the run's cell{plural} " + ", ".join(f"({r}, {c})" for c in columns)
        else:
            cells = "no run cell"
        lines.append(f"Row {r}{subject}: {cells}, so the kernel row is {_format_tensor(row, 0)}.")
    return lines


def _filter_lines(
    primitive: dict,
    spec: TaskSpec,
    name: str | None,
    rng: random.Random,
    symbols: Symbols | None,
    filter_steps: str,
    line_steps: str,
) -> list[str]:
    """The matched filter of one pattern, built from the values the prompt's legend gives its symbols; a motif's
    cells are listed as coordinates for ``cells`` steps and read row by row for ``rows``, and a line is one rule
    sentence for ``rule`` steps and, for ``rows``, a sentence giving its length and the window apart, then each kernel
    row."""
    k = spec.arch.kernel
    legend = build_legend(spec, symbols)
    shown = symbols or Symbols()
    mask = build_mask(primitive, k)
    must_one, must_zero = _legend_filter(mask, legend, shown)
    ones, zeros = int(must_one.sum()), int(must_zero.sum())
    who = f"{name}: " if name else ""
    if primitive["kind"] == "line":
        length = primitive["length"]
        intro = f'{who}The prompt says "{legend}" so a lit pixel is 1. A {primitive["orientation"]} run of {length} lit pixels'
        if line_steps == "rows":
            lines = [
                f"{intro} in a {k}x{k} window: {_line_sentence(primitive, k, must_one)}",
                *_line_row_lines(k, name, 2.0 * must_one - 2.0 * must_zero, must_one),
            ]
        else:
            rule = _RULES[primitive["orientation"]].format(mid=k // 2, last=length - 1)
            lines = [f"{intro} covers window cells {_cells(must_one)} ({rule})."]
        lines.append(f"Those {ones} must-be-1 cells get weight +2; every other cell is free, weight 0.")
        violation = "a run cell is 0"
    else:
        value = _symbol_value(legend, shown.on)
        wording = f" The pattern is given as '{shown.on}' on, '{shown.off}' off." if value == 1 else ""
        lines = [
            f"""{who}The prompt says "{legend}" so '{shown.on}' = {value} and '{shown.off}' = {1 - value}.{wording}"""
        ]
        if filter_steps == "rows":
            lines += _row_lines(primitive, k, name, legend, shown, 2.0 * must_one - 2.0 * must_zero)
        else:
            lines.append(f"Must-be-1 cells: {_cells(must_one)}. Must-be-0 cells: {_cells(must_zero)}.")
        lines.append(f"Weight +2 on the {ones} must-be-1 cells, -2 on the {zeros} must-be-0 cells, 0 elsewhere.")
        violation = "a must-be-1 cell is 0 or a must-be-0 cell is 1"
    if primitive["kind"] == "motif" and k > 3 and filter_steps == "cells":
        lines.append(f"The pattern fills the top-left 3x3 of the {k}x{k} window; the rest of the window is 0.")
    bias = 1 - 2 * ones
    lines.append(f"Bias{f' for {name}' if name else ''}: 1 - 2*{ones} = {bias}.")
    lines.append(
        _say(
            rng,
            f"A full match sums to 2*{ones} + ({bias}) = 1, so ReLU gives 1. Each violation ({violation}) lowers the sum by 2, so the sum is at most -1 and ReLU gives 0.",
            f"With every cell right the sum is 2*{ones} + ({bias}) = 1 and ReLU keeps 1. Any violation ({violation}) costs 2, leaving at most -1, which ReLU turns into 0.",
        )
    )
    return lines


def _single_pattern(
    spec: TaskSpec,
    rng: random.Random,
    symbols: Symbols | None,
    filter_steps: str,
    line_steps: str,
    weights: dict,
    changed: bool,
) -> list[str]:
    arch = spec.arch
    thing = f"the {spec.params['orientation']} run" if spec.family == "line" else "the pattern"
    lines = _network_lines(spec, 1, 1, "the pattern detector") if changed else []
    lines.append(
        _say(
            rng,
            "Step 1: one matched filter detects the pattern.",
            "Step 1: write one filter that fires on the pattern.",
        )
    )
    lines += _filter_lines(spec.params, spec, None, rng, symbols, filter_steps, line_steps)
    lines += ["Step 2: pooling and readout.", _positions_line(spec)]
    ring = f"The empty border ring of {arch.kernel - 1} pixels keeps every placement fully inside some window."
    if not changed:
        lines += [
            f"Max pool keeps the largest output, so the feature f is 1 if some window holds {thing}, else 0. {ring}",
            _say(
                rng,
                "Readout: class 0 logit = 0*f + 0.5 = 0.5, class 1 logit = 1*f + 0 = f. With f = 1, class 1 wins (1 > 0.5). With f = 0, class 0 wins (0 < 0.5).",
                "Class 0 gets the constant 0.5 (out_w row 0 = [0], out_b 0.5). Class 1 gets f (out_w row 1 = [1], out_b 0). It wins exactly when f = 1.",
            ),
        ]
        return lines
    positions = arch.conv_positions
    if arch.pool == "max":
        lines.append(
            f"Max pool keeps the largest output, so the feature f is 1 if some window holds {thing}, else 0. {ring}"
        )
    else:
        lines.append(
            f"Average pool divides the sum over the {positions} positions by {positions}. A detector that outputs 1 at each window "
            f"holding {thing} gives f = k/{positions} with k >= 1 when it is present and f = 0 when it is absent. {ring}"
        )
    lines += _spare_channel_lines(spec, 1)
    lines += _hidden_lines(spec, ["f"], weights)
    feature = _readers(spec, ["f"])[0]
    logit = f"{positions}*{feature} = k" if arch.pool == "avg" else feature
    row1 = _format_tensor(weights["out_w"][1], 0)
    row0 = _format_tensor(weights["out_w"][0], 0)
    if arch.pool == "avg":
        lines.append(
            f"Readout: multiply the readout weight by {positions}, so out_w row 1 = {row1} and class 1 logit = {logit}. Class 0 logit = 0.5 (out_w row 0 = {row0}, out_b = [0.5, 0]). "
            f"Present: k >= 1, so class 1 wins by k - 0.5 >= 0.5. Absent: 0 against 0.5, so class 0 wins by 0.5."
        )
    else:
        lines.append(
            f"Readout: class 1 logit = {feature} (out_w row 1 = {row1}), class 0 logit = 0.5 (out_w row 0 = {row0}, out_b = [0.5, 0]). "
            f"With {feature} = 1, class 1 wins (1 > 0.5). With {feature} = 0, class 0 wins (0 < 0.5)."
        )
    return lines


def _centre_tap_lines(spec: TaskSpec) -> list[str]:
    k, mid = spec.arch.kernel, spec.arch.kernel // 2
    return [
        "Step 1: read each pixel through the centre tap.",
        _positions_line(spec),
        f"Weight 1 at the centre ({mid}, {mid}) of the {k}x{k} window, 0 elsewhere, bias 0. Each position outputs the pixel at its window centre, so ReLU changes nothing.",
        f"The empty border ring of {k - 1} pixels holds no lit pixel, so every lit pixel is the centre of one window and no other. The conv outputs sum to the lit count.",
    ]


def _count(spec: TaskSpec, rng: random.Random, weights: dict, changed: bool) -> list[str]:
    n = spec.params["n"]
    positions = spec.arch.conv_positions
    feature = _readers(spec, ["f"])[0]
    lines = _network_lines(spec, 1, 1, "the lit-pixel count") if changed else []
    lines += [
        *_centre_tap_lines(spec),
        "Step 2: average pool and readout.",
        f"Average pool over {positions} positions gives f = count/{positions}.",
        *_hidden_lines(spec, ["f"], weights),
        _say(
            rng,
            f"Class 1 logit = {positions}*{feature} + 0 = count. Class 0 logit = {n} + 0.5 = {n + 0.5}. Class 1 wins iff count > {n + 0.5}, which for whole numbers means count > {n}.",
            f"Set out_w row 1 = {_format_tensor(weights['out_w'][1], 0)}, so class 1 logit = {positions}*{feature} = count. Set out_b[0] = {n} + 0.5 = {n + 0.5} for class 0. Class 1 wins iff count > {n}.",
        ),
    ]
    return lines


def _count_bins(spec: TaskSpec, weights: dict, changed: bool) -> list[str]:
    positions = spec.arch.conv_positions
    feature = _readers(spec, ["f"])[0]
    cuts = count_thresholds(spec)
    logits = "; ".join(
        f"class {c}: {_format_number(weights['out_w'][c][0] / positions)}*count + ({_format_number(weights['out_b'][c])})"
        for c in range(spec.arch.classes)
    )
    return [
        *(_network_lines(spec, 1, 1, "the lit-pixel count") if changed else []),
        *_centre_tap_lines(spec),
        "Step 2: average pool and readout.",
        f"Average pool over {positions} positions gives f = count/{positions}.",
        *_hidden_lines(spec, ["f"], weights),
        "The classes are bins of the lit count, cut at "
        + ", ".join(f"n{i + 1} = {n}" for i, n in enumerate(cuts))
        + ".",
        f"Class c logit = c*{positions}*{feature} - ((n1 + 0.5) + ... + (nc + 0.5)) = c*count - (the first c cuts plus 0.5 each); class 0 logit is 0. So {logits}.",
        "Going from class c-1 to class c changes the logit by count - (nc + 0.5), which is positive exactly when count > nc, so the argmax is the number of cuts the count exceeds.",
    ]


def _color(spec: TaskSpec, rng: random.Random, color_steps: str, weights: dict, changed: bool) -> list[str]:
    a, b = spec.params["a"], spec.params["b"]
    ia, ib = COLORS.index(a), COLORS.index(b)
    unused = []
    if color_steps != "plain":
        c = next(name for name in COLORS if name not in (a, b))
        ic = COLORS.index(c)
        unused = [
            f"The third colour, {c}, is channel {ic}. Neither count reads it, so every weight on channel {ic} is 0."
        ]
    k, mid = spec.arch.kernel, spec.arch.kernel // 2
    positions = spec.arch.conv_positions
    r0, r1 = _readers(spec, ["f0", "f1"])
    lines = _network_lines(spec, 2, 2, "the two colour counts") if changed else []
    lines += [
        "Step 1: read each pixel through the centre tap, in two channels.",
        _positions_line(spec),
        f"Input channels are red 0, green 1, blue 2. Here a = {a} is channel {ia} and b = {b} is channel {ib}.",
        *unused,
        f"Output channel 0: conv_w[0][{ia}][{mid}][{mid}] = 1 and conv_w[0][{ib}][{mid}][{mid}] = -1. Output channel 1 is the reverse: conv_w[1][{ia}][{mid}][{mid}] = -1 and conv_w[1][{ib}][{mid}][{mid}] = 1. Every other conv weight and both conv biases are 0.",
        f"On a {a} pixel the outputs are (1, -1), so ReLU gives (1, 0). On a {b} pixel they are (-1, 1), so ReLU gives (0, 1). On an empty pixel or the third colour both are 0.",
        f"Each lit pixel is the centre of one window and no other, because the empty border ring is {k - 1} pixels wide. So channel 0 counts {a} pixels and channel 1 counts {b} pixels.",
        "Step 2: average pool and readout.",
        f"Average pool over {positions} positions gives f0 = count_{a}/{positions} and f1 = count_{b}/{positions}.",
        *_hidden_lines(spec, ["f0", "f1"], weights),
    ]
    out_w, out_b = weights["out_w"], weights["out_b"]
    if spec.arch.classes == 3:
        lines.append(
            f"Three logits, with count_{a} = {positions}*{r0} and count_{b} = {positions}*{r1}. "
            f"Class 0 logit = count_{b} - count_{a} - 0.5 (out_w row 0 = {_format_tensor(out_w[0], 0)}, out_b[0] = {_format_number(out_b[0])}). "
            f"Class 1 logit = 0 (out_w row 1 = {_format_tensor(out_w[1], 0)}, out_b[1] = {_format_number(out_b[1])}). "
            f"Class 2 logit = count_{a} - count_{b} - 0.5 (out_w row 2 = {_format_tensor(out_w[2], 0)}, out_b[2] = {_format_number(out_b[2])}). "
            f"With fewer {a} than {b} the difference is at most -1, so class 0 is at least 0.5 and wins. On a tie both are -0.5, below 0, so class 1 wins. "
            f"With more {a} than {b}, class 2 is at least 0.5 and wins."
        )
        return lines
    lines.append(
        _say(
            rng,
            f"Class 1 logit = {positions}*{r0} - {positions}*{r1} - 0.5 = count_{a} - count_{b} - 0.5. Class 0 logit = 0. Class 1 wins iff count_{a} - count_{b} > 0.5, so only when {a} is strictly more. A tie gives -0.5 < 0, so class 0.",
            f"Set out_w row 1 = {_format_tensor(out_w[1], 0)} and out_b[1] = -0.5, so class 1 logit = count_{a} - count_{b} - 0.5, against 0 for class 0. Class 1 needs count_{a} - count_{b} >= 1, and a tie stays class 0.",
        )
    )
    return lines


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


def _compose_weights(conv_w: list, conv_b: list, rows: list[tuple[list[float], float]], hidden: int) -> dict:
    """Compose weights with one hidden unit per ``(hid_w row, hid_b)`` of ``rows``, the rest zero."""
    padded = rows + [([0.0, 0.0], 0.0)] * (hidden - len(rows))
    return {
        "conv_w": conv_w,
        "conv_b": conv_b,
        "hid_w": [list(row[0]) for row in padded],
        "hid_b": [row[1] for row in padded],
        "out_w": [[0.0] * hidden, [1.0] * len(rows) + [0.0] * (hidden - len(rows))],
        "out_b": [0.5, 0.0],
    }


def _compose_table(op: str) -> dict[tuple[int, int], int]:
    return {case: int(compose_op_value(op, *map(bool, case))) for case in _CASES}


def _truth_table_units(op: str, hidden: int) -> list[_TableUnit]:
    """The hidden units of a rule's class-1 cases: a matched filter per case; or, for three class-1 cases on two
    units with class 0 only at (0, 0), unit "A" over the cases with fA = 1 and unit "B" over those with fB = 1."""
    table = _compose_table(op)
    ones = [case for case in _CASES if table[case]]
    if len(ones) <= hidden:
        return [_TableUnit([1.0 if f else -1.0 for f in case], 1.0 - sum(case), (case,), None) for case in ones]
    if len(ones) == 3 and hidden == 2 and not table[(0, 0)]:
        return [
            _TableUnit([1.0, 0.0], 0.0, tuple(c for c in ones if c[0]), "A"),
            _TableUnit([0.0, 1.0], 0.0, tuple(c for c in ones if c[1]), "B"),
        ]
    raise ValueError(f"op {op!r} has {len(ones)} class-1 cases, which {hidden} hidden units cannot cover")


def _relu_text(hid_w: list[float], hid_b: float) -> str:
    text = ""
    for w, name in zip(hid_w, ("fA", "fB"), strict=True):
        if w:
            text += f" {'-' if w < 0 else '+'} {name}"
    if hid_b:
        text += f" {'-' if hid_b < 0 else '+'} {_format_number(abs(hid_b))}"
    return f"ReLU({'-' + text[3:] if text.startswith(' - ') else text[3:]})"


def _cases_text(cases: tuple[tuple[int, int], ...]) -> str:
    return ", ".join(f"({fa}, {fb})" for fa, fb in cases)


def _named_step_lines(spec: TaskSpec, hid: list, hid_b: list) -> list[str]:
    units = OP_UNITS[spec.params["op"]]
    lines = [_OP_FORMULA[spec.params["op"]]]
    for i, name in enumerate(units):
        relu = _UNIT_ROWS[name][2]
        lines.append(
            f'Unit {i + 1} is "{name}": h{i + 1} = {relu}, hid_w row {_format_tensor(hid[i], 0)}, hid_b {_format_number(hid_b[i])}.'
        )
    return lines


def _truth_table_step_lines(spec: TaskSpec, hid: list, hid_b: list) -> list[str]:
    op = spec.params["op"]
    table = _compose_table(op)
    ones = tuple(case for case in _CASES if table[case])
    lines = [f'The rule is "{OP_TEXT[op]}". Its truth table over fA and fB:']
    for case in _CASES:
        verdict = "the rule holds" if table[case] else "the rule fails"
        lines.append(f"({case[0]}, {case[1]}): {_CASE_TEXT[case]}; {verdict}, class {table[case]}.")
    lines.append(f"Class-1 cases: {_cases_text(ones)}.")
    units = _truth_table_units(op, spec.arch.hidden)
    if units[0].name is None:
        lines.append(
            "One hidden unit per class-1 case, a matched filter: +1 on an input that must be 1, -1 on one that must be 0, bias 1 - (inputs that must be 1)."
        )
    else:
        lines.append(
            f"{len(ones)} class-1 cases would need {len(ones)} matched filters, but there are only {len(units)} hidden units, so merge them: unit A covers the cases with fA = 1, unit B the cases with fB = 1."
        )
    for i, unit in enumerate(units):
        row, bias, relu = _format_tensor(hid[i], 0), _format_number(hid_b[i]), _relu_text(hid[i], hid_b[i])
        if unit.name is None:
            case = unit.cases[0]
            must = " and ".join(f"{'AB'[j]} must be {f}" for j, f in enumerate(case))
            lines.append(
                f"Unit {i + 1} is case ({case[0]}, {case[1]}): {must}, so hid_w row {row}, hid_b 1 - {sum(case)} = {bias}; h{i + 1} = {relu}, which is 1 only at ({case[0]}, {case[1]})."
            )
        else:
            lines.append(
                f'Unit {i + 1} is "{unit.name}": the class-1 cases with f{unit.name} = 1 are {_cases_text(unit.cases)}, so h{i + 1} = {relu}, hid_w row {row}, hid_b {bias}.'
            )
    if units[0].name is not None:
        zero = ", ".join(f"({fa}, {fb})" for fa, fb in _CASES if not table[(fa, fb)])
        lines.append(f"Together they are 0 only at {zero}, the one class-0 case.")
    return lines


def _compose(
    spec: TaskSpec,
    rng: random.Random,
    weights: dict,
    compose_steps: str,
    filter_steps: str,
    line_steps: str,
    symbols: Symbols | None,
) -> list[str]:
    op = spec.params["op"]
    hid, hid_b, out_w = weights["hid_w"], weights["hid_b"], weights["out_w"]
    truth_table = compose_steps == "truth-table"
    lines = ["Step 1: one matched filter per pattern, each with its own bias."]
    for name, key in (("A", "a"), ("B", "b")):
        lines += _filter_lines(spec.params[key], spec, name, rng, symbols, filter_steps, line_steps)
    lines += [
        "Step 2: pooling.",
        _positions_line(spec),
        "Max pool gives fA and fB, each 1 if that pattern appears somewhere and 0 if not. The empty border ring keeps every placement inside some window.",
    ]
    if truth_table:
        lines.append(
            "Step 3: hidden layer and readout. Write the rule's truth table, then one hidden unit per class-1 case."
        )
        lines += _truth_table_step_lines(spec, hid, hid_b)
        used = len(_truth_table_units(op, spec.arch.hidden))
    else:
        lines.append(
            "Step 3: hidden layer and readout. Write the rule as an OR of conjunctions, one hidden unit per conjunction."
        )
        lines += _named_step_lines(spec, hid, hid_b)
        used = len(OP_UNITS[op])
    lines += [
        f"Unit {i + 1} is unused: hid_w row {_format_tensor(hid[i], 0)}, hid_b 0." for i in range(used, len(hid))
    ]
    lines.append(
        f"Class 1 logit = the sum of the used units (out_w row 1 = {_format_tensor(out_w[1], 0)}). Class 0 logit = 0.5 (out_w row 0 = {_format_tensor(out_w[0], 0)}, out_b = [0.5, 0]). Class 1 wins iff at least one conjunction holds."
    )
    lines.append("Check all four cases against the table:" if truth_table else "Check all four cases:")
    table = _compose_table(op)
    for fa, fb in _CASES:
        h = np.maximum(np.array(hid) @ np.array([fa, fb]) + np.array(hid_b), 0.0)
        one = float(np.array(out_w)[1] @ h + weights["out_b"][1])
        zero = float(np.array(out_w)[0] @ h + weights["out_b"][0])
        if truth_table and int(one > zero) != table[(fa, fb)]:
            raise ValueError(
                f"case ({fa}, {fb}) of op {op!r} computes class {int(one > zero)}, the table says {table[(fa, fb)]}"
            )
        units_text = ", ".join(f"h{i + 1}={int(v)}" for i, v in enumerate(h))
        tail = ", as the table says." if truth_table else "."
        lines.append(
            f"fA={fa}, fB={fb}: {units_text}, class 1 = {one:g}, class 0 = {zero:g}, so class {int(one > zero)}{tail}"
        )
    return lines


def swap_and_not(record: dict, fraction: float) -> dict:
    """``record`` re-rendered as the same task with patterns A and B renamed and the rule "B appears and A does not",
    when it is an and_not record and its per-id draw falls under ``fraction``; every other record comes back as is."""
    spec = TaskSpec.from_json(record["task"])
    if spec.params.get("op") != "and_not" or random.Random(f"swap-and-not:{record['id']}").random() >= fraction:
        return record
    swapped = replace(spec, params={**spec.params, "a": spec.params["b"], "b": spec.params["a"], "op": "b_and_not_a"})
    return {
        **record,
        "prompt": build_prompt(swapped),
        "task": swapped.to_json(),
        "oracle_weights": json.dumps(build_oracle_weights(swapped)),
    }


def build_swapped_records(records: list[dict], fraction: float, compose_steps: str) -> list[dict]:
    """``records`` with a ``fraction`` of the and_not ones swapped; raises when ``fraction`` is positive and
    ``compose_steps`` is not ``truth-table``, the only style with a unit for the case (0, 1)."""
    if fraction and compose_steps != "truth-table":
        raise ValueError(f"swapping and_not records needs compose_steps 'truth-table', not {compose_steps!r}")
    return [swap_and_not(record, fraction) for record in records]


def _color_count(spec: TaskSpec, rng: random.Random, color_steps: str, weights: dict, changed: bool) -> list[str]:
    c, n = spec.params["c"], spec.params["n"]
    ic = COLORS.index(c)
    unused = []
    if color_steps != "plain":
        (o1, i1), (o2, i2) = [(name, i) for i, name in enumerate(COLORS) if name != c]
        unused = [
            f"The other colours, {o1} and {o2}, are channels {i1} and {i2}. The count does not read them, so every weight on channels {i1} and {i2} is 0."
        ]
    k, mid = spec.arch.kernel, spec.arch.kernel // 2
    positions = spec.arch.conv_positions
    feature = _readers(spec, ["f"])[0]
    lines = _network_lines(spec, 1, 1, f"the {c} count") if changed else []
    lines += [
        f"Step 1: read each pixel's {c} channel through the centre tap.",
        _positions_line(spec),
        f"Input channels are red 0, green 1, blue 2. The counted colour, {c}, is channel {ic}.",
        *unused,
        f"conv_w[0][{ic}][{mid}][{mid}] = 1. Every other conv weight and the conv bias are 0.",
        f"On a {c} pixel the output is 1, and ReLU keeps it. On an empty pixel or a pixel of another colour it is 0.",
        f"Each lit pixel is the centre of one window and no other, because the empty border ring is {k - 1} pixels wide. So the conv outputs sum to the {c} count.",
        "Step 2: average pool and readout.",
        f"Average pool over {positions} positions gives f = count_{c}/{positions}.",
        *_hidden_lines(spec, ["f"], weights),
        _say(
            rng,
            f"Class 1 logit = {positions}*{feature} + 0 = count_{c}. Class 0 logit = {n} + 0.5 = {n + 0.5}. Class 1 wins iff count_{c} > {n + 0.5}, which for whole numbers means count_{c} > {n}.",
            f"Set out_w row 1 = {_format_tensor(weights['out_w'][1], 0)}, so class 1 logit = {positions}*{feature} = count_{c}. Set out_b[0] = {n} + 0.5 = {n + 0.5} for class 0. Class 1 wins iff count_{c} > {n}.",
        ),
    ]
    return lines


def reject_held_out(spec: TaskSpec) -> None:
    if spec.family in HELD_OUT_FAMILIES or spec.params.get("op") in HELD_OUT_OPS:
        raise ValueError(
            f"family {spec.family!r} / op {spec.params.get('op')!r} is held out of SFT; pass allow_held_out to build it"
        )


def _channel_label(spec: TaskSpec, channel: int, name_roles: bool) -> str:
    colour = COLORS[channel]
    if not name_roles:
        return colour
    if spec.family == "color_count":
        return f"{colour}, counted" if spec.params["c"] == colour else f"{colour}, not counted, all 0"
    for role in ("a", "b"):
        if spec.params[role] == colour:
            return f"{colour}, counted as {role}"
    return f"{colour}, not counted, all 0"


def _kernel_section(spec: TaskSpec, weights: dict, name_roles: bool = False) -> str:
    """Every conv kernel as its own labelled block in the JSON's order, then each other tensor on one line; with
    ``name_roles`` a colour block's header says whether its input channel is counted as a or b or not counted."""
    arch, features = spec.arch, _FEATURES.get(spec.family, 1)
    lines = ["Weights as they appear in the JSON:"]
    for o, out_kernels in enumerate(weights["conv_w"]):
        for c, kernel in enumerate(out_kernels):
            who = f" (pattern {'AB'[o]})" if spec.family == "compose" else " (spare, all 0)" if o >= features else ""
            where = f"input channel {c}" + (
                f" ({_channel_label(spec, c, name_roles)})" if arch.in_channels == 3 else ""
            )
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
        raise ValueError(f"{record_id}: the conv_w blocks of the derivation differ from the weights it writes")


def build_derived_weights(
    spec: TaskSpec, compose_steps: str = COMPOSE_STEPS[0], symbols: Symbols | None = None
) -> dict:
    """The weights ``build_derivation`` writes: its pattern filters are built from the prompt's legend (drawn with
    ``symbols``) and its compose readout is an OR of conjunctions over the hidden layer, taken from ``OP_UNITS`` for
    the ``named`` steps and from the rule's class-1 cases for ``truth-table``, which also covers a held-out op."""
    if spec.family == "compose":
        filters = [_legend_kernel(spec.params[key], spec, symbols) for key in ("a", "b")]
        conv_w, conv_b = [[f[0].tolist()] for f in filters], [f[1] for f in filters]
        if compose_steps == "truth-table":
            units = _truth_table_units(spec.params["op"], spec.arch.hidden)
            rows = [(unit.hid_w, unit.hid_b) for unit in units]
        else:
            rows = [_UNIT_ROWS[name][:2] for name in OP_UNITS[spec.params["op"]]]
        return _compose_weights(conv_w, conv_b, rows, spec.arch.hidden)
    if spec.family in ("line", "motif", "dark_motif"):
        kernel, bias = _legend_kernel(spec.params, spec, symbols)
        return build_detector_weights(spec.arch, kernel, bias)
    return build_oracle_weights(spec)


def build_derivation(
    spec: TaskSpec,
    row_id: str,
    allow_held_out: bool = False,
    *,
    compose_steps: str = COMPOSE_STEPS[0],
    filter_steps: str = FILTER_STEPS[0],
    line_steps: str = LINE_STEPS[0],
    color_steps: str = COLOR_STEPS[0],
    symbols: Symbols | None = None,
) -> tuple[str, dict]:
    """The reasoning that derives the weights it returns for ``spec`` whose prompt is drawn with ``symbols``, with
    wording picked from ``row_id``, compose's Step 3 written in ``compose_steps`` style, each motif filter in
    ``filter_steps`` style, each line filter in ``line_steps`` style and a colour row in ``color_steps`` style; raises
    on a held-out family or op unless ``allow_held_out``."""
    if compose_steps not in COMPOSE_STEPS:
        raise ValueError(f"compose_steps {compose_steps!r} is not one of {COMPOSE_STEPS}")
    if filter_steps not in FILTER_STEPS:
        raise ValueError(f"filter_steps {filter_steps!r} is not one of {FILTER_STEPS}")
    if line_steps not in LINE_STEPS:
        raise ValueError(f"line_steps {line_steps!r} is not one of {LINE_STEPS}")
    if color_steps not in COLOR_STEPS:
        raise ValueError(f"color_steps {color_steps!r} is not one of {COLOR_STEPS}")
    if not allow_held_out:
        reject_held_out(spec)
    rng = random.Random(row_id)
    weights = build_derived_weights(spec, compose_steps, symbols)
    changed = network_split(spec) != "standard"
    if spec.family == "count":
        lines = _count(spec, rng, weights, changed)
    elif spec.family in COUNT_BIN_FAMILIES:
        lines = _count_bins(spec, weights, changed)
    elif spec.family in ("color", "color3"):
        lines = _color(spec, rng, color_steps, weights, changed)
    elif spec.family == "color_count":
        lines = _color_count(spec, rng, color_steps, weights, changed)
    elif spec.family == "compose":
        used = (
            len(_truth_table_units(spec.params["op"], spec.arch.hidden))
            if compose_steps == "truth-table"
            else len(OP_UNITS[spec.params["op"]])
        )
        lines = _network_lines(spec, 2, used, "detectors A and B") if changed else []
        lines += _compose(spec, rng, weights, compose_steps, filter_steps, line_steps, symbols)
    else:
        lines = _single_pattern(spec, rng, symbols, filter_steps, line_steps, weights, changed)
    return "\n".join(lines) + "\n\n" + _kernel_section(spec, weights, color_steps == "roles"), weights


def build_row(
    record: dict,
    mode: str,
    allow_held_out: bool = False,
    *,
    compose_steps: str = COMPOSE_STEPS[0],
    filter_steps: str = FILTER_STEPS[0],
    line_steps: str = LINE_STEPS[0],
    color_steps: str = COLOR_STEPS[0],
    symbols: Symbols | None = None,
) -> dict:
    """One SFT row for a split record, its prompt re-rendered with ``symbols`` when given; raises if the assistant
    turn does not score reward 1.0."""
    spec = TaskSpec.from_json(record["task"])
    prompt = record["prompt"] if symbols is None else build_prompt(spec, symbols)
    if mode == "json-only":
        if not allow_held_out:
            reject_held_out(spec)
        answer = f"```json\n{format_weights(json.loads(record['oracle_weights']))}\n```"
    else:
        derivation, weights = build_derivation(
            spec,
            record["id"],
            allow_held_out,
            compose_steps=compose_steps,
            filter_steps=filter_steps,
            line_steps=line_steps,
            color_steps=color_steps,
            symbols=symbols,
        )
        verify_kernel_blocks(record["id"], derivation, weights)
        answer = f"{derivation}\n\n```json\n{format_weights(weights)}\n```"
    result = score_response(spec, answer)
    if result["reward"] != 1.0:
        raise ValueError(f"{record['id']}: the assistant turn scores {result}, expected reward 1.0")
    return {
        "id": record["id"],
        "family": record["family"],
        "axis": record["axis"],
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": prompt},
            {"role": "assistant", "content": answer},
        ],
    }


def pick_symbols(record: dict, fraction: float) -> Symbols | None:
    """The symbols to re-render ``record`` with, or ``None`` to keep its prompt. The draw is seeded by the row id, so
    it does not depend on the other rows; only a family of ``SYMBOL_FAMILIES`` is drawn."""
    if record["family"] not in SYMBOL_FAMILIES:
        return None
    rng = random.Random(f"symbols:{record['id']}")
    if rng.random() >= fraction:
        return None
    on, off = SYMBOL_PAIRS[rng.randrange(len(SYMBOL_PAIRS))]
    if off == "#" or on == ".":
        raise ValueError(f"symbols {on!r} for 1 and {off!r} for 0 give a training prompt the held-out binding")
    return Symbols(on, off, off_first=rng.random() < 0.5)


def _read_split(splits: Path, split: str) -> list[dict]:
    return [json.loads(line) for line in (splits / f"{split}.jsonl").read_text().splitlines()]


def read_training_split(splits: Path, split: str) -> list[dict]:
    """The records of ``split``; raises unless it is one of ``TRAINING_SPLITS``."""
    if split not in TRAINING_SPLITS:
        raise ValueError(f"split {split!r} cannot give SFT rows; use one of {TRAINING_SPLITS}")
    return _read_split(splits, split)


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


def read_other_prompts(splits: Path, split: str) -> set[str]:
    """The prompts of every split in ``splits`` except ``split``."""
    return {
        record["prompt"]
        for name in SPLITS
        if name != split and (splits / f"{name}.jsonl").exists()
        for record in _read_split(splits, name)
    }


def reject_overlap(rows: list[dict], other_prompts: set[str]) -> None:
    """Raises if a row's user prompt is one of ``other_prompts``."""
    clash = [r["id"] for r in rows if r["messages"][1]["content"] in other_prompts]
    if clash:
        raise ValueError(f"{len(clash)} prompts also appear in another split, e.g. {clash[:3]}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--splits", type=Path, required=True, help="directory written by splits.py")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--mode", default="derivation", choices=MODES)
    parser.add_argument(
        "--split",
        default=TRAINING_SPLITS[0],
        choices=TRAINING_SPLITS,
        help="the split the rows come from; train-arch adds a network section to each derivation",
    )
    parser.add_argument(
        "--compose-steps", default=COMPOSE_STEPS[0], choices=COMPOSE_STEPS, help="how compose Step 3 is written"
    )
    parser.add_argument(
        "--filter-steps",
        default=FILTER_STEPS[0],
        choices=FILTER_STEPS,
        help="how a motif filter is written: its cells as coordinates, or the pattern row by row through the legend",
    )
    parser.add_argument(
        "--line-steps",
        default=LINE_STEPS[0],
        choices=LINE_STEPS,
        help="how a line filter is written: one rule sentence, or the run's length and the window apart, then each kernel row",
    )
    parser.add_argument(
        "--color-steps",
        default=COLOR_STEPS[0],
        choices=COLOR_STEPS,
        help="how a colour row is written: as is, naming the unused channel, or also naming each kernel block's role",
    )
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--per-family", type=int, default=None)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--swap-and-not-fraction",
        type=float,
        default=0.0,
        help="share of and_not records re-rendered with A and B swapped and the rule 'B appears and A does not'",
    )
    parser.add_argument(
        "--symbol-fraction",
        type=float,
        default=0.0,
        help="share of line, motif, count and compose rows re-rendered with another symbol pair for 1 and 0",
    )
    parser.add_argument("--allow-ood", action="store_true", help="derive held-out families too; never used for SFT")
    args = parser.parse_args()

    records = select_records(read_training_split(args.splits, args.split), args.per_family, args.limit, args.seed)
    records = build_swapped_records(records, args.swap_and_not_fraction, args.compose_steps)
    if not 0.0 <= args.symbol_fraction <= 1.0:
        parser.error("--symbol-fraction must be in [0, 1]")
    picks = [pick_symbols(record, args.symbol_fraction) for record in records]
    rows = [
        build_row(
            record,
            args.mode,
            args.allow_ood,
            compose_steps=args.compose_steps,
            filter_steps=args.filter_steps,
            line_steps=args.line_steps,
            color_steps=args.color_steps,
            symbols=symbols,
        )
        for record, symbols in zip(records, picks, strict=True)
    ]
    other_prompts = read_other_prompts(args.splits, args.split)
    reject_overlap(rows, other_prompts)
    args.out.write_text("".join(json.dumps(row) + "\n" for row in rows))
    counts = {}
    for row in rows:
        counts[row["family"]] = counts.get(row["family"], 0) + 1
    mean = sum(len(row["messages"][2]["content"]) for row in rows) / len(rows)
    print(f"{len(rows)} rows, all reward 1.0; no prompt equals any of {len(other_prompts)} prompts of other splits")
    print(f"rows per family: {dict(sorted(counts.items()))}; mean assistant length {mean:.0f} characters")
    if args.symbol_fraction:
        drawn = Counter((row["family"], s.on, s.off, s.off_first) for row, s in zip(rows, picks, strict=True) if s)
        print(f"re-rendered rows (family, on, off, off_first): {dict(sorted(drawn.items()))}")


if __name__ == "__main__":
    main()
