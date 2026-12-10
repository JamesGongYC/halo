"""Procedural vision tasks a model solves by writing TinyCNN weights: the task spec, an image sampler with exact
labels, an analytic oracle network per task, the prompt a model reads, and the scorer for its answer. Every image
keeps an empty outer ring of width ``kernel - 1``, so a pattern anywhere inside is seen by every kernel offset."""

import hashlib
import json
from dataclasses import asdict, dataclass

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from scripts.environments.weight_programming.tiny_cnn import (
    Arch,
    WeightFormatError,
    accuracy,
    find_weights_json,
    reward_from_accuracy,
    validate_weights,
)

FAMILIES = ("line", "motif", "count", "color", "compose", "dark_motif", "count3", "color3", "count4", "color_count")
# Families whose classes are bins of the lit-pixel count, cut at the thresholds n1 < n2 < ...
COUNT_BIN_FAMILIES = ("count3", "count4")
ORIENTATIONS = ("vertical", "horizontal", "diagonal", "antidiagonal")
COLORS = ("red", "green", "blue")
COMPOSE_OPS = ("and", "or", "and_not", "xor", "nor", "xnor")
EVAL_IMAGES = 512
MAX_SAMPLING_TRIES = 500
SYSTEM_PROMPT = (
    "You program small neural networks by writing their weights by hand. Work out what each weight must be, then "
    "give the final weights as one JSON object in a ```json block at the end of your answer."
)
TEST_TOOL_PROMPT = (
    " You may call test_weights with a candidate JSON object to see its accuracy on the labeled examples before "
    "you answer; it does not train anything."
)
# 3×3 motifs, rows joined by "|": "#" must be on, "." must be off.
NAMED_MOTIFS = {
    "plus": ".#.|###|.#.",
    "x": "#.#|.#.|#.#",
    "T": "###|.#.|.#.",
    "L": "#..|#..|###",
    "corner": "##.|#..|...",
    "ring": "###|#.#|###",
    "bar": "...|###|...",
    "steps": "#..|##.|.##",
    "cup": "#.#|#.#|###",
    "arrow": ".#.|###|#.#",
}
_ORIENTATION_TEXT = {
    "vertical": "vertically (top to bottom)",
    "horizontal": "horizontally (left to right)",
    "diagonal": "along the main diagonal (top-left to bottom-right)",
    "antidiagonal": "along the anti-diagonal (top-right to bottom-left)",
}
OP_TEXT = {
    "and": "both A and B appear",
    "or": "A appears, or B appears, or both",
    "and_not": "A appears and B does not",
    "b_and_not_a": "B appears and A does not",
    "xor": "exactly one of A and B appears",
    "nor": "neither A nor B appears",
    "xnor": "A and B both appear, or neither does",
}
# Per compose rule, the oracle's hidden layer and readout: (hid_w, hid_b, out_w row 1, out_b of class 0).
_COMPOSE_READOUT = {
    "and": ([[1.0, 0.0], [0.0, 1.0]], [0.0, 0.0], [1.0, 1.0], 1.5),
    "or": ([[1.0, 0.0], [0.0, 1.0]], [0.0, 0.0], [1.0, 1.0], 0.5),
    "and_not": ([[1.0, 0.0], [0.0, 1.0]], [0.0, 0.0], [1.0, -1.0], 0.5),
    "b_and_not_a": ([[1.0, 0.0], [0.0, 1.0]], [0.0, 0.0], [-1.0, 1.0], 0.5),
    "xor": ([[1.0, -1.0], [-1.0, 1.0]], [0.0, 0.0], [1.0, 1.0], 0.5),
    "nor": ([[-1.0, -1.0], [0.0, 0.0]], [1.0, 0.0], [1.0, 0.0], 0.5),
    "xnor": ([[-1.0, -1.0], [1.0, 1.0]], [1.0, -1.0], [1.0, 1.0], 0.5),
}
_TEMPLATES = {
    "line": (
        "Output class 1 if the image contains {length} or more consecutive lit pixels arranged {orientation}, else 0.",
        "Build a detector: class 1 when some run of {length} 'on' pixels lies {orientation}; otherwise class 0.",
        "Label 1 = there is a straight segment of at least {length} lit pixels {orientation}. Label 0 = there is not.",
        "Your network should fire whenever {length} adjacent bright cells line up {orientation}; any other image "
        "is a no.",
        "Answer 1 when you can find {length} lit cells in an unbroken line running {orientation}, and 0 when you "
        "cannot.",
    ),
    "motif": (
        "Output class 1 if the 3x3 pattern below appears anywhere in the image exactly ('{on}' on, '{off}' off), else 0.",
        "Build a detector for the 3x3 pattern below. It counts only where every '{on}' pixel is on and every "
        "'{off}' pixel is off. Class 1 if it occurs somewhere, else class 0.",
        "Label 1 = an exact copy of this 3x3 pattern is in the image ({on} = on, {off} = off). Label 0 = no exact copy.",
        "Say yes when the image holds this exact 3x3 stencil somewhere (lit where '{on}', dark where '{off}'); otherwise "
        "say no.",
        "Somewhere in the image, does a 3x3 window match the stencil below cell for cell ('{on}' lit, '{off}' "
        "unlit)? Answer 1 for a match and 0 for none.",
    ),
    "count": (
        "Output class 1 if more than {n} pixels are on, else 0.",
        "Build a counter: class 1 when the number of lit pixels exceeds {n}; otherwise class 0.",
        "Label 1 = strictly more than {n} pixels are 1. Label 0 = {n} or fewer.",
        "Your network should say yes once the image has at least {n_plus_one} bright pixels, and no below that.",
        "Tally the lit cells. If the tally goes past {n}, answer 1; if it stays at {n} or under, answer 0.",
    ),
    "color": (
        "Every lit pixel is pure red, green or blue. Output class 1 if there are more {a} pixels than {b} pixels, "
        "else 0 (a tie is 0).",
        "Pixels are one-hot colors (red, green, blue). Class 1 when {a} pixels outnumber {b} pixels; otherwise "
        "class 0, ties included.",
        "Label 1 = count({a}) > count({b}). Label 0 = count({a}) <= count({b}). Each lit pixel has exactly one color.",
        "Each colored cell is exactly one of red, green or blue. Say yes only when {a} cells strictly outnumber "
        "{b} cells.",
        "Compare two tallies, the {a} cells and the {b} cells (every lit cell has one of the three colors). Answer "
        "1 only if the {a} tally is the larger one; an equal tally is 0.",
    ),
    "compose": (
        "Patterns A and B are described below. Output class 1 if {op}, else 0.",
        "Build a detector for two patterns, A and B (below). Class 1 when {op}; otherwise class 0.",
        "Label 1 = {op} (A and B below). Label 0 = otherwise.",
        "Two features, A and B, are defined below. Your network should say yes exactly when {op}.",
        "Look for the two shapes A and B given below. Answer 1 in the case where {op}, and 0 in every other case.",
    ),
    "dark_motif": (
        "The image is light (1) with some dark (0) pixels. Output class 1 if the 3x3 pattern below appears "
        "anywhere exactly ('#' dark, '.' light), else 0.",
        "Background pixels are 1 and marks are 0. Build a detector for the 3x3 pattern below, where every '#' "
        "pixel is dark and every '.' pixel is light. Class 1 if it occurs, else 0.",
        "Polarity is inverted: 1 = light, 0 = dark. Label 1 = an exact copy of this pattern (# = dark, . = light) "
        "is in the image.",
        "On a bright canvas, say yes when this exact 3x3 stencil appears in dark ink ('#' dark, '.' bright).",
        "The canvas is mostly 1s with a few 0s. Answer 1 if some 3x3 window matches the stencil below, '#' being "
        "a 0 cell and '.' a 1 cell, and 0 otherwise.",
    ),
    "count3": (
        "Output class 0 if at most {n1} pixels are on, class 1 if more than {n1} but at most {n2} are on, and "
        "class 2 if more than {n2} are on.",
        "Build a three-way counter of lit pixels: class 0 for {n1} or fewer, class 1 for {n1_plus_one} to {n2}, "
        "class 2 for more than {n2}.",
        "Label 0 = {n1} or fewer pixels are 1. Label 1 = between {n1_plus_one} and {n2} pixels are 1. Label 2 = "
        "more than {n2}.",
        "Your network sorts images by how many bright pixels they have: up to {n1} is class 0, {n1_plus_one} "
        "through {n2} is class 1, and more is class 2.",
        "Tally the lit cells. A tally of {n1} or under is 0, from {n1_plus_one} to {n2} is 1, and past {n2} is 2.",
    ),
    "color_count": (
        "Every lit pixel is pure red, green or blue. Output class 1 if more than {n} pixels are {c}, else 0.",
        "Pixels are one-hot colors (red, green, blue). Class 1 when the number of {c} pixels exceeds {n}; otherwise "
        "class 0.",
        "Label 1 = count({c}) > {n}. Label 0 = count({c}) <= {n}. Each lit pixel has exactly one color.",
        "Each colored cell is exactly one of red, green or blue. Say yes once there are at least {n_plus_one} {c} "
        "cells, and no below that.",
        "Tally only the {c} cells (every lit cell has one of the three colors). If the tally goes past {n}, answer 1; "
        "if it stays at {n} or under, answer 0.",
    ),
    "color3": (
        "Every lit pixel is pure red, green or blue. Output class 0 if there are fewer {a} pixels than {b} pixels, "
        "class 1 if the two counts are equal, and class 2 if there are more {a} pixels than {b} pixels.",
        "Pixels are one-hot colors (red, green, blue). Class 0 when {b} pixels outnumber {a} pixels, class 1 on a "
        "tie, class 2 when {a} pixels outnumber {b} pixels.",
        "Label 0 = count({a}) < count({b}). Label 1 = count({a}) = count({b}). Label 2 = count({a}) > count({b}). "
        "Each lit pixel has exactly one color.",
        "Each colored cell is exactly one of red, green or blue. Say 0 when {a} cells are fewer than {b} cells, 1 "
        "when they are as many, and 2 when they are more.",
        "Compare the {a} tally with the {b} tally (every lit cell has one of the three colors). Answer 0 if the {a} "
        "tally is smaller, 1 if the tallies are equal, and 2 if it is larger.",
    ),
    "count4": (
        "Output class 0 if at most {n1} pixels are on, class 1 if {n1_plus_one} to {n2} are on, class 2 if "
        "{n2_plus_one} to {n3} are on, and class 3 if more than {n3} are on.",
        "Build a four-way counter of lit pixels: class 0 for {n1} or fewer, class 1 for {n1_plus_one} to {n2}, "
        "class 2 for {n2_plus_one} to {n3}, class 3 for more than {n3}.",
        "Label 0 = {n1} or fewer pixels are 1. Label 1 = {n1_plus_one} to {n2}. Label 2 = {n2_plus_one} to {n3}. "
        "Label 3 = more than {n3}.",
        "Your network sorts images by how many bright pixels they have: up to {n1} is class 0, {n1_plus_one} "
        "through {n2} is class 1, {n2_plus_one} through {n3} is class 2, and more is class 3.",
        "Tally the lit cells. A tally of {n1} or under is 0, {n1_plus_one} to {n2} is 1, {n2_plus_one} to {n3} is "
        "2, and past {n3} is 3.",
    ),
}


@dataclass(frozen=True)
class Symbols:
    """The characters a prompt draws 1 and 0 with, and whether its legend names the 0 symbol first. The defaults
    are the standard prompt; only 1-channel binary-grid families accept another choice."""

    on: str = "#"
    off: str = "."
    off_first: bool = False

    def __post_init__(self):
        for symbol in (self.on, self.off):
            if len(symbol) != 1 or symbol.isspace() or symbol in "'|":
                raise ValueError(f"symbol {symbol!r} must be one visible character other than ' and |")
        if self.on == self.off:
            raise ValueError(f"the symbols for 1 and 0 must differ, got {self.on!r} for both")

    def legend(self) -> str:
        meanings = [(self.on, 1), (self.off, 0)]
        (first, first_value), (second, second_value) = meanings[::-1] if self.off_first else meanings
        return f"Grids show '{first}' for {first_value} and '{second}' for {second_value}."

    def render_bits(self, bits: str) -> str:
        """A motif's ``#``/``.``/``|`` bits as the rows of its stencil drawn with these symbols."""
        return bits.translate(str.maketrans({"#": self.on, ".": self.off})).replace("|", "\n")


@dataclass(frozen=True)
class TaskSpec:
    """One task: what to detect (``params``), the network to write, and the seeds of its visible and hidden images."""

    family: str
    params: dict
    arch: Arch
    template: int
    n_examples: int
    visible_seed: int
    eval_seed: int
    axis: str = "in-distribution"

    def to_json(self) -> str:
        return json.dumps(asdict(self), sort_keys=True)

    @classmethod
    def from_json(cls, text: str) -> "TaskSpec":
        fields = json.loads(text)
        return cls(**{**fields, "arch": Arch(**fields["arch"])})

    @property
    def key(self) -> str:
        """What is detected and with which network, without seeds, wording or example count."""
        return json.dumps({"family": self.family, "params": self.params, "arch": asdict(self.arch)}, sort_keys=True)


def motif_bucket(bits: str) -> int:
    """Stable 0–9 bucket of a motif; buckets 0–6 train, 7 validation, 8–9 the held-out test."""
    return int(hashlib.sha256(bits.encode()).hexdigest(), 16) % 10


def build_motif_pool() -> list[str]:
    """Every 3×3 motif with three to six lit pixels, the named ones included."""
    pool = []
    for value in range(512):
        cells = ["#" if value >> i & 1 else "." for i in range(9)]
        if 3 <= cells.count("#") <= 6:
            pool.append("|".join("".join(cells[r * 3 : r * 3 + 3]) for r in range(3)))
    return pool


def build_mask(primitive: dict, kernel: int) -> np.ndarray:
    """A ``kernel``×``kernel`` int mask: 1 must be on, -1 must be off, 0 is free."""
    mask = np.zeros((kernel, kernel), dtype=np.int64)
    if primitive["kind"] == "line":
        length, mid = primitive["length"], kernel // 2
        for i in range(length):
            row, col = {
                "vertical": (i, mid),
                "horizontal": (mid, i),
                "diagonal": (i, i),
                "antidiagonal": (i, length - 1 - i),
            }[primitive["orientation"]]
            mask[row, col] = 1
        return mask
    rows = primitive["bits"].split("|")
    for r, row in enumerate(rows):
        for c, cell in enumerate(row):
            mask[r, c] = 1 if cell == "#" else -1
    return mask


def is_present(mask: np.ndarray, image: np.ndarray) -> bool:
    """Whether some valid window of the binary 2-D ``image`` satisfies ``mask``."""
    windows = sliding_window_view(image, mask.shape)
    on = np.all(windows[:, :, mask == 1] == 1, axis=-1)
    off = np.all(windows[:, :, mask == -1] == 0, axis=-1)
    return bool(np.any(on & off))


def _matched_filter(mask: np.ndarray) -> tuple[np.ndarray, float]:
    # Scaled by 2 so the ReLU output is exactly 1 on a match and 0 elsewhere for binary inputs.
    return 2.0 * mask.astype(np.float64), 1.0 - 2.0 * float(np.sum(mask == 1))


def _primitives(spec: TaskSpec) -> list[dict]:
    if spec.family == "compose":
        return [spec.params["a"], spec.params["b"]]
    if spec.family in ("line", "motif", "dark_motif"):
        return [spec.params]
    return []


def label_image(spec: TaskSpec, image: np.ndarray) -> int:
    """The exact class of one ``[in_channels, size, size]`` image."""
    kernel = spec.arch.kernel
    if spec.family in ("line", "motif"):
        return int(is_present(build_mask(spec.params, kernel), image[0]))
    if spec.family == "dark_motif":
        return int(is_present(build_mask(spec.params, kernel), 1.0 - image[0]))
    if spec.family == "count":
        return int(image[0].sum() > spec.params["n"])
    if spec.family in COUNT_BIN_FAMILIES:
        lit = image[0].sum()
        return int(sum(lit > n for n in count_thresholds(spec)))
    if spec.family == "color3":
        a, b = COLORS.index(spec.params["a"]), COLORS.index(spec.params["b"])
        return int(np.sign(image[a].sum() - image[b].sum())) + 1
    if spec.family == "color":
        a, b = COLORS.index(spec.params["a"]), COLORS.index(spec.params["b"])
        return int(image[a].sum() > image[b].sum())
    if spec.family == "color_count":
        return int(image[COLORS.index(spec.params["c"])].sum() > spec.params["n"])
    found_a, found_b = (is_present(build_mask(p, kernel), image[0]) for p in _primitives(spec))
    return int(compose_op_value(spec.params["op"], found_a, found_b))


def count_thresholds(spec: TaskSpec) -> list[int]:
    """The thresholds n1 < n2 < ... of a count-bin task; class k holds the images with more than k of them lit."""
    return [spec.params[f"n{i}"] for i in range(1, spec.arch.classes)]


def compose_op_value(op: str, found_a: bool, found_b: bool) -> bool:
    """Whether a compose task's rule ``op`` holds when pattern A is found or not and pattern B is found or not."""
    return bool(
        {
            "and": found_a and found_b,
            "or": found_a or found_b,
            "and_not": found_a and not found_b,
            "b_and_not_a": found_b and not found_a,
            "xor": found_a != found_b,
            "nor": not found_a and not found_b,
            "xnor": found_a == found_b,
        }[op]
    )


def _inner_slice(arch: Arch) -> slice:
    border = arch.kernel - 1
    return slice(border, arch.size - border)


def _stamp(canvas: np.ndarray, mask: np.ndarray, arch: Arch, rng: np.random.Generator) -> None:
    rows, cols = np.nonzero(mask)
    height, width = rows.max() - rows.min() + 1, cols.max() - cols.min() + 1
    border = arch.kernel - 1
    top = rng.integers(border, arch.size - border - height + 1) - rows.min()
    left = rng.integers(border, arch.size - border - width + 1) - cols.min()
    for r, c in zip(rows, cols, strict=True):
        canvas[top + r, left + c] = 1.0 if mask[r, c] == 1 else 0.0


def _near_miss(primitive: dict, rng: np.random.Generator) -> dict:
    if primitive["kind"] == "line":
        others = [o for o in ORIENTATIONS if o != primitive["orientation"]]
        if primitive["length"] > 2 and rng.random() < 0.5:
            return {**primitive, "length": primitive["length"] - 1}
        return {**primitive, "orientation": others[rng.integers(len(others))]}
    cells = list(primitive["bits"].replace("|", ""))
    flip = rng.integers(9)
    cells[flip] = "." if cells[flip] == "#" else "#"
    return {"kind": "motif", "bits": "|".join("".join(cells[r * 3 : r * 3 + 3]) for r in range(3))}


def _noise_canvas(arch: Arch, rng: np.random.Generator) -> np.ndarray:
    canvas = np.zeros((arch.size, arch.size))
    inner = _inner_slice(arch)
    region = canvas[inner, inner]
    region[...] = rng.random(region.shape) < rng.uniform(0.02, 0.10)
    return canvas


def _scatter(arch: Arch, counts: list[int], rng: np.random.Generator) -> np.ndarray:
    image = np.zeros((arch.in_channels, arch.size, arch.size))
    inner = _inner_slice(arch)
    side = arch.size - 2 * (arch.kernel - 1)
    cells = rng.choice(side * side, size=sum(counts), replace=False)
    start = 0
    for channel, count in enumerate(counts):
        for cell in cells[start : start + count]:
            image[channel, inner.start + cell // side, inner.start + cell % side] = 1.0
        start += count
    return image


def _draw_candidate(spec: TaskSpec, want: int, rng: np.random.Generator) -> np.ndarray:
    arch, params = spec.arch, spec.params
    if spec.family == "count":
        n = params["n"]
        count = n + 1 + int(rng.integers(0, 4)) if want else max(0, n - int(rng.integers(0, 4)))
        return _scatter(arch, [count], rng)
    if spec.family in COUNT_BIN_FAMILIES:
        cuts = count_thresholds(spec)
        if want == 0:
            count = max(0, cuts[0] - int(rng.integers(0, 4)))
        elif want < len(cuts):
            count = int(rng.integers(cuts[want - 1] + 1, cuts[want] + 1))
        else:
            count = cuts[-1] + 1 + int(rng.integers(0, 4))
        return _scatter(arch, [count], rng)
    if spec.family == "color3":
        b_count = int(rng.integers(1, 8))
        a_count = {0: b_count - int(rng.integers(1, b_count + 1)), 1: b_count, 2: b_count + int(rng.integers(1, 4))}
        counts = [0, 0, 0]
        counts[COLORS.index(params["a"])] = a_count[want]
        counts[COLORS.index(params["b"])] = b_count
        other = next(c for c in COLORS if c not in (params["a"], params["b"]))
        counts[COLORS.index(other)] = int(rng.integers(0, 6))
        return _scatter(arch, counts, rng)
    if spec.family == "color":
        b_count = int(rng.integers(0, 8))
        a_count = b_count + int(rng.integers(1, 4)) if want else max(0, b_count - int(rng.integers(0, 4)))
        counts = [0, 0, 0]
        counts[COLORS.index(params["a"])] = a_count
        counts[COLORS.index(params["b"])] = b_count
        other = next(c for c in COLORS if c not in (params["a"], params["b"]))
        counts[COLORS.index(other)] = int(rng.integers(0, 6))
        return _scatter(arch, counts, rng)
    if spec.family == "color_count":
        n, c = params["n"], COLORS.index(params["c"])
        # The other colours' counts fall on both sides of n, so only the counted colour's tally gives the class.
        counts = [int(rng.integers(0, n + 5)) for _ in COLORS]
        counts[c] = n + 1 + int(rng.integers(0, 4)) if want else max(0, n - int(rng.integers(0, 4)))
        return _scatter(arch, counts, rng)
    canvas = _noise_canvas(arch, rng)
    primitives = _primitives(spec)
    for _ in range(int(rng.integers(0, 3))):
        distractor = _near_miss(primitives[rng.integers(len(primitives))], rng)
        _stamp(canvas, build_mask(distractor, arch.kernel), arch, rng)
    # Each slot draws its pattern or a near miss of it, so the number of objects says nothing about the class.
    if spec.family == "compose":
        for primitive in primitives:
            shown = primitive if rng.random() < 0.5 else _near_miss(primitive, rng)
            _stamp(canvas, build_mask(shown, arch.kernel), arch, rng)
    else:
        shown = params if want else _near_miss(params, rng)
        _stamp(canvas, build_mask(shown, arch.kernel), arch, rng)
    image = canvas[None]
    return 1.0 - image if spec.family == "dark_motif" else image


def sample_images(spec: TaskSpec, n: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """``n`` images with balanced exact labels, cycling from the top class down (1, 0, ... for two classes); raises
    if a class cannot be drawn."""
    classes = spec.arch.classes
    images, labels = [], []
    for i in range(n):
        want = classes - 1 - i % classes
        for _ in range(MAX_SAMPLING_TRIES):
            image = _draw_candidate(spec, want, rng)
            if label_image(spec, image) == want:
                break
        else:
            raise RuntimeError(f"no class-{want} image after {MAX_SAMPLING_TRIES} draws for task {spec.key}")
        images.append(image)
        labels.append(want)
    return np.stack(images), np.asarray(labels)


def is_sampleable(spec: TaskSpec) -> bool:
    """Whether every class of ``spec`` can be drawn, which a pattern that implies another can rule out."""
    try:
        sample_images(spec, spec.arch.classes, np.random.default_rng([spec.visible_seed, 3]))
    except RuntimeError:
        return False
    return True


def implies(a: dict, b: dict, kernel: int = 3) -> bool:
    """Whether pattern ``a`` drawn alone on an empty canvas already shows pattern ``b``."""
    canvas = np.zeros((3 * kernel, 3 * kernel))
    mask = build_mask(a, kernel)
    canvas[kernel : 2 * kernel, kernel : 2 * kernel][mask == 1] = 1.0
    return is_present(build_mask(b, kernel), canvas)


def build_oracle_weights(spec: TaskSpec) -> dict[str, list]:
    """Hand-built weights that classify every image of ``spec`` correctly."""
    arch, params = spec.arch, spec.params
    k, mid = arch.kernel, arch.kernel // 2
    if spec.family in ("line", "motif", "dark_motif"):
        kernel, bias = _matched_filter(build_mask(params, k))
        if spec.family == "dark_motif":
            # Σ w·(1 - x) + b = Σ(-w)·x + (b + Σw)
            kernel, bias = -kernel, bias + float(kernel.sum())
        return build_detector_weights(arch, kernel, bias)
    if spec.family == "count":
        kernel = np.zeros((1, 1, k, k))
        kernel[0, 0, mid, mid] = 1.0
        weights = {
            "conv_w": kernel.tolist(),
            "conv_b": [0.0],
            "out_w": [[0.0], [float(arch.conv_positions)]],
            "out_b": [params["n"] + 0.5, 0.0],
        }
        return _route_through_hidden(weights, arch) if arch.hidden else weights
    if spec.family == "color_count":
        kernel = np.zeros((1, 3, k, k))
        kernel[0, COLORS.index(params["c"]), mid, mid] = 1.0
        weights = {
            "conv_w": kernel.tolist(),
            "conv_b": [0.0],
            "out_w": [[0.0], [float(arch.conv_positions)]],
            "out_b": [params["n"] + 0.5, 0.0],
        }
        return _route_through_hidden(weights, arch) if arch.hidden else weights
    if spec.family in COUNT_BIN_FAMILIES:
        # Logit k is k·s - Σ_{j<k} (n_j + ½) for s lit pixels, so the argmax steps up at each n_j + ½.
        kernel = np.zeros((1, 1, k, k))
        kernel[0, 0, mid, mid] = 1.0
        positions = float(arch.conv_positions)
        cuts = count_thresholds(spec)
        return {
            "conv_w": kernel.tolist(),
            "conv_b": [0.0],
            "out_w": [[float(c) * positions] for c in range(arch.classes)],
            "out_b": [0.0 - sum(n + 0.5 for n in cuts[:c]) for c in range(arch.classes)],
        }
    if spec.family == "color3":
        # Features are the a and b counts / positions; logits b - a - ½, 0, a - b - ½ (in counts) pick the sign.
        a, b = COLORS.index(params["a"]), COLORS.index(params["b"])
        kernel = np.zeros((2, 3, k, k))
        kernel[0, a, mid, mid], kernel[0, b, mid, mid] = 1.0, -1.0
        kernel[1, a, mid, mid], kernel[1, b, mid, mid] = -1.0, 1.0
        positions = float(arch.conv_positions)
        return {
            "conv_w": kernel.tolist(),
            "conv_b": [0.0, 0.0],
            "out_w": [[-positions, positions], [0.0, 0.0], [positions, -positions]],
            "out_b": [-0.5, 0.0, -0.5],
        }
    if spec.family == "color":
        a, b = COLORS.index(params["a"]), COLORS.index(params["b"])
        kernel = np.zeros((2, 3, k, k))
        kernel[0, a, mid, mid], kernel[0, b, mid, mid] = 1.0, -1.0
        kernel[1, a, mid, mid], kernel[1, b, mid, mid] = -1.0, 1.0
        positions = float(arch.conv_positions)
        weights = {
            "conv_w": kernel.tolist(),
            "conv_b": [0.0, 0.0],
            "out_w": [[0.0, 0.0], [positions, -positions]],
            "out_b": [0.0, -0.5],
        }
        return _route_through_hidden(weights, arch) if arch.hidden else weights
    filters = [_matched_filter(build_mask(p, k)) for p in _primitives(spec)]
    hid_w, hid_b, out_row, out_b = _COMPOSE_READOUT[params["op"]]
    spare = arch.hidden - 2
    return {
        "conv_w": [[f[0].tolist()] for f in filters],
        "conv_b": [f[1] for f in filters],
        "hid_w": [list(row) for row in hid_w] + [[0.0, 0.0]] * spare,
        "hid_b": list(hid_b) + [0.0] * spare,
        "out_w": [[0.0, 0.0] + [0.0] * spare, list(out_row) + [0.0] * spare],
        "out_b": [out_b, 0.0],
    }


def _route_through_hidden(weights: dict[str, list], arch: Arch) -> dict[str, list]:
    """``weights`` of a network without a hidden layer, rewritten for ``arch``'s hidden layer: the first units copy
    the pooled features, which ReLU leaves as they are because they are never negative, and the rest stay 0."""
    hid_w = np.zeros((arch.hidden, arch.channels))
    hid_w[: arch.channels, : arch.channels] = np.eye(arch.channels)
    out_w = np.zeros((arch.classes, arch.hidden))
    out_w[:, : arch.channels] = np.asarray(weights["out_w"])
    return {**weights, "hid_w": hid_w.tolist(), "hid_b": [0.0] * arch.hidden, "out_w": out_w.tolist()}


def build_detector_weights(arch: Arch, kernel: np.ndarray, bias: float) -> dict[str, list]:
    """The weights of a one-pattern detector with the conv ``kernel`` and ``bias`` in ``arch``. In a network with
    spare channels or hidden units, or average pooling, channel 0 holds the filter, every other weight is 0, and an
    average pool's readout is scaled by the position count so one match still lifts class 1 above 0.5."""
    if (arch.channels, arch.hidden, arch.pool) == (1, 0, "max"):
        return {
            "conv_w": kernel[None, None].tolist(),
            "conv_b": [bias],
            "out_w": [[0.0], [1.0]],
            "out_b": [0.5, 0.0],
        }
    scale = float(arch.conv_positions) if arch.pool == "avg" else 1.0
    conv_w = np.zeros((arch.channels, 1, arch.kernel, arch.kernel))
    conv_w[0, 0] = kernel
    weights = {"conv_w": conv_w.tolist(), "conv_b": [bias] + [0.0] * (arch.channels - 1)}
    features = arch.channels
    if arch.hidden:
        hid_w = np.zeros((arch.hidden, arch.channels))
        hid_w[0, 0] = 1.0
        weights["hid_w"], weights["hid_b"] = hid_w.tolist(), [0.0] * arch.hidden
        features = arch.hidden
    out_w = np.zeros((2, features))
    out_w[1, 0] = scale
    weights["out_w"], weights["out_b"] = out_w.tolist(), [0.5, 0.0]
    return weights


def _grid(image: np.ndarray, dark: bool, symbols: Symbols) -> str:
    if image.shape[0] == 3:
        letters = np.full(image.shape[1:], ".", dtype=object)
        for channel, letter in enumerate("RGB"):
            letters[image[channel] == 1] = letter
        return "\n".join("".join(row) for row in letters)
    marked = image[0] == 0 if dark else image[0] == 1
    return "\n".join("".join(symbols.on if v else symbols.off for v in row) for row in marked)


def _describe_primitive(primitive: dict, symbols: Symbols) -> str:
    if primitive["kind"] == "line":
        return f"{primitive['length']} or more consecutive lit pixels {_ORIENTATION_TEXT[primitive['orientation']]}"
    return f"this exact 3x3 pattern ('{symbols.on}' on, '{symbols.off}' off):\n" + symbols.render_bits(
        primitive["bits"]
    )


def _describe_network(arch: Arch) -> str:
    pool = "max" if arch.pool == "max" else "average"
    steps = [
        f"1. conv: valid {arch.kernel}x{arch.kernel} convolution, stride 1, no padding, {arch.channels} output "
        f"channel(s): out[o][i][j] = conv_b[o] + sum over c,u,v of conv_w[o][c][u][v] * x[c][i+u][j+v]",
        "2. ReLU",
        f"3. global {pool} pool of each channel over all {arch.size - arch.kernel + 1}x"
        f"{arch.size - arch.kernel + 1} positions, giving {arch.channels} feature(s)",
    ]
    if arch.hidden:
        steps.append(f"4. hidden layer: h = ReLU(hid_w @ features + hid_b), {arch.hidden} units")
    steps.append(
        f"{len(steps) + 1}. output: logits = out_w @ {'h' if arch.hidden else 'features'} + out_b, "
        f"{arch.classes} logits; the predicted class is the argmax, and a tie goes to "
        + ("class 0" if arch.classes == 2 else "the lowest tied class")
    )
    shapes = "\n".join(f"  {name}: {list(shape)}" for name, shape in arch.shapes().items())
    return "\n".join(steps) + "\n\nAnswer with one JSON object with exactly these keys and shapes:\n" + shapes


def build_legend(spec: TaskSpec, symbols: Symbols | None = None) -> str:
    """The sentence of the prompt that says what the symbols of its grids mean; raises ValueError when ``symbols``
    is given for a 3-channel or ``dark_motif`` task, whose symbols are fixed."""
    if symbols is not None and (spec.arch.in_channels == 3 or spec.family == "dark_motif"):
        raise ValueError(f"symbols cannot change the prompt of a {spec.family!r} task")
    if spec.arch.in_channels == 3:
        return "Grids show R, G or B for a lit pixel and '.' for an unlit one."
    if spec.family == "dark_motif":
        return "Grids show '#' for a dark pixel (0) and '.' for a light one (1)."
    return (symbols or Symbols()).legend()


def build_prompt(spec: TaskSpec, symbols: Symbols | None = None) -> str:
    """The text a model reads: the image format, the network, the task and its visible examples, drawn with
    ``symbols`` where given (see ``build_legend`` for what refuses them)."""
    arch, params = spec.arch, spec.params
    border = arch.kernel - 1
    pixels = (
        "3 channels (red, green, blue); each lit pixel is 1 in exactly one channel and 0 in the others"
        if arch.in_channels == 3
        else "1 channel, each pixel 0 or 1"
    )
    legend = build_legend(spec, symbols)
    symbols = symbols or Symbols()
    ring = 1 if spec.family == "dark_motif" else 0
    template = _TEMPLATES[spec.family][spec.template]
    if spec.family == "line":
        task = template.format(length=params["length"], orientation=_ORIENTATION_TEXT[params["orientation"]])
    elif spec.family == "count":
        task = template.format(n=params["n"], n_plus_one=params["n"] + 1)
    elif spec.family in COUNT_BIN_FAMILIES:
        cuts = {f"n{i}": n for i, n in enumerate(count_thresholds(spec), start=1)}
        task = template.format(**cuts, **{f"{name}_plus_one": n + 1 for name, n in cuts.items()})
    elif spec.family in ("color", "color3"):
        task = template.format(a=params["a"], b=params["b"])
    elif spec.family == "color_count":
        task = template.format(c=params["c"], n=params["n"], n_plus_one=params["n"] + 1)
    elif spec.family == "compose":
        task = (
            template.format(op=OP_TEXT[params["op"]])
            + f"\nA = {_describe_primitive(params['a'], symbols)}\nB = {_describe_primitive(params['b'], symbols)}"
        )
    elif spec.family == "motif":
        task = template.format(on=symbols.on, off=symbols.off) + "\n" + symbols.render_bits(params["bits"])
    else:
        task = template + "\n" + symbols.render_bits(params["bits"])
    parts = [
        "You program a tiny convolutional network by writing its weights directly. Nothing is trained: the "
        "weights you write are used as they are and scored on fresh images you have not seen.",
        f"Images: {arch.size}x{arch.size} pixels, {pixels}. The outer ring of {border} pixel(s) is always {ring}. "
        f"{legend}",
        "Network:\n" + _describe_network(arch),
        f"Values are plain numbers with magnitude at most 1000.\n\nTask: {task}",
    ]
    if spec.n_examples:
        images, labels = sample_images(spec, spec.n_examples, np.random.default_rng([spec.visible_seed, 0]))
        order = np.random.default_rng([spec.visible_seed, 2]).permutation(spec.n_examples)
        dark = spec.family == "dark_motif"
        examples = [
            f"Example {i + 1} (class {labels[j]}):\n{_grid(images[j], dark, symbols)}" for i, j in enumerate(order)
        ]
        parts.append("Labeled examples:\n\n" + "\n\n".join(examples))
    parts.append("Reason it through, then end your answer with the JSON object in a ```json block.")
    return "\n\n".join(parts)


def build_eval_set(spec: TaskSpec, n: int = EVAL_IMAGES, seed: int | None = None) -> tuple[np.ndarray, np.ndarray]:
    """The hidden images a written network is scored on: the spec's own ``eval_seed`` unless ``seed`` replaces it."""
    return sample_images(spec, n, np.random.default_rng([spec.eval_seed if seed is None else seed, 1]))


def score_response(spec: TaskSpec, text: str, n: int = EVAL_IMAGES, seed: int | None = None) -> dict:
    """``reward`` in [0, 1], ``accuracy`` on the hidden images and ``error`` (``None`` when the weights parsed)."""
    raw = find_weights_json(text)
    if raw is None:
        return {"reward": 0.0, "accuracy": None, "error": "no JSON object with conv_w in the answer"}
    try:
        weights = validate_weights(raw, spec.arch)
    except WeightFormatError as err:
        return {"reward": 0.0, "accuracy": None, "error": str(err)}
    images, labels = build_eval_set(spec, n, seed)
    value = accuracy(weights, spec.arch, images, labels)
    return {"reward": reward_from_accuracy(value, spec.arch.classes), "accuracy": value, "error": None}


def visible_accuracy(spec: TaskSpec, text: str) -> float | None:
    """Accuracy of the network written in ``text`` on the ``spec.n_examples`` images its prompt shows (never the
    hidden set), or ``None`` when the answer does not parse; ``None`` too when the prompt shows no example."""
    raw = find_weights_json(text)
    if raw is None or spec.n_examples == 0:
        return None
    try:
        weights = validate_weights(raw, spec.arch)
    except WeightFormatError:
        return None
    images, labels = sample_images(spec, spec.n_examples, np.random.default_rng([spec.visible_seed, 0]))
    return accuracy(weights, spec.arch, images, labels)
