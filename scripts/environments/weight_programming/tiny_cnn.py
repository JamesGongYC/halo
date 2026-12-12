"""TinyCNN, the fixed network family a model programs by writing its weights: the architecture, the JSON weight
format a model answers in, and the numpy forward pass that scores written weights on images."""

import json
import math
import re
from dataclasses import dataclass

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

MAX_ABS_WEIGHT = 1000.0
# The weights object closes the answer, so only the last few "{" can open it; this bounds the bare-object scan.
MAX_BARE_OBJECT_STARTS = 64
# What json and numpy raise on hostile input beyond a decode error: over-long or huge integers, deep nesting.
_HOSTILE_INPUT_ERRORS = (ValueError, OverflowError, RecursionError)
POOLS = ("max", "avg")
_FENCED_JSON = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", re.DOTALL)


class WeightFormatError(ValueError):
    """Written weights that do not parse into the architecture's tensors."""


@dataclass(frozen=True)
class Arch:
    """valid k×k conv → ReLU → global pool → [Linear → ReLU] → Linear; the predicted class is the first argmax."""

    in_channels: int
    size: int
    kernel: int
    channels: int
    pool: str
    hidden: int
    classes: int = 2

    def __post_init__(self):
        if self.pool not in POOLS:
            raise ValueError(f"pool must be one of {POOLS}, got {self.pool!r}")

    def shapes(self) -> dict[str, tuple[int, ...]]:
        shapes = {
            "conv_w": (self.channels, self.in_channels, self.kernel, self.kernel),
            "conv_b": (self.channels,),
        }
        features = self.channels
        if self.hidden:
            shapes["hid_w"] = (self.hidden, self.channels)
            shapes["hid_b"] = (self.hidden,)
            features = self.hidden
        shapes["out_w"] = (self.classes, features)
        shapes["out_b"] = (self.classes,)
        return shapes

    @property
    def parameter_count(self) -> int:
        return sum(math.prod(shape) for shape in self.shapes().values())

    @property
    def conv_positions(self) -> int:
        return (self.size - self.kernel + 1) ** 2


def _parse_object(text: str) -> dict | None:
    try:
        parsed = json.loads(text)
    except _HOSTILE_INPUT_ERRORS:
        return None
    return parsed if isinstance(parsed, dict) else None


def find_weights_json(text: str) -> dict | None:
    """The last JSON object in ``text`` that holds ``conv_w``: fenced blocks first, then bare objects."""
    for block in reversed(_FENCED_JSON.findall(text)):
        parsed = _parse_object(block)
        if parsed is not None and "conv_w" in parsed:
            return parsed
    decoder = json.JSONDecoder()
    starts = [match.start() for match in re.finditer(r"\{", text)][-MAX_BARE_OBJECT_STARTS:]
    for start in reversed(starts):
        try:
            parsed, _ = decoder.raw_decode(text, start)
        except _HOSTILE_INPUT_ERRORS:
            continue
        if isinstance(parsed, dict) and "conv_w" in parsed:
            return parsed
    return None


def validate_weights(raw: object, arch: Arch) -> dict[str, np.ndarray]:
    """Float64 tensors of ``arch``'s shapes; raises ``WeightFormatError`` on a missing or extra key, a wrong shape,
    a value that is not a JSON number (strings and booleans included), a non-finite value or one above
    ``MAX_ABS_WEIGHT`` in magnitude. A flat list holding exactly a shape's element count is read row-major, the
    index order the prompt's formulas give, so only nesting is forgiven."""
    expected = arch.shapes()
    if not isinstance(raw, dict):
        raise WeightFormatError("the answer is not a JSON object")
    missing = sorted(set(expected) - set(raw))
    unexpected = sorted(set(raw) - set(expected))
    if missing or unexpected:
        raise WeightFormatError(f"keys must be exactly {sorted(expected)}; missing {missing}, unexpected {unexpected}")
    tensors = {}
    for name, shape in expected.items():
        try:
            cells = np.asarray(raw[name], dtype=object)
        except _HOSTILE_INPUT_ERRORS as err:
            raise WeightFormatError(f"{name} is not a nested list of numbers") from err
        if cells.ndim == 1 and cells.size == math.prod(shape):
            cells = cells.reshape(shape)
        if cells.shape != shape:
            raise WeightFormatError(f"{name} has shape {list(cells.shape)}, expected {list(shape)}")
        if not all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in cells.flat):
            raise WeightFormatError(f"{name} holds a value that is not a plain number")
        try:
            tensor = cells.astype(np.float64)
        except OverflowError as err:
            raise WeightFormatError(f"{name} holds a value above {MAX_ABS_WEIGHT:g} in magnitude") from err
        if not np.all(np.isfinite(tensor)) or np.max(np.abs(tensor), initial=0.0) > MAX_ABS_WEIGHT:
            raise WeightFormatError(f"{name} holds a non-finite value or one above {MAX_ABS_WEIGHT:g} in magnitude")
        tensors[name] = tensor
    return tensors


def forward(weights: dict[str, np.ndarray], arch: Arch, images: np.ndarray) -> np.ndarray:
    """Logits ``[N, classes]`` for images ``[N, in_channels, size, size]``."""
    windows = sliding_window_view(images, (arch.kernel, arch.kernel), axis=(2, 3))
    conv = np.einsum("nchwuv,ocuv->nohw", windows, weights["conv_w"]) + weights["conv_b"][None, :, None, None]
    activations = np.maximum(conv, 0.0)
    features = activations.max(axis=(2, 3)) if arch.pool == "max" else activations.mean(axis=(2, 3))
    if arch.hidden:
        features = np.maximum(features @ weights["hid_w"].T + weights["hid_b"], 0.0)
    return features @ weights["out_w"].T + weights["out_b"]


def accuracy(weights: dict[str, np.ndarray], arch: Arch, images: np.ndarray, labels: np.ndarray) -> float:
    predictions = np.argmax(forward(weights, arch, images), axis=1)
    return float(np.mean(predictions == labels))


def reward_from_accuracy(value: float, classes: int) -> float:
    """Accuracy rescaled so chance on balanced classes scores 0 and a perfect network 1."""
    chance = 1.0 / classes
    return max(0.0, (value - chance) / (1.0 - chance))
