"""The frozen task splits of the weight-programming project and the checks that keep them apart. Each split is
drawn from its own seed, so the files are rebuilt bit for bit instead of committed; ``splits_manifest.json`` pins
their hashes. Run from the repository root:
    python -m scripts.environments.weight_programming.splits --out <dir> [--write-manifest]"""

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np

from scripts.environments.weight_programming.tasks import (
    NAMED_MOTIFS,
    ORIENTATIONS,
    TaskSpec,
    build_motif_pool,
    build_oracle_weights,
    build_prompt,
    implies,
    is_sampleable,
    motif_bucket,
)
from scripts.environments.weight_programming.tiny_cnn import Arch

# fresh-ood and fresh-arch are drawn last, so they never change the others; each is scored once per submitted
# model, after selection. fresh-arch keeps the tasks of training and changes only the network a model must write.
SPLITS = {
    "train": (1000, 20000),
    "val": (2000, 300),
    "test-id": (3000, 500),
    "test-ood": (4000, 600),
    "fresh-ood": (5000, 300),
    "fresh-arch": (6000, 240),
}
MANIFEST_PATH = Path(__file__).with_name("splits_manifest.json")
TRAIN_BUCKETS = frozenset(range(7))
VAL_BUCKETS = frozenset({7})
OOD_BUCKETS = frozenset({8, 9})
TRAIN_COLOR_PAIRS = (("red", "blue"), ("blue", "red"), ("red", "green"), ("green", "red"))
VAL_COLOR_PAIRS = (("green", "blue"), ("blue", "green"))
VAL_THRESHOLDS = (5, 10, 15, 20)
TRAIN_THRESHOLDS = tuple(n for n in range(1, 21) if n not in VAL_THRESHOLDS)
VAL_AXES = ("unseen-motif", "unseen-threshold", "unseen-color-pair", "larger-image", "count-14", "kernel-4")
OOD_AXES = ("xor", "dark-motif", "held-out-motif", "kernel-5", "count-16", "paraphrase")
FRESH_AXES = ("nor", "xnor", "kernel-7", "count-20", "fresh-wording")
FRESH_OPS = ("nor", "xnor")
FRESH_ARCH_AXES = ("motif-avg-pool", "line-wide", "count-3-class")
PARAPHRASE_TEMPLATE = 3
FRESH_TEMPLATE = 4
_MOTIF_POOL = build_motif_pool()
_NAMED = frozenset(NAMED_MOTIFS.values())


def _arch(family: str, size: int = 12, kernel: int = 3) -> Arch:
    if family == "count":
        return Arch(in_channels=1, size=size, kernel=kernel, channels=1, pool="avg", hidden=0)
    if family == "color":
        return Arch(in_channels=3, size=size, kernel=kernel, channels=2, pool="avg", hidden=0)
    if family == "compose":
        return Arch(in_channels=1, size=size, kernel=kernel, channels=2, pool="max", hidden=2)
    return Arch(in_channels=1, size=size, kernel=kernel, channels=1, pool="max", hidden=0)


def _pick(rng: np.random.Generator, options):
    return options[rng.integers(len(options))]


def _motif(rng: np.random.Generator, buckets: frozenset) -> dict:
    pool = [m for m in _MOTIF_POOL if motif_bucket(m) in buckets]
    named = [m for m in pool if m in _NAMED]
    bits = _pick(rng, named) if named and rng.random() < 0.3 else _pick(rng, pool)
    return {"kind": "motif", "bits": bits}


def _line(rng: np.random.Generator, length: int = 3) -> dict:
    return {"kind": "line", "orientation": _pick(rng, ORIENTATIONS), "length": length}


def _primitive(rng: np.random.Generator, buckets: frozenset) -> dict:
    return _line(rng) if rng.random() < 0.4 else _motif(rng, buckets)


def _two_primitives(rng: np.random.Generator, buckets_a: frozenset, buckets_b: frozenset) -> tuple[dict, dict]:
    while True:
        a, b = _primitive(rng, buckets_a), _primitive(rng, buckets_b)
        if a != b and not implies(a, b) and not implies(b, a):
            return a, b


def _train_task(rng: np.random.Generator) -> tuple[str, dict, Arch]:
    family = _pick(rng, ("line", "motif", "motif", "count", "color", "compose", "compose"))
    if family == "line":
        return family, _line(rng), _arch(family)
    if family == "motif":
        return family, _motif(rng, TRAIN_BUCKETS), _arch(family)
    if family == "count":
        return family, {"n": int(_pick(rng, TRAIN_THRESHOLDS))}, _arch(family)
    if family == "color":
        a, b = _pick(rng, TRAIN_COLOR_PAIRS)
        return family, {"a": a, "b": b}, _arch(family)
    a, b = _two_primitives(rng, TRAIN_BUCKETS, TRAIN_BUCKETS)
    return family, {"op": _pick(rng, ("and", "or", "and_not")), "a": a, "b": b}, _arch(family)


def _val_task(rng: np.random.Generator, axis: str) -> tuple[str, dict, Arch]:
    if axis == "unseen-motif":
        if rng.random() < 0.6:
            return "motif", _motif(rng, VAL_BUCKETS), _arch("motif")
        a, b = _motif(rng, VAL_BUCKETS), _primitive(rng, TRAIN_BUCKETS)
        while implies(a, b) or implies(b, a):
            b = _primitive(rng, TRAIN_BUCKETS)
        return "compose", {"op": _pick(rng, ("and", "or", "and_not")), "a": a, "b": b}, _arch("compose")
    if axis == "unseen-threshold":
        return "count", {"n": int(_pick(rng, VAL_THRESHOLDS))}, _arch("count")
    if axis == "unseen-color-pair":
        a, b = _pick(rng, VAL_COLOR_PAIRS)
        return "color", {"a": a, "b": b}, _arch("color")
    # Scale changes between train's and test-ood's (count-16, kernel-5), so selection sees the same transfer.
    if axis == "count-14":
        return "count", {"n": int(_pick(rng, VAL_THRESHOLDS))}, _arch("count", size=14)
    if axis == "kernel-4":
        return "line", _line(rng, length=int(rng.integers(3, 5))), _arch("line", size=14, kernel=4)
    family, params, arch = _train_task(rng)
    while family == "count":
        family, params, arch = _train_task(rng)
    return family, params, _arch(family, size=16)


def _ood_task(rng: np.random.Generator, axis: str) -> tuple[str, dict, Arch]:
    if axis == "xor":
        a, b = _two_primitives(rng, TRAIN_BUCKETS, TRAIN_BUCKETS)
        return "compose", {"op": "xor", "a": a, "b": b}, _arch("compose")
    if axis == "dark-motif":
        return "dark_motif", _motif(rng, TRAIN_BUCKETS | VAL_BUCKETS | OOD_BUCKETS), _arch("dark_motif")
    if axis == "held-out-motif":
        return "motif", _motif(rng, OOD_BUCKETS), _arch("motif")
    if axis == "kernel-5":
        return "line", _line(rng, length=int(rng.integers(4, 6))), _arch("line", size=16, kernel=5)
    if axis == "count-16":
        return "count", {"n": int(rng.integers(21, 41))}, _arch("count", size=16)
    return _train_task(rng)


def _fresh_task(rng: np.random.Generator, axis: str) -> tuple[str, dict, Arch]:
    if axis in FRESH_OPS:
        a, b = _two_primitives(rng, TRAIN_BUCKETS, TRAIN_BUCKETS)
        return "compose", {"op": axis, "a": a, "b": b}, _arch("compose")
    if axis == "kernel-7":
        return "line", _line(rng, length=int(rng.integers(6, 8))), _arch("line", size=20, kernel=7)
    if axis == "count-20":
        return "count", {"n": int(rng.integers(41, 81))}, _arch("count", size=20)
    return _train_task(rng)


def _fresh_arch_task(rng: np.random.Generator, axis: str) -> tuple[str, dict, Arch]:
    """A train-distribution task in a network no other split uses: average pooling for a motif, spare channels and
    a hidden layer for a line, or a third output class for a count."""
    if axis == "motif-avg-pool":
        return (
            "motif",
            _motif(rng, TRAIN_BUCKETS),
            Arch(in_channels=1, size=12, kernel=3, channels=1, pool="avg", hidden=0),
        )
    if axis == "line-wide":
        return "line", _line(rng), Arch(in_channels=1, size=12, kernel=3, channels=2, pool="max", hidden=2)
    n1 = int(rng.integers(3, 16))
    params = {"n1": n1, "n2": n1 + int(rng.integers(3, 9))}
    return "count3", params, Arch(in_channels=1, size=12, kernel=3, channels=1, pool="avg", hidden=0, classes=3)


def _is_fresh_arch(spec: TaskSpec) -> bool:
    arch = spec.arch
    return (
        arch.classes != 2
        or (spec.family == "motif" and arch.pool == "avg")
        or (spec.family == "line" and (arch.channels, arch.hidden) != (1, 0))
    )


def _draw_task(rng: np.random.Generator, split: str) -> TaskSpec:
    template, axis = int(rng.integers(0, 3)), "in-distribution"
    if split in ("train", "test-id"):
        family, params, arch = _train_task(rng)
    elif split == "val":
        axis = _pick(rng, VAL_AXES)
        family, params, arch = _val_task(rng, axis)
    elif split == "test-ood":
        axis = _pick(rng, OOD_AXES)
        family, params, arch = _ood_task(rng, axis)
        template = PARAPHRASE_TEMPLATE if axis == "paraphrase" else template
    elif split == "fresh-ood":
        axis = _pick(rng, FRESH_AXES)
        family, params, arch = _fresh_task(rng, axis)
        template = FRESH_TEMPLATE if axis == "fresh-wording" else template
    elif split == "fresh-arch":
        axis = _pick(rng, FRESH_ARCH_AXES)
        family, params, arch = _fresh_arch_task(rng, axis)
    else:
        raise ValueError(f"unknown split {split!r}; expected one of {sorted(SPLITS)}")
    return TaskSpec(
        family=family,
        params=params,
        arch=arch,
        template=template,
        n_examples=int(_pick(rng, (0, 4, 8))),
        visible_seed=int(rng.integers(2**31)),
        eval_seed=int(rng.integers(2**31)),
        axis=axis,
    )


def sample_task(rng: np.random.Generator, split: str) -> TaskSpec:
    """One task of ``split`` whose classes can all be drawn; validation and the held-out test name the axis
    on which they leave training."""
    while True:
        spec = _draw_task(rng, split)
        if is_sampleable(spec):
            return spec


def build_split(split: str, count: int | None = None, exclude: frozenset[str] = frozenset()) -> list[dict]:
    """The records of ``split``: id, axis, family, prompt, the task as JSON and its oracle weights. A prompt in
    ``exclude`` or already drawn is skipped, so a zero-example task never reaches two records with one wording."""
    seed, default_count = SPLITS[split]
    rng = np.random.default_rng(seed)
    records, seen = [], set(exclude)
    while len(records) < (default_count if count is None else count):
        spec = sample_task(rng, split)
        prompt = build_prompt(spec)
        if prompt in seen:
            continue
        seen.add(prompt)
        records.append(
            {
                "id": f"{split}-{len(records):05d}",
                "split": split,
                "axis": spec.axis,
                "family": spec.family,
                "prompt": prompt,
                "task": spec.to_json(),
                "oracle_weights": json.dumps(build_oracle_weights(spec)),
            }
        )
    return records


def build_all_splits() -> dict[str, list[dict]]:
    """Every split in ``SPLITS`` order, each skipping the prompts of the splits before it."""
    records_by_split, drawn = {}, set()
    for split in SPLITS:
        records_by_split[split] = build_split(split, exclude=frozenset(drawn))
        drawn.update(r["prompt"] for r in records_by_split[split])
    return records_by_split


def _motifs_of(spec: TaskSpec) -> set[str]:
    primitives = [spec.params["a"], spec.params["b"]] if spec.family == "compose" else [spec.params]
    return {p["bits"] for p in primitives if p.get("kind") == "motif"}


def find_leaks(records_by_split: dict[str, list[dict]]) -> list[str]:
    """Every way a validation or test record repeats training; an empty list means the splits are clean."""
    specs = {split: [TaskSpec.from_json(r["task"]) for r in records] for split, records in records_by_split.items()}
    train = specs.get("train", [])
    train_keys = {s.key for s in train}
    train_motifs = set().union(*(_motifs_of(s) for s in train)) if train else set()
    train_seeded = {(s.key, s.visible_seed) for s in train}
    leaks = []
    owners = {}
    for records in records_by_split.values():
        for record in records:
            other = owners.setdefault(record["prompt"], record["id"])
            if other != record["id"]:
                leaks.append(f"{record['id']} repeats the prompt of {other}")
    for split in ("val", "test-ood", "fresh-ood", "fresh-arch"):
        for record, spec in zip(records_by_split.get(split, []), specs.get(split, []), strict=True):
            if spec.axis in ("unseen-motif", "held-out-motif") and _motifs_of(spec) <= train_motifs:
                leaks.append(f"{record['id']} ({spec.axis}) uses only motifs seen in train")
            if spec.axis not in ("paraphrase", "fresh-wording") and spec.key in train_keys:
                leaks.append(f"{record['id']} ({spec.axis}) has the same task as a train record")
    for record, spec in zip(records_by_split.get("test-id", []), specs.get("test-id", []), strict=True):
        if (spec.key, spec.visible_seed) in train_seeded:
            leaks.append(f"{record['id']} repeats a train task with the same examples")
    for split in ("train", "val", "test-id"):
        for record, spec in zip(records_by_split.get(split, []), specs.get(split, []), strict=True):
            if spec.template == PARAPHRASE_TEMPLATE:
                leaks.append(f"{record['id']} uses the wording held out for test-ood")
    for split in ("train", "val", "test-id", "test-ood"):
        for record, spec in zip(records_by_split.get(split, []), specs.get(split, []), strict=True):
            if spec.template == FRESH_TEMPLATE or spec.params.get("op") in FRESH_OPS:
                leaks.append(f"{record['id']} uses a wording or rule held out for fresh-ood")
    for split in ("train", "val", "test-id", "test-ood", "fresh-ood"):
        for record, spec in zip(records_by_split.get(split, []), specs.get(split, []), strict=True):
            if _is_fresh_arch(spec):
                leaks.append(f"{record['id']} uses a network held out for fresh-arch")
    return leaks


def _file_hash(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_splits(out: Path, write_manifest: bool = False) -> None:
    """Build every split, write ``<split>.jsonl`` into ``out`` and pin the hashes in ``splits_manifest.json`` when
    ``write_manifest``; otherwise raise ``SystemExit`` if the splits leak or a hash differs from the manifest."""
    out.mkdir(parents=True, exist_ok=True)
    records_by_split = build_all_splits()
    leaks = find_leaks(records_by_split)
    if leaks:
        raise SystemExit("splits leak into each other:\n" + "\n".join(leaks[:50]))
    manifest = {}
    for split, records in records_by_split.items():
        path = out / f"{split}.jsonl"
        path.write_text("".join(json.dumps(r, sort_keys=True) + "\n" for r in records))
        manifest[split] = {
            "records": len(records),
            "sha256": _file_hash(path),
            "axes": dict(sorted(Counter(r["axis"] for r in records).items())),
            "families": dict(sorted(Counter(r["family"] for r in records).items())),
        }
        print(f"{split}: {len(records)} records -> {path}")
    if write_manifest:
        MANIFEST_PATH.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
        print(f"pinned hashes in {MANIFEST_PATH}")
        return
    pinned = json.loads(MANIFEST_PATH.read_text())
    drifted = [s for s in SPLITS if pinned.get(s, {}).get("sha256") != manifest[s]["sha256"]]
    if drifted:
        raise SystemExit(f"splits {drifted} differ from splits_manifest.json: the generator or numpy changed")
    print("all splits match splits_manifest.json")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, required=True, help="directory for <split>.jsonl")
    parser.add_argument("--write-manifest", action="store_true", help="pin these hashes in splits_manifest.json")
    args = parser.parse_args()
    write_splits(args.out, args.write_manifest)


if __name__ == "__main__":
    main()
