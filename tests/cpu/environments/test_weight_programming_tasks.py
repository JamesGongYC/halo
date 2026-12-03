#!/usr/bin/env python
"""Weight-programming tasks: every oracle network solves its task exactly, near-miss and constant networks score
near chance, malformed answers score zero, and the frozen splits stay disjoint and reproducible."""

import hashlib
import json
from dataclasses import replace

import numpy as np
import pytest

from scripts.environments.weight_programming.splits import (
    MANIFEST_PATH,
    OOD_AXES,
    SPLITS,
    build_split,
    find_leaks,
    sample_task,
    write_splits,
)
from scripts.environments.weight_programming.tasks import (
    FAMILIES,
    TaskSpec,
    build_eval_set,
    build_oracle_weights,
    build_prompt,
    implies,
    score_response,
)
from scripts.environments.weight_programming.tiny_cnn import (
    MAX_ABS_WEIGHT,
    WeightFormatError,
    find_weights_json,
    reward_from_accuracy,
    validate_weights,
)


def _answer(weights: dict) -> str:
    return "Reasoning first.\n```json\n" + json.dumps(weights) + "\n```"


def _tasks(split: str, count: int, seed: int = 0) -> list[TaskSpec]:
    rng = np.random.default_rng(seed)
    return [sample_task(rng, split) for _ in range(count)]


@pytest.mark.parametrize("split", sorted(SPLITS))
def test_oracle_solves_every_task_exactly(split):
    for spec in _tasks(split, 40):
        result = score_response(spec, _answer(build_oracle_weights(spec)), n=256)
        assert result["accuracy"] == 1.0, (split, spec.key, result)
        assert result["reward"] == 1.0


def test_val_scale_axes_sit_between_train_and_test():
    def scales(split: str, axes: set[str]) -> set[tuple[str, int, int]]:
        return {(s.family, s.arch.size, s.arch.kernel) for s in _tasks(split, 400, seed=6) if s.axis in axes}

    val = scales("val", {"count-14", "kernel-4"})
    assert val == {("count", 14, 3), ("line", 14, 4)}
    assert not val & (scales("train", {"in-distribution"}) | scales("test-ood", set(OOD_AXES)))


def test_every_family_is_drawn():
    drawn = {spec.family for split in SPLITS for spec in _tasks(split, 60, seed=1)}
    assert drawn == set(FAMILIES)


def test_eval_set_is_balanced_and_seeded():
    spec = _tasks("train", 1, seed=2)[0]
    images, labels = build_eval_set(spec, n=64)
    again, _ = build_eval_set(spec, n=64)
    fresh, _ = build_eval_set(spec, n=64, seed=spec.eval_seed + 1)
    assert labels.sum() == 32
    assert np.array_equal(images, again)
    assert not np.array_equal(images, fresh)


def test_near_miss_and_constant_networks_score_near_chance():
    motif = next(s for s in _tasks("train", 80, seed=3) if s.family == "motif")
    cells = list(motif.params["bits"].replace("|", ""))
    cells[4] = "." if cells[4] == "#" else "#"
    wrong = replace(motif, params={"kind": "motif", "bits": "|".join("".join(cells[i : i + 3]) for i in (0, 3, 6))})
    assert score_response(motif, _answer(build_oracle_weights(wrong)), n=256)["accuracy"] < 0.75
    zeros = {name: np.zeros(shape).tolist() for name, shape in motif.arch.shapes().items()}
    assert score_response(motif, _answer(zeros), n=256) == {"reward": 0.0, "accuracy": 0.5, "error": None}


def test_malformed_answers_score_zero():
    spec = _tasks("train", 1, seed=4)[0]
    oracle = build_oracle_weights(spec)
    assert score_response(spec, "no weights here")["error"] is not None
    for broken in (
        {**oracle, "conv_b": oracle["conv_b"] + [0.0]},
        {k: v for k, v in oracle.items() if k != "out_b"},
        {**oracle, "extra": [1.0]},
        {**oracle, "out_b": [MAX_ABS_WEIGHT * 2, 0.0]},
        {**oracle, "out_b": ["a", 0.0]},
    ):
        result = score_response(spec, _answer(broken))
        assert result["reward"] == 0.0 and result["accuracy"] is None and result["error"], broken
    with pytest.raises(WeightFormatError, match="non-finite"):
        validate_weights({**oracle, "conv_b": [float("nan")] * len(oracle["conv_b"])}, spec.arch)


def test_flat_lists_of_the_exact_size_read_row_major():
    spec = next(s for s in _tasks("train", 50, seed=5) if s.family == "motif")
    oracle = build_oracle_weights(spec)
    flat = {name: np.asarray(value).ravel().tolist() for name, value in oracle.items()}
    nested_result = score_response(spec, _answer(oracle), n=256, seed=9)
    assert nested_result["reward"] == 1.0
    assert score_response(spec, _answer(flat), n=256, seed=9) == nested_result
    column_major = {**flat, "conv_w": np.asarray(oracle["conv_w"]).ravel(order="F").tolist()}
    assert score_response(spec, _answer(column_major), n=256, seed=9)["reward"] < 1.0
    conv_w = np.asarray(oracle["conv_w"])
    for broken in (
        {**flat, "conv_w": flat["conv_w"][:-1]},
        {**oracle, "conv_w": conv_w.reshape(conv_w.shape[0], -1).tolist()},
    ):
        with pytest.raises(WeightFormatError, match="conv_w has shape"):
            validate_weights(broken, spec.arch)


def test_hostile_answers_score_zero_without_raising():
    spec = _tasks("train", 1, seed=6)[0]
    oracle = build_oracle_weights(spec)
    as_strings = {k: json.loads(json.dumps(v), parse_float=str, parse_int=str) for k, v in oracle.items()}
    for text in (
        'answer {"conv_w": ' + "1" * 5000 + "}",
        _answer({**oracle, "conv_b": [10**400] * len(oracle["conv_b"])}),
        '{"conv_w": ' + "[" * 100000 + "]" * 100000 + "}",
        '{"a":[' * 8000,
        _answer(as_strings),
        _answer({**oracle, "conv_b": [True] * len(oracle["conv_b"])}),
    ):
        result = score_response(spec, text, n=64)
        assert result["reward"] == 0.0 and result["error"], text[:60]


def test_a_pattern_blind_detector_scores_near_chance():
    # One fixed answer for every line/motif task: fire when some 3x3 window holds four lit pixels.
    blind = _answer({"conv_w": [[[[1.0] * 3] * 3]], "conv_b": [-3.0], "out_w": [[0.0], [1.0]], "out_b": [0.5, 0.0]})
    tasks = [s for s in _tasks("train", 120, seed=7) if s.family in ("line", "motif")]
    rewards = [score_response(spec, blind, n=256)["reward"] for spec in tasks]
    assert np.mean(rewards) < 0.15


def test_find_weights_json_takes_the_last_object():
    first, last = {"conv_w": [[1]]}, {"conv_w": [[2]]}
    assert find_weights_json(f"```json\n{json.dumps(first)}\n```\nthen\n```json\n{json.dumps(last)}\n```") == last
    assert find_weights_json(f"draft {json.dumps(first)} final {json.dumps(last)}") == last
    assert find_weights_json('{"other": 1}') is None


def test_reward_rescales_chance_to_zero():
    assert reward_from_accuracy(0.5, 2) == 0.0
    assert reward_from_accuracy(0.4, 2) == 0.0
    assert reward_from_accuracy(0.75, 2) == 0.5


def test_implying_patterns_are_detected():
    line = {"kind": "line", "orientation": "horizontal", "length": 3}
    holds_line = {"kind": "motif", "bits": ".##|#..|###"}
    assert implies(holds_line, line)
    assert not implies(line, holds_line)


def test_prompt_states_shapes_and_hides_eval_images():
    spec = next(s for s in _tasks("train", 50, seed=5) if s.n_examples == 8)
    prompt = build_prompt(spec)
    for name, shape in spec.arch.shapes().items():
        assert f"{name}: {list(shape)}" in prompt
    assert prompt.count("Example ") == 8
    assert TaskSpec.from_json(spec.to_json()) == spec


def test_small_splits_are_disjoint_and_reproducible():
    records, drawn = {}, set()
    for split in SPLITS:
        records[split] = build_split(split, count=60, exclude=frozenset(drawn))
        drawn.update(r["prompt"] for r in records[split])
    assert find_leaks(records) == []
    assert build_split("train", count=10) == records["train"][:10]
    assert {r["axis"] for r in records["test-ood"]} <= set(OOD_AXES)


def test_find_leaks_reports_a_copied_record():
    train = build_split("train", count=20)
    leaked = {**train[0], "id": "test-id-00000", "split": "test-id"}
    assert any("repeats" in leak for leak in find_leaks({"train": train, "test-id": [leaked]}))


def test_write_splits_reproduces_the_pinned_hashes(tmp_path):
    write_splits(tmp_path)
    pinned = json.loads(MANIFEST_PATH.read_text())
    assert sorted(path.name for path in tmp_path.iterdir()) == sorted(f"{split}.jsonl" for split in SPLITS)
    for split in SPLITS:
        assert hashlib.sha256((tmp_path / f"{split}.jsonl").read_bytes()).hexdigest() == pinned[split]["sha256"]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
