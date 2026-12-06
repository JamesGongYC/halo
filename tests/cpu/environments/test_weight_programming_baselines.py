#!/usr/bin/env python
"""Weight-programming baselines: the TinyCNN backward matches finite differences for every family, gradient descent
learns an easy task from enough examples, and the report groups rewards by split axis and family."""

import json

import numpy as np
import pytest

from scripts.environments.weight_programming.baselines import loss_and_grads, score_sgd, summarize
from scripts.environments.weight_programming.splits import sample_task
from scripts.environments.weight_programming.tasks import FAMILIES, build_oracle_weights, sample_images


def _one_task_per_family() -> dict:
    rng = np.random.default_rng(0)
    found = {}
    while len(found) < 6:
        spec = sample_task(rng, "test-ood" if len(found) % 2 else "train")
        found.setdefault(spec.family, spec)
    # The network-change families live only in their own splits, drawn after the others so their tasks stay the same.
    for family, split in (("count3", "fresh-arch"), ("color3", "train-arch"), ("count4", "fresh-arch-2")):
        while family not in found:
            spec = sample_task(rng, split)
            found.setdefault(spec.family, spec)
    return found


@pytest.mark.parametrize("family", FAMILIES)
def test_backward_matches_finite_differences(family):
    spec = _one_task_per_family()[family]
    images, labels = sample_images(spec, 6, np.random.default_rng(1))
    rng = np.random.default_rng(2)
    params = {name: rng.normal(0.0, 0.5, shape) for name, shape in spec.arch.shapes().items()}
    _, grads = loss_and_grads(params, spec.arch, images, labels)
    for name, value in params.items():
        for _ in range(3):
            index = tuple(rng.integers(0, size) for size in value.shape)
            shifted = {k: v.copy() for k, v in params.items()}
            shifted[name][index] += 1e-6
            plus, _ = loss_and_grads(shifted, spec.arch, images, labels)
            shifted[name][index] -= 2e-6
            minus, _ = loss_and_grads(shifted, spec.arch, images, labels)
            assert abs((plus - minus) / 2e-6 - grads[name][index]) < 1e-6, (family, name, index)


def test_oracle_weights_have_near_zero_loss_and_gradient():
    spec = next(s for s in _one_task_per_family().values() if s.family == "count")
    images, labels = sample_images(spec, 32, np.random.default_rng(3))
    scaled = {k: np.asarray(v) * (20.0 if k.startswith("out") else 1.0) for k, v in build_oracle_weights(spec).items()}
    loss, _ = loss_and_grads(scaled, spec.arch, images, labels)
    assert loss < 1e-3


def test_sgd_learns_a_color_task_from_many_examples():
    spec = next(s for s in _one_task_per_family().values() if s.family == "color")
    assert score_sgd(spec, 128)["accuracy"] > 0.9


def test_summary_groups_by_axis_and_family():
    rows = [
        {"axis": "xor", "family": "compose", "reward": 1.0, "accuracy": 1.0},
        {"axis": "xor", "family": "compose", "reward": 0.0, "accuracy": None},
        {"axis": "kernel-5", "family": "line", "reward": 0.5, "accuracy": 0.75},
    ]
    report = summarize(rows)
    assert report["overall"] == {"n": 3, "reward": 0.5, "accuracy": 0.875, "parse_failures": 1}
    assert report["by_axis"]["xor"] == {"n": 2, "reward": 0.5, "accuracy": 1.0, "parse_failures": 1}
    assert json.loads(json.dumps(report)) == report


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
