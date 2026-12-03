#!/usr/bin/env python
"""Weight-programming derivations: each family's SFT row scores reward 1.0 in both modes, a held-out family or op is
refused, and the bias the text states is the oracle's conv_b."""

import itertools
import json
import re
from dataclasses import replace

import pytest

from scripts.environments.weight_programming.derivations import (
    build_derivation,
    build_row,
    format_weights,
    parse_kernel_blocks,
    select_records,
    verify_kernel_blocks,
)
from scripts.environments.weight_programming.splits import build_split
from scripts.environments.weight_programming.tasks import SYSTEM_PROMPT, TaskSpec, score_response

pytestmark = pytest.mark.cpu

_BIAS_LINE = re.compile(r"^Bias[^\n]*= (-?\d+)\.$", re.MULTILINE)


@pytest.fixture(scope="module")
def by_family() -> dict[str, dict]:
    records = build_split("train", count=60)
    return {
        family: next(r for r in records if r["family"] == family)
        for family in ("line", "motif", "count", "color", "compose")
    }


@pytest.mark.parametrize("family", ["line", "motif", "count", "color", "compose"])
@pytest.mark.parametrize("mode", ["derivation", "json-only"])
def test_row_scores_full_reward(by_family, family, mode):
    record = by_family[family]
    row = build_row(record, mode)
    system, user, assistant = row["messages"]
    assert (system["content"], user["content"]) == (SYSTEM_PROMPT, record["prompt"])
    assert score_response(TaskSpec.from_json(record["task"]), assistant["content"])["reward"] == 1.0
    assert assistant["content"].startswith("```json") == (mode == "json-only")


@pytest.mark.parametrize("family", ["line", "motif", "compose"])
def test_stated_bias_is_the_oracle_bias(by_family, family):
    record = by_family[family]
    text = build_row(record, "derivation")["messages"][2]["content"]
    stated = [float(v) for v in _BIAS_LINE.findall(text)]
    assert stated == json.loads(record["oracle_weights"])["conv_b"]


def _json_block(text: str) -> str:
    return text.split("```json\n")[1].split("\n```")[0]


@pytest.mark.parametrize("family", ["line", "motif", "count", "color", "compose"])
def test_weights_json_is_laid_out_by_nesting(by_family, family):
    record = by_family[family]
    oracle = json.loads(record["oracle_weights"])
    block = _json_block(build_row(record, "json-only")["messages"][2]["content"])
    assert json.loads(block) == oracle
    assert list(json.loads(block)) == list(oracle)
    assert not re.search(r"-0(?![.\d])|\d\.0(?!\d)", block)
    for line in block.splitlines():
        assert len(re.findall(r"\[(?=\s*-?\d)", line)) <= 1
        assert not re.search(r"\]\s*,?\s*\[|\[\[|\]\]", line)
    assert max(len(line) - len(line.lstrip()) for line in block.splitlines()) // 2 >= 2


@pytest.mark.parametrize("family", ["line", "motif", "count", "color", "compose"])
def test_kernel_blocks_equal_the_oracle_in_json_order(by_family, family):
    record = by_family[family]
    oracle = json.loads(record["oracle_weights"])["conv_w"]
    text = build_row(record, "derivation")["messages"][2]["content"]
    blocks = parse_kernel_blocks(text)
    assert [(o, c) for o, c, _ in blocks] == list(itertools.product(range(len(oracle)), range(len(oracle[0]))))
    assert all(kernel == oracle[o][c] for o, c, kernel in blocks)
    assert text.index("conv_w[0][0]:") < text.index("```json")
    assert len(re.findall(r"^conv_w\[", text.split("```json")[0], re.MULTILINE)) == len(blocks)


def test_a_wrong_kernel_block_fails_loudly(by_family):
    record = by_family["color"]
    oracle = json.loads(record["oracle_weights"])
    text = build_derivation(TaskSpec.from_json(record["task"]), record["id"], oracle)
    verify_kernel_blocks(record["id"], text, oracle)
    oracle["conv_w"][0][0][1][1] += 1
    with pytest.raises(ValueError, match="differ from the oracle"):
        verify_kernel_blocks(record["id"], text, oracle)


def test_color_tensor_layout():
    weights = {"conv_w": [[[[1.0, -0.0], [0.5, 2.0]]], [[[0.0, 3.0], [-1.0, 8.5]]]], "conv_b": [0.0, 1.0]}
    assert format_weights(weights) == (
        "{\n"
        '  "conv_w": [\n    [\n      [\n        [1, 0],\n        [0.5, 2]\n      ]\n    ],\n'
        "    [\n      [\n        [0, 3],\n        [-1, 8.5]\n      ]\n    ]\n  ],\n"
        '  "conv_b": [0, 1]\n'
        "}"
    )


def test_text_mentions_the_task_numbers(by_family):
    record = by_family["count"]
    spec = TaskSpec.from_json(record["task"])
    text = build_row(record, "derivation")["messages"][2]["content"]
    assert f"{spec.params['n']} + 0.5 = {spec.params['n'] + 0.5}" in text
    assert f"= {spec.arch.conv_positions} positions" in text


def test_held_out_family_and_op_are_refused(by_family):
    motif = TaskSpec.from_json(by_family["motif"]["task"])
    compose = TaskSpec.from_json(by_family["compose"]["task"])
    weights = json.loads(by_family["motif"]["oracle_weights"])
    with pytest.raises(ValueError, match="held out"):
        build_derivation(replace(motif, family="dark_motif"), "x", weights)
    with pytest.raises(ValueError, match="held out"):
        build_derivation(replace(compose, params={**compose.params, "op": "xor"}), "x", weights)


def test_select_records_balances_families(by_family):
    records = [{"family": f, "id": f"{f}-{i}"} for f in ("a", "b") for i in range(5)]
    picked = select_records(records, per_family=2, limit=None, seed=0)
    assert sorted(r["family"] for r in picked) == ["a", "a", "b", "b"]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
