#!/usr/bin/env python
"""Weight-programming derivations: each family's SFT row scores reward 1.0 in both modes, a held-out family or op is
refused, and the bias the text states is the oracle's conv_b."""

import json
import re
from dataclasses import replace

import pytest

from scripts.environments.weight_programming.derivations import (
    build_derivation,
    build_row,
    select_records,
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
