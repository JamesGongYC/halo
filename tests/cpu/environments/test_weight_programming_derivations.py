#!/usr/bin/env python
"""Weight-programming derivations: each family's SFT row scores reward 1.0 in both modes, a held-out family or op is
refused, the filters built from the prompt's legend equal the oracle's, and a compose op is an OR of conjunctions."""

import hashlib
import itertools
import json
import re
import sys
from dataclasses import replace

import numpy as np
import pytest

from scripts.environments.weight_programming.derivations import (
    COLOR_STEPS,
    COMPOSE_STEPS,
    FILTER_STEPS,
    HELD_OUT_OPS,
    LINE_STEPS,
    OP_UNITS,
    SYMBOL_FAMILIES,
    SYMBOL_PAIRS,
    _line_row_lines,
    build_derivation,
    build_derived_weights,
    build_row,
    build_swapped_records,
    format_weights,
    main,
    parse_kernel_blocks,
    pick_symbols,
    read_training_split,
    reject_overlap,
    select_records,
    swap_and_not,
    verify_kernel_blocks,
)
from scripts.environments.weight_programming.splits import ARCH_VARIANTS, build_split
from scripts.environments.weight_programming.tasks import (
    COMPOSE_OPS,
    OP_TEXT,
    SYSTEM_PROMPT,
    Symbols,
    TaskSpec,
    build_eval_set,
    build_oracle_weights,
    build_prompt,
    compose_op_value,
    label_image,
    score_response,
)
from scripts.environments.weight_programming.tiny_cnn import validate_weights

_BIAS_LINE = re.compile(r"^Bias[^\n]*= (-?\d+)\.$", re.MULTILINE)
_ROW_LINE = re.compile(
    r'^Row (\d+) of (?:the pattern|pattern ([AB])) is "([^"]*)": [^\n]*?cells must be ([^\n]*?) and the kernel row is (\[[^\n]*\])\.$',
    re.MULTILINE,
)
_LINE_ROW = re.compile(
    r"^Row (\d+)(?: of pattern ([AB]))?: [^\n]*, so the kernel row is (\[[^\n]*\])\.$", re.MULTILINE
)
_BINDING = re.compile(r"'(.)' (?:=|for) (?:a dark pixel \()?([01])")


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


@pytest.mark.parametrize("family", ["line", "motif", "compose"])
def test_legend_filter_equals_the_oracle_filter(by_family, family):
    spec = TaskSpec.from_json(by_family[family]["task"])
    oracle, derived = build_oracle_weights(spec), build_derived_weights(spec)
    assert derived["conv_w"] == oracle["conv_w"]
    assert derived["conv_b"] == oracle["conv_b"]


def _compose_spec(op):
    record = next(r for r in build_split("train", count=200) if r["family"] == "compose")
    spec = TaskSpec.from_json(record["task"])
    return replace(spec, params={**spec.params, "op": op})


@pytest.mark.parametrize("op", sorted(OP_UNITS))
def test_every_compose_op_scores_on_its_four_cases(op):
    spec = _compose_spec(op)
    weights = validate_weights(build_derived_weights(spec), spec.arch)
    truth = {"and": lambda a, b: a and b, "or": lambda a, b: a or b, "and_not": lambda a, b: a and not b}[op]
    for fa, fb in itertools.product((0, 1), repeat=2):
        hidden = (weights["hid_w"] @ [fa, fb] + weights["hid_b"]).clip(min=0)
        logits = weights["out_w"] @ hidden + weights["out_b"]
        assert int(logits[1] > logits[0]) == int(truth(fa, fb)), (op, fa, fb)


def test_compose_ops_use_the_documented_hidden_rows():
    assert set(OP_UNITS) == set(COMPOSE_OPS) - set(HELD_OUT_OPS)
    expected = {
        "and": ([[1, 1], [0, 0]], [-1, 0], [1, 0]),
        "or": ([[1, 0], [0, 1]], [0, 0], [1, 1]),
        "and_not": ([[1, -1], [0, 0]], [0, 0], [1, 0]),
    }
    for op, (hid_w, hid_b, out_row) in expected.items():
        spec = _compose_spec(op)
        weights = build_derived_weights(spec)
        assert (weights["hid_w"], weights["hid_b"], weights["out_w"][1]) == (hid_w, hid_b, out_row), op
        assert weights["out_w"][0] == [0, 0] and weights["out_b"] == [0.5, 0]


def _compose_record(op):
    record = next(r for r in build_split("train", count=200) if r["family"] == "compose")
    task = json.loads(record["task"])
    return {**record, "task": json.dumps({**task, "params": {**task["params"], "op": op}})}


def _assistant(record, **kwargs):
    return build_row(record, "derivation", **kwargs)["messages"][2]["content"]


@pytest.mark.parametrize("op", sorted(OP_UNITS))
def test_truth_table_rows_write_the_named_weights_and_score_full_reward(op):
    record = _compose_record(op)
    named, table = _assistant(record), _assistant(record, compose_steps="truth-table")
    assert _json_block(table) == _json_block(named)
    assert score_response(TaskSpec.from_json(record["task"]), table)["reward"] == 1.0
    spec = TaskSpec.from_json(record["task"])
    assert build_derived_weights(spec, "truth-table") == build_derived_weights(spec)


def test_a_held_out_xor_truth_table_row_scores_full_reward():
    record = _compose_record("xor")
    row = build_row(record, "derivation", allow_held_out=True, compose_steps="truth-table")
    assistant = row["messages"][2]["content"]
    assert score_response(TaskSpec.from_json(record["task"]), assistant)["reward"] == 1.0
    weights = build_derived_weights(TaskSpec.from_json(record["task"]), "truth-table")
    assert (weights["hid_w"], weights["hid_b"], weights["out_w"][1]) == ([[-1, 1], [1, -1]], [0, 0], [1, 1])
    with pytest.raises(ValueError, match="held out"):
        build_row(record, "derivation", compose_steps="truth-table")


@pytest.mark.parametrize("op", sorted(COMPOSE_OPS))
def test_truth_table_lines_give_each_case_its_class(op):
    record = _compose_record(op)
    text = _assistant(record, allow_held_out=True, compose_steps="truth-table")
    assert f'The rule is "{OP_TEXT[op]}".' in text
    for fa, fb in itertools.product((0, 1), repeat=2):
        expected = int(compose_op_value(op, bool(fa), bool(fb)))
        assert re.search(rf"^\({fa}, {fb}\): [^\n]*, class {expected}\.$", text, re.MULTILINE), (op, fa, fb)
        assert f"fA={fa}, fB={fb}: " in text
        assert re.search(rf"^fA={fa}, fB={fb}: [^\n]*so class {expected}, as the table says\.$", text, re.MULTILINE)
    ones = ", ".join(f"({fa}, {fb})" for fa, fb in itertools.product((0, 1), repeat=2) if compose_op_value(op, fa, fb))
    assert f"Class-1 cases: {ones}." in text


def test_the_default_style_is_the_named_one(by_family):
    record = _compose_record("and")
    named = _assistant(record)
    assert named == _assistant(record, compose_steps="named")
    assert 'The rule is "A and B", one conjunction.' in named
    assert "Check all four cases:" in named
    assert "truth table" not in named and "as the table says" not in named
    assert COMPOSE_STEPS == ("named", "truth-table")
    with pytest.raises(ValueError, match="compose_steps"):
        _assistant(record, compose_steps="other")


def test_the_derivation_quotes_the_legend_and_never_names_a_held_out_idea(by_family):
    for family, record in by_family.items():
        text = build_row(record, "derivation")["messages"][2]["content"]
        assert ("Grids show '#' for 1 and '.' for 0." in text) == (family in ("line", "motif", "compose"))
        assert not re.search(r"xor|exactly one|dark|invert", text, re.IGNORECASE)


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
def test_kernel_blocks_equal_the_written_weights_in_json_order(by_family, family):
    record = by_family[family]
    oracle = build_derived_weights(TaskSpec.from_json(record["task"]))["conv_w"]
    text = build_row(record, "derivation")["messages"][2]["content"]
    blocks = parse_kernel_blocks(text)
    assert [(o, c) for o, c, _ in blocks] == list(itertools.product(range(len(oracle)), range(len(oracle[0]))))
    assert all(kernel == oracle[o][c] for o, c, kernel in blocks)
    assert text.index("conv_w[0][0]:") < text.index("```json")
    assert len(re.findall(r"^conv_w\[", text.split("```json")[0], re.MULTILINE)) == len(blocks)


def test_a_wrong_kernel_block_fails_loudly(by_family):
    record = by_family["color"]
    text, weights = build_derivation(TaskSpec.from_json(record["task"]), record["id"])
    verify_kernel_blocks(record["id"], text, weights)
    weights["conv_w"][0][0][1][1] += 1
    with pytest.raises(ValueError, match="differ from the weights"):
        verify_kernel_blocks(record["id"], text, weights)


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
    with pytest.raises(ValueError, match="held out"):
        build_derivation(replace(motif, family="dark_motif"), "x")
    with pytest.raises(ValueError, match="held out"):
        build_derivation(replace(compose, params={**compose.params, "op": "xor"}), "x")


def test_select_records_balances_families():
    records = [{"family": f, "id": f"{f}-{i}"} for f in ("a", "b") for i in range(5)]
    picked = select_records(records, per_family=2, limit=None, seed=0)
    assert sorted(r["family"] for r in picked) == ["a", "a", "b", "b"]


def test_overlap_with_another_split_is_refused():
    rows = [{"id": "r1", "messages": [{}, {"content": "p1"}, {}]}]
    reject_overlap(rows, {"p2"})
    with pytest.raises(ValueError, match="another split"):
        reject_overlap(rows, {"p1"})


def test_json_only_refuses_a_held_out_family(by_family):
    record = by_family["motif"]
    record = {**record, "task": json.dumps({**json.loads(record["task"]), "family": "dark_motif"})}
    with pytest.raises(ValueError, match="held out"):
        build_row(record, "json-only")


def _train_records():
    return build_split("train", count=400)


def _and_not_record():
    return next(
        r for r in _train_records() if r["family"] == "compose" and json.loads(r["task"])["params"]["op"] == "and_not"
    )


def test_the_new_op_is_worded_and_valued_as_b_and_not_a():
    assert OP_TEXT["b_and_not_a"] == "B appears and A does not"
    assert "b_and_not_a" not in COMPOSE_OPS
    values = {
        (a, b): compose_op_value("b_and_not_a", bool(a), bool(b)) for a, b in itertools.product((0, 1), repeat=2)
    }
    assert values == {(0, 0): False, (0, 1): True, (1, 0): False, (1, 1): False}


def test_a_swapped_row_is_the_same_task_with_a_and_b_renamed():
    record = _and_not_record()
    swapped = swap_and_not(record, 1.0)
    old, new = TaskSpec.from_json(record["task"]), TaskSpec.from_json(swapped["task"])
    assert (new.params["a"], new.params["b"], new.params["op"]) == (old.params["b"], old.params["a"], "b_and_not_a")
    assert new.arch == old.arch and (new.family, new.axis) == (old.family, old.axis)
    assert "B appears and A does not" in swapped["prompt"] and "B appears and A does not" not in record["prompt"]
    assert swapped["prompt"] != record["prompt"]
    assert (swapped["id"], swapped["family"], swapped["axis"]) == (record["id"], record["family"], record["axis"])
    row = build_row(swapped, "derivation", compose_steps="truth-table")
    assert row["messages"][1]["content"] == swapped["prompt"]
    assistant = row["messages"][2]["content"]
    assert score_response(new, assistant)["reward"] == 1.0
    weights = build_derived_weights(new, "truth-table")
    assert (weights["hid_w"], weights["hid_b"]) == ([[-1, 1], [0, 0]], [0, 0])
    assert re.search(r"^\(0, 1\): B appears and A does not; the rule holds, class 1\.$", assistant, re.MULTILINE)
    assert (
        score_response(new, f"```json\n{format_weights(json.loads(swapped['oracle_weights']))}\n```")["reward"] == 1.0
    )


def test_a_swapped_spec_has_balanced_correctly_labelled_hidden_images():
    new = TaskSpec.from_json(swap_and_not(_and_not_record(), 1.0)["task"])
    images, labels = build_eval_set(new, 64)
    assert labels.sum() == 32
    assert all(label_image(new, image) == label for image, label in zip(images, labels, strict=True))


def test_the_swap_draw_is_per_id_stable_and_touches_only_and_not_records():
    records = _train_records()
    first = build_swapped_records(records, 0.5, "truth-table")
    assert first == build_swapped_records(records, 0.5, "truth-table")
    changed = [a["id"] for a, b in zip(records, first, strict=True) if a != b]
    and_not = [r["id"] for r in records if json.loads(r["task"]).get("params", {}).get("op") == "and_not"]
    assert changed and set(changed) < set(and_not)
    assert 0.2 < len(changed) / len(and_not) < 0.8
    assert build_swapped_records(records, 0.0, "named") == records
    assert build_swapped_records(records, 0.0, "truth-table") == records


def test_swapping_with_the_named_style_is_refused():
    with pytest.raises(ValueError, match="truth-table"):
        build_swapped_records(_train_records(), 0.5, "named")


def _bindings(text: str) -> dict[str, str]:
    return dict(_BINDING.findall(text))


@pytest.fixture(scope="module")
def train_records() -> list[dict]:
    return build_split("train", count=150)


@pytest.mark.parametrize("family", SYMBOL_FAMILIES)
@pytest.mark.parametrize("symbols", [Symbols("*", "_"), Symbols("1", "0", off_first=True), Symbols("X", ".")])
def test_an_augmented_row_redraws_the_prompt_and_keeps_the_weights(by_family, family, symbols):
    record = by_family[family]
    plain = build_row(record, "derivation")["messages"]
    row = build_row(record, "derivation", symbols=symbols)["messages"]
    spec = TaskSpec.from_json(record["task"])
    assert row[1]["content"] == build_prompt(spec, symbols) != plain[1]["content"]
    assert symbols.legend() in row[1]["content"]
    assert score_response(spec, row[2]["content"])["reward"] == 1.0
    assert _json_block(row[2]["content"]) == _json_block(plain[2]["content"])
    if family in ("motif", "compose"):
        assert f"so '{symbols.on}' = 1 and '{symbols.off}' = 0." in row[2]["content"]
        assert f"The pattern is given as '{symbols.on}' on, '{symbols.off}' off." in row[2]["content"]


@pytest.mark.parametrize("family", SYMBOL_FAMILIES)
def test_an_augmented_derivation_names_no_symbol_the_prompt_does_not_use(by_family, family):
    symbols = Symbols("*", "_", off_first=True)
    answer = build_row(by_family[family], "derivation", symbols=symbols)["messages"][2]["content"]
    reasoning = answer.split("```json")[0]
    assert "#" not in reasoning and "'.'" not in reasoning
    assert _bindings(reasoning) in ({}, {"*": "1", "_": "0"})


def test_every_row_binds_its_symbols_as_its_legend_says_and_never_the_held_out_binding(train_records):
    drawn = 0
    for record in train_records:
        symbols = pick_symbols(record, 0.5)
        drawn += symbols is not None
        row = build_row(record, "derivation", symbols=symbols)["messages"]
        prompt_binding = _bindings(row[1]["content"].split("Network:")[0])
        assert prompt_binding.get("#") != "0" and prompt_binding.get(".") != "1", record["id"]
        assert _bindings(row[2]["content"].split("```json")[0]).items() <= prompt_binding.items(), record["id"]
    assert drawn >= 20


def test_no_symbol_pair_is_the_held_out_binding():
    assert len(set(SYMBOL_PAIRS)) == len(SYMBOL_PAIRS)
    assert all(on != "." and off != "#" and on != off for on, off in SYMBOL_PAIRS)


def test_symbol_picks_depend_on_the_row_id_only(train_records):
    picks = {r["id"]: pick_symbols(r, 0.5) for r in train_records}
    assert picks == {r["id"]: pick_symbols(r, 0.5) for r in reversed(train_records)}
    kept = train_records[::3]
    assert {r["id"]: pick_symbols(r, 0.5) for r in kept} == {r["id"]: picks[r["id"]] for r in kept}
    symbol_rows = [r for r in train_records if r["family"] in SYMBOL_FAMILIES]
    share = sum(picks[r["id"]] is not None for r in symbol_rows) / len(symbol_rows)
    assert 0.35 < share < 0.65
    drawn = [picks[r["id"]] for r in symbol_rows if picks[r["id"]] is not None]
    assert {s.off_first for s in drawn} == {False, True}
    assert len({(s.on, s.off) for s in drawn}) > 3


def test_only_the_fraction_and_the_family_decide_whether_a_row_is_redrawn(train_records):
    for record in train_records:
        assert pick_symbols(record, 0.0) is None
        assert (pick_symbols(record, 1.0) is not None) == (record["family"] in SYMBOL_FAMILIES)
    assert {r["family"] for r in train_records} >= {"color", *SYMBOL_FAMILIES}


def test_a_zero_fraction_row_is_the_plain_row(by_family):
    for record in by_family.values():
        for mode in ("derivation", "json-only"):
            assert build_row(record, mode, symbols=pick_symbols(record, 0.0)) == build_row(record, mode)


def test_the_held_out_family_still_derives_through_its_own_legend():
    record = next(r for r in build_split("test-ood", count=60) if r["family"] == "dark_motif")
    row = build_row(record, "derivation", allow_held_out=True)["messages"]
    assert "so '#' = 0 and '.' = 1." in row[2]["content"]
    assert score_response(TaskSpec.from_json(record["task"]), row[2]["content"])["reward"] == 1.0


def _row_lines(text: str) -> dict[str, list[tuple[str, list[int], list[float]]]]:
    """The row lines of a derivation as ``{pattern: [(drawn row, cells, kernel row)]}``, '' for a lone pattern."""
    found: dict[str, list] = {}
    for _, name, drawn, cells, kernel in _ROW_LINE.findall(text):
        found.setdefault(name, []).append((drawn, [int(c) for c in cells.split(", ")], json.loads(kernel)))
    return found


@pytest.mark.parametrize("family", ["motif", "compose"])
@pytest.mark.parametrize("symbols", [None, Symbols("*", "_"), Symbols("1", "0", off_first=True), Symbols("X", ".")])
def test_row_lines_write_the_kernel_rows_of_the_weights(by_family, family, symbols):
    record = by_family[family]
    spec = TaskSpec.from_json(record["task"])
    text, weights = build_derivation(spec, record["id"], filter_steps="rows", symbols=symbols)
    prompt = build_prompt(spec, symbols)
    shown = symbols or Symbols()
    found = _row_lines(text)
    kernels = (
        {"A": weights["conv_w"][0][0], "B": weights["conv_w"][1][0]}
        if family == "compose"
        else {"": weights["conv_w"][0][0]}
    )
    assert found
    for name, rows in found.items():
        assert [row[2] for row in rows] == kernels[name][:3]
        for drawn, cells, _ in rows:
            assert drawn in prompt
            assert set(drawn) <= {shown.on, shown.off}
            assert cells == [int(char == shown.on) for char in drawn]
    assert "Must-be-1 cells:" not in text


@pytest.mark.parametrize("k", [4, 5])
def test_a_large_kernel_pads_its_row_lines_with_zeros_and_says_so(by_family, k):
    spec = TaskSpec.from_json(by_family["motif"]["task"])
    spec = replace(spec, arch=replace(spec.arch, kernel=k))
    text, weights = build_derivation(spec, "x", filter_steps="rows")
    rows = _row_lines(text)[""]
    kernel = weights["conv_w"][0][0]
    assert len(rows) == 3
    assert [row[2] for row in rows] == kernel[:3]
    assert all(len(row[2]) == k and not any(row[2][3:]) for row in rows)
    assert all(len(row) == k and not any(row) for row in kernel[3:])
    assert f"{'row 3 is' if k == 4 else f'rows 3 to {k - 1} are'} below it, all-zero kernel rows" in text


def test_the_dark_legend_inverts_the_row_lines_and_still_scores_full_reward():
    record = next(r for r in build_split("test-ood", count=60) if r["family"] == "dark_motif")
    spec = TaskSpec.from_json(record["task"])
    row = build_row(record, "derivation", allow_held_out=True, filter_steps="rows")["messages"][2]["content"]
    assert score_response(spec, row)["reward"] == 1.0
    lines = _row_lines(row)[""]
    assert "so '#' = 0 and '.' = 1." in row
    for drawn, cells, kernel in lines:
        assert cells == [int(char == ".") for char in drawn]
        assert kernel[: len(cells)] == [2.0 if cell else -2.0 for cell in cells]
    assert [r[2] for r in lines] == build_derived_weights(spec)["conv_w"][0][0][:3]


def test_row_steps_change_only_the_filter_lines_of_a_motif_and_a_default_is_cells(by_family):
    assert FILTER_STEPS[0] == "cells"
    for family in ("motif", "compose", "line", "count", "color"):
        record = by_family[family]
        cells = build_row(record, "derivation")
        assert cells == build_row(record, "derivation", filter_steps="cells")
        rows = build_row(record, "derivation", filter_steps="rows")
        if family in ("line", "count", "color"):
            assert rows == cells
        else:
            assert rows != cells
            assert _json_block(rows["messages"][2]["content"]) == _json_block(cells["messages"][2]["content"])


def test_an_unknown_filter_steps_is_refused(by_family):
    record = by_family["motif"]
    with pytest.raises(ValueError, match="filter_steps"):
        build_row(record, "derivation", filter_steps="columns")


def _color_record(a: str, b: str) -> dict:
    record = next(r for r in build_split("train", count=60) if r["family"] == "color")
    spec = TaskSpec.from_json(record["task"])
    return {**record, "task": replace(spec, params={**spec.params, "a": a, "b": b}).to_json()}


@pytest.mark.parametrize(("a", "b", "third", "channel"), [("red", "green", "blue", 2), ("blue", "red", "green", 1)])
def test_the_unused_colour_step_names_the_third_channel(a, b, third, channel):
    record = _color_record(a, b)
    line = f"The third colour, {third}, is channel {channel}. Neither count reads it, so every weight on channel {channel} is 0."
    spec = TaskSpec.from_json(record["task"])
    assert (spec.params["a"], spec.params["b"]) == (a, b)
    unused = build_row(record, "derivation", color_steps="unused")["messages"][2]["content"]
    plain = build_row(record, "derivation")["messages"][2]["content"]
    assert unused.count(line) == 1
    assert unused.replace(line + "\n", "") == plain
    assert unused.index("Input channels are") < unused.index(line) < unused.index("Output channel 0:")
    assert "The third colour" not in plain


def _blocks_by_header(answer: str) -> dict[tuple[int, int], tuple[str, list]]:
    headers = re.findall(r"^conv_w\[(\d+)\]\[(\d+)\]:[^\n]*\(([^)]*)\):$", answer, flags=re.M)
    kernels = {(o, c): k for o, c, k in parse_kernel_blocks(answer)}
    return {(int(o), int(c)): (role, kernels[(int(o), int(c))]) for o, c, role in headers}


def test_the_roles_colour_step_names_each_blocks_role_in_its_header():
    record = _color_record("red", "green")
    answer = build_row(record, "derivation", color_steps="roles")["messages"][2]["content"]
    blocks = _blocks_by_header(answer)
    assert len(blocks) == 6
    expected = {0: "red, counted as a", 1: "green, counted as b", 2: "blue, not counted, all 0"}
    assert {(o, c): role for (o, c), (role, _) in blocks.items()} == {
        (o, c): expected[c] for o in (0, 1) for c in range(3)
    }
    for o in (0, 1):
        assert all(v == 0 for row in blocks[(o, 2)][1] for v in row)
        assert any(v != 0 for row in blocks[(o, 0)][1] for v in row)
    unused = build_row(record, "derivation", color_steps="unused")["messages"][2]["content"]
    assert (
        answer.replace(", counted as a)", ")").replace(", counted as b)", ")").replace(", not counted, all 0)", ")")
        == unused
    )


def test_the_unused_colour_step_leaves_block_headers_without_a_role():
    answer = build_row(_color_record("red", "green"), "derivation", color_steps="unused")["messages"][2]["content"]
    assert "input channel 2 (blue):" in answer
    assert "counted" not in answer.split("Weights as they appear in the JSON:")[1]


def test_an_unknown_color_steps_is_refused(by_family):
    assert COLOR_STEPS[0] == "plain"
    with pytest.raises(ValueError, match="color_steps"):
        build_row(by_family["color"], "derivation", color_steps="all")


ORIENTATIONS = ("vertical", "horizontal", "diagonal", "antidiagonal")


def _line_spec(orientation: str, length: int, k: int) -> TaskSpec:
    spec = TaskSpec.from_json(by_family_line_task())
    primitive = {"kind": "line", "orientation": orientation, "length": length}
    return replace(spec, params=primitive, arch=replace(spec.arch, kernel=k, size=4 * k + 4), axis="test-ood")


def by_family_line_task() -> str:
    return next(r for r in build_split("train", count=60) if r["family"] == "line")["task"]


def _line_kernel_rows(text: str) -> dict[str, list[list[float]]]:
    found: dict[str, list] = {}
    for _, name, kernel in _LINE_ROW.findall(text):
        found.setdefault(name, []).append(json.loads(kernel))
    return found


@pytest.mark.parametrize("k", [3, 4, 5])
@pytest.mark.parametrize("orientation", ORIENTATIONS)
def test_line_row_lines_write_the_kernel_the_weights_carry_for_every_length(orientation, k):
    for length in range(3, k + 1):
        spec = _line_spec(orientation, length, k)
        text, weights = build_derivation(spec, "x", True, line_steps="rows")
        assert _line_kernel_rows(text) == {"": weights["conv_w"][0][0]}
        assert len(weights["conv_w"][0][0]) == k
        assert score_response(spec, f"{text}\n\n```json\n{format_weights(weights)}\n```")["reward"] == 1.0


def test_a_compose_line_names_its_rows_by_pattern():
    record = next(r for r in build_split("train", count=150) if r["family"] == "compose")
    spec = TaskSpec.from_json(record["task"])
    a, b = (
        {"kind": "line", "orientation": "antidiagonal", "length": 3},
        {"kind": "line", "orientation": "vertical", "length": 3},
    )
    spec = replace(spec, params={**spec.params, "a": a, "b": b})
    text, weights = build_derivation(spec, record["id"], True, line_steps="rows")
    assert _line_kernel_rows(text) == {"A": weights["conv_w"][0][0], "B": weights["conv_w"][1][0]}


def test_the_run_length_and_the_window_are_named_apart():
    text, _ = build_derivation(_line_spec("antidiagonal", 4, 5), "x", True, line_steps="rows")
    assert "A antidiagonal run of 4 lit pixels in a 5x5 window: the run has 4 cells" in text
    assert "(i, 4-1-i) = (i, 3-i) for i = 0 to 3: (0, 3), (1, 2), (2, 1), (3, 0)." in text
    assert "4-i" not in text
    vertical, _ = build_derivation(_line_spec("vertical", 4, 5), "x", True, line_steps="rows")
    assert "the window is 5x5, so its middle column is 5 // 2 = 2; the run has 4 cells" in vertical


def test_a_wrong_line_row_fails_loudly():
    spec = _line_spec("diagonal", 3, 4)
    kernel = build_derived_weights(spec)["conv_w"][0][0]
    must_one = np.array(kernel) > 0
    with pytest.raises(ValueError, match="reads as kernel row"):
        _line_row_lines(4, None, np.array(kernel) * 0, must_one)


def test_line_rows_change_only_a_lines_filter_text_and_the_default_is_the_rule():
    assert LINE_STEPS[0] == "rule"
    records = build_split("train", count=150)
    for family in ("line", "motif", "count", "color", "compose"):
        record = next(r for r in records if r["family"] == family)
        rule = build_row(record, "derivation", compose_steps="truth-table")
        assert rule == build_row(record, "derivation", compose_steps="truth-table", line_steps="rule")
        rows = build_row(record, "derivation", compose_steps="truth-table", line_steps="rows")
        a, b = rule["messages"][2]["content"], rows["messages"][2]["content"]
        assert _json_block(a) == _json_block(b)
        if family in ("motif", "count", "color"):
            assert rows == rule
        else:
            assert rows != rule
            assert b.count("Row ") > 0 and a.count("Row ") == 0
    for filter_steps in FILTER_STEPS:
        motif = next(r for r in records if r["family"] == "motif")
        assert build_row(motif, "derivation", filter_steps=filter_steps) == build_row(
            motif, "derivation", filter_steps=filter_steps, line_steps="rows"
        )


def test_the_default_rows_are_the_rows_the_code_wrote_before_the_flag(train_records):
    rows = [
        build_row(record, "derivation", compose_steps=compose_steps, filter_steps=filter_steps)
        for record in train_records[:40]
        for compose_steps in COMPOSE_STEPS
        for filter_steps in FILTER_STEPS
    ]
    assert hashlib.sha256(json.dumps(rows, sort_keys=True).encode()).hexdigest() == (
        "cf6e7da91a218d85afebaff6a8075537784200e7b9d5921d711344cd87807e6c"
    )
    line = _line_spec("antidiagonal", 3, 3)
    text, _ = build_derivation(line, "x", True)
    assert "covers window cells (0, 2), (1, 1), (2, 0) (cells (i, 2-i) for i = 0 to 2)." in text


def test_an_unknown_line_steps_is_refused(by_family):
    with pytest.raises(ValueError, match="line_steps"):
        build_row(by_family["line"], "derivation", line_steps="cells")


@pytest.mark.parametrize("op", ["nor", "xnor"])
def test_the_fresh_ood_rules_are_held_out_of_derivations(op):
    with pytest.raises(ValueError, match="held out"):
        build_row(_compose_record(op), "derivation", compose_steps="truth-table")


@pytest.fixture(scope="module")
def train_arch_records() -> dict[str, list[dict]]:
    records = build_split("train-arch", count=150)
    return {axis: [r for r in records if r["axis"] == axis] for axis in ARCH_VARIANTS["train-arch"]}


_SPARE_PARTS = {
    "line-avg-pool": ["no part of it is spare", "Average pool divides the sum over the 100 positions by 100"],
    "motif-wide": [
        "conv channel 1 and hidden unit 2 are spare",
        "Spare conv channel 1: every weight in conv_w[1] and the bias conv_b[1] is 0",
        "Unit 2 is spare: hid_w row [0, 0], hid_b 0, and its out_w column is 0.",
    ],
    "count-hidden": [
        "hidden unit 2 is spare",
        "Hidden layer: unit 1 copies f: hid_w row [1], hid_b 0",
        "Unit 2 is spare: hid_w row [0], hid_b 0",
    ],
    "color-3-class": ["3 logits", "Class 1 logit = 0 (out_w row 1 = [0, 0]", "On a tie both are -0.5"],
}


@pytest.mark.parametrize("axis", ARCH_VARIANTS["train-arch"])
def test_a_train_arch_row_scores_full_reward_and_names_what_the_network_changes(train_arch_records, axis):
    assert train_arch_records[axis]
    for record in train_arch_records[axis]:
        text = build_row(record, "derivation", compose_steps="truth-table")["messages"][2]["content"]
        assert text.startswith("Network: the prompt gives ")
        for part in _SPARE_PARTS.get(axis, []):
            assert part in text
        if axis == "compose-spare-hidden" and json.loads(record["task"])["params"]["op"] in ("and", "and_not"):
            assert "hidden unit 2 and hidden unit 3 are spare" in text
            assert text.count("is unused: hid_w row [0, 0], hid_b 0.") == 2


def test_the_spare_conv_block_of_a_wide_network_is_written_all_zero_and_labelled(train_arch_records):
    record = train_arch_records["motif-wide"][0]
    row = build_row(record, "derivation")
    text = row["messages"][2]["content"]
    blocks = parse_kernel_blocks(text)
    assert [(o, c) for o, c, _ in blocks] == [(0, 0), (1, 0)]
    assert not np.any(blocks[1][2]) and np.any(blocks[0][2])
    assert "conv_w[1][0]: output channel 1 (spare, all 0), input channel 0:" in text
    assert "(pattern" not in text


def test_an_average_pool_scales_the_readout_by_the_position_count(train_arch_records):
    record = train_arch_records["line-avg-pool"][0]
    _, weights = build_derivation(TaskSpec.from_json(record["task"]), record["id"])
    assert weights["out_w"] == [[0.0], [100.0]]
    assert "Readout: multiply the readout weight by 100, so out_w row 1 = [100]" in _assistant(record)


def test_standard_networks_carry_no_network_section(by_family, train_records):
    for record in [*by_family.values(), *train_records]:
        assert "Network:" not in _assistant(record)


@pytest.mark.parametrize("split", ["val-arch", "fresh-arch", "fresh-arch-2"])
def test_the_network_section_derives_every_other_changed_network_too(split):
    for record in build_split(split, count=40):
        build_row(record, "derivation", True, compose_steps="truth-table")


@pytest.mark.parametrize(
    "split", ["val", "test-id", "test-ood", "fresh-ood", "fresh-arch", "val-arch", "fresh-arch-2"]
)
def test_no_split_but_the_training_ones_gives_rows(split, tmp_path, monkeypatch):
    with pytest.raises(ValueError, match="cannot give SFT rows"):
        read_training_split(tmp_path, split)
    argv = ["derivations", "--splits", str(tmp_path), "--out", str(tmp_path / "x.jsonl"), "--split", split]
    monkeypatch.setattr(sys, "argv", argv)
    with pytest.raises(SystemExit):
        main()
    assert not (tmp_path / "x.jsonl").exists()


def test_the_cli_writes_train_arch_rows_and_checks_them_against_the_other_splits(tmp_path, monkeypatch):
    records = build_split("train-arch", count=12)
    (tmp_path / "train-arch.jsonl").write_text("".join(json.dumps(r) + "\n" for r in records))
    (tmp_path / "train.jsonl").write_text(json.dumps(build_split("train", count=1)[0]) + "\n")
    out = tmp_path / "rows.jsonl"
    argv = ["derivations", "--splits", str(tmp_path), "--out", str(out), "--split", "train-arch"]
    monkeypatch.setattr(sys, "argv", argv)
    main()
    rows = [json.loads(line) for line in out.read_text().splitlines()]
    assert sorted(r["id"] for r in rows) == sorted(r["id"] for r in records)
    assert all(r["messages"][2]["content"].startswith("Network:") for r in rows)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))


def _color_count_record(colour: str) -> dict:
    record = next(r for r in build_split("train-color-count", count=20) if r["family"] == "color_count")
    spec = TaskSpec.from_json(record["task"])
    return {**record, "task": replace(spec, params={**spec.params, "c": colour}).to_json()}


@pytest.mark.parametrize("colour", ["red", "green", "blue"])
def test_a_colour_count_row_names_and_zeroes_every_uncounted_channel(colour):
    answer = build_row(_color_count_record(colour), "derivation", color_steps="roles")["messages"][2]["content"]
    blocks = _blocks_by_header(answer)
    assert {c: role for (_, c), (role, _) in blocks.items()} == {
        c: f"{name}, counted" if name == colour else f"{name}, not counted, all 0"
        for c, name in enumerate(("red", "green", "blue"))
    }
    for (_, c), (_, kernel) in blocks.items():
        assert any(v != 0 for row in kernel for v in row) == (c == ("red", "green", "blue").index(colour))
    plain = build_row(_color_count_record(colour), "derivation")["messages"][2]["content"]
    assert "counted" not in plain.split("Weights as they appear in the JSON:")[1]
    assert "The other colours" not in plain and "The other colours" in answer


def test_colour_count_rows_come_from_their_training_split(tmp_path):
    records = build_split("train-color-count", count=3)
    (tmp_path / "train-color-count.jsonl").write_text("".join(json.dumps(r) + "\n" for r in records))
    assert read_training_split(tmp_path, "train-color-count") == records
