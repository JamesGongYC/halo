#!/usr/bin/env python
"""Weight-programming tasks: every oracle network solves its task exactly, near-miss and constant networks score
near chance, malformed answers score zero, and the frozen splits stay disjoint and reproducible."""

import hashlib
import json
from dataclasses import replace

import numpy as np
import pytest

from scripts.environments.weight_programming.splits import (
    ARCH_VARIANTS,
    BASE_SPLITS,
    FRESH_ARCH_AXES,
    FRESH_AXES,
    FRESH_CHECK_AXES,
    FRESH_OPS,
    FRESH_TEMPLATE,
    MANIFEST_PATH,
    OOD_AXES,
    SPLITS,
    VAL_COLOR_PAIRS,
    build_split,
    find_leaks,
    network_split,
    sample_task,
    write_splits,
)
from scripts.environments.weight_programming.tasks import (
    COLORS,
    FAMILIES,
    OP_TEXT,
    Symbols,
    TaskSpec,
    build_eval_set,
    build_legend,
    build_oracle_weights,
    build_prompt,
    compose_op_value,
    implies,
    label_image,
    score_response,
)
from scripts.environments.weight_programming.tiny_cnn import (
    MAX_ABS_WEIGHT,
    WeightFormatError,
    find_weights_json,
    forward,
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


# sha256 over the prompts of one train spec per family (dark_motif from test-ood) in all four templates,
# taken before ``Symbols`` existed.
_PRE_SYMBOLS_PROMPT_DIGEST = "9e703791ce366e1c808178deaaf9a9b85bd9e838965539df5d5e14dec09336d9"
_PRE_SYMBOLS_FAMILIES = ("line", "motif", "count", "color", "compose", "dark_motif")


def _first_spec(family: str, split: str = "train", **fields) -> TaskSpec:
    spec = next(s for s in _tasks(split, 400, seed=3) if s.family == family and s.n_examples)
    return replace(spec, **fields)


def _stencil_and_grid_rows(prompt: str, spec: TaskSpec) -> list[str]:
    return [line for line in prompt.splitlines() if " " not in line and len(line) in (3, spec.arch.size)]


def test_the_default_prompt_of_every_family_and_template_is_byte_identical_to_the_one_before_symbols():
    digest = hashlib.sha256()
    for family in _PRE_SYMBOLS_FAMILIES:
        base = _first_spec(family, "test-ood" if family == "dark_motif" else "train")
        for template in range(4):
            digest.update(build_prompt(replace(base, template=template)).encode())
    assert digest.hexdigest() == _PRE_SYMBOLS_PROMPT_DIGEST


@pytest.mark.parametrize("family", ["line", "motif", "count", "compose"])
def test_the_default_symbols_draw_the_standard_prompt(family):
    spec = _first_spec(family)
    assert build_prompt(spec, Symbols()) == build_prompt(spec)
    assert "Grids show '#' for 1 and '.' for 0." in build_prompt(spec)


@pytest.mark.parametrize(
    ("template", "wording"),
    [
        (0, "appears anywhere in the image exactly ('#' on, '.' off), else 0."),
        (1, "It counts only where every '#' pixel is on and every '.' pixel is off."),
        (2, "(# = on, . = off). Label 0"),
        (3, "(lit where '#', dark where '.'); otherwise say no."),
    ],
)
def test_the_motif_templates_keep_their_standard_wording(template, wording):
    assert wording in build_prompt(_first_spec("motif", template=template))


@pytest.mark.parametrize("off_first", [False, True])
@pytest.mark.parametrize("symbols", [("*", "_"), ("1", "0"), ("@", "-")])
@pytest.mark.parametrize("family", ["line", "motif", "count", "compose"])
@pytest.mark.parametrize("template", range(4))
def test_a_redrawn_prompt_shows_only_the_chosen_symbols(family, template, symbols, off_first):
    spec = _first_spec(family, template=template)
    chosen = Symbols(*symbols, off_first=off_first)
    plain, prompt = build_prompt(spec), build_prompt(spec, chosen)
    cells = _stencil_and_grid_rows(prompt, spec)
    assert len(cells) == len(_stencil_and_grid_rows(plain, spec)) > 0
    assert set("".join(cells)) <= set(symbols)
    assert "#" not in prompt and chosen.legend() in prompt
    assert chosen.legend() == build_legend(spec, chosen)
    undo = str.maketrans({chosen.on: "#", chosen.off: "."})
    assert [row.translate(undo) for row in cells] == _stencil_and_grid_rows(plain, spec)
    if off_first:
        assert prompt.index(f"'{chosen.off}' for 0") < prompt.index(f"'{chosen.on}' for 1")


@pytest.mark.parametrize("family", ["color", "dark_motif"])
def test_symbols_are_refused_for_color_and_dark_motif(family):
    spec = _first_spec(family, "test-ood" if family == "dark_motif" else "train")
    with pytest.raises(ValueError, match=family):
        build_prompt(spec, Symbols("1", "0"))
    with pytest.raises(ValueError, match=family):
        build_legend(spec, Symbols())


@pytest.mark.parametrize("on_off", [("#", "#"), ("ab", "."), ("'", "."), (" ", "."), ("|", ".")])
def test_symbols_must_be_two_distinct_visible_characters(on_off):
    with pytest.raises(ValueError):
        Symbols(*on_off)


@pytest.mark.parametrize("op", sorted(OP_TEXT))
def test_every_compose_rule_s_oracle_readout_follows_its_truth_table(op):
    spec = replace(_first_spec("compose"), params={**_first_spec("compose").params, "op": op})
    weights = build_oracle_weights(spec)
    hid_w, hid_b = np.array(weights["hid_w"]), np.array(weights["hid_b"])
    out_w, out_b = np.array(weights["out_w"]), np.array(weights["out_b"])
    for fa in (0, 1):
        for fb in (0, 1):
            logits = out_w @ np.maximum(hid_w @ np.array([fa, fb]) + hid_b, 0.0) + out_b
            assert int(logits[1] > logits[0]) == int(compose_op_value(op, bool(fa), bool(fb))), (op, fa, fb)


def test_fresh_ood_draws_only_its_new_axes():
    records = build_split("fresh-ood", count=120)
    specs = [TaskSpec.from_json(r["task"]) for r in records]
    assert {s.axis for s in specs} == set(FRESH_AXES)
    for spec in specs:
        assert (spec.template == FRESH_TEMPLATE) == (spec.axis == "fresh-wording")
        assert (spec.params.get("op") in FRESH_OPS) == (spec.axis in FRESH_OPS)
        if spec.axis in FRESH_OPS:
            assert spec.params["op"] == spec.axis
        if spec.axis == "kernel-7":
            assert (spec.family, spec.arch.size, spec.arch.kernel) == ("line", 20, 7)
            assert spec.params["length"] in (6, 7)
        if spec.axis == "count-20":
            assert (spec.family, spec.arch.size) == ("count", 20) and 41 <= spec.params["n"] <= 80


@pytest.mark.parametrize("split", [s for s in SPLITS if s != "fresh-ood"])
def test_no_other_split_draws_a_fresh_rule_wording_or_scale(split):
    for spec in _tasks(split, 400, seed=4):
        assert spec.template != FRESH_TEMPLATE
        assert spec.params.get("op") not in FRESH_OPS
        assert (spec.arch.size, spec.arch.kernel) != (20, 7)
        assert spec.arch.size != 20


@pytest.mark.parametrize("change", [{"template": FRESH_TEMPLATE}, {"op": "nor"}])
def test_find_leaks_reports_a_fresh_rule_or_wording_outside_fresh_ood(change):
    record = next(r for r in build_split("train", count=40) if r["family"] == "compose")
    spec = TaskSpec.from_json(record["task"])
    spec = replace(spec, params={**spec.params, "op": change["op"]}) if "op" in change else replace(spec, **change)
    leaked = {**record, "task": spec.to_json(), "prompt": build_prompt(spec)}
    assert any("held out for fresh-ood" in leak for leak in find_leaks({"train": [leaked]}))


def test_fresh_arch_keeps_train_tasks_and_changes_only_the_network():
    specs = [TaskSpec.from_json(r["task"]) for r in build_split("fresh-arch", count=60)]
    assert {s.axis for s in specs} == set(FRESH_ARCH_AXES)
    for spec in specs:
        arch = spec.arch
        assert (arch.size, arch.kernel, arch.in_channels) == (12, 3, 1)
        assert spec.template in (0, 1, 2)
        if spec.axis == "motif-avg-pool":
            assert spec.family == "motif" and (arch.pool, arch.channels, arch.hidden, arch.classes) == ("avg", 1, 0, 2)
        if spec.axis == "line-wide":
            assert spec.family == "line" and (arch.pool, arch.channels, arch.hidden, arch.classes) == ("max", 2, 2, 2)
            assert spec.params["length"] == 3
        if spec.axis == "count-3-class":
            assert spec.family == "count3" and (arch.pool, arch.classes) == ("avg", 3)
            assert 3 <= spec.params["n1"] < spec.params["n2"] - 2 <= spec.params["n1"] + 6


@pytest.mark.parametrize("split", sorted(SPLITS))
def test_every_split_draws_only_its_own_networks(split):
    allowed = "standard" if split in BASE_SPLITS else split
    for spec in _tasks(split, 300, seed=5):
        assert network_split(spec) == allowed, (split, spec.family, spec.arch)


@pytest.mark.parametrize("split", sorted(ARCH_VARIANTS))
def test_each_network_change_split_draws_every_axis_with_its_change(split):
    specs = [TaskSpec.from_json(r["task"]) for r in build_split(split, count=80)]
    assert {s.axis for s in specs} == set(ARCH_VARIANTS[split])
    for spec in specs:
        family, change = ARCH_VARIANTS[split][spec.axis]
        assert spec.family == family
        assert all(getattr(spec.arch, name) == value for name, value in change.items()), (spec.axis, spec.arch)
        assert (spec.arch.size, spec.arch.kernel) == (12, 3) and spec.template in (0, 1, 2)


def test_no_network_change_is_owned_by_two_splits():
    owners = {}
    for split, axes in ARCH_VARIANTS.items():
        for family, change in axes.values():
            spec = next(s for s in _tasks(split, 200, seed=11) if s.family == family and network_split(s) == split)
            key = (family, spec.arch.pool, spec.arch.channels, spec.arch.hidden, spec.arch.classes)
            assert owners.setdefault(key, split) == split
    assert len(owners) == sum(len(axes) for axes in ARCH_VARIANTS.values())


def test_find_leaks_reports_a_fresh_arch_network_outside_fresh_arch():
    record = next(r for r in build_split("train", count=40) if r["family"] == "motif")
    spec = TaskSpec.from_json(record["task"])
    spec = replace(spec, arch=replace(spec.arch, pool="avg"))
    leaked = {**record, "task": spec.to_json(), "prompt": build_prompt(spec)}
    assert any("held out for fresh-arch" in leak for leak in find_leaks({"train": [leaked]}))


def test_three_class_count_labels_and_oracle_switch_at_both_thresholds():
    spec = next(s for s in _tasks("fresh-arch", 60, seed=7) if s.family == "count3")
    n1, n2 = spec.params["n1"], spec.params["n2"]
    weights = {k: np.asarray(v, dtype=np.float64) for k, v in build_oracle_weights(spec).items()}
    inner = [(r, c) for r in range(2, 10) for c in range(2, 10)]
    for lit, want in [(0, 0), (n1, 0), (n1 + 1, 1), (n2, 1), (n2 + 1, 2), (n2 + 4, 2)]:
        image = np.zeros((1, 12, 12))
        for r, c in inner[:lit]:
            image[0, r, c] = 1.0
        assert label_image(spec, image) == want, (lit, want)
        assert int(np.argmax(forward(weights, spec.arch, image[None])[0])) == want, (lit, want)


@pytest.mark.parametrize(
    ("source", "target"), [("train-arch", "val"), ("val-arch", "train"), ("fresh-arch-2", "test-ood")]
)
def test_find_leaks_reports_a_changed_network_outside_its_split(source, target):
    record = build_split(source, count=1)[0]
    leaked = {**record, "id": f"{target}-00000", "split": target}
    assert any(f"held out for {source}" in leak for leak in find_leaks({target: [leaked]}))


def test_three_color_classes_switch_at_the_tie():
    spec = next(s for s in _tasks("train-arch", 80, seed=12) if s.family == "color3")
    weights = {k: np.asarray(v, dtype=np.float64) for k, v in build_oracle_weights(spec).items()}
    a, b = ("red", "green", "blue").index(spec.params["a"]), ("red", "green", "blue").index(spec.params["b"])
    inner = [(r, c) for r in range(2, 10) for c in range(2, 10)]
    for a_count, b_count, want in [(0, 1, 0), (2, 5, 0), (3, 3, 1), (0, 0, 1), (4, 3, 2), (6, 1, 2)]:
        image = np.zeros((3, 12, 12))
        for r, c in inner[:a_count]:
            image[a, r, c] = 1.0
        for r, c in inner[a_count : a_count + b_count]:
            image[b, r, c] = 1.0
        assert label_image(spec, image) == want, (a_count, b_count)
        assert int(np.argmax(forward(weights, spec.arch, image[None])[0])) == want, (a_count, b_count)


def test_four_class_count_switches_at_each_threshold():
    spec = next(s for s in _tasks("fresh-arch-2", 80, seed=13) if s.family == "count4")
    n1, n2, n3 = spec.params["n1"], spec.params["n2"], spec.params["n3"]
    weights = {k: np.asarray(v, dtype=np.float64) for k, v in build_oracle_weights(spec).items()}
    inner = [(r, c) for r in range(2, 10) for c in range(2, 10)]
    for lit, want in [(n1, 0), (n1 + 1, 1), (n2, 1), (n2 + 1, 2), (n3, 2), (n3 + 1, 3), (n3 + 4, 3)]:
        image = np.zeros((1, 12, 12))
        for r, c in inner[:lit]:
            image[0, r, c] = 1.0
        assert label_image(spec, image) == want, (lit, want)
        assert int(np.argmax(forward(weights, spec.arch, image[None])[0])) == want, (lit, want)
    _, labels = build_eval_set(spec, n=80)
    assert np.bincount(labels).tolist() == [20, 20, 20, 20]


def test_four_class_prompt_names_every_bin():
    spec = next(s for s in _tasks("fresh-arch-2", 80, seed=14) if s.family == "count4")
    prompt = build_prompt(spec)
    assert "4 logits" in prompt and "out_w: [4, 1]" in prompt and str(spec.params["n3"]) in prompt


def test_three_class_eval_set_is_balanced():
    spec = next(s for s in _tasks("fresh-arch", 60, seed=8) if s.family == "count3")
    _, labels = build_eval_set(spec, n=60)
    assert np.bincount(labels).tolist() == [20, 20, 20]


def test_three_class_prompt_states_three_logits_and_the_tie_rule():
    spec = next(s for s in _tasks("fresh-arch", 60, seed=9) if s.family == "count3")
    prompt = build_prompt(spec)
    assert "3 logits" in prompt and "the lowest tied class" in prompt and "out_w: [3, 1]" in prompt
    two_class = build_prompt(_first_spec("count"))
    assert "a tie goes to class 0" in two_class


def _color_count_image(spec: TaskSpec, counted: int, others: int) -> np.ndarray:
    image = np.zeros((3, spec.arch.size, spec.arch.size))
    border, c = spec.arch.kernel - 1, COLORS.index(spec.params["c"])
    cells = [(border + i // 8, border + i % 8) for i in range(counted + 2 * others)]
    channels = [c] * counted + [ch for ch in range(3) if ch != c for _ in range(others)]
    for (row, col), channel in zip(cells, channels, strict=True):
        image[channel, row, col] = 1.0
    return image


@pytest.mark.parametrize("colour", COLORS)
def test_a_colour_count_reads_only_its_colour(colour):
    base = next(s for s in _tasks("train-color-count", 20) if s.params["n"] >= 4)
    spec = replace(base, params={**base.params, "c": colour})
    n = spec.params["n"]
    weights = build_oracle_weights(spec)
    for counted, others, label in ((n, n + 4, 0), (n + 1, 0, 1), (0, n + 4, 0)):
        image = _color_count_image(spec, counted, others)
        assert label_image(spec, image) == label
        assert int(np.argmax(forward(validate_weights(weights, spec.arch), spec.arch, image[None])[0])) == label
    assert [any(v for row in weights["conv_w"][0][ch] for v in row) for ch in range(3)] == [
        name == colour for name in COLORS
    ]


def test_train_color_count_makes_every_colour_the_counted_one_and_compares_no_pair():
    records = build_split("train-color-count", count=120)
    specs = [TaskSpec.from_json(r["task"]) for r in records]
    assert {s.family for s in specs} == {"color_count"}
    assert {s.params["c"] for s in specs} == set(COLORS)
    assert all(set(s.params) == {"c", "n"} and network_split(s) == "standard" for s in specs)


def test_fresh_check_draws_only_dark_motifs_and_unseen_colour_pairs():
    specs = _tasks("fresh-check", 80)
    assert {s.axis for s in specs} == set(FRESH_CHECK_AXES)
    for spec in specs:
        if spec.axis == "dark-motif":
            assert spec.family == "dark_motif"
        else:
            assert spec.family == "color" and (spec.params["a"], spec.params["b"]) in VAL_COLOR_PAIRS


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
