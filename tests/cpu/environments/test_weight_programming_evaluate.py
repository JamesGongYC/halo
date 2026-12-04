#!/usr/bin/env python
"""Weight-programming evaluate: visible-example accuracy never touches the hidden set, the verified pick ranks
samples by it, and the report scored from answer files on disk carries pass@1 and verified best-of-n."""

import json
from dataclasses import replace

import numpy as np
import pytest

from scripts.environments.weight_programming import evaluate
from scripts.environments.weight_programming.generation import read_answer_files
from scripts.environments.weight_programming.splits import build_split, sample_task
from scripts.environments.weight_programming.tasks import (
    TaskSpec,
    build_oracle_weights,
    sample_images,
    visible_accuracy,
)

GARBAGE = "I could not work out the weights."


def _answer(weights: dict) -> str:
    return "Here is the network.\n```json\n" + json.dumps(weights) + "\n```"


def _oracle(spec: TaskSpec) -> str:
    return _answer(build_oracle_weights(spec))


def _zeros(spec: TaskSpec) -> str:
    return _answer({name: np.zeros(shape).tolist() for name, shape in spec.arch.shapes().items()})


def _spec() -> TaskSpec:
    rng = np.random.default_rng(5)
    while (spec := sample_task(rng, "test-id")).n_examples == 0:
        pass
    return spec


def test_visible_accuracy_is_one_for_the_oracle_and_the_class_balance_for_zeros():
    spec = _spec()
    _, labels = sample_images(spec, spec.n_examples, np.random.default_rng([spec.visible_seed, 0]))
    assert visible_accuracy(spec, _oracle(spec)) == 1.0
    # An all-zero network ties every logit, and the first argmax is class 0.
    assert visible_accuracy(spec, _zeros(spec)) == pytest.approx(float(np.mean(labels == 0)))
    assert visible_accuracy(spec, GARBAGE) is None


def test_visible_accuracy_reads_the_prompts_examples_not_the_hidden_set():
    spec = _spec()
    assert visible_accuracy(replace(spec, eval_seed=spec.eval_seed + 1), _zeros(spec)) == visible_accuracy(
        spec, _zeros(spec)
    )
    assert visible_accuracy(replace(spec, visible_seed=spec.visible_seed + 1), _oracle(spec)) == 1.0
    assert visible_accuracy(replace(spec, n_examples=0), _oracle(spec)) is None


@pytest.mark.parametrize(
    ("kinds", "expected"),
    [
        (("zeros", "oracle"), 1),
        (("zeros", "oracle", "oracle"), 1),
        (("garbage", "zeros"), 1),
        (("oracle", "zeros", "oracle"), 0),
        (("zeros", "zeros"), 0),
        (("garbage", "garbage", "garbage"), 0),
        (("garbage", "garbage", "zeros"), 2),
    ],
)
def test_verified_pick_prefers_visible_accuracy_ranks_parse_failures_last_and_breaks_ties_early(kinds, expected):
    spec = _spec()
    made = {"oracle": _oracle(spec), "zeros": _zeros(spec), "garbage": GARBAGE}
    assert evaluate.pick_verified(spec, [made[kind] for kind in kinds]) == expected


def test_verified_pick_without_examples_keeps_the_first_sample():
    spec = replace(_spec(), n_examples=0)
    assert evaluate.pick_verified(spec, [GARBAGE, _oracle(spec)]) == 0


def _write_run(tmp_path, records, oracle_ids_by_sample):
    splits, answers = tmp_path / "splits", tmp_path / "answers"
    splits.mkdir()
    answers.mkdir()
    (splits / "test-id.jsonl").write_text("".join(json.dumps(r) + "\n" for r in records))
    for sample, oracle_ids in enumerate(oracle_ids_by_sample):
        lines = [
            {"id": r["id"], "response": _oracle(TaskSpec.from_json(r["task"])) if r["id"] in oracle_ids else GARBAGE}
            for r in records
        ]
        (answers / f"org-model__test-id__s{sample}.jsonl").write_text("".join(json.dumps(x) + "\n" for x in lines))
    return splits, answers


def test_report_from_answer_files_gives_pass_at_1_and_verified_best_of_n(tmp_path, monkeypatch, capsys):
    records = build_split("test-id", 5)
    ids = [r["id"] for r in records]
    # Per sample the oracle answers 3, 2 and 1 of the 5 prompts: pass@1 = (0.6 + 0.4 + 0.2) / 3; the best pick of
    # the three samples is the oracle on prompts 0-3 and a parse failure on prompt 4.
    splits, answers = _write_run(tmp_path, records, [set(ids[:3]), {ids[0], ids[3]}, {ids[0]}])
    out = tmp_path / "out"
    monkeypatch.setattr(
        "sys.argv",
        ["evaluate", "--splits", str(splits), "--split", "test-id", "--answers", str(answers), "--out", str(out)],
    )
    evaluate.main()
    entry = json.loads((out / "report.json").read_text())["test-id"]
    assert entry["pass_at_1_per_sample"] == [0.6, 0.4, 0.2]
    assert entry["pass_at_1"] == pytest.approx(0.4)
    assert entry["verified_best_of_n"]["overall"]["reward"] == pytest.approx(0.8)
    assert entry["verified_best_of_n"]["overall"]["parse_failures"] == 1
    assert entry["parse_failures"] == 2 + 3 + 4
    assert entry["overall"]["n"] == 15
    assert sum(stats["n"] for stats in entry["by_family"].values()) == 15
    assert "test-id" in capsys.readouterr().out


def test_generation_reads_the_chat_template_file_and_scores_what_it_returns(tmp_path, monkeypatch):
    records = build_split("test-id", 2)
    splits, _ = _write_run(tmp_path, records, [])
    template = tmp_path / "no-reasoning.jinja"
    template.write_text("{{ messages[-1].content }}")
    seen = []

    def fake_generate_answers(**arguments):
        seen.append(arguments["chat_template"])
        oracle = _oracle(TaskSpec.from_json(records[0]["task"]))
        return [
            {"id": r["id"], "sample": 0, "response": oracle if i == 0 else GARBAGE, "finish_reason": "stop",
             "completion_tokens": 1}
            for i, r in enumerate(records)
        ]  # fmt: skip

    monkeypatch.setattr(evaluate, "generate_answers", fake_generate_answers)
    out = tmp_path / "out"
    argv = ["evaluate", "--splits", str(splits), "--split", "test-id", "--model", "org/model", "--n", "1"]
    for extra, expected in (([], None), (["--chat-template", str(template)], "{{ messages[-1].content }}")):
        monkeypatch.setattr("sys.argv", [*argv, "--out", str(out / str(len(seen))), *extra])
        evaluate.main()
        assert seen[-1] == expected
    assert json.loads((out / "1" / "report.json").read_text())["test-id"]["pass_at_1"] == pytest.approx(0.5)


def test_keep_special_tokens_reaches_the_generator(tmp_path, monkeypatch):
    records = build_split("test-id", 1)
    splits, _ = _write_run(tmp_path, records, [])
    seen = []

    def fake_generate_answers(**arguments):
        seen.append(arguments["skip_special_tokens"])
        return [
            {"id": records[0]["id"], "sample": 0, "response": GARBAGE, "finish_reason": "stop", "completion_tokens": 1}
        ]

    monkeypatch.setattr(evaluate, "generate_answers", fake_generate_answers)
    argv = ["evaluate", "--splits", str(splits), "--split", "test-id", "--model", "org/model", "--n", "1"]
    for extra in ([], ["--keep-special-tokens"]):
        monkeypatch.setattr("sys.argv", [*argv, "--out", str(tmp_path / f"out{len(seen)}"), *extra])
        evaluate.main()
    assert seen == [True, False]


def test_answer_files_of_two_models_or_a_missing_sample_raise(tmp_path):
    for name in ("a__test-id__s0.jsonl", "b__test-id__s0.jsonl"):
        (tmp_path / name).write_text("")
    with pytest.raises(ValueError, match="several models"):
        read_answer_files(tmp_path, "test-id")
    assert read_answer_files(tmp_path, "test-id", "a") == [{}]
    (tmp_path / "a__test-id__s2.jsonl").write_text("")
    with pytest.raises(ValueError, match="not s0"):
        read_answer_files(tmp_path, "test-id", "a")


def test_a_record_without_an_answer_raises(tmp_path):
    records = build_split("test-id", 2)
    with pytest.raises(ValueError, match="no answer"):
        evaluate.build_report({"test-id": records}, {"test-id": [{records[0]["id"]: GARBAGE}]})


def test_ensure_splits_builds_a_missing_directory_and_keeps_existing_files(tmp_path, monkeypatch):
    built = []

    def fake_write_splits(out):
        built.append(out)
        out.mkdir(parents=True, exist_ok=True)
        for name in ("test-id", "test-ood"):
            (out / f"{name}.jsonl").write_text("original\n")

    monkeypatch.setattr(evaluate, "write_splits", fake_write_splits)
    target = tmp_path / "splits"
    evaluate.ensure_splits(target, ["test-id", "test-ood"])
    assert built == [target]
    (target / "test-id.jsonl").write_text("edited\n")
    evaluate.ensure_splits(target, ["test-id", "test-ood"])
    assert built == [target]
    assert (target / "test-id.jsonl").read_text() == "edited\n"
    (target / "test-ood.jsonl").unlink()
    evaluate.ensure_splits(target, ["test-id", "test-ood"])
    assert built == [target, target]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
