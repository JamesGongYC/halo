#!/usr/bin/env python
"""Xor report: op and filter classes read from hand-written answers, and the report over answer files on disk."""

import json
from dataclasses import replace

import pytest

from scripts.environments.weight_programming import xor_report
from scripts.environments.weight_programming.answer_breakdown import load_answer_rows
from scripts.environments.weight_programming.generation import write_answer_files
from scripts.environments.weight_programming.tasks import TaskSpec, build_oracle_weights
from scripts.environments.weight_programming.tiny_cnn import Arch

SPEC = TaskSpec(
    family="compose",
    params={
        "op": "xor",
        "a": {"kind": "motif", "bits": "#.#|.#.|#.#"},
        "b": {"kind": "motif", "bits": "##.|#..|..."},
    },
    arch=Arch(in_channels=1, size=12, kernel=3, channels=2, pool="max", hidden=2),
    template=0,
    n_examples=0,
    visible_seed=1,
    eval_seed=2,
)
RECORD = {"id": "xor-0", "family": "compose", "task": SPEC.to_json()}
OR_READOUT = {"hid_w": [[1.0, 0.0], [0.0, 1.0]], "out_w": [[0.0, 0.0], [1.0, 1.0]], "out_b": [0.5, 0.0]}
AND_READOUT = {**OR_READOUT, "out_b": [1.5, 0.0]}
# Hidden rows [[1, -1], [-1, 1]] with the readout on the first hidden unit only: A and not B.
A_NOT_B_READOUT = {"hid_w": [[1.0, -1.0], [-1.0, 1.0]], "out_w": [[0.0, 0.0], [1.0, 0.0]], "out_b": [0.5, 0.0]}


def _json_block(**changes) -> str:
    weights = {**build_oracle_weights(SPEC), **changes}
    return "```json\n" + json.dumps(weights) + "\n```"


def _row(response: str) -> dict:
    return xor_report.build_row(RECORD, response)


def test_oracle_json_is_xor_with_right_filters_and_full_reward():
    row = _row(_json_block())
    assert (row["op"], row["filters"], row["reward"]) == ("xor", "right", 1.0)


def test_or_readout_is_or_and_scores_between_zero_and_one():
    row = _row(_json_block(**OR_READOUT))
    assert (row["op"], row["filters"]) == ("or", "right")
    assert 0.0 < row["reward"] < 1.0


def test_and_readout_is_and():
    assert _row(_json_block(**AND_READOUT))["op"] == "and"


def test_swapped_channels_name_the_op_from_pattern_a_view():
    oracle = build_oracle_weights(SPEC)
    swapped = {"conv_w": oracle["conv_w"][::-1], "conv_b": oracle["conv_b"][::-1]}
    # Channel 0 detects pattern B here, so the unit "channel 0 and not channel 1" is "B and not A".
    row = _row(_json_block(**swapped, **A_NOT_B_READOUT))
    assert (row["op"], row["filters"]) == ("B and not A", "right")
    # The same readout over the oracle's channel order is "A and not B".
    row = _row(_json_block(**A_NOT_B_READOUT))
    assert (row["op"], row["filters"]) == ("A and not B", "right")


def test_one_filter_with_a_flipped_sign_is_signs_wrong():
    conv_w = build_oracle_weights(SPEC)["conv_w"]
    conv_w[0][0][0][0] = -conv_w[0][0][0][0]
    row = _row(_json_block(conv_w=conv_w))
    assert row["filters"] == "signs_wrong"
    assert row["op"] == "xor"


def test_a_wrong_conv_bias_is_signs_right_bias_wrong():
    conv_b = [bias + 1.0 for bias in build_oracle_weights(SPEC)["conv_b"]]
    assert _row(_json_block(conv_b=conv_b))["filters"] == "signs_right_bias_wrong"


def test_swapped_channels_need_the_swapped_bias():
    oracle = build_oracle_weights(SPEC)
    swapped = {"conv_w": oracle["conv_w"][::-1], "conv_b": oracle["conv_b"][::-1]}
    assert _row(_json_block(**swapped))["filters"] == "right"
    assert _row(_json_block(conv_w=swapped["conv_w"]))["filters"] == "signs_right_bias_wrong"


def test_a_tie_at_the_readout_is_class_zero():
    tied = {"hid_w": [[1.0, 0.0], [0.0, 1.0]], "out_w": [[0.0, 0.0], [0.0, 0.0]], "out_b": [0.0, 0.0]}
    assert _row(_json_block(**tied))["op"] == "always 0"
    boundary = {**OR_READOUT, "out_b": [2.0, 0.0]}
    assert _row(_json_block(**boundary))["op"] == "always 0"


def test_no_json_is_unparsed():
    row = _row("I cannot write weights.")
    assert (row["op"], row["filters"], row["reward"]) == ("unparsed", "unparsed", 0.0)


def _write_answers(directory, slug, responses):
    directory.mkdir(exist_ok=True)
    rows = [{"id": "xor-0", "sample": k, "response": r, "finish_reason": "stop", "completion_tokens": 1}
            for k, r in enumerate(responses)]  # fmt: skip
    write_answer_files(directory, slug, {"test-ood": [RECORD]}, rows, len(responses))


def _write_splits(tmp_path):
    splits = tmp_path / "splits"
    splits.mkdir()
    and_spec = replace(SPEC, params={**SPEC.params, "op": "and"})
    other = {"id": "and-0", "family": "compose", "task": and_spec.to_json()}
    (splits / "test-ood.jsonl").write_text(json.dumps(RECORD) + "\n" + json.dumps(other) + "\n")
    (splits / "train.jsonl").write_text(json.dumps(RECORD) + "\n")
    return splits


def test_report_over_answer_files_counts_each_pair(tmp_path, monkeypatch, capsys):
    splits = _write_splits(tmp_path)
    answers = tmp_path / "answers"
    _write_answers(answers, "org-model", [_json_block(), _json_block(**OR_READOUT), "no weights"])
    out = tmp_path / "report.json"
    monkeypatch.setattr(
        "sys.argv", ["xor_report", "--answers", str(answers), "--splits", str(splits), "--out", str(out)]
    )
    xor_report.main()
    report = json.loads(out.read_text())
    assert report["answers"] == 3
    assert {k: v["n"] for k, v in report["by_op"].items()} == {"xor": 1, "or": 1, "unparsed": 1}
    assert {k: v["n"] for k, v in report["by_filters"].items()} == {"right": 2, "unparsed": 1}
    assert set(report["by_pair"]) == {"xor | right", "or | right", "unparsed | unparsed"}
    assert report["by_pair"]["xor | right"]["reward"] == 1.0
    assert [row["sample"] for row in report["rows"]] == [0, 1, 2]
    assert "xor | right" in capsys.readouterr().out


def test_a_directory_without_answers_for_an_xor_split_raises(tmp_path):
    splits = _write_splits(tmp_path)
    (tmp_path / "answers").mkdir()
    with pytest.raises(ValueError, match="xor"):
        load_answer_rows(
            tmp_path / "answers", splits, None, xor_report.is_xor_record, xor_report.build_row, "xor compose"
        )


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
