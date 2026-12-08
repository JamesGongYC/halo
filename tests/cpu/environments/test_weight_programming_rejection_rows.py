#!/usr/bin/env python
"""Weight-programming rejection rows: a served gpt-oss turn splits into analysis and final, only train answers whose
final scores 1.0 become rows, and the command writes them from answer files on disk."""

import json

import pytest

from scripts.environments.weight_programming import rejection_rows
from scripts.environments.weight_programming.generation import write_answer_files
from scripts.environments.weight_programming.splits import build_split
from scripts.environments.weight_programming.tasks import TaskSpec, build_oracle_weights, score_response

WRONG = '```json\n{"conv_w": [[1]]}\n```'


def _turn(analysis: str, final: str, stop: str = "<|return|>") -> str:
    return f"<|channel|>analysis<|message|>{analysis}<|end|><|start|>assistant<|channel|>final<|message|>{final}{stop}"


def _oracle(record: dict) -> str:
    return "```json\n" + json.dumps(build_oracle_weights(TaskSpec.from_json(record["task"]))) + "\n```"


@pytest.mark.parametrize("stop", ["<|return|>", ""])
def test_a_served_turn_splits_into_analysis_and_final(stop):
    assert rejection_rows.split_harmony_turn(_turn(" Think. ", " Answer. ", stop)) == ("Think.", "Answer.")


@pytest.mark.parametrize(
    "response",
    [
        "Answer with no channels.",
        "<|channel|>final<|message|>Answer.<|return|>",
        _turn("a", "b").replace("<|end|>", "", 1),
        "<|channel|>analysis<|message|>a<|end|>" + _turn("b", "c"),
        "analysisThink.assistantfinalAnswer.",
    ],
)
def test_anything_but_one_analysis_then_one_final_does_not_split(response):
    assert rejection_rows.split_harmony_turn(response) is None


def _inkling_turn(thinking: str, text: str, stop: str = "<|end_message|>") -> str:
    return f"<|content_thinking|>{thinking}<|end_message|><|message_model|><|content_text|>{text}{stop}"


@pytest.mark.parametrize("opening", ["<|message_model|>", ""])
@pytest.mark.parametrize("stop", ["<|end_message|>", ""])
def test_a_served_inkling_message_splits_into_thinking_and_text(opening, stop):
    response = opening + _inkling_turn(" Think. ", " Answer. ", stop)
    assert rejection_rows.split_inkling_turn(response) == ("Think.", "Answer.")


@pytest.mark.parametrize(
    "response",
    [
        "Think.Answer.",
        "<|content_text|>Answer.<|end_message|>",
        _inkling_turn("a", "b").replace("<|message_model|>", "", 1),
        "<|content_thinking|>a<|end_message|><|message_model|>" + _inkling_turn("b", "c"),
    ],
)
def test_anything_but_one_thinking_then_one_text_segment_does_not_split(response):
    assert rejection_rows.split_inkling_turn(response) is None


def test_inkling_rows_carry_the_thinking_where_its_template_reads_it():
    record = build_split("train", 1)[0]
    samples = [{record["id"]: _inkling_turn("reason", _oracle(record))}]
    rows, _ = rejection_rows.build_rejection_rows(
        [record], samples, 1, 10**6, turn_format=rejection_rows.TURN_FORMATS["inkling"]
    )
    assistant = rows[0]["messages"][-1]
    assert assistant == {"role": "assistant", "content": _oracle(record), "reasoning_content": "reason"}


def test_a_plain_row_is_the_stripped_response_with_no_reasoning_key():
    record = build_split("train", 1)[0]
    samples = [{record["id"]: f"\n  {_oracle(record)}  \n"}]
    rows, skipped = rejection_rows.build_rejection_rows(
        [record], samples, 1, 10**6, turn_format=rejection_rows.TURN_FORMATS["plain"]
    )
    assert rows[0]["messages"][-1] == {"role": "assistant", "content": _oracle(record)}
    assert skipped == {"unsplit": 0, "wrong": 0, "too_long": 0}


def test_plain_skips_a_wrong_answer_and_counts_an_empty_one_unsplit():
    record = build_split("train", 1)[0]
    samples = [{record["id"]: WRONG}, {record["id"]: " \n "}, {record["id"]: ""}]
    rows, skipped = rejection_rows.build_rejection_rows(
        [record], samples, 1, 10**6, turn_format=rejection_rows.TURN_FORMATS["plain"]
    )
    assert rows == []
    assert skipped == {"unsplit": 2, "wrong": 1, "too_long": 0}


def test_plain_applies_max_chars_to_the_answer():
    record = build_split("train", 1)[0]
    samples = [{record["id"]: _oracle(record)}]
    rows, skipped = rejection_rows.build_rejection_rows(
        [record], samples, 1, len(_oracle(record)) - 1, turn_format=rejection_rows.TURN_FORMATS["plain"]
    )
    assert rows == [] and skipped["too_long"] == 1


def test_rows_keep_the_first_correct_samples_and_count_each_skip():
    records = build_split("train", 3)
    first, second, third = records
    samples = [
        {first["id"]: _turn("guess", WRONG), second["id"]: "no channels", third["id"]: _turn("x" * 50, _oracle(third))},
        {first["id"]: _turn("work it out", _oracle(first)), second["id"]: _turn("ok", _oracle(second)),
         third["id"]: _turn("short", _oracle(third))},
        {first["id"]: _turn("again", _oracle(first)), second["id"]: _turn("ok", WRONG),
         third["id"]: _turn("short", _oracle(third))},
    ]  # fmt: skip
    max_chars = len(_oracle(third)) + 20
    rows, skipped = rejection_rows.build_rejection_rows(records, samples, per_task=1, max_chars=max_chars)
    assert [row["id"] for row in rows] == [f"{first['id']}-s1", f"{second['id']}-s1", f"{third['id']}-s1"]
    # Every sample is classified, so the wrong third sample of the second record counts too.
    assert skipped == {"unsplit": 1, "wrong": 2, "too_long": 1}
    system, user, assistant = rows[0]["messages"]
    assert user["content"] == first["prompt"] and system["role"] == "system"
    assert assistant == {"role": "assistant", "content": _oracle(first), "thinking": "work it out"}
    for row in rows:
        spec = TaskSpec.from_json(next(r for r in records if row["id"].startswith(r["id"]))["task"])
        assert score_response(spec, row["messages"][2]["content"])["reward"] == 1.0

    rows, _ = rejection_rows.build_rejection_rows(records, samples, per_task=2, max_chars=max_chars)
    assert [row["id"] for row in rows].count(f"{first['id']}-s2") == 1
    assert len(rows) == 5


def test_shortest_keeps_the_shortest_correct_samples_whatever_their_order():
    record = build_split("train", 1)[0]
    samples = [
        {record["id"]: _turn("long " * 40, _oracle(record))},
        {record["id"]: _turn("short", WRONG)},
        {record["id"]: _turn("mid " * 10, _oracle(record))},
        {record["id"]: _turn("tiny", _oracle(record))},
    ]
    first, _ = rejection_rows.build_rejection_rows([record], samples, per_task=2, max_chars=10**6)
    shortest, _ = rejection_rows.build_rejection_rows([record], samples, per_task=2, max_chars=10**6, shortest=True)
    assert [row["id"][-3:] for row in first] == ["-s0", "-s2"]
    assert [row["id"][-3:] for row in shortest] == ["-s3", "-s2"]


@pytest.mark.parametrize("split", ["test-id", "val-arch", "fresh-arch-2"])
def test_a_record_outside_the_training_splits_is_refused(split):
    record = build_split(split, 1)[0]
    with pytest.raises(ValueError, match="training splits only"):
        rejection_rows.build_rejection_rows([record], [{record["id"]: _turn("a", _oracle(record))}], 1, 10**6)


def test_a_train_arch_record_gives_a_row():
    record = build_split("train-arch", 1)[0]
    rows, _ = rejection_rows.build_rejection_rows([record], [{record["id"]: _turn("a", _oracle(record))}], 1, 10**6)
    assert [row["id"] for row in rows] == [f"{record['id']}-s0"]


def test_the_command_writes_rows_from_answer_files(tmp_path, monkeypatch, capsys):
    records = build_split("train", 2)
    splits, answers, out = tmp_path / "splits", tmp_path / "answers", tmp_path / "rows" / "rows.jsonl"
    splits.mkdir()
    (splits / "train.jsonl").write_text("".join(json.dumps(r) + "\n" for r in records))
    rows = [
        {"id": r["id"], "sample": 0, "response": _turn("why", _oracle(r) if i == 0 else WRONG),
         "finish_reason": "stop", "completion_tokens": 1}
        for i, r in enumerate(records)
    ]  # fmt: skip
    write_answer_files(answers, "org-model", {"train": records}, rows, 1)
    argv = ["rejection_rows", "--answers", str(answers), "--splits", str(splits), "--out", str(out)]
    monkeypatch.setattr("sys.argv", argv)
    rejection_rows.main()
    written = [json.loads(line) for line in out.read_text().splitlines()]
    assert [row["id"] for row in written] == [f"{records[0]['id']}-s0"]
    assert "1 rows from 1 of 2 train tasks" in capsys.readouterr().out


def test_the_command_reads_train_arch_with_split(tmp_path, monkeypatch, capsys):
    records = build_split("train-arch", 2)
    splits, answers, out = tmp_path / "splits", tmp_path / "answers", tmp_path / "rows.jsonl"
    splits.mkdir()
    (splits / "train-arch.jsonl").write_text("".join(json.dumps(r) + "\n" for r in records))
    rows = [
        {"id": r["id"], "sample": 0, "response": _turn("why", _oracle(r)), "finish_reason": "stop",
         "completion_tokens": 1}
        for r in records
    ]  # fmt: skip
    write_answer_files(answers, "org-model", {"train-arch": records}, rows, 1)
    argv = ["rejection_rows", "--answers", str(answers), "--splits", str(splits), "--out", str(out)]
    monkeypatch.setattr("sys.argv", [*argv, "--split", "train-arch"])
    rejection_rows.main()
    assert len(out.read_text().splitlines()) == 2
    assert "2 rows from 2 of 2 train-arch tasks" in capsys.readouterr().out


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
