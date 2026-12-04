#!/usr/bin/env python
"""Answer breakdown: grouping by class with shares and mean reward, and the error of a directory with no answers."""

import json

import pytest

from scripts.environments.weight_programming.answer_breakdown import format_breakdown, group_rewards, load_answer_rows


def test_group_rewards_orders_by_size_and_reports_share_and_mean():
    rows = [{"c": "a", "reward": 0.0}, {"c": "b", "reward": 1.0}, {"c": "b", "reward": 0.5}, {"c": "b", "reward": 0.0}]
    groups = group_rewards(rows, lambda row: row["c"])
    assert list(groups) == ["b", "a"]
    assert groups["b"] == {"n": 3, "share": 0.75, "reward": 0.5}
    assert groups["a"] == {"n": 1, "share": 0.25, "reward": 0.0}


def test_format_breakdown_prints_header_and_one_line_per_class():
    report = {"answers": 2, "reward": 0.5, "by_c": group_rewards([{"c": "a", "reward": 1.0}], lambda row: row["c"])}
    lines = format_breakdown(report, "things", (("class", "by_c"),)).splitlines()
    assert lines[0] == "2 things, mean reward 0.500"
    assert lines[2].split() == ["class", "n", "share", "reward"]
    assert lines[3].split() == ["a", "1", "100.0%", "1.000"]


def test_a_directory_without_answers_for_the_selected_records_raises_naming_the_kind(tmp_path):
    splits = tmp_path / "splits"
    splits.mkdir()
    (splits / "test.jsonl").write_text(json.dumps({"id": "r-0", "family": "line"}) + "\n")
    (tmp_path / "answers").mkdir()
    with pytest.raises(ValueError, match="no split .* with widget records"):
        load_answer_rows(
            tmp_path / "answers", splits, None, lambda record: True, lambda record, response: {}, "widget"
        )


def test_a_record_without_an_answer_raises(tmp_path):
    splits = tmp_path / "splits"
    answers = tmp_path / "answers"
    splits.mkdir()
    answers.mkdir()
    records = [{"id": "r-0", "family": "line"}, {"id": "r-1", "family": "line"}]
    (splits / "test.jsonl").write_text("".join(json.dumps(r) + "\n" for r in records))
    (answers / "m__test__s0.jsonl").write_text(json.dumps({"id": "r-0", "response": "x"}) + "\n")
    with pytest.raises(ValueError, match="no answer for 1 records"):
        load_answer_rows(answers, splits, None, lambda record: True, lambda record, response: {"reward": 0.0}, "line")


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
