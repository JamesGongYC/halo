#!/usr/bin/env python
"""Dark-motif report: reasoning and weight classes read from hand-written answers in both derivation formats, and the
report over answer files on disk."""

import json

import numpy as np
import pytest

from scripts.environments.weight_programming import dark_motif_report, derivations
from scripts.environments.weight_programming.answer_breakdown import load_answer_rows
from scripts.environments.weight_programming.generation import write_answer_files
from scripts.environments.weight_programming.tasks import TaskSpec, build_oracle_weights, build_prompt
from scripts.environments.weight_programming.tiny_cnn import Arch

# 'x': '#' on the corners and the centre, '.' on the four edge cells.
HASHES = "(0, 0), (0, 2), (1, 1), (2, 0), (2, 2)"
DOTS = "(0, 1), (1, 0), (1, 2), (2, 1)"
SPEC = TaskSpec(
    family="dark_motif",
    params={"kind": "motif", "bits": "#.#|.#.|#.#"},
    arch=Arch(in_channels=1, size=12, kernel=3, channels=1, pool="max", hidden=0),
    template=0,
    n_examples=0,
    visible_seed=1,
    eval_seed=2,
)
RECORD = {"id": "dm-0", "family": "dark_motif", "task": SPEC.to_json()}


def _json_block(kernel: np.ndarray | None = None) -> str:
    weights = build_oracle_weights(SPEC)
    if kernel is not None:
        weights["conv_w"] = kernel[None, None].tolist()
    return "```json\n" + json.dumps(weights) + "\n```"


def _kernel(plus: str) -> np.ndarray:
    """Plus 2 on the named cell list, minus 2 on the other, as a model following its reasoning writes it."""
    cells = {HASHES: DOTS, DOTS: HASHES}
    kernel = np.zeros((3, 3))
    for text, sign in ((plus, 2.0), (cells[plus], -2.0)):
        for r, c in dark_motif_report.CELL.findall(text):
            kernel[int(r), int(c)] = sign
    return kernel


def _v4(plus_label: str, ones: str, zeros: str, block: str, labels: tuple[str, str] = ("1", "0")) -> str:
    return (
        f"Must-be-{labels[0]} cells: {ones}. Must-be-{labels[1]} cells: {zeros}.\n"
        f"Weight +2 on the {plus_label} cells, -2 on the others, 0 elsewhere.\n{block}"
    )


def _v3(plus_symbol: str, block: str, magnitude: str = "2", phrases: tuple[str, str] = ("off", "on")) -> str:
    return (
        f"the '#' cells (must be {phrases[0]}) are {HASHES}; the '.' cells (must be {phrases[1]}) are {DOTS}.\n"
        f"Weight {magnitude} on the 4 '{plus_symbol}' cells, -{magnitude} on the others, 0 elsewhere.\n{block}"
    )


def test_v4_right_lists_and_oracle_json_are_right_and_follow_the_reasoning():
    response = _v4("4 must-be-1", DOTS, HASHES, _json_block())
    row = dark_motif_report.build_row(RECORD, response)
    assert (row["reasoning"], row["weights"], row["wrong_sign_cells"]) == ("right", "follows_reasoning", 0)
    assert row["reward"] == 1.0


def test_v4_with_plus_two_on_the_hash_cells_is_polarity_wrong_and_scores_low():
    response = _v4("5 must-be-dark", HASHES, DOTS, _json_block(_kernel(HASHES)), labels=("dark", "light"))
    row = dark_motif_report.build_row(RECORD, response)
    assert (row["reasoning"], row["weights"]) == ("polarity_wrong", "follows_reasoning")
    assert row["wrong_sign_cells"] == 9
    assert row["reward"] < 0.5


def test_v3_plus_two_on_the_hash_cells_is_polarity_wrong():
    row = dark_motif_report.build_row(RECORD, _v3("#", _json_block(_kernel(HASHES))))
    assert (row["reasoning"], row["weights"]) == ("polarity_wrong", "follows_reasoning")


def test_v3_right_set_with_one_flipped_cell_in_the_json_differs_from_the_reasoning():
    flipped = _kernel(DOTS)
    flipped[0, 1] = -2.0
    row = dark_motif_report.build_row(RECORD, _v3(".", _json_block(flipped)))
    assert (row["reasoning"], row["weights"], row["wrong_sign_cells"]) == ("right", "differs_from_reasoning", 1)


def test_v3_weight_one_sentence_is_read_as_the_positive_set():
    row = dark_motif_report.build_row(RECORD, _v3(".", _json_block(_kernel(DOTS) / 2), magnitude="1"))
    assert (row["reasoning"], row["weights"]) == ("right", "follows_reasoning")


def test_v3_lists_with_must_be_one_or_zero_phrases_are_read():
    response = _v3(".", _json_block(), phrases=("0", "1"))
    assert dark_motif_report.build_row(RECORD, response)["reasoning"] == "right"
    response = _v3("#", _json_block(), phrases=("dark, pixel 0", "light"))
    assert dark_motif_report.build_row(RECORD, response)["reasoning"] == "polarity_wrong"


def test_a_plus_set_one_cell_off_names_the_nearer_set_and_the_distance():
    off = "(0, 1), (1, 0), (1, 2)"
    response = (
        f"Must-be-1 cells: {off}. Must-be-0 cells: {HASHES}.\nWeight +2 on the 3 must-be-1 cells.\n{_json_block()}"
    )
    row = dark_motif_report.build_row(RECORD, response)
    assert (row["reasoning"], row["cells_off_by"], row["nearer"]) == ("cells_off", 1, "'.'")
    nearer_hashes = f"Must-be-1 cells: (0, 0), (0, 2), (1, 1), (2, 0). Must-be-0 cells: {DOTS}.\nWeight +2 on the 4 must-be-1 cells."
    row = dark_motif_report.build_row(RECORD, nearer_hashes)
    assert (row["reasoning"], row["cells_off_by"], row["nearer"]) == ("cells_off", 1, "'#'")


def test_cells_outside_the_kernel_are_ignored():
    response = _v4("4 must-be-1", DOTS + ", (3, 3), (0, 7)", HASHES, _json_block())
    assert dark_motif_report.build_row(RECORD, response)["reasoning"] == "right"


def test_no_json_is_unparsed_and_no_reasoning_sentence_is_no_reasoning():
    unparsed = dark_motif_report.build_row(RECORD, _v4("4 must-be-1", DOTS, HASHES, "no weights here"))
    assert (unparsed["reasoning"], unparsed["weights"], unparsed["reward"]) == ("right", "unparsed", 0.0)
    assert "wrong_sign_cells" not in unparsed
    silent = dark_motif_report.build_row(RECORD, "I think so.\n" + _json_block())
    assert (silent["reasoning"], silent["weights"], silent["reward"]) == ("no_reasoning", "no_reasoning", 1.0)


def _rows(*kernel_rows: str) -> str:
    return "\n".join(
        f'Row {r} of the pattern is "...": the cells must be 1, 0, 1 and the kernel row is [{row}].'
        for r, row in enumerate(kernel_rows)
    )


def test_rows_derivation_of_the_record_is_right_and_follows_the_reasoning():
    record = {**RECORD, "axis": "test", "prompt": build_prompt(SPEC)}
    response = derivations.build_row(record, "derivation", True, filter_steps="rows")["messages"][-1]["content"]
    row = dark_motif_report.build_row(RECORD, response)
    assert (row["reasoning"], row["weights"], row["reward"]) == ("right", "follows_reasoning", 1.0)


def test_row_lines_with_plus_two_on_the_hash_cells_are_polarity_wrong():
    block = _json_block(_kernel(HASHES))
    response = _rows("2, -2, 2", "-2, 2, -2", "2, -2, 2") + "\n" + block
    row = dark_motif_report.build_row(RECORD, response)
    assert (row["reasoning"], row["weights"]) == ("polarity_wrong", "follows_reasoning")


def test_row_lines_with_one_kernel_cell_unlike_the_json_differ_from_the_reasoning():
    response = _rows("-2, 2, -2", "2, -2, 2", "-2, 2, 2") + "\n" + _json_block()
    row = dark_motif_report.build_row(RECORD, response)
    assert (row["reasoning"], row["weights"]) == ("cells_off", "differs_from_reasoning")


def test_a_malformed_kernel_entry_in_a_row_line_does_not_raise_and_the_other_cells_are_read():
    response = _rows("-2, 2, -2", "2, -2, ", "-2, 2, -2") + "\n" + _json_block()
    row = dark_motif_report.build_row(RECORD, response)
    assert (row["reasoning"], row["cells_off_by"], row["weights"]) == ("cells_off", 1, "differs_from_reasoning")


def _write_answers(directory, slug, responses):
    directory.mkdir(exist_ok=True)
    rows = [{"id": "dm-0", "sample": k, "response": r, "finish_reason": "stop", "completion_tokens": 1}
            for k, r in enumerate(responses)]  # fmt: skip
    write_answer_files(directory, slug, {"test-ood": [RECORD]}, rows, len(responses))


def _write_splits(tmp_path):
    splits = tmp_path / "splits"
    splits.mkdir()
    other = {"id": "line-0", "family": "line", "task": SPEC.to_json()}
    (splits / "test-ood.jsonl").write_text(json.dumps(RECORD) + "\n" + json.dumps(other) + "\n")
    (splits / "train.jsonl").write_text(json.dumps(RECORD) + "\n")
    return splits


def test_report_over_answer_files_counts_each_pair(tmp_path, monkeypatch, capsys):
    splits = _write_splits(tmp_path)
    answers = tmp_path / "answers"
    _write_answers(
        answers,
        "org-model",
        [
            _v4("4 must-be-1", DOTS, HASHES, _json_block()),
            _v3("#", _json_block(_kernel(HASHES))),
            "I think so.\n" + _json_block(),
        ],
    )
    out = tmp_path / "report.json"
    monkeypatch.setattr(
        "sys.argv",
        ["dark_motif_report", "--answers", str(answers), "--splits", str(splits), "--out", str(out)],
    )
    dark_motif_report.main()
    report = json.loads(out.read_text())
    assert report["answers"] == 3
    assert {k: v["n"] for k, v in report["by_reasoning"].items()} == {
        "right": 1,
        "polarity_wrong": 1,
        "no_reasoning": 1,
    }
    assert set(report["by_pair"]) == {
        "right | follows_reasoning",
        "polarity_wrong | follows_reasoning",
        "no_reasoning | no_reasoning",
    }
    assert report["by_pair"]["right | follows_reasoning"]["reward"] == 1.0
    assert report["reward"] == pytest.approx(
        (1.0 + report["by_pair"]["polarity_wrong | follows_reasoning"]["reward"] + 1.0) / 3, abs=1e-3
    )
    assert [row["sample"] for row in report["rows"]] == [0, 1, 2]
    assert "right | follows_reasoning" in capsys.readouterr().out


def load_dark_rows(answers, splits, slug):
    return load_answer_rows(
        answers,
        splits,
        slug,
        dark_motif_report.is_dark_motif_record,
        dark_motif_report.build_row,
        "dark_motif",
    )


def test_answer_files_of_two_models_raise_without_a_slug_and_read_with_one(tmp_path):
    splits = _write_splits(tmp_path)
    answers = tmp_path / "answers"
    _write_answers(answers, "a", [_v4("4 must-be-1", DOTS, HASHES, _json_block())])
    _write_answers(answers, "b", ["no answer"])
    with pytest.raises(ValueError, match="several models"):
        load_dark_rows(answers, splits, None)
    rows = load_dark_rows(answers, splits, "b")
    assert [row["reasoning"] for row in rows] == ["no_reasoning"]


def test_a_directory_without_answers_for_a_dark_motif_split_raises(tmp_path):
    splits = _write_splits(tmp_path)
    (tmp_path / "answers").mkdir()
    with pytest.raises(ValueError, match="dark_motif"):
        load_dark_rows(tmp_path / "answers", splits, None)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
