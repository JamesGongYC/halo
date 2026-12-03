#!/usr/bin/env python
"""Weight-programming forgetting check: the answer scorers, the pinned question draw and the report scored from
answer files on disk."""

import json

import pytest

from scripts.environments.weight_programming import forgetting
from scripts.environments.weight_programming.generation import read_answer_files, write_answer_files

ROWS = 300


def _gsm8k(i: int) -> dict:
    return {"question": f"What is {i} plus 1?", "answer": f"{i} + 1 = <<{i}+1>>{i + 1}\n#### {i + 1:,}"}


def _mmlu(i: int) -> dict:
    return {"question": f"Question {i}?", "choices": [f"w{i}", f"x{i}", f"y{i}", f"z{i}"], "answer": i % 4}


def _fake_load_dataset(calls):
    def load_dataset(dataset, config, split, revision):
        calls.append((dataset, config, split, revision))
        return [(_gsm8k if dataset == "openai/gsm8k" else _mmlu)(i) for i in range(ROWS)]

    return load_dataset


def _build(monkeypatch):
    calls = []
    monkeypatch.setattr(forgetting, "load_dataset", _fake_load_dataset(calls))
    revisions = {"gsm8k": "rev-g", "mmlu": "rev-m"}
    return forgetting.build_manifest(revisions), calls


@pytest.mark.parametrize(
    ("response", "gold", "expected"),
    [
        ("Step 1.\nAnswer: 1,234", "1234", True),
        ("Answer: $18.", "18", True),
        ("so it is\nanswer: 18.00", "18", True),
        ("It is 18 apples.\nAnswer: 20", "18", False),
        ("The total is 18 so I stop here", "18", True),
        ("I do not know.", "18", False),
        ("Answer: 17", "18", False),
    ],
)
def test_score_gsm8k_reads_the_last_answer_line_else_the_last_number(response, gold, expected):
    assert forgetting.score_gsm8k(response, gold) is expected


@pytest.mark.parametrize(
    ("response", "expected"),
    [
        ("Answer: (B)", True),
        ("Answer: B.", True),
        ("Answer: **B**", True),
        ("Answer: B", True),
        ("Answer: B. Yes, with p=3.", True),
        ("Answer: A student said B", False),
        ("Answer: C", False),
        ("The answer is clearly B", False),
        ("B", False),
    ],
)
def test_score_mmlu_reads_the_letter_after_the_last_answer_line(response, expected):
    assert forgetting.score_mmlu(response, "B") is expected


def test_score_mmlu_rejects_a_letter_that_starts_a_word():
    assert forgetting.score_mmlu("Answer: A student said", "A") is False


def test_records_have_the_specified_prompts_golds_and_row_ids(monkeypatch):
    manifest, calls = _build(monkeypatch)
    records = forgetting.build_forgetting_records(manifest)
    assert [r["benchmark"] for r in records] == ["gsm8k"] * 200 + ["mmlu"] * 200
    assert ("openai/gsm8k", "main", "test", "rev-g") in calls and ("cais/mmlu", "all", "test", "rev-m") in calls
    gsm8k, mmlu = records[0], records[200]
    row = int(gsm8k["id"].removeprefix("gsm8k-"))
    assert gsm8k["prompt"] == f"What is {row} plus 1?\n\n{forgetting.GSM8K_INSTRUCTION}"
    assert gsm8k["answer"] == str(row + 1)
    row = int(mmlu["id"].removeprefix("mmlu-"))
    assert mmlu["prompt"] == (
        f"Question {row}?\n\nA. w{row}\nB. x{row}\nC. y{row}\nD. z{row}\n\n{forgetting.MMLU_INSTRUCTION}"
    )
    assert mmlu["answer"] == "ABCD"[row % 4]
    assert manifest["gsm8k"]["rows"] == sorted(manifest["gsm8k"]["rows"])
    assert [int(r["id"].split("-")[1]) for r in records[:200]] == manifest["gsm8k"]["rows"]


def test_the_draw_is_deterministic_and_a_disagreeing_manifest_raises(monkeypatch):
    manifest, _ = _build(monkeypatch)
    assert forgetting.build_forgetting_records(manifest) == forgetting.build_forgetting_records(manifest)
    assert len(set(manifest["gsm8k"]["rows"])) == 200
    for key, bad in (("sha256", "0" * 64), ("rows", list(range(200)))):
        wrong = {**manifest, "mmlu": {**manifest["mmlu"], key: bad}}
        with pytest.raises(ValueError, match="write-manifest"):
            forgetting.build_forgetting_records(wrong)


def test_report_from_answer_files_gives_accuracy_per_sample_and_no_final_answer_rate(tmp_path):
    records = [
        {"id": "gsm8k-1", "benchmark": "gsm8k", "prompt": "p", "answer": "5"},
        {"id": "gsm8k-2", "benchmark": "gsm8k", "prompt": "p", "answer": "7"},
        {"id": "mmlu-1", "benchmark": "mmlu", "prompt": "p", "answer": "C"},
        {"id": "mmlu-2", "benchmark": "mmlu", "prompt": "p", "answer": "D"},
    ]
    responses = [
        {"gsm8k-1": "Answer: 5", "gsm8k-2": "Answer: 8", "mmlu-1": "Answer: C", "mmlu-2": "Answer: D"},
        {"gsm8k-1": "it is 5", "gsm8k-2": "Answer: 7", "mmlu-1": "I think C", "mmlu-2": "Answer: A"},
    ]
    rows = [
        {"id": id_, "sample": k, "response": text, "finish_reason": "stop", "completion_tokens": 1}
        for k, sample in enumerate(responses)
        for id_, text in sample.items()
    ]
    write_answer_files(tmp_path, "org-model", {forgetting.SPLIT_NAME: records}, rows, 2)
    samples = read_answer_files(tmp_path, forgetting.SPLIT_NAME, "org-model")
    report = forgetting.build_report(records, samples, "org/model")
    assert report["model"] == "org/model"
    assert report["benchmarks"]["gsm8k"] == {
        "questions": 2,
        "samples": 2,
        "accuracy": 0.75,
        "accuracy_per_sample": [0.5, 1.0],
        "no_final_answer_rate": 0.25,
    }
    assert report["benchmarks"]["mmlu"]["accuracy_per_sample"] == [1.0, 0.0]
    assert report["benchmarks"]["mmlu"]["no_final_answer_rate"] == 0.25
    with pytest.raises(ValueError, match="no answer"):
        forgetting.build_report(records, [{"gsm8k-1": "Answer: 5"}], None)


def test_generation_reads_the_chat_template_file_and_passes_its_text(tmp_path, monkeypatch):
    records = [
        {"id": "gsm8k-1", "benchmark": "gsm8k", "prompt": "p", "answer": "5"},
        {"id": "mmlu-1", "benchmark": "mmlu", "prompt": "p", "answer": "C"},
    ]
    monkeypatch.setattr(forgetting, "build_forgetting_records", lambda: records)
    template = tmp_path / "no-reasoning.jinja"
    template.write_text("{{ messages[-1].content }}")
    seen = []

    def fake_generate_answers(**arguments):
        seen.append(arguments["chat_template"])
        return [
            {"id": r["id"], "sample": 0, "response": f"Answer: {r['answer']}", "finish_reason": "stop",
             "completion_tokens": 1}
            for r in records
        ]  # fmt: skip

    monkeypatch.setattr(forgetting, "generate_answers", fake_generate_answers)
    out = tmp_path / "out"
    argv = ["forgetting", "--model", "org/model", "--n", "1"]
    for extra, expected in (([], None), (["--chat-template", str(template)], "{{ messages[-1].content }}")):
        monkeypatch.setattr("sys.argv", [*argv, "--out", str(out / str(len(seen))), *extra])
        forgetting.main()
        assert seen[-1] == expected
    report = json.loads((out / "1" / forgetting.REPORT_NAME).read_text())
    assert report["benchmarks"]["gsm8k"]["accuracy"] == 1.0
    assert (out / "1" / forgetting.RECORDS_NAME).read_text() == forgetting.build_records_text(records)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
