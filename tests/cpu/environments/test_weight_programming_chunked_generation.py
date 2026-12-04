#!/usr/bin/env python
"""Weight-programming chunked generation: records split into chunks and rejoin in the unchunked row order, a failed
chunk raises naming itself with no rows, the chunk size is validated and only hub ids are downloaded."""

import pytest

from scripts.environments.weight_programming.generation import (
    build_record_chunks,
    generate_in_chunks,
    is_hub_model,
    validate_chunk_size,
    write_answer_files,
)

N_SAMPLES = 2


def _records(count: int) -> list[dict]:
    return [{"id": f"r{i}", "prompt": f"p{i}"} for i in range(count)]


def _rows(records: list[dict]) -> list[dict]:
    return [
        {"id": r["id"], "sample": s, "response": f"{r['id']}-{s}", "finish_reason": "stop", "completion_tokens": 1}
        for r in records
        for s in range(N_SAMPLES)
    ]


SHARED = {"model": "m", "system_prompt": "s", "n": N_SAMPLES, "seed": 0}


def _arguments(count: int, **overrides) -> dict:
    return {**SHARED, **overrides, "records": _records(count)}


def _fake_map(calls: list, order=lambda results: results, fail: tuple = ()):
    """A ``map_chunks`` yielding each chunk's rows (an exception for a chunk whose first id is in ``fail``)."""

    def map_chunks(chunks, shared):
        calls.append([chunk[0]["id"] for chunk in chunks])
        results = [TimeoutError("timed out") if chunk[0]["id"] in fail else _rows(chunk) for chunk in chunks]
        return order(results)

    return map_chunks


@pytest.mark.parametrize(("count", "chunk_size"), [(7, 3), (6, 3), (5, 5), (5, 100), (1, 1)])
def test_out_of_order_chunks_merge_in_the_unchunked_row_order(tmp_path, count, chunk_size):
    rows = generate_in_chunks(_arguments(count), chunk_size, tmp_path, _fake_map([], order=lambda r: r[::-1]))
    assert rows == _rows(_records(count))


def test_a_failed_chunk_keeps_the_finished_ones_and_names_only_itself(tmp_path):
    with pytest.raises(RuntimeError, match=r"(?s)1 of 3.*chunk 1 \(records r3 \.\. r5\).*timed out") as error:
        generate_in_chunks(_arguments(7), 3, tmp_path, _fake_map([], fail=("r3",)))
    assert "chunk 0" not in str(error.value) and "chunk 2" not in str(error.value)
    assert sorted(path.name[:9] for path in tmp_path.glob("chunk-*.jsonl")) == ["chunk-000", "chunk-002"]


def test_a_rerun_maps_only_the_missing_chunk_and_matches_a_one_shot_run(tmp_path):
    first_calls, rerun_calls = [], []
    with pytest.raises(RuntimeError):
        generate_in_chunks(_arguments(7), 3, tmp_path, _fake_map(first_calls, fail=("r3",)))
    rows = generate_in_chunks(_arguments(7), 3, tmp_path, _fake_map(rerun_calls))
    assert first_calls == [["r0", "r3", "r6"]] and rerun_calls == [["r3"]]
    assert rows == generate_in_chunks(_arguments(7), 3, tmp_path / "fresh", _fake_map([]))


def test_changed_settings_or_records_reuse_no_cached_chunk(tmp_path):
    generate_in_chunks(_arguments(4), 2, tmp_path, _fake_map([]))
    for changed in (_arguments(4, seed=1), {**_arguments(4), "records": _records(5)[1:]}):
        calls = []
        generate_in_chunks(changed, 2, tmp_path, _fake_map(calls))
        assert calls == [[changed["records"][0]["id"], changed["records"][2]["id"]]]


def test_no_temporary_file_is_left_and_a_killed_write_is_not_a_cached_chunk(tmp_path):
    generate_in_chunks(_arguments(4), 2, tmp_path, _fake_map([]))
    assert not list(tmp_path.glob("*.tmp"))
    (tmp_path / "chunk-009-deadbeefdead.tmp").write_text("{")
    calls = []
    generate_in_chunks(_arguments(4), 2, tmp_path, _fake_map(calls))
    assert calls == []


def test_a_failed_run_writes_no_answer_files(tmp_path):
    out = tmp_path / "out"
    with pytest.raises(RuntimeError):
        rows = generate_in_chunks(_arguments(4), 2, tmp_path / "chunks", _fake_map([], fail=("r0",)))
        write_answer_files(out, "m", {"split": _records(4)}, rows, N_SAMPLES)
    assert not out.exists()


@pytest.mark.parametrize("chunk_size", [0, -4])
def test_chunk_size_below_one_is_rejected(chunk_size):
    with pytest.raises(ValueError, match="chunk_size must be at least 1"):
        validate_chunk_size(chunk_size)
    with pytest.raises(ValueError, match="chunk_size must be at least 1"):
        build_record_chunks(_records(3), chunk_size)


@pytest.mark.parametrize(
    ("model", "download"),
    [
        ("Qwen/Qwen3-4B-Instruct-2507", True),
        ("openai/gpt-oss-20b", True),
        ("/mnt/halo/runs/sft-1/merged", False),
        ("/mnt/halo-other/model", True),
        ("/mnt/halo", True),
    ],
)
def test_only_hub_ids_are_downloaded(model, download):
    assert is_hub_model(model, "/mnt/halo") is download


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
