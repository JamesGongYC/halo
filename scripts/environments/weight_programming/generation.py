"""Chat a model over weight_programming prompts with vLLM, and read and write the per-sample answer files that
``evaluate`` and ``baselines score`` consume. The generator runs locally or inside the Modal function."""

import hashlib
import json
from collections.abc import Callable, Iterable
from pathlib import Path

# Each Modal chunk pays minutes of container start and model load, so a chunk holds enough records to amortize that.
DEFAULT_CHUNK_SIZE = 200
CHUNKS_DIR = "chunks"


def generate_answers(
    model: str,
    records: list[dict],
    system_prompt: str,
    n: int,
    temperature: float,
    top_p: float,
    max_tokens: int,
    seed: int,
    max_model_len: int,
    chat_template: str | None = None,
    skip_special_tokens: bool = True,
    text_only: bool = False,
) -> list[dict]:
    """Chat every record's prompt ``n`` times; one row per record and sample with its response and finish reason.
    ``chat_template`` (jinja text) replaces the tokenizer's own, e.g. to prompt a reasoning model without reasoning;
    ``skip_special_tokens=False`` keeps markers such as gpt-oss's channel tokens in the response text;
    ``text_only`` builds the engine with no image inputs, which the ``vllm_inkling2_loop`` model requires."""
    from vllm import LLM, SamplingParams  # noqa: PLC0415

    engine_options = {"limit_mm_per_prompt": {"image": 0}} if text_only else {}
    llm = LLM(model=model, max_model_len=max_model_len, seed=seed, **engine_options)
    sampling = SamplingParams(
        n=n,
        temperature=temperature,
        top_p=top_p,
        max_tokens=max_tokens,
        seed=seed,
        skip_special_tokens=skip_special_tokens,
    )
    conversations = [
        [{"role": "system", "content": system_prompt}, {"role": "user", "content": record["prompt"]}]
        for record in records
    ]
    rows = []
    for record, request in zip(records, llm.chat(conversations, sampling, chat_template=chat_template), strict=True):
        for sample, completion in enumerate(request.outputs):
            rows.append(
                {
                    "id": record["id"],
                    "sample": sample,
                    "response": completion.text,
                    "finish_reason": completion.finish_reason,
                    "completion_tokens": len(completion.token_ids),
                }
            )
    return rows


def validate_chunk_size(chunk_size: int) -> None:
    """Raise unless ``chunk_size`` (records per Modal chunk) is at least 1."""
    if chunk_size < 1:
        raise ValueError(f"chunk_size must be at least 1, got {chunk_size}")


def build_record_chunks(records: list[dict], chunk_size: int) -> list[list[dict]]:
    """``records`` split in order into consecutive chunks of ``chunk_size`` (the last may be shorter)."""
    validate_chunk_size(chunk_size)
    return [records[start : start + chunk_size] for start in range(0, len(records), chunk_size)]


def _chunk_path(cache_dir: Path, index: int, shared: dict, chunk: list[dict]) -> Path:
    """The chunk's cache file; its key hashes the generation settings and the chunk's record ids, so a changed
    setting or record set never reuses a file."""
    payload = json.dumps([shared, [record["id"] for record in chunk]], sort_keys=True)
    return cache_dir / f"chunk-{index:03d}-{hashlib.sha256(payload.encode()).hexdigest()[:12]}.jsonl"


def generate_in_chunks(
    arguments: dict,
    chunk_size: int,
    cache_dir: Path,
    map_chunks: Callable[[list[list[dict]], dict], Iterable[list[dict] | Exception]],
) -> list[dict]:
    """``generate_answers`` rows for ``arguments`` (its keywords), joined in chunk order. Each chunk's rows are
    cached in ``cache_dir`` as they arrive, and only chunks with no cache file go to ``map_chunks(chunks, shared)``
    (``shared``: ``arguments`` without records), which yields each result, in any order, as rows or an exception.
    Raises, naming every chunk still missing, so a rerun generates only those."""
    chunks = build_record_chunks(arguments["records"], chunk_size)
    shared = {key: value for key, value in arguments.items() if key != "records"}
    paths = [_chunk_path(cache_dir, index, shared, chunk) for index, chunk in enumerate(chunks)]
    missing = [index for index, path in enumerate(paths) if not path.exists()]
    errors = []
    if missing:
        cache_dir.mkdir(parents=True, exist_ok=True)
        by_first_id = {chunks[index][0]["id"]: index for index in missing}
        for result in map_chunks([chunks[index] for index in missing], shared):
            if isinstance(result, Exception):
                errors.append(repr(result))
                continue
            path = paths[by_first_id[result[0]["id"]]]
            temp = path.with_suffix(".tmp")
            temp.write_text("".join(json.dumps(row) + "\n" for row in result))
            temp.replace(path)
    absent = [
        f"chunk {index} (records {chunks[index][0]['id']} .. {chunks[index][-1]['id']})"
        for index in missing
        if not paths[index].exists()
    ]
    if absent:
        raise RuntimeError(
            f"{len(absent)} of {len(chunks)} generation chunks have no rows: {'; '.join(absent)}; errors: {errors}. "
            f"Finished chunks are cached in {cache_dir}: rerun with the same --out to generate only these."
        )
    return [json.loads(line) for path in paths for line in path.read_text().splitlines()]


def is_hub_model(model: str, volume_root: str) -> bool:
    """Whether ``model`` is a hub id to cache first; a path under ``volume_root`` is read in place."""
    return not model.startswith(f"{volume_root.rstrip('/')}/")


def model_slug(model: str) -> str:
    return model.strip("/").replace("/", "-")


def load_split_records(splits: Path, names: list[str], limit: int = 0) -> dict[str, list[dict]]:
    """The first ``limit`` records (all when 0) of each named split file in ``splits``."""
    by_split = {}
    for name in names:
        lines = (splits / f"{name}.jsonl").read_text().splitlines()
        by_split[name] = [json.loads(line) for line in lines[: limit or None]]
    return by_split


def write_answer_files(out_dir: Path, slug: str, by_split: dict[str, list[dict]], rows: list[dict], n: int) -> None:
    """Write ``<slug>__<split>__s<k>.jsonl`` for every split and sample from ``generate_answers`` rows and print
    each split's completion-length summary."""
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, records in by_split.items():
        ids = {record["id"] for record in records}
        split_rows = [row for row in rows if row["id"] in ids]
        for sample in range(n):
            kept = [
                {k: row[k] for k in ("id", "response", "finish_reason", "completion_tokens")}
                for row in split_rows
                if row["sample"] == sample
            ]
            (out_dir / f"{slug}__{name}__s{sample}.jsonl").write_text("".join(json.dumps(row) + "\n" for row in kept))
        tokens = [row["completion_tokens"] for row in split_rows]
        truncated = sum(row["finish_reason"] == "length" for row in split_rows) / len(split_rows)
        print(
            f"{name}: {len(records)} records x {n} samples, completion tokens mean {sum(tokens) / len(tokens):.0f} "
            f"max {max(tokens)}, finished by length {truncated:.3f}"
        )


def read_answer_files(directory: Path, split: str, slug: str | None = None) -> list[dict[str, str]]:
    """Per sample index, ``{id: response}`` from ``<slug>__<split>__s<k>.jsonl`` files in ``directory``. Without
    ``slug`` the files must come from one model; raises when none match, several models match or a sample is missing."""
    suffix = f"__{split}__s"
    found: dict[str, dict[int, Path]] = {}
    for path in directory.glob(f"*{suffix}*.jsonl"):
        model_part, _, sample = path.stem.rpartition(suffix)
        if sample.isdigit() and (slug is None or model_part == slug):
            found.setdefault(model_part, {})[int(sample)] = path
    if not found:
        raise FileNotFoundError(f"no *{suffix}<k>.jsonl answer file for slug {slug!r} in {directory}")
    if len(found) > 1:
        raise ValueError(
            f"answer files of several models in {directory}: {sorted(found)}; keep one model per directory"
        )
    paths = next(iter(found.values()))
    if sorted(paths) != list(range(len(paths))):
        raise ValueError(f"sample files of split {split} are not s0..s{len(paths) - 1}: {sorted(paths)}")
    return [
        {answer["id"]: answer["response"] for answer in map(json.loads, paths[k].read_text().splitlines())}
        for k in sorted(paths)
    ]
