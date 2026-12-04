"""Chat a model over weight_programming prompts with vLLM, and read and write the per-sample answer files that
``evaluate`` and ``baselines score`` consume. The generator runs locally or inside the Modal function."""

import json
from collections.abc import Callable
from pathlib import Path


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
    on_model_loaded: Callable[[], None] | None = None,
    chat_template: str | None = None,
    skip_special_tokens: bool = True,
) -> list[dict]:
    """Chat every record's prompt ``n`` times; one row per record and sample with its response and finish reason.
    ``chat_template`` (jinja text) replaces the tokenizer's own, e.g. to prompt a reasoning model without reasoning;
    ``skip_special_tokens=False`` keeps markers such as gpt-oss's channel tokens in the response text."""
    from vllm import LLM, SamplingParams  # noqa: PLC0415

    llm = LLM(model=model, max_model_len=max_model_len, seed=seed)
    if on_model_loaded is not None:
        on_model_loaded()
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
