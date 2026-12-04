"""Forgetting check of the weight-programming project: a model's accuracy on a fixed 200 GSM8K and 200 MMLU test
questions, so a base and a fine-tuned model can be compared. The questions are redrawn from pinned dataset
revisions and verified against ``forgetting_manifest.json``. Run from the repository root:
    python -m scripts.environments.weight_programming.forgetting --model <id> --out <dir> [--modal]"""

import argparse
import hashlib
import json
import re
from pathlib import Path

import numpy as np
from datasets import load_dataset
from huggingface_hub import HfApi

from scripts.environments.weight_programming.evaluate import generate_remotely
from scripts.environments.weight_programming.generation import (
    CHUNKS_DIR,
    DEFAULT_CHUNK_SIZE,
    generate_answers,
    model_slug,
    read_answer_files,
    validate_chunk_size,
    write_answer_files,
)

SYSTEM_PROMPT = "You are a helpful assistant."
MANIFEST_PATH = Path(__file__).with_name("forgetting_manifest.json")
RECORDS_NAME = "forgetting.jsonl"
REPORT_NAME = "forgetting_report.json"
SPLIT_NAME = "forgetting"
SAMPLE_SIZE = 200
DRAW_SEED = 0
SOURCES = {
    "gsm8k": {"dataset": "openai/gsm8k", "config": "main", "split": "test"},
    "mmlu": {"dataset": "cais/mmlu", "config": "all", "split": "test"},
}
GSM8K_INSTRUCTION = 'Solve it step by step. End with a last line of the form "Answer: <number>".'
MMLU_INSTRUCTION = 'Think briefly. End with a last line of the form "Answer: <letter>".'
ANSWER_MARKER = re.compile(r"answer\s*:", re.IGNORECASE)
NUMBER = re.compile(r"-?\$?\d[\d,]*(?:\.\d+)?")
LETTER_LINE = re.compile(r"[\s*(\[]*([A-D])(?:[).:\]*]+.*|\s*)")


def _gsm8k_record(row: int, example: dict) -> dict:
    gold = example["answer"].split("####")[-1].strip().replace(",", "")
    return {
        "id": f"gsm8k-{row}",
        "benchmark": "gsm8k",
        "prompt": f"{example['question']}\n\n{GSM8K_INSTRUCTION}",
        "answer": gold,
    }


def _mmlu_record(row: int, example: dict) -> dict:
    choices = "\n".join(f"{letter}. {text}" for letter, text in zip("ABCD", example["choices"], strict=True))
    return {
        "id": f"mmlu-{row}",
        "benchmark": "mmlu",
        "prompt": f"{example['question']}\n\n{choices}\n\n{MMLU_INSTRUCTION}",
        "answer": "ABCD"[example["answer"]],
    }


RECORD_BUILDERS = {"gsm8k": _gsm8k_record, "mmlu": _mmlu_record}


def build_records_text(records: list[dict]) -> str:
    return "".join(json.dumps(record, sort_keys=True) + "\n" for record in records)


def build_benchmark_records(name: str, revision: str) -> tuple[list[int], list[dict]]:
    """The sorted row indices and records of benchmark ``name`` at dataset ``revision``."""
    source = SOURCES[name]
    dataset = load_dataset(source["dataset"], source["config"], split=source["split"], revision=revision)
    rows = sorted(np.random.default_rng(DRAW_SEED).choice(len(dataset), SAMPLE_SIZE, replace=False).tolist())
    return rows, [RECORD_BUILDERS[name](row, dataset[row]) for row in rows]


def build_manifest(revisions: dict[str, str]) -> dict:
    """The manifest of the questions drawn at ``revisions`` (benchmark name to dataset commit sha)."""
    manifest = {}
    for name, revision in revisions.items():
        rows, records = build_benchmark_records(name, revision)
        manifest[name] = {
            **SOURCES[name],
            "revision": revision,
            "rows": rows,
            "sha256": hashlib.sha256(build_records_text(records).encode()).hexdigest(),
        }
    return manifest


def build_forgetting_records(manifest: dict | None = None) -> list[dict]:
    """The GSM8K then MMLU records drawn at the manifest's revisions. Raises when a drawn row set or the records'
    hash differs from ``manifest`` (default: ``forgetting_manifest.json``); fix it with ``--write-manifest``."""
    manifest = json.loads(MANIFEST_PATH.read_text()) if manifest is None else manifest
    records = []
    for name in SOURCES:
        rows, drawn = build_benchmark_records(name, manifest[name]["revision"])
        digest = hashlib.sha256(build_records_text(drawn).encode()).hexdigest()
        if rows != manifest[name]["rows"] or digest != manifest[name]["sha256"]:
            raise ValueError(
                f"{name} questions differ from forgetting_manifest.json: the dataset revision, numpy or the "
                "builder changed; rerun with --write-manifest to repin"
            )
        records.extend(drawn)
    return records


def _final_answer_line(response: str) -> str | None:
    """The text after the last ``Answer:`` up to the end of its line, or None without one."""
    markers = list(ANSWER_MARKER.finditer(response))
    return response[markers[-1].end() :].split("\n", 1)[0] if markers else None


def _as_number(text: str) -> float:
    return float(text.replace("$", "").replace(",", "").rstrip("."))


def score_gsm8k(response: str, gold: str) -> bool:
    """The number after the last ``Answer:`` (else the last number of the response) equals ``gold``."""
    line = _final_answer_line(response)
    after_marker = NUMBER.findall(line) if line is not None else []
    if after_marker:
        found = after_marker[0]
    else:
        everywhere = NUMBER.findall(response)
        if not everywhere:
            return False
        found = everywhere[-1]
    return abs(_as_number(found) - float(gold)) < 1e-6


def score_mmlu(response: str, gold: str) -> bool:
    """The letter after the last ``Answer:`` (alone, or followed by punctuation and text) equals ``gold``; a response with no such line is wrong."""
    line = _final_answer_line(response)
    match = LETTER_LINE.fullmatch(line) if line is not None else None
    return match is not None and match.group(1) == gold


SCORERS = {"gsm8k": score_gsm8k, "mmlu": score_mmlu}


def build_report(records: list[dict], samples: list[dict[str, str]], model: str | None) -> dict:
    """Per benchmark: accuracy averaged over samples, each sample's accuracy and the share of responses without an
    ``Answer:`` line; ``samples[k]`` maps a record id to sample ``k``'s response."""
    missing = [r["id"] for r in records if any(r["id"] not in sample for sample in samples)]
    if missing:
        raise ValueError(f"{len(missing)} records have no answer in some sample, e.g. {missing[:3]}")
    report = {}
    for name in SOURCES:
        rows = [r for r in records if r["benchmark"] == name]
        per_sample = [
            float(np.mean([SCORERS[name](sample[r["id"]], r["answer"]) for r in rows])) for sample in samples
        ]
        unmarked = [_final_answer_line(sample[r["id"]]) is None for sample in samples for r in rows]
        report[name] = {
            "questions": len(rows),
            "samples": len(samples),
            "accuracy": round(float(np.mean(per_sample)), 4),
            "accuracy_per_sample": [round(value, 4) for value in per_sample],
            "no_final_answer_rate": round(float(np.mean(unmarked)), 4),
        }
    return {"model": model, "benchmarks": report}


def format_table(report: dict) -> str:
    lines = [f"{'benchmark':<10} {'accuracy':>9} {'no answer':>10}  per-sample"]
    for name, entry in report["benchmarks"].items():
        lines.append(
            f"{name:<10} {entry['accuracy']:>9.3f} {entry['no_final_answer_rate']:>10.3f}  "
            f"{entry['accuracy_per_sample']}"
        )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, help="directory for forgetting.jsonl, the answer files and the report")
    parser.add_argument("--model", help="hub id or local path to generate with")
    parser.add_argument("--answers", type=Path, help="score the answer files in this directory instead of generating")
    parser.add_argument("--modal", action="store_true", help="generate on Modal instead of with local vLLM")
    parser.add_argument(
        "--chunk-size",
        type=int,
        default=DEFAULT_CHUNK_SIZE,
        help="records per parallel Modal container (with --modal); each chunk has its own 2-hour limit",
    )
    parser.add_argument("--write-manifest", action="store_true", help="repin forgetting_manifest.json and exit")
    parser.add_argument("--n", type=int, default=3)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--max-tokens", type=int, default=2048)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--max-model-len", type=int, default=8192)
    parser.add_argument(
        "--chat-template", type=Path, help="jinja file replacing the model's chat template; use a fresh --out for it"
    )
    args = parser.parse_args()
    validate_chunk_size(args.chunk_size)
    if args.write_manifest:
        revisions = {name: HfApi().dataset_info(source["dataset"]).sha for name, source in SOURCES.items()}
        MANIFEST_PATH.write_text(json.dumps(build_manifest(revisions), indent=2, sort_keys=True) + "\n")
        print(f"pinned the questions in {MANIFEST_PATH}")
        return
    if args.out is None:
        parser.error("--out is required")
    if (args.answers is None) == (args.model is None):
        parser.error("give exactly one of --model (generate) and --answers (score files on disk)")

    records = build_forgetting_records()
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / RECORDS_NAME).write_text(build_records_text(records))
    if args.answers is not None:
        samples = read_answer_files(args.answers, SPLIT_NAME)
    else:
        arguments = {
            "model": args.model,
            "records": [{"id": record["id"], "prompt": record["prompt"]} for record in records],
            "system_prompt": SYSTEM_PROMPT,
            "n": args.n,
            "temperature": args.temperature,
            "top_p": args.top_p,
            "max_tokens": args.max_tokens,
            "seed": args.seed,
            "max_model_len": args.max_model_len,
            "chat_template": args.chat_template.read_text() if args.chat_template else None,
        }
        rows = (
            generate_remotely(arguments, args.chunk_size, args.out / CHUNKS_DIR)
            if args.modal
            else generate_answers(**arguments)
        )
        slug = model_slug(args.model)
        write_answer_files(args.out, slug, {SPLIT_NAME: records}, rows, args.n)
        samples = read_answer_files(args.out, SPLIT_NAME, slug)

    report = build_report(records, samples, args.model)
    (args.out / REPORT_NAME).write_text(json.dumps(report, indent=2) + "\n")
    print(format_table(report))


if __name__ == "__main__":
    main()
