"""One command that scores a model on the weight_programming splits: generate its answers (local vLLM, or the Modal
generator with ``--modal``) or re-read answers already on disk (``--answers``), then report pass@1 by split, axis and
family, parse failures, and verified best-of-n, which picks per prompt the sample whose network fits the prompt's
own visible examples best. A ``--splits`` directory without the split files is filled with the frozen splits first.
Run from the repository root:
    python -m scripts.environments.weight_programming.evaluate --model <id> --splits /tmp/wp-splits --out /tmp/wp-eval"""

import argparse
import json
from pathlib import Path

import numpy as np

from scripts.environments.weight_programming.baselines import summarize
from scripts.environments.weight_programming.generation import (
    CHUNKS_DIR,
    DEFAULT_CHUNK_SIZE,
    generate_answers,
    load_split_records,
    model_slug,
    read_answer_files,
    validate_chunk_size,
    write_answer_files,
)
from scripts.environments.weight_programming.splits import write_splits
from scripts.environments.weight_programming.tasks import SYSTEM_PROMPT, TaskSpec, score_response, visible_accuracy

REPORT_NAME = "report.json"


def pick_verified(spec: TaskSpec, responses: list[str]) -> int:
    """Index of the sample whose written network is most accurate on the prompt's visible examples. A parse failure
    ranks below any parsed answer and ties go to the earliest sample; a prompt with no examples keeps sample 0."""
    if spec.n_examples == 0:
        return 0
    scores = [visible_accuracy(spec, response) for response in responses]
    return max(range(len(responses)), key=lambda k: (-1.0 if scores[k] is None else scores[k], -k))


def build_report(records_by_split: dict[str, list[dict]], answers_by_split: dict[str, list[dict[str, str]]]) -> dict:
    """Per split: pass@1 (mean over samples of the mean reward, each sample's value listed), the breakdown of every
    sample's rows by axis and family, and the verified best-of-n pick's breakdown; ``answers_by_split[split][k]``
    maps a record id to sample ``k``'s response."""
    report = {}
    for split, records in records_by_split.items():
        samples = answers_by_split[split]
        missing = [r["id"] for r in records if any(r["id"] not in sample for sample in samples)]
        if missing:
            raise ValueError(
                f"split {split}: {len(missing)} records have no answer in some sample, e.g. {missing[:3]}"
            )
        specs = [TaskSpec.from_json(record["task"]) for record in records]
        scored = [
            [
                {"id": r["id"], "axis": r["axis"], "family": r["family"], **score_response(spec, sample[r["id"]])}
                for r, spec in zip(records, specs, strict=True)
            ]
            for sample in samples
        ]
        picks = [
            pick_verified(spec, [sample[r["id"]] for sample in samples])
            for r, spec in zip(records, specs, strict=True)
        ]
        verified = [scored[pick][i] for i, pick in enumerate(picks)]
        per_sample = [summarize(rows)["overall"]["reward"] for rows in scored]
        report[split] = {
            "prompts": len(records),
            "samples": len(samples),
            "pass_at_1": round(float(np.mean(per_sample)), 4),
            "pass_at_1_per_sample": per_sample,
            "parse_failures": sum(row["accuracy"] is None for rows in scored for row in rows),
            **summarize([row for rows in scored for row in rows]),
            "verified_best_of_n": summarize(verified),
        }
    return report


def format_table(report: dict) -> str:
    lines = [f"{'split':<10} {'pass@1':>7} {'verified':>9} {'parse fails':>12}  per-sample"]
    for split, entry in report.items():
        lines.append(
            f"{split:<10} {entry['pass_at_1']:>7.3f} {entry['verified_best_of_n']['overall']['reward']:>9.3f} "
            f"{entry['parse_failures']:>12}  {entry['pass_at_1_per_sample']}"
        )
    for split, entry in report.items():
        for title, key in (("axis", "by_axis"), ("family", "by_family")):
            lines.append(f"\n{split} by {title}: pass@1 / verified best-of-n reward")
            verified = entry["verified_best_of_n"][key]
            for name, stats in entry[key].items():
                lines.append(f"  {name:<22} {stats['reward']:>7.3f} {verified[name]['reward']:>7.3f}  n={stats['n']}")
    return "\n".join(lines)


def ensure_splits(splits: Path, names: list[str]) -> None:
    """Build the frozen splits into ``splits`` unless it already holds a file for every name in ``names``."""
    if all((splits / f"{name}.jsonl").is_file() for name in names):
        return
    print(f"no split files in {splits}: building the frozen splits there")
    write_splits(splits)


def generate_remotely(arguments: dict, chunk_size: int, cache_dir: Path) -> list[dict]:
    """Run the Modal generator for ``arguments`` (the ``generate_answers`` keywords) in chunks of ``chunk_size``
    records, cached in ``cache_dir``, which need not have vLLM here."""
    import modal  # noqa: PLC0415

    from scripts.environments.weight_programming.modal_generate import app, generate_chunked  # noqa: PLC0415

    with modal.enable_output(), app.run():
        return generate_chunked(arguments, chunk_size, cache_dir)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "--splits", type=Path, required=True, help="directory of <split>.jsonl; built there when missing"
    )
    parser.add_argument("--split", default="test-id,test-ood", help="comma-separated split names")
    parser.add_argument("--out", type=Path, required=True, help="directory for the answer files and report.json")
    parser.add_argument("--model", help="hub id or local path to generate with")
    parser.add_argument("--answers", type=Path, help="score the answer files in this directory instead of generating")
    parser.add_argument("--modal", action="store_true", help="generate on Modal instead of with local vLLM")
    parser.add_argument(
        "--chunk-size",
        type=int,
        default=DEFAULT_CHUNK_SIZE,
        help="records per parallel Modal container (with --modal); each chunk has its own 2-hour limit",
    )
    parser.add_argument("--n", type=int, default=3)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--max-tokens", type=int, default=4096)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--max-model-len", type=int, default=16384)
    parser.add_argument("--limit", type=int, default=0, help="score only the first N records of each split")
    parser.add_argument(
        "--chat-template", type=Path, help="jinja file replacing the model's chat template; use a fresh --out for it"
    )
    parser.add_argument(
        "--keep-special-tokens",
        action="store_true",
        help="keep special tokens (gpt-oss's channel markers) in the answer files, as rejection_rows needs",
    )
    args = parser.parse_args()
    validate_chunk_size(args.chunk_size)
    if (args.answers is None) == (args.model is None):
        parser.error("give exactly one of --model (generate) and --answers (score files on disk)")

    names = args.split.split(",")
    ensure_splits(args.splits, names)
    records_by_split = load_split_records(args.splits, names, args.limit)
    if args.answers is not None:
        answers_by_split = {name: read_answer_files(args.answers, name) for name in names}
    else:
        arguments = {
            "model": args.model,
            "records": [
                {"id": record["id"], "prompt": record["prompt"]}
                for records in records_by_split.values()
                for record in records
            ],
            "system_prompt": SYSTEM_PROMPT,
            "n": args.n,
            "temperature": args.temperature,
            "top_p": args.top_p,
            "max_tokens": args.max_tokens,
            "seed": args.seed,
            "max_model_len": args.max_model_len,
            "chat_template": args.chat_template.read_text() if args.chat_template else None,
            "skip_special_tokens": not args.keep_special_tokens,
        }
        rows = (
            generate_remotely(arguments, args.chunk_size, args.out / CHUNKS_DIR)
            if args.modal
            else generate_answers(**arguments)
        )
        slug = model_slug(args.model)
        write_answer_files(args.out, slug, records_by_split, rows, args.n)
        answers_by_split = {name: read_answer_files(args.out, name, slug) for name in names}

    report = build_report(records_by_split, answers_by_split)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / REPORT_NAME).write_text(json.dumps(report, indent=2) + "\n")
    print(format_table(report))


if __name__ == "__main__":
    main()
