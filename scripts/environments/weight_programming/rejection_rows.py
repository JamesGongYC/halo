"""SFT rows from a model's own correct answers to train tasks: per record, up to ``per_task`` samples whose final
answer scores reward 1.0 (the first ones, or the shortest with ``--shortest``), split into the reasoning and the final
answer (``content``) by the model's turn format (``--turn-format``: gpt-oss harmony, Inkling, or plain for Qwen3 Instruct).
Reads only a training split (train, or train-arch with ``--split train-arch``), so no eval task can reach the rows.
Run from the repository root on answer files that ``evaluate --split <split> --keep-special-tokens`` wrote:
    python -m scripts.environments.weight_programming.rejection_rows --answers <dir> --splits <dir> --out rows.jsonl"""

import argparse
import json
import re
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from scripts.environments.weight_programming.generation import load_split_records, read_answer_files
from scripts.environments.weight_programming.tasks import SYSTEM_PROMPT, TaskSpec, score_response

# The splits rows may come from: train, and train-arch (#108), its tasks in changed networks.
TRAIN_SPLITS = ("train", "train-arch")
# A served gpt-oss turn: one analysis message, then the final message; the stop token may be cut from the text.
HARMONY_TURN = re.compile(
    r"^<\|channel\|>analysis<\|message\|>(?P<analysis>.*?)<\|end\|>"
    r"<\|start\|>assistant<\|channel\|>final<\|message\|>(?P<final>.*?)(?:<\|return\|>)?$",
    re.DOTALL,
)
# A served Inkling model message (vLLM may echo its opening <|message_model|>): a thinking segment, then the text
# segment; the closing marker and stop token may be cut from the text.
INKLING_TURN = re.compile(
    r"^(?:<\|message_model\|>)?<\|content_thinking\|>(?P<analysis>.*?)<\|end_message\|>"
    r"<\|message_model\|><\|content_text\|>(?P<final>.*?)(?:<\|end_message\|>)?(?:<\|[a-z_]+\|>)?$",
    re.DOTALL,
)
SKIPS = ("unsplit", "wrong", "too_long")


def split_harmony_turn(response: str) -> tuple[str, str] | None:
    """The (analysis, final) texts of one served gpt-oss turn, or None when ``response`` is not exactly one analysis
    message followed by one final message."""
    match = HARMONY_TURN.match(response.strip())
    if match is None or "<|" in match["analysis"] or "<|" in match["final"]:
        return None
    return match["analysis"].strip(), match["final"].strip()


def split_inkling_turn(response: str) -> tuple[str, str] | None:
    """The (thinking, text) of one served Inkling model message, or None when ``response`` is not exactly one thinking
    segment followed by one text segment."""
    match = INKLING_TURN.match(response.strip())
    if match is None or "<|" in match["analysis"] or "<|" in match["final"]:
        return None
    return match["analysis"].strip(), match["final"].strip()


def split_plain_turn(response: str) -> tuple[str, str] | None:
    """The ("", answer) of a model with no reasoning channel: the whole stripped ``response``, or None when it is
    empty."""
    answer = response.strip()
    return ("", answer) if answer else None


@dataclass(frozen=True)
class TurnFormat:
    """How to split a served turn, and the assistant message key the model's chat template reads its reasoning from
    (None when the model has no reasoning channel)."""

    split: Callable[[str], tuple[str, str] | None]
    reasoning_key: str | None


TURN_FORMATS = {
    "harmony": TurnFormat(split_harmony_turn, "thinking"),
    "inkling": TurnFormat(split_inkling_turn, "reasoning_content"),
    "plain": TurnFormat(split_plain_turn, None),
}


def build_rejection_rows(
    records: list[dict],
    samples: list[dict[str, str]],
    per_task: int,
    max_chars: int,
    shortest: bool = False,
    turn_format: TurnFormat = TURN_FORMATS["harmony"],
) -> tuple[list[dict], dict[str, int]]:
    """Rows of up to ``per_task`` usable samples of each record, the first in sample order or, with ``shortest``, the
    shortest analysis + final (which counters the length drift of training on long samples), and the count of every
    sample skipped per reason: ``unsplit`` (no clean analysis/final split), ``wrong`` (final answer below reward 1.0)
    or ``too_long`` (analysis and final longer than ``max_chars`` together)."""
    rows, skipped = [], dict.fromkeys(SKIPS, 0)
    for record in records:
        if record["split"] not in TRAIN_SPLITS:
            raise ValueError(
                f"record {record['id']} is from split {record['split']!r}; rows come from training splits only "
                f"{TRAIN_SPLITS}"
            )
        spec = TaskSpec.from_json(record["task"])
        usable = []
        for sample, responses in enumerate(samples):
            parts = turn_format.split(responses[record["id"]])
            if parts is None:
                skipped["unsplit"] += 1
                continue
            analysis, final = parts
            if len(analysis) + len(final) > max_chars:
                skipped["too_long"] += 1
                continue
            if score_response(spec, final)["reward"] < 1.0:
                skipped["wrong"] += 1
                continue
            usable.append((sample, analysis, final))
        if shortest:
            usable.sort(key=lambda kept: (len(kept[1]) + len(kept[2]), kept[0]))
        for sample, analysis, final in usable[:per_task]:
            assistant = {"role": "assistant", "content": final}
            if turn_format.reasoning_key is not None:
                assistant[turn_format.reasoning_key] = analysis
            rows.append(
                {
                    "id": f"{record['id']}-s{sample}",
                    "family": record["family"],
                    "axis": record["axis"],
                    "messages": [
                        {"role": "system", "content": SYSTEM_PROMPT},
                        {"role": "user", "content": record["prompt"]},
                        assistant,
                    ],
                }
            )
    return rows, skipped


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--answers", type=Path, required=True, help="directory of <slug>__<split>__s<k>.jsonl files")
    parser.add_argument("--splits", type=Path, required=True, help="directory holding <split>.jsonl")
    parser.add_argument("--split", default="train", choices=TRAIN_SPLITS, help="the training split answered")
    parser.add_argument("--out", type=Path, required=True, help="JSONL file for the SFT rows")
    parser.add_argument("--model-slug", help="the model of the answer files when the directory holds several")
    parser.add_argument("--per-task", type=int, default=2, help="most rows kept from one task")
    parser.add_argument(
        "--max-chars", type=int, default=32000, help="longest analysis + final kept, in characters (~8k tokens)"
    )
    parser.add_argument(
        "--shortest", action="store_true", help="keep the shortest correct samples of a task, not the first ones"
    )
    parser.add_argument(
        "--turn-format", default="harmony", choices=sorted(TURN_FORMATS), help="the model's turn layout"
    )
    args = parser.parse_args()
    samples = read_answer_files(args.answers, args.split, args.model_slug)
    answered = set.intersection(*(set(sample) for sample in samples))
    records = [
        record for record in load_split_records(args.splits, [args.split])[args.split] if record["id"] in answered
    ]
    rows, skipped = build_rejection_rows(
        records, samples, args.per_task, args.max_chars, args.shortest, TURN_FORMATS[args.turn_format]
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("".join(json.dumps(row) + "\n" for row in rows))
    tasks = len({row["id"].rsplit("-s", 1)[0] for row in rows})
    print(f"{len(rows)} rows from {tasks} of {len(records)} {args.split} tasks; skipped {skipped}")


if __name__ == "__main__":
    main()
