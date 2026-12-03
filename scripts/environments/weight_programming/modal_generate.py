"""Generate a model's answers to the weight_programming splits with vLLM on Modal, as the scorer's input.

Run from the repo root (module form, so Modal ships the ``scripts`` package):
    modal run -m scripts.environments.weight_programming.modal_generate --splits <dir> --out <dir>
Each (split, sample) lands in ``<out>/<model-slug>__<split>__s<k>.jsonl``; score a file with
``python -m scripts.environments.weight_programming.baselines score --splits <dir> --responses <file>``."""

import json
from pathlib import Path

import modal

from scripts.environments.weight_programming.tasks import SYSTEM_PROMPT

VOLUME_PATH = "/mnt/halo"
IMAGE = "public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0"

app = modal.App("weight-programming-generate")
volume = modal.Volume.from_name("halo-runs", create_if_missing=True, version=2)
# Modal's runtime needs a ``python`` (the image ships ``python3`` only) and its own deps on sys.path, which Modal adds
# from a sitecustomize that the image's patch-loading sitecustomize (first on the baked PYTHONPATH) shadows: a .pth
# appends them after the image's packages instead. PYTHONPATH stays as baked, since it carries the vLLM patches.
image = (
    modal.Image.from_registry(IMAGE)
    .entrypoint([])
    .run_commands(
        "ln -s $(command -v python3) /usr/local/bin/python",
        "echo /__modal/deps > $(python3 -c \"import sysconfig; print(sysconfig.get_paths()['purelib'])\")/modal_deps.pth",
    )
    .env({"HF_HOME": f"{VOLUME_PATH}/hf"})
)


@app.function(image=image, gpu="H100", timeout=7200, volumes={VOLUME_PATH: volume})
def generate(
    model: str,
    records: list[dict],
    system_prompt: str,
    n: int,
    temperature: float,
    top_p: float,
    max_tokens: int,
    seed: int,
    max_model_len: int,
) -> list[dict]:
    """Chat every record's prompt ``n`` times; one row per record and sample with its response and finish reason."""
    from vllm import LLM, SamplingParams  # noqa: PLC0415

    llm = LLM(model=model, max_model_len=max_model_len, seed=seed)
    volume.commit()
    sampling = SamplingParams(n=n, temperature=temperature, top_p=top_p, max_tokens=max_tokens, seed=seed)
    conversations = [
        [{"role": "system", "content": system_prompt}, {"role": "user", "content": record["prompt"]}]
        for record in records
    ]
    rows = []
    for record, request in zip(records, llm.chat(conversations, sampling), strict=True):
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


@app.local_entrypoint()
def main(
    splits: str,
    out: str,
    model: str = "Qwen/Qwen3-4B-Instruct-2507",
    split: str = "test-id,test-ood",
    n: int = 3,
    temperature: float = 0.7,
    top_p: float = 0.95,
    max_tokens: int = 8192,
    seed: int = 0,
    max_model_len: int = 16384,
    limit: int = 0,
) -> None:
    out_dir = Path(out)
    out_dir.mkdir(parents=True, exist_ok=True)
    slug = model.strip("/").replace("/", "-")
    by_split = {}
    for name in split.split(","):
        lines = (Path(splits) / f"{name}.jsonl").read_text().splitlines()
        by_split[name] = [json.loads(line) for line in lines[: limit or None]]
    # One call for every split, so the model loads once.
    rows = generate.remote(
        model,
        [{"id": record["id"], "prompt": record["prompt"]} for records in by_split.values() for record in records],
        SYSTEM_PROMPT,
        n,
        temperature,
        top_p,
        max_tokens,
        seed,
        max_model_len,
    )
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
