"""Generate a model's answers to the weight_programming splits with transformers on Modal, for models no vLLM image
serves (Inkling-2-Mini). Writes the same answer files as ``modal_generate``; ``--adapter`` applies a LoRA adapter
directory on the volume. Run from the repo root (module form, so Modal ships the ``scripts`` package):
    modal run -m scripts.environments.weight_programming.modal_generate_transformers --splits <dir> --out <dir>
Score with ``python -m scripts.environments.weight_programming.evaluate --splits <dir> --answers <dir> --out <dir>``."""

import time
from pathlib import Path

import modal

from scripts.environments.weight_programming.generation import (
    CHUNKS_DIR,
    generate_in_chunks,
    load_split_records,
    model_slug,
    write_answer_files,
)
from scripts.environments.weight_programming.tasks import SYSTEM_PROMPT

VOLUME_PATH = "/mnt/halo"
IMAGE = "public.ecr.aws/whitecircle/halo:hopper-1.3.0"
REPO_ROOT = Path(__file__).resolve().parents[3]

app = modal.App("weight-programming-generate-transformers")
volume = modal.Volume.from_name("halo-runs", create_if_missing=True, version=2)
image = (
    modal.Image.from_registry(IMAGE)
    .entrypoint([])
    .run_commands(
        "ln -sf $(command -v python3) /usr/local/bin/python",
        "echo /__modal/deps > $(python3 -c \"import sysconfig; print(sysconfig.get_paths()['purelib'])\")/modal_deps.pth",
    )
    .env({"HF_HOME": f"{VOLUME_PATH}/hf", "HF_HUB_OFFLINE": "1", "PYTHONPATH": "/repo"})
    .add_local_dir(REPO_ROOT / "halo", "/repo/halo", ignore=["**/__pycache__"])
)


@app.function(image=image, gpu="H200", timeout=7200, volumes={VOLUME_PATH: volume})
def generate(
    records: list[dict],
    model: str,
    adapter: str,
    system_prompt: str,
    n: int,
    temperature: float,
    top_p: float,
    max_tokens: int,
    seed: int,
    batch_size: int,
) -> list[dict]:
    """One row per record and sample of ``records``, sampled in batches of ``batch_size`` sequences sorted by prompt
    length; ``finish_reason`` is ``length`` when the answer reached ``max_tokens``."""
    import torch  # noqa: PLC0415
    from transformers import AutoModelForImageTextToText, AutoTokenizer  # noqa: PLC0415

    from halo.model_loading.finalization import finalize_loaded_model  # noqa: PLC0415

    torch.manual_seed(seed)
    tokenizer = AutoTokenizer.from_pretrained(model)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token is None:
        tokenizer.pad_token = "<|endoftext|>"
    network = AutoModelForImageTextToText.from_pretrained(model, dtype=torch.bfloat16, device_map="cuda")
    finalize_loaded_model(network)
    if adapter:
        from peft import PeftModel  # noqa: PLC0415

        network = PeftModel.from_pretrained(network, adapter).merge_and_unload()
    network.eval()
    stop_ids = {network.generation_config.eos_token_id, tokenizer.pad_token_id}

    texts = [
        tokenizer.apply_chat_template(
            [{"role": "system", "content": system_prompt}, {"role": "user", "content": record["prompt"]}],
            tokenize=False,
            add_generation_prompt=True,
        )
        for record in records
    ]
    jobs = sorted(
        ((index, sample) for index in range(len(records)) for sample in range(n)), key=lambda j: len(texts[j[0]])
    )
    rows_by_job = {}
    started = time.monotonic()
    for start in range(0, len(jobs), batch_size):
        batch = jobs[start : start + batch_size]
        encoded = tokenizer(
            [texts[index] for index, _ in batch], return_tensors="pt", padding=True, add_special_tokens=False
        )
        encoded = encoded.to("cuda")
        with torch.no_grad():
            output = network.generate(
                **encoded, max_new_tokens=max_tokens, do_sample=True, temperature=temperature, top_p=top_p
            )
        for (index, sample), tokens in zip(batch, output[:, encoded["input_ids"].shape[1] :].tolist(), strict=True):
            end = next((position for position, token in enumerate(tokens) if token in stop_ids), None)
            kept = tokens if end is None else tokens[:end]
            rows_by_job[index, sample] = {
                "id": records[index]["id"],
                "sample": sample,
                "response": tokenizer.decode(kept, skip_special_tokens=True),
                "finish_reason": "length" if end is None else "stop",
                "completion_tokens": len(kept),
            }
        print(f"{len(rows_by_job)}/{len(jobs)} answers after {time.monotonic() - started:.0f}s", flush=True)
    # In record order: generate_in_chunks matches a chunk's rows to it by their first record id.
    return [rows_by_job[job] for job in sorted(rows_by_job)]


@app.local_entrypoint()
def main(
    splits: str,
    out: str,
    model: str = "thinkingmachines/Inkling-2-Mini",
    adapter: str = "",
    split: str = "test-id,test-ood",
    n: int = 3,
    temperature: float = 0.7,
    top_p: float = 0.95,
    max_tokens: int = 4096,
    seed: int = 0,
    limit: int = 0,
    chunk_size: int = 80,
    batch_size: int = 40,  # eager attention: prefill scores of ~1.4k-token prompts outgrow an H200 near 100
) -> None:
    by_split = load_split_records(Path(splits), split.split(","), limit)
    arguments = {
        "model": model,
        "adapter": adapter,
        "records": [
            {"id": record["id"], "prompt": record["prompt"]} for records in by_split.values() for record in records
        ],
        "system_prompt": SYSTEM_PROMPT,
        "n": n,
        "temperature": temperature,
        "top_p": top_p,
        "max_tokens": max_tokens,
        "seed": seed,
        "batch_size": batch_size,
    }

    def map_chunks(chunks: list[list[dict]], shared: dict):
        return generate.map(chunks, kwargs=shared, order_outputs=False, return_exceptions=True)

    rows = generate_in_chunks(arguments, chunk_size, Path(out) / CHUNKS_DIR, map_chunks)
    write_answer_files(Path(out), model_slug(adapter or model), by_split, rows, n)
