"""Generate a model's answers to the weight_programming splits with vLLM on Modal, as the scorer's input.

Run from the repo root (module form, so Modal ships the ``scripts`` package):
    modal run -m scripts.environments.weight_programming.modal_generate --splits <dir> --out <dir>
Each (split, sample) lands in ``<out>/<model-slug>__<split>__s<k>.jsonl``; score a file with
``python -m scripts.environments.weight_programming.baselines score --splits <dir> --responses <file>``."""

from pathlib import Path

import modal

from scripts.environments.weight_programming.generation import (
    generate_answers,
    load_split_records,
    model_slug,
    write_answer_files,
)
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
    chat_template: str | None = None,
    skip_special_tokens: bool = True,
) -> list[dict]:
    """Run ``generate_answers`` on the GPU, committing the volume once the model is cached."""
    return generate_answers(
        model,
        records,
        system_prompt,
        n,
        temperature,
        top_p,
        max_tokens,
        seed,
        max_model_len,
        on_model_loaded=volume.commit,
        chat_template=chat_template,
        skip_special_tokens=skip_special_tokens,
    )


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
    by_split = load_split_records(Path(splits), split.split(","), limit)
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
    write_answer_files(Path(out), model_slug(model), by_split, rows, n)
