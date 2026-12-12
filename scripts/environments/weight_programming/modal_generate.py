"""Generate a model's answers to the weight_programming splits with vLLM on Modal, as the scorer's input.

Run from the repo root (module form, so Modal ships the ``scripts`` package):
    modal run -m scripts.environments.weight_programming.modal_generate --splits <dir> --out <dir>
Each (split, sample) lands in ``<out>/<model-slug>__<split>__s<k>.jsonl``; score a file with
``python -m scripts.environments.weight_programming.baselines score --splits <dir> --responses <file>``."""

from pathlib import Path

import modal
from huggingface_hub import snapshot_download

from scripts.environments.weight_programming.generation import (
    CHUNKS_DIR,
    DEFAULT_CHUNK_SIZE,
    generate_answers,
    generate_in_chunks,
    is_hub_model,
    load_split_records,
    model_slug,
    write_answer_files,
)
from scripts.environments.weight_programming.modal_inkling2_loop import vllm_image as inkling2_loop_image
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


# The chunks only read the model cache that ``download_model`` filled, so parallel containers never write to it.
generate_image = image.env({"HF_HUB_OFFLINE": "1"})


@app.function(image=image, timeout=3600, volumes={VOLUME_PATH: volume})
def download_model(model: str) -> None:
    """Cache the hub model ``model`` in the volume's HF_HOME and commit it for the chunks that start afterwards."""
    snapshot_download(
        model,
        allow_patterns=["*.json", "*.safetensors", "*.txt", "*.jinja", "*.model", "*.tiktoken"],
        ignore_patterns=["original/*", "metal/*"],
    )
    volume.commit()


def _generate(
    records: list[dict],
    model: str,
    system_prompt: str,
    n: int,
    temperature: float,
    top_p: float,
    max_tokens: int,
    seed: int,
    max_model_len: int,
    chat_template: str | None = None,
    skip_special_tokens: bool = True,
    engine: str = "vllm",
) -> list[dict]:
    """Run ``generate_answers`` on one chunk of records on the GPU."""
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
        chat_template=chat_template,
        skip_special_tokens=skip_special_tokens,
        text_only=engine == "inkling2-loop",
    )


# One function per engine: Modal fixes a function's image and GPU when it is declared. ``inkling2-loop`` is vLLM's
# Inkling 2 build with the vllm_inkling2_loop plugin (Inkling-2-Mini), whose quantized expert kernels need Blackwell.
GENERATORS = {
    "vllm": app.function(
        image=generate_image, gpu="H100", timeout=7200, volumes={VOLUME_PATH: volume}, name="generate"
    )(_generate),
    "inkling2-loop": app.function(
        image=inkling2_loop_image,
        gpu="B200",
        timeout=7200,
        volumes={VOLUME_PATH: volume},
        name="generate_inkling2_loop",
    )(_generate),
}


def generate_chunked(arguments: dict, chunk_size: int, cache_dir: Path) -> list[dict]:
    """``generate_in_chunks`` with ``generate`` chunks mapped in parallel after one model download. Call inside a
    Modal app run."""

    def map_chunks(chunks: list[list[dict]], shared: dict):
        if is_hub_model(shared["model"], VOLUME_PATH):
            download_model.remote(shared["model"])
        generator = GENERATORS[shared.get("engine", "vllm")]
        return generator.map(chunks, kwargs=shared, order_outputs=False, return_exceptions=True)

    return generate_in_chunks(arguments, chunk_size, cache_dir, map_chunks)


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
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    engine: str = "vllm",
    keep_special_tokens: bool = False,
) -> None:
    if engine not in GENERATORS:
        raise ValueError(f"--engine must be one of {sorted(GENERATORS)}, got {engine!r}")
    by_split = load_split_records(Path(splits), split.split(","), limit)
    arguments = {
        "model": model,
        "records": [
            {"id": record["id"], "prompt": record["prompt"]} for records in by_split.values() for record in records
        ],
        "system_prompt": SYSTEM_PROMPT,
        "n": n,
        "temperature": temperature,
        "top_p": top_p,
        "max_tokens": max_tokens,
        "seed": seed,
        "max_model_len": max_model_len,
        "engine": engine,
        "skip_special_tokens": not keep_special_tokens,
    }
    rows = generate_chunked(arguments, chunk_size, Path(out) / CHUNKS_DIR)
    write_answer_files(Path(out), model_slug(model), by_split, rows, n)
