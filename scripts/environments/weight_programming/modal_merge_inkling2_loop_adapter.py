"""Fold an attention LoRA adapter trained on Inkling-2-Mini into a copy of the release checkpoint, under the
release's own names, so vLLM (``vllm_inkling2_loop``) serves the fine-tuned model over the shipped quantized experts.
Runs on a Modal CPU container; the adapter and the output live on the volume:
    modal run -m scripts.environments.weight_programming.modal_merge_inkling2_loop_adapter \
        --adapter /mnt/halo/runs/<run>/checkpoint/checkpoint-<step> --out /mnt/halo/runs/<run>/merged-native"""

import re

import modal

MODEL = "thinkingmachines/Inkling-2-Mini"
IMAGE = "public.ecr.aws/whitecircle/halo:hopper-1.3.0"
VOLUME_PATH = "/mnt/halo"
# transformers' Inkling 2 attention module -> the release's tensor (conversion_mapping's renames, no transposes).
RELEASE_PROJECTIONS = {
    "q_proj.linear": "wq_du",
    "k_proj.linear": "wk_dv",
    "v_proj.linear": "wv_dv",
    "relative_position_bias.linear": "wr_du",
    "o_proj.linear": "wo_ud",
}
ADAPTER_KEY = re.compile(
    r"^base_model\.model\.model\.language_model\.layers\.(\d+)\.self_attn\.(.+)\.lora_([AB])\.weight$"
)

app = modal.App("merge-inkling2-loop-adapter")
volume = modal.Volume.from_name("halo-runs", version=2)
image = (
    modal.Image.from_registry(IMAGE)
    .entrypoint([])
    .run_commands(
        "ln -sf $(command -v python3) /usr/local/bin/python",
        "echo /__modal/deps > $(python3 -c \"import sysconfig; print(sysconfig.get_paths()['purelib'])\")/modal_deps.pth",
    )
    .env({"HF_HOME": f"{VOLUME_PATH}/hf", "HF_HUB_OFFLINE": "1"})
)


def release_key(adapter_key: str) -> tuple[str, str]:
    """``(release tensor name, "A" | "B")`` of one PEFT adapter key; raises on a module the release does not name."""
    match = ADAPTER_KEY.match(adapter_key)
    if match is None or match.group(2) not in RELEASE_PROJECTIONS:
        raise ValueError(
            f"adapter key {adapter_key!r} is not a text-tower attention LoRA weight; only "
            f"{sorted(RELEASE_PROJECTIONS)} fold into the release (expert adapters do not merge into packed experts)"
        )
    layer, module, side = match.groups()
    return f"model.llm.layers.{layer}.attn.{RELEASE_PROJECTIONS[module]}.weight", side


@app.function(image=image, cpu=8, memory=98304, timeout=3600, volumes={VOLUME_PATH: volume})
def merge(adapter: str, out: str) -> str:
    """Write the release with every adapted attention weight replaced by ``W + (alpha / r) * B @ A`` (fp32, cast back
    to the weight's dtype) into ``out``; raises on a missing or mis-shaped target before writing."""
    import json  # noqa: PLC0415
    import shutil  # noqa: PLC0415
    from pathlib import Path  # noqa: PLC0415

    import torch  # noqa: PLC0415
    from huggingface_hub import snapshot_download  # noqa: PLC0415
    from safetensors import safe_open  # noqa: PLC0415
    from safetensors.torch import load_file, save_file  # noqa: PLC0415

    config = json.loads((Path(adapter) / "adapter_config.json").read_text())
    if config.get("use_dora") or config.get("use_rslora"):
        raise ValueError("DoRA and rsLoRA adapters are not supported: their scaling is not alpha / r")
    scale = config["lora_alpha"] / config["r"]
    pairs: dict[str, dict[str, torch.Tensor]] = {}
    for key, tensor in load_file(str(Path(adapter) / "adapter_model.safetensors")).items():
        name, side = release_key(key)
        pairs.setdefault(name, {})[side] = tensor
    incomplete = sorted(name for name, sides in pairs.items() if set(sides) != {"A", "B"})
    if incomplete:
        raise ValueError(f"adapter holds only one LoRA side for {incomplete}")

    release = Path(snapshot_download(MODEL))
    out_dir = Path(out)
    if out_dir.exists():
        raise FileExistsError(f"{out_dir} exists; pick a new --out")
    index = json.loads((release / "model.safetensors.index.json").read_text())["weight_map"]
    missing = sorted(name for name in pairs if name not in index)
    if missing:
        raise KeyError(f"the release stores no tensor named {missing[:3]} ({len(missing)} in all)")

    out_dir.mkdir(parents=True)
    for item in release.iterdir():
        if item.is_dir():
            shutil.copytree(item, out_dir / item.name)
        elif not item.name.endswith(".safetensors") or item.name == "mtp.safetensors":
            shutil.copy(item, out_dir / item.name, follow_symlinks=True)
    for shard in sorted(set(index.values())):
        with safe_open(str(release / shard), framework="pt") as handle:
            metadata = handle.metadata()
            tensors = {key: handle.get_tensor(key) for key in handle.keys()}  # noqa: SIM118 (safe_open is no dict)
        for name in (name for name in pairs if index[name] == shard):
            weight, lora_a, lora_b = tensors[name], pairs[name]["A"], pairs[name]["B"]
            if weight.shape != (lora_b.shape[0], lora_a.shape[1]):
                raise ValueError(
                    f"{name}: weight {tuple(weight.shape)} vs LoRA B@A {lora_b.shape[0]}x{lora_a.shape[1]}"
                )
            tensors[name] = (weight.float() + scale * (lora_b.float() @ lora_a.float())).to(weight.dtype)
        save_file(tensors, str(out_dir / shard), metadata=metadata)
    volume.commit()
    return f"merged {len(pairs)} attention weights (scale {scale}) into {out_dir}"


@app.local_entrypoint()
def main(adapter: str, out: str) -> None:
    print(merge.remote(adapter, out))
