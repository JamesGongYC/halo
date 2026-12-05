"""Average fine-tunes of one base into one model (a weight soup): every floating tensor is the elementwise mean of the
same tensor in each model, computed in fp32 and saved in the first model's dtype. One output shard is built at a time,
so memory holds a shard, not the model. The models must have the same tensor names, shapes and dtypes. The
tokenizer, config and chat template files come from the first model; ``soup_provenance.json`` lists the models.
    python -m scripts.environments.weight_programming.soup --models <dir>,<dir>,<dir> --out <dir>
``modal_soup.py`` runs it on Modal, on models in the ``halo-runs`` volume."""

import argparse
import json
import shutil
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file

INDEX = "model.safetensors.index.json"
SINGLE = "model.safetensors"
# Files that describe one training run, not the soup.
SKIPPED = {"README.md", "training_provenance.json", "original_adapter_config"}
PROVENANCE = "soup_provenance.json"


def weight_map(model: Path) -> dict[str, str]:
    """Tensor name to the safetensors file in ``model`` that holds it."""
    if (model / INDEX).is_file():
        return json.loads((model / INDEX).read_text())["weight_map"]
    with safe_open(model / SINGLE, "pt") as handle:
        return dict.fromkeys(handle.keys(), SINGLE)


def soup_models(models: list[Path], out: Path) -> dict[str, int]:
    """Write the soup of ``models`` to ``out``; return how many tensors were averaged and how many copied unchanged
    (integer tensors, which must be equal in every model)."""
    if len(models) < 2:
        raise ValueError("a soup needs at least two models")
    maps = [weight_map(model) for model in models]
    for model, names in zip(models[1:], maps[1:], strict=True):
        if names.keys() != maps[0].keys():
            raise ValueError(f"{model} has different tensor names from {models[0]}")
    out.mkdir(parents=True, exist_ok=True)
    counts = {"averaged": 0, "copied": 0}
    for shard in sorted(set(maps[0].values())):
        tensors, metadata = {}, None
        with safe_open(models[0] / shard, "pt") as first:
            metadata = first.metadata()
            for name in [name for name, file in maps[0].items() if file == shard]:
                reference = first.get_tensor(name)
                others = []
                for model, names in zip(models[1:], maps[1:], strict=True):
                    with safe_open(model / names[name], "pt") as handle:
                        others.append(handle.get_tensor(name))
                for model, tensor in zip(models[1:], others, strict=True):
                    if tensor.shape != reference.shape or tensor.dtype != reference.dtype:
                        raise ValueError(
                            f"{name} in {model} is {tensor.dtype} {tuple(tensor.shape)}, "
                            f"not {reference.dtype} {tuple(reference.shape)}"
                        )
                if reference.is_floating_point():
                    total = reference.to(torch.float32)
                    for tensor in others:
                        total += tensor.to(torch.float32)
                    tensors[name] = (total / len(models)).to(reference.dtype)
                    counts["averaged"] += 1
                else:
                    if any(not torch.equal(tensor, reference) for tensor in others):
                        raise ValueError(f"integer tensor {name} differs between models")
                    tensors[name] = reference
                    counts["copied"] += 1
        save_file(tensors, out / shard, metadata=metadata)
    for path in models[0].iterdir():
        if path.is_file() and path.suffix != ".safetensors" and path.name not in SKIPPED:
            shutil.copy2(path, out / path.name)
    provenance = {"soup_of": [str(model) for model in models], "method": "elementwise mean in fp32", **counts}
    for model in models:
        if (model / "training_provenance.json").is_file():
            provenance.setdefault("training_provenance", {})[str(model)] = json.loads(
                (model / "training_provenance.json").read_text()
            )
    (out / PROVENANCE).write_text(json.dumps(provenance, indent=2) + "\n")
    return counts


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "--models", required=True, help="comma-separated model directories, the first gives the config"
    )
    parser.add_argument("--out", type=Path, required=True, help="directory for the averaged model")
    args = parser.parse_args()
    counts = soup_models([Path(model) for model in args.models.split(",")], args.out)
    print(f"wrote the soup to {args.out}: {counts['averaged']} tensors averaged, {counts['copied']} copied")


if __name__ == "__main__":
    main()
