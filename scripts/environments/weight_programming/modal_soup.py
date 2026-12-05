"""Run ``soup.py`` on Modal, on merged models in the ``halo-runs`` volume, on a CPU container. Run from the repo root:
    modal run -m scripts.environments.weight_programming.modal_soup \\
        --models /mnt/halo/runs/a/merged,/mnt/halo/runs/b/merged --out /mnt/halo/runs/soup/merged"""

from pathlib import Path

import modal

from scripts.environments.weight_programming.modal_generate import VOLUME_PATH, image
from scripts.environments.weight_programming.soup import soup_models

app = modal.App("weight-programming-soup")
volume = modal.Volume.from_name("halo-runs", version=2)


@app.function(image=image, cpu=8, memory=65536, timeout=3600, volumes={VOLUME_PATH: volume})
def soup(models: list[str], out: str) -> dict[str, int]:
    """Average ``models`` into ``out`` and commit the volume."""
    volume.reload()
    counts = soup_models([Path(model) for model in models], Path(out))
    volume.commit()
    return counts


@app.local_entrypoint()
def main(models: str, out: str) -> None:
    counts = soup.remote(models.split(","), out)
    print(f"wrote the soup to {out}: {counts['averaged']} tensors averaged, {counts['copied']} copied")
