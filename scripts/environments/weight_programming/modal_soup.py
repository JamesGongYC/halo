"""Run ``soup.py`` on Modal, on merged models in the ``halo-runs`` volume, on a CPU container. Run from the repo root:
    modal run -m scripts.environments.weight_programming.modal_soup \\
        --models /mnt/halo/runs/a/merged,/mnt/halo/runs/b/merged --out /mnt/halo/runs/soup/merged
``soup.py`` runs as a subprocess in the container, so the launching machine needs no torch."""

import subprocess
from pathlib import Path

import modal

from scripts.environments.weight_programming.modal_generate import VOLUME_PATH, image

# The directory that holds the uploaded ``scripts`` package, inside the container and in a checkout alike.
PACKAGE_ROOT = Path(__file__).resolve().parents[3]

app = modal.App("weight-programming-soup")
volume = modal.Volume.from_name("halo-runs", version=2)


@app.function(image=image, cpu=8, memory=65536, timeout=3600, volumes={VOLUME_PATH: volume})
def soup(models: list[str], out: str) -> str:
    """Average ``models`` into ``out``, commit the volume, and return ``soup.py``'s summary line."""
    volume.reload()
    result = subprocess.run(
        ["python", "-m", "scripts.environments.weight_programming.soup", "--models", ",".join(models), "--out", out],
        cwd=PACKAGE_ROOT,
        capture_output=True,
        text=True,
        check=True,
    )
    volume.commit()
    return result.stdout.strip()


@app.local_entrypoint()
def main(models: str, out: str) -> None:
    print(soup.remote(models.split(","), out))
