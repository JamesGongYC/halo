#!/usr/bin/env python
"""Weight soup: floating tensors are the fp32 mean in the original dtype across shards, integer tensors are copied,
config files come from the first model, and models that don't match are refused."""

import json

import pytest
import torch
from safetensors.torch import load_file, save_file

from scripts.environments.weight_programming.soup import INDEX, PROVENANCE, soup_models


def _model(path, scale, sharded=True, extra=None):
    path.mkdir()
    tensors = {
        "a.weight": torch.full((2, 3), scale, dtype=torch.bfloat16),
        "b.bias": torch.full((4,), scale * 2, dtype=torch.float32),
        "c.index": torch.arange(3),
    }
    tensors.update(extra or {})
    if sharded:
        save_file({k: tensors[k] for k in ("a.weight",)}, path / "model-00001-of-00002.safetensors")
        save_file({k: v for k, v in tensors.items() if k != "a.weight"}, path / "model-00002-of-00002.safetensors")
        weight_map = {
            k: "model-00001-of-00002.safetensors" if k == "a.weight" else "model-00002-of-00002.safetensors"
            for k in tensors
        }
        (path / INDEX).write_text(json.dumps({"metadata": {}, "weight_map": weight_map}))
    else:
        save_file(tensors, path / "model.safetensors")
    (path / "config.json").write_text(json.dumps({"scale": scale}))
    (path / "training_provenance.json").write_text(json.dumps({"seed": scale}))
    (path / "README.md").write_text("one run")
    return path


@pytest.mark.parametrize("sharded", [True, False])
def test_the_soup_is_the_mean_in_the_original_dtype(tmp_path, sharded):
    models = [_model(tmp_path / f"m{i}", scale, sharded) for i, scale in enumerate([1.0, 2.0, 6.0])]
    counts = soup_models(models, tmp_path / "soup")
    assert counts == {"averaged": 2, "copied": 1}
    out = {}
    for shard in (tmp_path / "soup").glob("*.safetensors"):
        out.update(load_file(shard))
    assert out["a.weight"].dtype == torch.bfloat16 and torch.equal(out["a.weight"], torch.full((2, 3), 3.0).bfloat16())
    assert out["b.bias"].dtype == torch.float32 and torch.allclose(out["b.bias"], torch.full((4,), 6.0))
    assert torch.equal(out["c.index"], torch.arange(3))
    soup = tmp_path / "soup"
    assert json.loads((soup / "config.json").read_text()) == {"scale": 1.0}
    assert not (soup / "README.md").exists() and not (soup / "training_provenance.json").exists()
    provenance = json.loads((soup / PROVENANCE).read_text())
    assert provenance["soup_of"] == [str(m) for m in models]
    assert [p["seed"] for p in provenance["training_provenance"].values()] == [1.0, 2.0, 6.0]


def test_models_with_different_tensors_are_refused(tmp_path):
    first = _model(tmp_path / "m0", 1.0)
    second = _model(tmp_path / "m1", 2.0, extra={"d.weight": torch.zeros(1)})
    with pytest.raises(ValueError, match="different tensor names"):
        soup_models([first, second], tmp_path / "soup")


def test_differing_integer_tensors_are_refused(tmp_path):
    first = _model(tmp_path / "m0", 1.0)
    second = _model(tmp_path / "m1", 2.0, extra={"c.index": torch.arange(3) + 1})
    with pytest.raises(ValueError, match="integer tensor c.index differs"):
        soup_models([first, second], tmp_path / "soup")


def test_one_model_is_not_a_soup(tmp_path):
    with pytest.raises(ValueError, match="at least two"):
        soup_models([_model(tmp_path / "m0", 1.0)], tmp_path / "soup")


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
