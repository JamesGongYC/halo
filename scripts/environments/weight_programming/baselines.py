"""Reference points for the weight-programming splits: TinyCNN trained by gradient descent on the same k examples a
prompt shows (the bar a model's written weights should beat), and one report format for scoring any model's answers
by split, axis and family. Run from the repository root:
    python -m scripts.environments.weight_programming.baselines sgd --splits <dir> --split test-ood --k 8
    python -m scripts.environments.weight_programming.baselines score --splits <dir> --responses <answers.jsonl>"""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from scripts.environments.weight_programming.tasks import TaskSpec, build_eval_set, sample_images, score_response
from scripts.environments.weight_programming.tiny_cnn import Arch, accuracy, reward_from_accuracy

SGD_STEPS = 400
SGD_RESTARTS = 4
SGD_LEARNING_RATE = 0.05


def _forward_cache(params: dict[str, np.ndarray], arch: Arch, images: np.ndarray) -> dict:
    windows = sliding_window_view(images, (arch.kernel, arch.kernel), axis=(2, 3))
    conv = np.einsum("nchwuv,ocuv->nohw", windows, params["conv_w"]) + params["conv_b"][None, :, None, None]
    act = np.maximum(conv, 0.0)
    if arch.pool == "max":
        flat = act.reshape(act.shape[0], act.shape[1], -1)
        winner = flat.argmax(axis=2)
        features = np.take_along_axis(flat, winner[..., None], axis=2)[..., 0]
    else:
        winner = None
        features = act.mean(axis=(2, 3))
    cache = {"windows": windows, "conv": conv, "act": act, "winner": winner, "features": features}
    top = features
    if arch.hidden:
        cache["pre_hidden"] = features @ params["hid_w"].T + params["hid_b"]
        top = np.maximum(cache["pre_hidden"], 0.0)
    cache["top"] = top
    cache["logits"] = top @ params["out_w"].T + params["out_b"]
    return cache


def loss_and_grads(
    params: dict[str, np.ndarray], arch: Arch, images: np.ndarray, labels: np.ndarray
) -> tuple[float, dict[str, np.ndarray]]:
    """Mean softmax cross-entropy of TinyCNN on ``images`` and its exact gradient with respect to ``params``."""
    cache = _forward_cache(params, arch, images)
    logits = cache["logits"] - cache["logits"].max(axis=1, keepdims=True)
    probs = np.exp(logits) / np.exp(logits).sum(axis=1, keepdims=True)
    n = len(labels)
    loss = float(-np.mean(np.log(probs[np.arange(n), labels] + 1e-12)))
    d_logits = probs
    d_logits[np.arange(n), labels] -= 1.0
    d_logits /= n
    grads = {"out_w": d_logits.T @ cache["top"], "out_b": d_logits.sum(axis=0)}
    d_features = d_logits @ params["out_w"]
    if arch.hidden:
        d_pre = d_features * (cache["pre_hidden"] > 0)
        grads["hid_w"] = d_pre.T @ cache["features"]
        grads["hid_b"] = d_pre.sum(axis=0)
        d_features = d_pre @ params["hid_w"]
    act = cache["act"]
    if arch.pool == "max":
        d_flat = np.zeros((act.shape[0], act.shape[1], act.shape[2] * act.shape[3]))
        np.put_along_axis(d_flat, cache["winner"][..., None], d_features[..., None], axis=2)
        d_act = d_flat.reshape(act.shape)
    else:
        d_act = np.broadcast_to(d_features[..., None, None] / (act.shape[2] * act.shape[3]), act.shape)
    d_conv = d_act * (cache["conv"] > 0)
    grads["conv_w"] = np.einsum("nohw,nchwuv->ocuv", d_conv, cache["windows"])
    grads["conv_b"] = d_conv.sum(axis=(0, 2, 3))
    return loss, grads


def train_sgd(arch: Arch, images: np.ndarray, labels: np.ndarray, seed: int) -> dict[str, np.ndarray]:
    """TinyCNN trained with Adam on ``images``; of ``SGD_RESTARTS`` random starts, the lowest training loss wins."""
    rng = np.random.default_rng(seed)
    best, best_loss = None, np.inf
    for _ in range(SGD_RESTARTS):
        params = {name: rng.normal(0.0, 0.5, shape) for name, shape in arch.shapes().items()}
        moments = {name: (np.zeros_like(p), np.zeros_like(p)) for name, p in params.items()}
        for step in range(1, SGD_STEPS + 1):
            loss, grads = loss_and_grads(params, arch, images, labels)
            for name, grad in grads.items():
                first, second = moments[name]
                first[...] = 0.9 * first + 0.1 * grad
                second[...] = 0.999 * second + 0.001 * grad**2
                corrected = first / (1 - 0.9**step) / (np.sqrt(second / (1 - 0.999**step)) + 1e-8)
                params[name] -= SGD_LEARNING_RATE * corrected
        loss, _ = loss_and_grads(params, arch, images, labels)
        if loss < best_loss:
            best, best_loss = {name: p.copy() for name, p in params.items()}, loss
    return best


def score_sgd(spec: TaskSpec, k: int) -> dict:
    """Hidden-set accuracy and reward of TinyCNN trained on the ``k`` examples drawn from ``spec``'s visible stream;
    at ``k == spec.n_examples`` those are exactly the prompt's examples."""
    images, labels = sample_images(spec, k, np.random.default_rng([spec.visible_seed, 0]))
    weights = train_sgd(spec.arch, images, labels, seed=spec.visible_seed)
    eval_images, eval_labels = build_eval_set(spec)
    value = accuracy(weights, spec.arch, eval_images, eval_labels)
    return {"accuracy": value, "reward": reward_from_accuracy(value, spec.arch.classes)}


def summarize(rows: list[dict]) -> dict:
    """Mean reward and accuracy overall and by axis and family; ``rows`` carry axis, family, reward, accuracy."""

    def stats(group: list[dict]) -> dict:
        accuracies = [r["accuracy"] for r in group if r["accuracy"] is not None]
        return {
            "n": len(group),
            "reward": round(float(np.mean([r["reward"] for r in group])), 4),
            "accuracy": round(float(np.mean(accuracies)), 4) if accuracies else None,
            "parse_failures": sum(r["accuracy"] is None for r in group),
        }

    by_axis, by_family = defaultdict(list), defaultdict(list)
    for row in rows:
        by_axis[row["axis"]].append(row)
        by_family[row["family"]].append(row)
    return {
        "overall": stats(rows),
        "by_axis": {k: stats(v) for k, v in sorted(by_axis.items())},
        "by_family": {k: stats(v) for k, v in sorted(by_family.items())},
    }


def _read_split(splits: Path, split: str) -> list[dict]:
    return [json.loads(line) for line in (splits / f"{split}.jsonl").read_text().splitlines()]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    sgd = commands.add_parser("sgd", help="train TinyCNN on k examples per task and score it on the hidden set")
    sgd.add_argument("--splits", type=Path, required=True, help="directory written by splits.py")
    sgd.add_argument("--split", required=True)
    sgd.add_argument("--k", type=int, required=True, help="training examples per task (8 matches the prompts)")
    sgd.add_argument("--limit", type=int, default=None, help="score only the first N records")
    sgd.add_argument("--out", type=Path, default=None)
    score = commands.add_parser("score", help="score a model's answers: JSONL lines of {id, response}")
    score.add_argument("--splits", type=Path, required=True)
    score.add_argument("--responses", type=Path, required=True)
    score.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    if args.command == "sgd":
        records = _read_split(args.splits, args.split)[: args.limit]
        rows = []
        for record in records:
            spec = TaskSpec.from_json(record["task"])
            rows.append(
                {"id": record["id"], "axis": record["axis"], "family": record["family"], **score_sgd(spec, args.k)}
            )
        report = {"baseline": f"sgd-k{args.k}", "split": args.split, **summarize(rows)}
    else:
        by_id = {}
        for split in ("train", "val", "test-id", "test-ood"):
            if (args.splits / f"{split}.jsonl").exists():
                by_id.update({r["id"]: r for r in _read_split(args.splits, split)})
        rows = []
        for line in args.responses.read_text().splitlines():
            answer = json.loads(line)
            record = by_id[answer["id"]]
            result = score_response(TaskSpec.from_json(record["task"]), answer["response"])
            rows.append({"id": answer["id"], "axis": record["axis"], "family": record["family"], **result})
        report = {"baseline": args.responses.stem, **summarize(rows)}
    text = json.dumps(report, indent=2)
    if args.out:
        args.out.write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
