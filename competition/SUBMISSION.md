# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: ft-hf
- Model: Qwen/Qwen3-4B-Instruct-2507
- Category (optimization tracks): not an optimization track
- Reference row (optimization tracks): none
- Best-use tracks: modal
- Team lead: @armorfaye
- Branch of the public fork that holds the final code: model/qwen

## What changed and why

The model reads a visual detection task in words, plus a few example images drawn as character grids, and writes the
literal weights of a tiny CNN that solves it. The network is then scored on hidden images. We post-train
Qwen3-4B-Instruct-2507 with Halo LoRA SFT on derivations that a program writes, with no teacher model: each answer
reads the grid legend, builds matched filters, counts and readouts step by step, writes boolean rules as
OR-of-conjunction hidden units, lists every kernel as a labelled block and ends with the JSON. Every training row
scores reward 1.0 by construction, and rows come only from the train split.

The task kit, the data generator
(`derivations.py`), the eval and the Modal launchers are in `scripts/environments/weight_programming/`; the recipe is
`examples/sft/qwen3/weight-programming-qwen3-4b-lora-derivation.yaml`.

## Result

Reward on the task kinds held out of training, test-ood: the written CNN's accuracy on hidden images, rescaled so
that chance is 0 and perfect is 1. The base model scores 0.002 and ours 0.758, the mean over training seeds 42, 1
and 2: 0.774, 0.743 and 0.757. The submitted checkpoint is seed 1, picked on val, at 0.743. One H100, LoRA SFT, 3 samples per task at temperature 0.7,
top-p 0.95, at most 4,096 new tokens, sampling seed 0, vLLM 0.32.0.

| point | base | ours |
|---|---|---|
| test-id reward, 3-seed mean | 0.002 | 0.999 |
| test-ood reward, 3-seed mean | 0.002 | 0.758 |
| test-ood reward, the submitted checkpoint (seed 1) | 0.002 | 0.743 |
| test-ood, verified best-of-3 (pick by the visible examples), 3-seed mean | 0.003 | 0.783 |
| test-ood count-16, 3-seed mean | 0.008 | 0.995 |
| test-ood held-out motif, 3-seed mean | 0.0 | 0.995 |
| test-ood kernel-5, 3-seed mean | 0.0 | 0.946 |
| test-ood paraphrase, 3-seed mean | 0.004 | 0.971 |
| test-ood xor, 3-seed mean | 0.0 | 0.598 |
| test-ood dark motif, 3-seed mean | 0.0 | 0.104 |
| GSM8K-200 accuracy, forgetting check (seed 1) | 0.955 | 0.887 |
| MMLU-200 accuracy, forgetting check (seed 1) | 0.778 | 0.730 |

The v4 derivation method was chosen after seeing which held-out axes v3 failed. v3, frozen before that, scores
test-ood 0.655 over 3 seeds, 0.692, 0.647 and 0.627, and test-id 0.993.

`competition/artifacts/qwen/` holds the runs behind the table. `reports/` has the eval report of each row, rebuilt
from the answer files with `evaluate --answers`, and both forgetting reports. `logs/` has the training and eval logs
of the three seeds and the base, with local paths redacted, and `answers/` the seeds' answer files, so the scores can
be checked without a GPU.

## How to reproduce

Generation needs vLLM, so the eval runs in `public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0`. It builds the frozen splits
itself and checks them against `splits_manifest.json`. As written it scores the base model; swap the model id for our
checkpoint to score ours:

```bash
python -m scripts.environments.weight_programming.evaluate --model Qwen/Qwen3-4B-Instruct-2507 --splits /tmp/wp-splits --out /tmp/wp-eval
```

One GPU; we measured on an H100. `run.command`, the same eval with `--limit 50 --n 1` on our checkpoint, takes about
4 minutes there with the download. It is added once the Hugging Face repos exist. Training: `derivations.py --per-family 2400 --limit 12000 --seed 0` writes the
rows, then

```bash
python scripts/training/sft.py examples/sft/qwen3/weight-programming-qwen3-4b-lora-derivation.yaml --output_dir=/mnt/halo/runs/wp-sft-derivation-v4-12k-seed1/checkpoint --report_to=none --seed=1
```

## What it builds on

Halo at `base_commit` and the Qwen3-4B-Instruct-2507 weights. GSM8K and MMLU are used only to measure forgetting.

## Limits

Dark motifs, drawn with inverted polarity, stay unsolved at 0.104 over 3 seeds: the model quotes the legend, then puts positive
weights on the dark cells. On xor it gets the filters right but picks OR for "exactly one" in 41% of answers. General
ability drops 5 to 7 points: GSM8K-200 from 0.955 to 0.887, MMLU-200 from 0.778 to 0.730. Mixing the base's own chat answers
back into training recovers most of that, but test-ood falls from 0.743 to 0.685. Training on all 20k train tasks in
place of 12k lowered val and test-ood. Only one base model was trained.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @armorfaye, 2026-12-02 (team lead; App installed on the private copy under "Only select repositories")
- Rules read and accepted by: @userjackshi, 2026-12-03 (qwen lane, track ft-hf)
