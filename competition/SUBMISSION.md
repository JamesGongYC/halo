# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: ft-gpt-oss
- Model: openai/gpt-oss-20b
- Category (optimization tracks): not an optimization track
- Reference row (optimization tracks): none
- Best-use tracks: modal
- Team lead: @armorfaye
- Branch of the public fork that holds the final code: model/gpt-oss

## What changed and why

The model reads a visual detection task in words, plus a few example images drawn as character grids, and writes the
literal weights of a tiny CNN that solves it. The network is then scored on hidden images. We post-train gpt-oss-20b
with Halo LoRA SFT on its own correct answers. The base model answers 3,000 train tasks 3 times with its full
reasoning, and `rejection_rows.py` keeps every answer whose network scores reward 1.0, split into the harmony analysis
channel and the final answer: 3,888 rows from 2,360 tasks, all from the train split. Training covers both channels with
the attention sinks live, on one B200 with FlashAttention-4, so the model trains the way it is served.

The task kit, the row builder, the eval and the Modal launchers are in `scripts/environments/weight_programming/`; the
recipe is `examples/sft/gptoss/weight-programming-gptoss-20b-lora-rft.yaml`.

## Result

Reward on the task kinds held out of training, test-ood: the written CNN's accuracy on hidden images, rescaled so
that chance is 0 and perfect is 1. The base model, reasoning with its own template, scores 0.552 and ours 0.606, the
mean over training seeds 42, 1 and 2: 0.624, 0.595 and 0.600. The submitted checkpoint is seed 1, picked on val, at
0.595. One H100, 3 samples per task at temperature 0.7, top-p 0.95, at most 16,384 new tokens, sampling seed 0, vLLM
0.32.0. Without its reasoning the base model scores 0.020.

| point | base | ours |
|---|---|---|
| test-id reward, 3-seed mean | 0.586 | 0.634 |
| test-ood reward, 3-seed mean | 0.552 | 0.606 |
| test-ood reward, the submitted checkpoint (seed 1) | 0.552 | 0.595 |
| test-id, verified best-of-3 (pick by the visible examples), 3-seed mean | 0.851 | 0.849 |
| test-ood, verified best-of-3 (pick by the visible examples), 3-seed mean | 0.761 | 0.801 |
| test-ood count-16, 3-seed mean | 0.701 | 0.717 |
| test-ood dark motif, 3-seed mean | 0.561 | 0.654 |
| test-ood held-out motif, 3-seed mean | 0.503 | 0.580 |
| test-ood kernel-5, 3-seed mean | 0.728 | 0.750 |
| test-ood paraphrase, 3-seed mean | 0.541 | 0.621 |
| test-ood xor, 3-seed mean | 0.345 | 0.380 |
| test-ood compose family, 3-seed mean | 0.378 | 0.415 |
| test-ood answers cut at the 16,384-token limit (of 1,800), 3-seed mean | 123 | 176 |

`competition/artifacts/gpt-oss/` holds the runs behind the table. `reports/` has each run's eval report and the
length-limit counts. `logs/` has the logs of the sample generation, the row building, each seed's training and the
evals, with local paths redacted. The answer files are too large for git and go to the HF dataset.

## How to reproduce

Generation needs vLLM, so the eval runs in `public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0`. It builds the frozen
splits itself and checks them against `splits_manifest.json`. As written it scores the base model; swap the model id
for our checkpoint to score ours:

```bash
python -m scripts.environments.weight_programming.evaluate --model openai/gpt-oss-20b --splits /tmp/wp-splits --max-tokens 16384 --max-model-len 20480 --out /tmp/wp-eval
```

One GPU; we measured on an H100. `run.command`, the same eval with `--limit 50 --n 1` on our checkpoint, is added
with its time once the Hugging Face repos exist. The rows come from the same eval on the train split
(`--split train --limit 3000 --n 3 --keep-special-tokens`) and `rejection_rows.py`, then training on one B200:

```bash
python scripts/training/sft.py examples/sft/gptoss/weight-programming-gptoss-20b-lora-rft.yaml --output_dir=/mnt/halo/runs/gptoss-rft-s1/checkpoint --report_to=none --seed=1
```

## What it builds on

Halo at `base_commit` and the gpt-oss-20b weights (trained from `unsloth/gpt-oss-20b-BF16`, a bf16 copy).

## Limits

Xor and the compose family barely move: xor from 0.345 to 0.380, compose from 0.378 to 0.415 on test-ood, since the
base model rarely solves compose tasks and few correct ones reach the rows. Answers get longer, and more reach the
16,384-token limit, where they score nothing: 123 to 176 of 1,800 on test-ood. Verified best-of-3 on test-id is flat,
0.851 to 0.849. General ability was not measured for this model. The same rows do not transfer: Qwen3-4B trained on
them scores 0.279 on test-ood. Only one base model was trained.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @armorfaye, 2026-12-02 (team lead; App installed on the private copy under "Only select repositories")
