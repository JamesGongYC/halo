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
the attention sinks live, on one B200 with FlashAttention-4, so the model trains the way it is served. Three seeds
train this way, and the submitted checkpoint is their weight average (`soup.py`), picked on val.

The task kit, the row builder, the soup, the eval and the Modal launchers are in `scripts/environments/weight_programming/`; the
recipe is `examples/sft/gptoss/weight-programming-gptoss-20b-lora-rft.yaml`.

## Result

Reward on the task kinds held out of training, test-ood: the written CNN's accuracy on hidden images, rescaled so
that chance is 0 and perfect is 1. The base model, reasoning with its own template, scores 0.552 and the submitted
checkpoint 0.593. That checkpoint averages training seeds 42, 1 and 2, which score 0.624, 0.595 and 0.600 alone (mean
0.606). One H100, 3 samples per task at temperature 0.7, top-p 0.95, at most 16,384 new tokens, sampling seed 0, vLLM
0.32.0. Without its reasoning the base model scores 0.020.

The checkpoint was picked on val by a rule fixed before the numbers existed: a round's soup is its candidate if it
beats that round's seed mean, and the candidate with the higher val is submitted. Round 1's soup scored 0.7256 and
round 2's soup 0.7252. A margin of 0.0004 is less than one answer in 900, so the pick is a coin flip, and round 2's
soup scores higher on test-ood (0.616). Round 2 added compose answers and kept the shortest correct samples, choices
made after round 1's test-ood was seen, so its points are held-out-informed. Round 1's are not.

fresh-ood is a second held-out split of 300 tasks, built after both rounds trained. Its rules (nor, xnor), kernel
size 7, counts on 20x20 images and a fifth wording appear in no other split. It was pre-registered, each model was
scored on it once, and it chose nothing.

fresh-arch keeps the tasks of training and changes only the network the model must write. Its 240 tasks put a
motif behind an average pool, a line in a network with a spare channel and a hidden layer, or a pixel count into
three logits. It was built and scored the same way, after selection. The submitted checkpoint gains on every axis
of it, 0.641 to 0.719 overall, so the skill carries over to networks that no training row used.

| point | base | ours |
|---|---|---|
| test-ood reward, the submitted checkpoint (round 1 soup) | 0.552 | 0.593 |
| test-id reward, the submitted checkpoint | 0.586 | 0.635 |
| test-ood reward, round 1 seeds 42, 1, 2, mean | 0.552 | 0.606 |
| test-id reward, round 1 seeds, mean | 0.586 | 0.634 |
| test-ood reward, round 2 seeds, mean (held-out-informed) | 0.552 | 0.614 |
| test-id reward, round 2 seeds, mean (held-out-informed) | 0.586 | 0.646 |
| test-ood reward, round 2 soup (held-out-informed) | 0.552 | 0.616 |
| test-id reward, round 2 soup (held-out-informed) | 0.586 | 0.656 |
| test-id, verified best-of-3 (pick by the visible examples), the submitted checkpoint | 0.851 | 0.838 |
| test-ood, verified best-of-3 (pick by the visible examples), the submitted checkpoint | 0.761 | 0.791 |
| test-ood count-16, the submitted checkpoint | 0.701 | 0.706 |
| test-ood dark motif, the submitted checkpoint | 0.561 | 0.620 |
| test-ood held-out motif, the submitted checkpoint | 0.503 | 0.550 |
| test-ood kernel-5, the submitted checkpoint | 0.728 | 0.746 |
| test-ood paraphrase, the submitted checkpoint | 0.541 | 0.642 |
| test-ood xor, the submitted checkpoint | 0.345 | 0.361 |
| test-ood compose family, the submitted checkpoint | 0.378 | 0.405 |
| test-ood answers cut at the 16,384-token limit (of 1,800), the submitted checkpoint | 123 | 177 |
| fresh-ood reward (300 tasks built after training, scored once), the submitted checkpoint | 0.555 | 0.589 |
| fresh-ood reward, round 2 soup (held-out-informed) | 0.555 | 0.609 |
| fresh-ood, verified best-of-3, the submitted checkpoint | 0.761 | 0.791 |
| fresh-arch reward (240 train-distribution tasks in networks no other split uses, scored once), the submitted checkpoint | 0.641 | 0.719 |
| fresh-arch, verified best-of-3, the submitted checkpoint | 0.844 | 0.883 |
| fresh-arch motif-avg-pool (a motif behind an average pool), the submitted checkpoint | 0.557 | 0.614 |
| fresh-arch line-wide (a line in a network with a spare channel and a hidden layer), the submitted checkpoint | 0.761 | 0.860 |
| fresh-arch count-3-class (a pixel counter with three logits), the submitted checkpoint | 0.621 | 0.706 |
| GSM8K-200 accuracy, the submitted checkpoint | 0.967 | 0.973 |
| MMLU-200 accuracy, the submitted checkpoint | 0.857 | 0.847 |

`competition/artifacts/gpt-oss/` holds the runs behind the table. `reports/` has each run's eval report, the
fresh-ood scores, the GSM8K/MMLU forgetting reports and the length-limit counts. `logs/` has the logs of the sample generation, the row building, each seed's training and the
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

The same command runs with `--seed=42` and `--seed=2`, and `soup.py` averages the three merged models, on Modal:

```bash
modal run -m scripts.environments.weight_programming.modal_soup --models /mnt/halo/runs/gptoss-rft-s42/merged,/mnt/halo/runs/gptoss-rft-s1/merged,/mnt/halo/runs/gptoss-rft-s2/merged --out /mnt/halo/runs/gptoss-rft-soup/merged
```

## What it builds on

Halo at `base_commit` and the gpt-oss-20b weights (trained from `unsloth/gpt-oss-20b-BF16`, a bf16 copy).

## Limits

The submitted soup scores below each of its own seeds on test-ood, 0.593 against 0.595 to 0.624, and below round 2's
soup at 0.616, which it beat on val by 0.0004. The val rule picked it, and on these numbers the choice is a coin flip.
Xor and the compose family barely move: xor from 0.345 to 0.361, compose from 0.378 to 0.405 on test-ood. Round 2
added compose answers and didn't move them either, since the base model rarely solves compose tasks. Answers get
longer, and more reach the 16,384-token limit, where they score nothing: 123 to 177 of 1,800 on test-ood. Verified
best-of-3 on test-id falls, 0.851 to 0.838. GSM8K-200 and MMLU-200 move by under 0.011, within the noise of 200
questions. The same rows do not transfer: Qwen3-4B trained on them scores 0.279 on test-ood. Only one base model was
trained.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @armorfaye, 2026-12-02 (team lead; App installed on the private copy under "Only select repositories")
