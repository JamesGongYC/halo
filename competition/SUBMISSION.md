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
with Halo LoRA SFT on its own correct answers. The model answers train tasks 3 times with its full reasoning, and
`rejection_rows.py` keeps every answer whose network scores reward 1.0, split into the harmony analysis channel and
the final answer. Training covers both channels with the attention sinks live, on one B200 with FlashAttention-4, so
the model trains the way it is served.

The rows come in two parts. Round 1: the base model on 3,000 standard train tasks, 3,888 rows from 2,360 tasks.
Generalization round (issue #108): the round 1 soup on 1,500 train tasks in changed networks, 2,139 rows from 1,267
tasks. Those networks put a line behind an average pool, give a motif two channels and two hidden units, give a count
two hidden units, compare two colors into three classes, or give a compose a spare hidden unit. Each network change
belongs to one split only, so no validation or test network appears in a training row. Three seeds train from the
base on all 6,027 rows, and the submitted checkpoint is their weight average (`soup.py`).

The task kit, the row builder, the soup, the eval and the Modal launchers are in
`scripts/environments/weight_programming/`; the recipe is `examples/sft/gptoss/weight-programming-gptoss-20b-lora-rft-gen.yaml`.

## Result

Reward on the task kinds held out of training, test-ood: the written CNN's accuracy on hidden images, rescaled so
that chance is 0 and perfect is 1. The base model, reasoning with its own template, scores 0.552 and the submitted
checkpoint 0.600. One H100, 3 samples per task at temperature 0.7, top-p 0.95, at most 16,384 new tokens, sampling
seed 0, vLLM 0.32.0. Without its reasoning the base model scores 0.020.

The checkpoint replaced round 1's soup under a rule fixed on #108 before the round trained. Round 1's soup scored
0.709 on val-arch, 300 tasks in three more network changes. A candidate had to beat that, and keep val within 0.010
of round 1's 0.726. The round's soup was the candidate if its val beat the seed mean. Seeds 42, 1 and 2 scored val
0.722, 0.729 and 0.724 and val-arch 0.749, 0.722 and 0.726. The soup scored val 0.737 and val-arch 0.720, so it went in.
Round 1's soup scores 0.593 on test-ood; its points stay in the table, labelled.

Three splits were built after training and ran once on the submitted checkpoint, after the choice, choosing nothing.
fresh-ood holds rules (nor, xnor), a kernel size of 7, counts on 20x20 images and a wording no other split has: 0.555
for the base, 0.601 for ours. fresh-arch keeps the training tasks and changes only the network: 0.641 for the base,
0.675 for ours, below round 1's soup at 0.719. fresh-arch-2 holds three more network changes: a 4-class count, a
motif with three channels and four hidden units, and a dark motif behind an average pool. Ours scores 0.583 there.

| point | base | ours |
|---|---|---|
| test-ood reward, the submitted checkpoint (generalization round soup, #108) | 0.552 | 0.600 |
| test-id reward, the submitted checkpoint | 0.586 | 0.632 |
| val reward, the submitted checkpoint | - | 0.737 |
| val-arch reward (300 tasks of network changes #108 selects on), the submitted checkpoint | - | 0.720 |
| val-arch reward, round 1 soup (the bar in #108's rule) | - | 0.709 |
| val-arch color-hidden, the submitted checkpoint | - | 0.780 |
| val-arch dark-motif-wide, the submitted checkpoint | - | 0.584 |
| val-arch line-three-channel, the submitted checkpoint | - | 0.825 |
| val reward, generalization round seeds 42, 1, 2, mean | - | 0.725 |
| val-arch reward, generalization round seeds, mean | - | 0.732 |
| val-arch reward, generalization round seed 42 alone | - | 0.749 |
| test-id, verified best-of-3 (pick by the visible examples), the submitted checkpoint | 0.851 | 0.848 |
| test-ood, verified best-of-3 (pick by the visible examples), the submitted checkpoint | 0.761 | 0.804 |
| test-ood count-16, the submitted checkpoint | 0.701 | 0.760 |
| test-ood dark motif, the submitted checkpoint | 0.561 | 0.598 |
| test-ood held-out motif, the submitted checkpoint | 0.503 | 0.598 |
| test-ood kernel-5, the submitted checkpoint | 0.728 | 0.764 |
| test-ood paraphrase, the submitted checkpoint | 0.541 | 0.589 |
| test-ood xor, the submitted checkpoint | 0.345 | 0.368 |
| test-ood compose family, the submitted checkpoint | 0.378 | 0.389 |
| test-ood answers cut at the 16,384-token limit (of 1,800), the submitted checkpoint | 123 | 198 |
| fresh-ood reward (300 tasks built after training, scored once), the submitted checkpoint | 0.555 | 0.601 |
| fresh-ood, verified best-of-3, the submitted checkpoint | 0.761 | 0.800 |
| fresh-arch reward (240 train-distribution tasks in networks no other split uses, scored once; held-out-informed for this round), the submitted checkpoint | 0.641 | 0.675 |
| fresh-arch, verified best-of-3, the submitted checkpoint | 0.844 | 0.876 |
| fresh-arch motif-avg-pool, the submitted checkpoint | 0.557 | 0.615 |
| fresh-arch line-wide, the submitted checkpoint | 0.761 | 0.757 |
| fresh-arch count-3-class, the submitted checkpoint | 0.621 | 0.664 |
| fresh-arch-2 reward (240 tasks of network changes no other split has, built before this round trained, scored once), the submitted checkpoint | - | 0.583 |
| fresh-arch-2, verified best-of-3, the submitted checkpoint | - | 0.782 |
| fresh-arch-2 count-4-class (four output logits), the submitted checkpoint | - | 0.680 |
| fresh-arch-2 dark-motif-avg-pool, the submitted checkpoint | - | 0.565 |
| fresh-arch-2 motif-wider (three channels, four hidden units), the submitted checkpoint | - | 0.507 |
| GSM8K-200 accuracy, the submitted checkpoint | 0.967 | 0.970 |
| MMLU-200 accuracy, the submitted checkpoint | 0.857 | 0.853 |
| test-ood reward, round 1 soup (submitted before #108) | 0.552 | 0.593 |
| test-id reward, round 1 soup | 0.586 | 0.635 |
| test-ood reward, round 1 seeds 42, 1, 2, mean | 0.552 | 0.606 |
| test-id reward, round 1 seeds, mean | 0.586 | 0.634 |
| test-ood reward, round 2 seeds, mean (held-out-informed) | 0.552 | 0.614 |
| test-id reward, round 2 seeds, mean (held-out-informed) | 0.586 | 0.646 |
| test-ood reward, round 2 soup (held-out-informed) | 0.552 | 0.616 |
| test-id reward, round 2 soup (held-out-informed) | 0.586 | 0.656 |
| test-id, verified best-of-3 (pick by the visible examples), round 1 soup | 0.851 | 0.838 |
| test-ood, verified best-of-3 (pick by the visible examples), round 1 soup | 0.761 | 0.791 |
| test-ood count-16, round 1 soup | 0.701 | 0.706 |
| test-ood dark motif, round 1 soup | 0.561 | 0.620 |
| test-ood held-out motif, round 1 soup | 0.503 | 0.550 |
| test-ood kernel-5, round 1 soup | 0.728 | 0.746 |
| test-ood paraphrase, round 1 soup | 0.541 | 0.642 |
| test-ood xor, round 1 soup | 0.345 | 0.361 |
| test-ood compose family, round 1 soup | 0.378 | 0.405 |
| test-ood answers cut at the 16,384-token limit (of 1,800), round 1 soup | 123 | 177 |
| fresh-ood reward (300 tasks built after training, scored once), round 1 soup | 0.555 | 0.589 |
| fresh-ood reward, round 2 soup (held-out-informed) | 0.555 | 0.609 |
| fresh-ood, verified best-of-3, round 1 soup | 0.761 | 0.791 |
| fresh-arch reward (240 train-distribution tasks in networks no other split uses, scored once), round 1 soup | 0.641 | 0.719 |
| fresh-arch, verified best-of-3, round 1 soup | 0.844 | 0.883 |
| fresh-arch motif-avg-pool (a motif behind an average pool), round 1 soup | 0.557 | 0.614 |
| fresh-arch line-wide (a line in a network with a spare channel and a hidden layer), round 1 soup | 0.761 | 0.860 |
| fresh-arch count-3-class (a pixel counter with three logits), round 1 soup | 0.621 | 0.706 |
| GSM8K-200 accuracy, round 1 soup | 0.967 | 0.973 |
| MMLU-200 accuracy, round 1 soup | 0.857 | 0.847 |

`competition/artifacts/gpt-oss/` holds the runs behind the table. `reports/` has each run's eval report, the late
splits' scores, the GSM8K/MMLU forgetting reports and the length-limit counts. `logs/` has the logs of the sample
generation, the row building, each seed's training, the soups and the evals, with local paths redacted. The answer
files are too large for git and go to the HF dataset.

## How to reproduce

Generation needs vLLM, so the eval runs in `public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0`. It builds the frozen
splits itself and checks them against `splits_manifest.json`. As written it scores the base model; swap the model id
for our checkpoint to score ours:

```bash
python -m scripts.environments.weight_programming.evaluate --model openai/gpt-oss-20b --splits /tmp/wp-splits --max-tokens 16384 --max-model-len 20480 --out /tmp/wp-eval
```

One GPU; we measured on an H100. `run.command`, the same eval with `--limit 50 --n 1` on our checkpoint, is added
with its time once the Hugging Face repos exist. Round 1's rows come from that eval on the base model with
`--split train --limit 3000 --n 3 --keep-special-tokens` and `rejection_rows.py`. The network-change rows come from
the same eval on round 1's soup with `--split train-arch --limit 1500`, then `rejection_rows.py --split train-arch`.
The two files, concatenated in that order, train on one B200:

```bash
python scripts/training/sft.py examples/sft/gptoss/weight-programming-gptoss-20b-lora-rft-gen.yaml --output_dir=/mnt/halo/runs/gptoss-gen-s1/checkpoint --report_to=none --seed=1
```

The same command runs with `--seed=42` and `--seed=2`, and `soup.py` averages the three merged models, on Modal:

```bash
modal run -m scripts.environments.weight_programming.modal_soup --models /mnt/halo/runs/gptoss-gen-s42/merged,/mnt/halo/runs/gptoss-gen-s1/merged,/mnt/halo/runs/gptoss-gen-s2/merged --out /mnt/halo/runs/gptoss-gen-soup/merged
```

## What it builds on

Halo at `base_commit` and the gpt-oss-20b weights (trained from `unsloth/gpt-oss-20b-BF16`, a bf16 copy).

## Limits

The generalization round raised val-arch, the network changes it selected on, from 0.709 to 0.720, and lowered
fresh-arch, other network changes, from 0.719 to 0.675. Line-wide falls from 0.860 to 0.757, back to the base's 0.761,
and count-3-class from 0.706 to 0.664. Training on five nearby network changes moved which changes the model does well
on more than it made it better at new ones. The rule picked this soup on val and val-arch, and fresh-arch chose
nothing, so it stays. fresh-arch is also held-out-informed for this round, since the round was designed after round
1's soup was scored on it. On the standard splits the soup is level with round 1's: test-ood 0.600 against 0.593,
fresh-ood 0.601 against 0.589, test-id 0.632 against 0.635, gaps the size of the seed spread. Seed 42 alone scored
higher on val-arch than the soup.

Xor and the compose family barely move: xor from 0.345 to 0.368, compose from 0.378 to 0.389 on test-ood. The base
model rarely solves compose tasks, so its own correct answers hold few. Answers get longer, and more reach the
16,384-token limit, where they score nothing: 123 to 198 of 1,800 on test-ood. General ability holds: the submitted soup
scores 0.970 on GSM8K-200 and 0.853 on MMLU-200, against the base's 0.967 and 0.857. Round 1's rows do not
transfer: Qwen3-4B trained on them scores 0.279 on test-ood. Only one base model was trained.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @armorfaye, 2026-12-02 (team lead; App installed on the private copy under "Only select repositories")
