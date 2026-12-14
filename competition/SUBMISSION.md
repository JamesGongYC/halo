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

The model reads a visual detection task in words, plus a few example images drawn as character grids, and
writes the literal weights of a tiny CNN that solves it. The network is then scored on hidden images. We post-train
Qwen3-4B-Instruct-2507 with Halo LoRA SFT on three kinds of rows.

12,000 rows are derivations that a program writes, with no teacher model. Each answer reads the grid legend, builds
each motif's matched filter row by row, works out counts and readouts step by step, and writes each boolean rule as
its truth table and then one hidden unit per class-1 case. It labels every kernel block with its role and ends with
the JSON. Half the "A and not B" rows are the same task with A and B swapped, so training covers both one-sided
units that xor needs while xor itself stays held out. Half the prompts draw the grid with other symbols.

1,200 rows are program derivations of a one-colour count, such as "class 1 if more than 4 pixels are blue". The
counted colour is red, green or blue in equal measure, so each colour, red included, is sometimes a channel whose
weights are all 0. Without them every colour task in training compares red with another colour, and the row-by-row
rows alone put weights on red when val asks about green and blue. No row compares green with blue, the pair val
holds out.

The other 3,074 rows are an earlier submission's own answers. `train-arch` holds train tasks that each ask for a
changed network: average pooling on lines, a wider motif network, a hidden layer on counts, three output classes on
colour, a spare hidden unit on compose. The v5 soup wrote 4 answers for each of 3,000 of them, and the answers that
score 1.0, at most 2 per task, became rows (`rejection_rows.py`). Every training row scores reward 1.0, and rows
come only from the train splits. Three training seeds are then averaged, weight by weight, into the one model we
submit (a weight soup).

The task kit, the data generators (`derivations.py`, `rejection_rows.py`), the soup (`soup.py`), the eval and the
Modal launchers are in `scripts/environments/weight_programming/`; the recipe is
`examples/sft/qwen3/weight-programming-qwen3-4b-lora-derivation.yaml`.

## Result

Reward on the task kinds held out of training, test-ood: the written CNN's accuracy on hidden images, rescaled so
that chance is 0 and perfect is 1. The base model scores 0.002 and ours 0.879. Ours is the soup, the elementwise
mean of the weights of training seeds 1, 42 and 2. One H100, LoRA SFT, 3 samples per task at temperature 0.7, top-p
0.95, at most 4,096 new tokens, sampling seed 0, vLLM 0.32.0.

| point | base | ours |
|---|---|---|
| test-ood reward, the soup | 0.002 | 0.879 |
| test-id reward, the soup | 0.002 | 1.0 |
| test-ood, verified best-of-3 (pick by the visible examples), the soup | 0.003 | 0.908 |
| test-ood count-16, the soup | 0.008 | 0.999 |
| test-ood held-out motif, the soup | 0.0 | 1.0 |
| test-ood kernel-5, the soup | 0.0 | 0.928 |
| test-ood paraphrase, the soup | 0.004 | 0.976 |
| test-ood xor, the soup | 0.0 | 0.991 |
| test-ood dark motif, the soup | 0.0 | 0.371 |
| val reward, the soup | - | 0.980 |
| val kernel-4, the soup | - | 0.877 |
| val unseen-color-pair (the green-blue pair no training row compares), the soup | - | 1.0 |
| val-arch reward (300 tasks of network changes no training row writes; the rule selects on it), the soup | - | 0.462 |
| val-arch color-hidden (a hidden layer of two for colour), the soup | - | 0.485 |
| val-arch dark-motif-wide (two channels and two hidden units for a dark motif), the soup | - | 0.134 |
| val-arch line-three-channel (three conv channels for a line), the soup | - | 0.874 |
| fresh-check reward (240 dark-motif and unseen-colour-pair tasks no selection saw, built before training, scored once), the soup | - | 0.624 |
| fresh-check unseen-color-pair (94 tasks), the soup | - | 1.0 |
| fresh-check dark motif (146 tasks), the soup | - | 0.382 |
| GSM8K-200 accuracy, forgetting check (the soup) | 0.955 | 0.888 |
| MMLU-200 accuracy, forgetting check (the soup) | 0.778 | 0.760 |
| fresh-ood reward (300 tasks built after the choice, scored once), the soup | 0.001 | 0.869 |
| fresh-ood, verified best-of-3, the soup | 0.003 | 0.892 |
| fresh-ood nor, the soup | 0.0 | 0.925 |
| fresh-ood xnor, the soup | 0.0 | 0.583 |
| fresh-ood kernel-7, the soup | 0.0 | 0.932 |
| fresh-ood count-20, the soup | 0.006 | 0.969 |
| fresh-ood fifth wording, the soup | 0.0 | 0.921 |
| fresh-arch reward (240 tasks of the training kinds whose network changes, built after the choice, scored once), the soup | 0.0 | 0.623 |
| fresh-arch, verified best-of-3, the soup | 0.0 | 0.670 |
| fresh-arch motif-avg-pool (average pooling in place of max), the soup | 0.0 | 1.0 |
| fresh-arch line-wide (a spare conv channel and hidden unit), the soup | 0.0 | 0.770 |
| fresh-arch count-3-class (three output logits), the soup | 0.0 | 0.010 |
| fresh-arch-2 reward (240 tasks of network changes no other split has, built after the choice, scored once), the soup | - | 0.204 |
| fresh-arch-2 count-4-class (four output logits), the soup | - | 0.019 |
| fresh-arch-2 motif-wider (three channels and four hidden units), the soup | - | 0.229 |
| fresh-arch-2 dark-motif-avg-pool (a dark motif under average pooling), the soup | - | 0.384 |
| test-ood reward, the v12 soup | 0.002 | 0.842 |
| test-ood dark motif, the v12 soup | 0.0 | 0.114 |
| val reward, the v12 soup | - | 0.974 |
| val-arch reward (300 tasks of network changes no training row writes; the rule selects on it), the v12 soup | - | 0.359 |
| fresh-ood reward (300 tasks built after the choice, scored once), the v12 soup | 0.001 | 0.895 |
| fresh-arch reward (240 tasks of the training kinds whose network changes, built after the choice, scored once), the v12 soup | 0.0 | 0.564 |
| fresh-arch-2 reward (240 tasks of network changes no other split has, built after the choice, scored once), the v12 soup | - | 0.153 |
| GSM8K-200 accuracy, forgetting check (the v12 soup) | 0.955 | 0.867 |
| MMLU-200 accuracy, forgetting check (the v12 soup) | 0.778 | 0.732 |
| train-arch reward, the v5 soup writing the own-answer rows (4 answers for each of 3,000 train-arch tasks; 3,074 that score 1.0, at most 2 per task, became training rows) | - | 0.435 |
| test-ood reward, the v5 soup | 0.002 | 0.832 |
| fresh-ood reward (300 tasks built after the choice, scored once), the v5 soup | 0.001 | 0.892 |
| test-ood reward, the v4 soup (v4 rows, the candidate before v5) | 0.002 | 0.769 |
| fresh-ood reward, the v4 soup (v4 rows) | 0.001 | 0.726 |
| fresh-ood reward, v3 (frozen before test-ood shaped anything), mean of seeds 42, 1 and 2 | 0.001 | 0.629 |

The manifest holds every point, including the previous soups' breakdowns and the candidates that were not
submitted.

This soup replaced the v12 soup by a rule fixed in issue #124 before any of its seeds trained: val at least 0.9662
and `val-arch` at least 0.320, the low end of the v12 soup's 95% interval. It scored 0.980 and 0.462 (95% interval
0.420 to 0.503). Paired against the v12 soup over tasks (10,000 resamples), its val change is +0.006 (+0.000 to
+0.014), its `val-arch` change +0.103 (+0.068 to +0.137) and its test-ood change +0.037 (+0.021 to +0.054). Its seeds
were not scored. test-ood and the fresh splits played no part in the choice. Two earlier rules chose the soups before
it: issue #75's put the v5 soup in place of the v4 soup, and issue #118's put the v12 soup in place of the v5 soup at
`val-arch` 0.359 against 0.283.

Issue #124 is held-out-informed twice over. It is the third design pass shaped by val's colour pairs, so the switch
rests partly on that axis, and it aims at dark motifs, a test-ood axis. `fresh-check` (seed 11000) was built and
pinned before training from just those two axes, 146 dark motifs and 94 unseen colour pairs, and scored once. It
gives 1.000 on the colour pairs and 0.382 on dark motifs.

`splits.py`'s leak check finds no eval prompt that repeats a training one and no eval task that repeats a train
task, across all eleven splits, and the hidden images come from a seed separate from the prompt's examples. The
own-answer rows come only from `train-arch` prompts, and `splits.py` gives each network change to one split, so no
eval split asks for a change they write.

The derivation method was held-out-informed from the start. v4's rows were designed after seeing which held-out axes
v3 failed, and the truth tables and swapped rows after seeing how v4 failed xor. v3, frozen before any of that, scores
test-ood 0.655 over 3 seeds, 0.692, 0.647 and 0.627, and test-id 0.993.

fresh-ood checks the redesigns on tasks nobody tuned against: 300 tasks whose rules (nor, xnor), kernel size (7),
count range (20) and wording appear in no other split. It was built after the choice, each model was scored on it
once, and it chose nothing. v3 scores 0.629 over its 3 seeds, the v4 soup 0.726, the v5 soup 0.892, the v12 soup
0.895 and ours 0.869. The `fresh-arch` and `fresh-arch-2` splits, built later under the same rule, change only the
network the model must write. Ours scores 0.623 and 0.204 there, against the v12 soup's 0.564 and 0.153.

Before #124, seven candidates were each tried under a rule fixed before its eval and missed it, so they appear only
as points marked not submitted. The row-by-row recipe reached test-ood 0.940 and dark motifs 0.741, but val 0.921,
because on the colour pair held out of training it weighted the colour the task doesn't count. Two passes that named
that colour in the rows each stopped after seed 1. Issue #108's program derivations on `train-arch` lost on
`val-arch`. FlashAttention-3's backward pass is not deterministic, so a fixed seed does not fix a run. Since #118
every rule decides on the three-seed soup alone, and the training file's hash and step count are checked before any
score.

`competition/artifacts/qwen/` holds the runs behind every point. `reports/` has each eval report, the forgetting reports,
the report of the v5 soup's `train-arch` samples and each soup's provenance. `logs/` has the training, soup and eval
logs, with local paths redacted. `answers/` has the val and test answer files of every model in the points, so the
scores can be checked without a GPU. The answer files of the late splits and `fresh-check` stay unopened until after
the cutoff, as their rules say, and go to the HF dataset.

The writeup is at
[huggingface.co/spaces/jamesgongyc/halo-qwen3-weight-programming](https://huggingface.co/spaces/jamesgongyc/halo-qwen3-weight-programming),
open without signing in. The soup's weights and the training rows are still to go up on HuggingFace: they sit on
the Modal workspace they were trained in, and `finetune.checkpoint` and `finetune.dataset` stay empty until that
upload runs.

## How to reproduce

Generation needs vLLM, so the eval runs in `public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0`. It builds the frozen splits
itself and checks them against `splits_manifest.json`. As written it scores the base model; swap the model id for our
checkpoint to score ours:

```bash
python -m scripts.environments.weight_programming.evaluate --model Qwen/Qwen3-4B-Instruct-2507 --splits /tmp/wp-splits --out /tmp/wp-eval
```

`--split fresh-ood`, `--split fresh-arch`, `--split fresh-arch-2` and `--split fresh-check` score those splits the
same way.

One GPU; we measured on an H100. `run.command`, the same eval with `--limit 50 --n 1` on our checkpoint, takes about
4 minutes there with the download. It is added once the Hugging Face repos exist.

Training rows come in three parts, joined in this order into the file the recipe reads: the program's 12,000, the
v5 soup's 3,074 own answers on `train-arch` (the v5 soup is published as its own HF model; sampling runs in the vLLM
image), and the program's 1,200 colour counts:

```bash
python -m scripts.environments.weight_programming.derivations --splits /tmp/wp-splits --out rows.jsonl \
  --per-family 2400 --limit 12000 --seed 0 --compose-steps truth-table --swap-and-not-fraction 0.5 \
  --filter-steps rows --symbol-fraction 0.5 --color-steps roles
python -m scripts.environments.weight_programming.evaluate --model <the v5 soup> --splits /tmp/wp-splits \
  --split train-arch --limit 3000 --n 4 --out samples
python -m scripts.environments.weight_programming.rejection_rows --answers samples --splits /tmp/wp-splits \
  --split train-arch --turn-format plain --out own-arch.jsonl
python -m scripts.environments.weight_programming.derivations --splits /tmp/wp-splits --split train-color-count \
  --out colour-count.jsonl --seed 0 --color-steps roles
cat rows.jsonl own-arch.jsonl colour-count.jsonl > /mnt/halo/data/train-derivation.jsonl   # 16,274 rows
```

The HF dataset holds the three parts and the samples, so the rows also rebuild without sampling. Then each seed
trains its 1,018 steps and its final adapter is merged, and `soup.py` averages the three merged models:

```bash
for s in 1 42 2; do
  python scripts/training/sft.py examples/sft/qwen3/weight-programming-qwen3-4b-lora-derivation.yaml \
    --output_dir=/mnt/halo/runs/wp-sft-v13-colour-count-seed$s/checkpoint --report_to=none --seed=$s
  python scripts/after_training/merge_peft_adapters.py \
    --adapter_dir /mnt/halo/runs/wp-sft-v13-colour-count-seed$s/checkpoint/checkpoint-1018 --output_dir /mnt/halo/runs/wp-sft-v13-colour-count-seed$s/merged
done
python -m scripts.environments.weight_programming.soup \
  --models /mnt/halo/runs/wp-sft-v13-colour-count-seed1/merged,/mnt/halo/runs/wp-sft-v13-colour-count-seed42/merged,/mnt/halo/runs/wp-sft-v13-colour-count-seed2/merged --out /mnt/halo/runs/wp-soup-v13-colour-count/merged
```

On Modal, `evaluate --modal` samples, `modal_train.py run_sft` trains and merges one seed (name the uploaded file
`train-derivation.jsonl`), and `modal_soup.py` runs the soup on a CPU container.

## What it builds on

Halo at `base_commit` and the Qwen3-4B-Instruct-2507 weights. GSM8K and MMLU are used only to measure forgetting.

## Limits

It learned the networks it trained on more than the skill of writing weights. `fresh-arch` keeps the training tasks
and changes only the network asked for. There the soup scores 0.623 (verified best-of-3 0.670), against 0.869 on
`fresh-ood`; the v12 soup scored 0.564. The spare channel rises to 0.770 (v12 0.566) and average pooling stays at
1.000, but the three-class pixel counter is at 0.010 (0.024). Every program-written row writes two output logits, and
sampling its own answers cannot teach a change it almost never gets right. `fresh-arch-2`, three changes no split
trains, puts the soup at 0.204 (v12 0.153): dark motifs under average pooling rise to 0.384 (0.132), but the wider
motif network falls to 0.229 (0.289), most of its answers unparsable, and four-class counts stay at 0.019.

Dark motifs are half fixed: 0.371 on test-ood (v12 0.114), 0.382 on `fresh-check` and 0.134 on `val-arch`'s wider
dark-motif network, well short of the 0.741 the row-by-row soup scored on test-ood. We did not test which part of
the mix holds that back.

On `fresh-ood` the soup scores 0.869, below the v12 soup's 0.895: nor falls to 0.925 (0.985) and the fifth wording
to 0.921 (1.000), and xnor is the weakest kind at 0.583. That split chose nothing and v12's answers to it stay
unopened, so there is no paired interval for the drop.

The colour counts fix the held-out colour pair, but this is the third design pass aimed at that axis. The seeds were
not scored, so the soup has no seed spread to show, and a fixed seed does not fix a run: #108's seed 1, trained twice
on the same rows and code, scored `val-arch` 0.187 and 0.301.

General ability drops less than before but still drops: GSM8K-200 from 0.955 to 0.888, MMLU-200 from 0.778 to 0.760
(the v12 soup 0.867 and 0.732). Mixing the base's own chat answers back into training recovers most of that, but
test-ood falls from 0.743 to 0.685 for v4 seed 1. Blending the v5 soup's weights toward the base doesn't: at 3 to 1,
GSM8K-200 rises to 0.890 and MMLU-200 falls to 0.730. Training on all 20k train tasks in place of 12k lowered val and
test-ood. Only one base model was trained.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @armorfaye, 2026-12-02 (team lead; App installed on the private copy under "Only select repositories")
- Rules read and accepted by: @userjackshi, 2026-12-03 (qwen lane, track ft-hf)
