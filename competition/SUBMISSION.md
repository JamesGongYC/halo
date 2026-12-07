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
reads the grid legend, builds matched filters, counts and readouts step by step, writes each boolean rule as its
truth table and then one hidden unit per class-1 case, lists every kernel as a labelled block and ends with the
JSON. Half the "A and not B" rows are the same task with A and B swapped, worded "B appears and A does not", so
training covers both one-sided units that xor needs while xor itself stays held out. Every training row scores
reward 1.0 by construction, and rows come only from the train split. Three training seeds are then averaged,
weight by weight, into the one model we submit (a weight soup).

The task kit, the data generator
(`derivations.py`), the soup (`soup.py`), the eval and the Modal launchers are in `scripts/environments/weight_programming/`; the recipe is
`examples/sft/qwen3/weight-programming-qwen3-4b-lora-derivation.yaml`.

## Result

Reward on the task kinds held out of training, test-ood: the written CNN's accuracy on hidden images, rescaled so
that chance is 0 and perfect is 1. The base model scores 0.002 and ours 0.832. Ours is the soup, the elementwise
mean of the weights of training seeds 1, 42 and 2. Those seeds on their own score 0.760, 0.749 and 0.793, mean 0.768.
One H100, LoRA SFT, 3 samples per task at temperature 0.7, top-p 0.95, at most 4,096 new tokens, sampling seed 0,
vLLM 0.32.0.

| point | base | ours |
|---|---|---|
| test-id reward, the soup | 0.002 | 1.0 |
| test-ood reward, the soup | 0.002 | 0.832 |
| test-ood, verified best-of-3 (pick by the visible examples), the soup | 0.003 | 0.842 |
| test-ood count-16, the soup | 0.008 | 0.995 |
| test-ood held-out motif, the soup | 0.0 | 1.0 |
| test-ood kernel-5, the soup | 0.0 | 0.917 |
| test-ood paraphrase, the soup | 0.004 | 0.992 |
| test-ood xor, the soup | 0.0 | 0.979 |
| test-ood dark motif, the soup | 0.0 | 0.093 |
| test-id reward, mean of the 3 seeds in the soup | 0.002 | 0.999 |
| test-ood reward, mean of the 3 seeds in the soup | 0.002 | 0.768 |
| test-ood, verified best-of-3, mean of the 3 seeds | 0.003 | 0.797 |
| test-ood reward, the previous soup (v4 rows, the candidate before this one) | 0.002 | 0.769 |
| GSM8K-200 accuracy, forgetting check (the soup) | 0.955 | 0.878 |
| MMLU-200 accuracy, forgetting check (the soup) | 0.778 | 0.732 |
| fresh-ood reward (300 tasks built after the choice, scored once), the soup | 0.001 | 0.892 |
| fresh-ood, verified best-of-3, the soup | 0.003 | 0.900 |
| fresh-ood nor, the soup | 0.0 | 0.985 |
| fresh-ood xnor, the soup | 0.0 | 0.547 |
| fresh-ood kernel-7, the soup | 0.0 | 0.937 |
| fresh-ood count-20, the soup | 0.006 | 0.975 |
| fresh-ood fifth wording, the soup | 0.0 | 1.0 |
| fresh-ood reward, the previous soup (v4 rows) | 0.001 | 0.726 |
| fresh-ood reward, v3 (frozen before test-ood shaped anything), mean of seeds 42, 1 and 2 | 0.001 | 0.629 |
| fresh-arch reward (240 tasks of the training kinds whose network changes, built after the choice, scored once), the soup | 0.0 | 0.438 |
| fresh-arch, verified best-of-3, the soup | 0.0 | 0.590 |
| fresh-arch motif-avg-pool (average pooling in place of max), the soup | 0.0 | 0.671 |
| fresh-arch line-wide (a spare conv channel and hidden unit), the soup | 0.0 | 0.576 |
| fresh-arch count-3-class (three output logits), the soup | 0.0 | 0.013 |
| fresh-arch-2 reward (240 tasks of network changes no other split has, built after the choice, scored once), the soup | - | 0.076 |
| fresh-arch-2 count-4-class (four output logits), the soup | - | 0.020 |
| fresh-arch-2 motif-wider (three channels and four hidden units), the soup | - | 0.161 |
| fresh-arch-2 dark-motif-avg-pool (a dark motif under average pooling), the soup | - | 0.038 |
| val-arch reward (300 tasks of the network changes #108 selects on), the soup, scored by the team lead in #108 | - | 0.283 |

This soup replaced the previous one, the same recipe on v4 rows, by a rule fixed in issue #75 before its eval: the
seeds' val mean above 0.960, then the soup's val above the previous soup's 0.974. It scored 0.976, a margin of 2 of
900 val answers, so val alone barely separates the two soups; test-ood played no part in the choice.
A bootstrap over tasks (10,000 resamples, paired) puts that val margin at +0.002 (95% interval -0.009 to +0.014),
within noise, and the test-ood gain over the previous soup at +0.062 (+0.044 to +0.082). An audit of the 12,000
rows found none that matches an eval prompt or uses a held-out kind, and the hidden images come from a seed separate
from the prompt's examples. The three seeds
each fail xor in their own way, one computing "B and not A" and the other two writing a constant output in part of
their answers, and their average computes xor in nearly every answer.

The derivation method is held-out-informed. v4's rows were designed after seeing which held-out axes v3 failed, and
the truth tables and swapped rows after seeing how v4 failed xor. v3, frozen before any of that, scores test-ood
0.655 over 3 seeds, 0.692, 0.647 and 0.627, and test-id 0.993.

fresh-ood checks the redesigns on tasks nobody tuned against: 300 tasks whose rules (nor, xnor), kernel size (7),
count range (20) and wording appear in no other split. It was built after the choice, each model was scored on it
once, and it chose nothing. The gains hold there: v3 0.629 over its 3 seeds, the v4 soup 0.726, ours 0.892.

The `fresh-arch` split, built later under the same rule, keeps the tasks of training and changes only the network the model
must write. There ours scores 0.438, and 0.013 on a three-class counter. Limits says what that means.

After this soup was submitted, six more candidates were each tried under a rule fixed before its eval. None met its
rule, so they appear only as points marked not submitted. The strongest reads each motif row by row through the
legend. Its soup scores 0.940 on test-ood and 0.741 on dark motifs, but its val is 0.921, and its rule needed above
0.976 (Limits says why). Three follow-ups to that recipe each stopped after seed 1, at test-ood 0.925, 0.908 and
0.919. Blending the soup toward the base model scores 0.837 at 3 to 1 and 0.081 at 1 to 1. One soup of all nine v4
and v5 seeds breaks compose and scores 0.678.

Issue #108 then opened one more round, on networks. It trained on v5's 12,000 rows plus 3,000 derivations on
`train-arch`, train tasks that each change the network once. Its rule, fixed before training, needed `val-arch` above
the soup's 0.283 and val at least 0.966. Seed 1 scored 0.187 and 0.938, so no other seed was trained. As points it
scores 0.767 on test-ood, 0.663 on `fresh-arch` and 0.122 on `fresh-arch-2`. The derivation writer was built after #108
published every set's changes. It derives `val-arch`, `fresh-arch` and `fresh-arch-2` correctly in memory, but it writes
no training rows for them, so the rows teach only `train-arch`'s changes.

Issue #118 meant to train on the soup's own correct `train-arch` answers. A file-name mistake made its three seeds
train on #108's rows again, so they are a second run of #108's recipe, labelled `v10-arch-15k-rerun` in the artifacts.
With the same rows, seed 1 and code, the second run scores val 0.967 and `val-arch` 0.301, against the first run's
0.938 and 0.187. FlashAttention-3's backward pass is not deterministic, so a fixed seed does not fix a run. The soup
of seeds 1, 42 and 2 scores val 0.971, `val-arch` 0.304, test-id 0.982 and test-ood 0.832. It would pass #108's
candidate rule, but it was built only because seed 1 ran twice, so it is a point and the v5 soup stays.

`competition/artifacts/qwen/` holds the runs behind every point. `reports/` has each eval report, the forgetting reports
and each soup's provenance. `logs/` has the training, soup and eval logs, with local paths redacted. `answers/` has the
val and test answer files of every model in the points, so the scores can be checked without a GPU. The answer files of
the late splits stay unopened until after the cutoff, as their rules say, and go to the HF dataset.

## How to reproduce

Generation needs vLLM, so the eval runs in `public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0`. It builds the frozen splits
itself and checks them against `splits_manifest.json`. As written it scores the base model; swap the model id for our
checkpoint to score ours:

```bash
python -m scripts.environments.weight_programming.evaluate --model Qwen/Qwen3-4B-Instruct-2507 --splits /tmp/wp-splits --out /tmp/wp-eval
```

`--split fresh-ood` and `--split fresh-arch` score those splits the same way.

One GPU; we measured on an H100. `run.command`, the same eval with `--limit 50 --n 1` on our checkpoint, takes about
4 minutes there with the download. It is added once the Hugging Face repos exist. Training: `derivations.py --per-family 2400 --limit 12000 --seed 0 --compose-steps truth-table
--swap-and-not-fraction 0.5` writes the rows; then each seed trains and its final adapter is merged, and `soup.py` averages the three merged models:

```bash
for s in 42 1 2; do
  python scripts/training/sft.py examples/sft/qwen3/weight-programming-qwen3-4b-lora-derivation.yaml \
    --output_dir=/mnt/halo/runs/wp-sft-derivation-v5b-swap-12k-seed$s/checkpoint --report_to=none --seed=$s
  python scripts/after_training/merge_peft_adapters.py \
    --adapter_dir /mnt/halo/runs/wp-sft-derivation-v5b-swap-12k-seed$s/checkpoint/checkpoint-750 --output_dir /mnt/halo/runs/wp-sft-derivation-v5b-swap-12k-seed$s/merged
done
python -m scripts.environments.weight_programming.soup \
  --models /mnt/halo/runs/wp-sft-derivation-v5b-swap-12k-seed1/merged,/mnt/halo/runs/wp-sft-derivation-v5b-swap-12k-seed42/merged,/mnt/halo/runs/wp-sft-derivation-v5b-swap-12k-seed2/merged --out /mnt/halo/runs/wp-soup-v5b-swap-12k/merged
```

On Modal, `modal_train.py run_sft` trains and merges one seed, and `modal_soup.py` runs the soup on a CPU container.

## What it builds on

Halo at `base_commit` and the Qwen3-4B-Instruct-2507 weights. GSM8K and MMLU are used only to measure forgetting.

## Limits

It learned the networks it trained on more than the skill of writing weights. The `fresh-arch` split keeps the training tasks
and changes only the network asked for: average pooling in place of max, a spare conv channel and hidden unit, or
three output logits. There the soup scores 0.438 (verified best-of-3 0.590), against 0.892 on fresh-ood. On the
three-class pixel counter it scores 0.013: its accuracy, 0.308, sits at the chance of one in three, though only 6
of 222 answers fail to parse. Every training row writes two output logits.

`fresh-arch-2`, three more network changes no split trains (four output logits, a wider motif network, average pooling
on dark motifs), puts the soup at 0.076. Training on `train-arch`'s changes (#108's seed 1, not submitted) raises
`fresh-arch` to 0.663, on the two changes closest to its rows, and `fresh-arch-2` to 0.122, while counts with more than
two output logits stay near 0. That run also lost on `val-arch` and on kernels larger than 3x3: kernel-5 on test-ood
fell from 0.917 to 0.594, and 39 of 147 answers on val's 4x4 lines wrote a 3x4 kernel. Both were one run's draw. The
second run of the same seed writes 2 such kernels, and the recipe's three-seed soup scores 0.915 on kernel-5, level
with this soup. The rules that stopped earlier recipes after seed 1 each decided on one run with noise this large.

Dark motifs, drawn with inverted polarity, stay unsolved: 0.093 for the soup and 0.043 over its 3 seeds, down from
0.147 for the previous soup. This soup reads the legend right in 19% of its dark-motif answers, its weights follow
that reading in 24 of those 56, and 45% of its answers put the positive weights on the wrong polarity. The
row-by-row recipe fixes most of that but scores unseen-color-pair 0.608 on val. On the colour pair held out of
training it puts weights on the one colour the task doesn't count, since every training pair includes red. On
fresh-ood, xnor is the weakest kind, 0.547. On xor the seeds alone score 0.659 to 0.838.

General ability drops 4 to 8 points: GSM8K-200 from 0.955 to 0.878, MMLU-200 from 0.778 to 0.732. Mixing the base's
own chat answers back into training recovers most of that, but test-ood falls from 0.743 to 0.685 for v4 seed 1.
Blending the weights toward the base doesn't: at 3 to 1, GSM8K-200 rises to 0.890 and MMLU-200 falls to 0.730.
Training on all 20k train tasks in place of 12k lowered val and test-ood. The soup is one model with no seed spread
of its own. Only one base model was trained.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @armorfaye, 2026-12-02 (team lead; App installed on the private copy under "Only select repositories")
- Rules read and accepted by: @userjackshi, 2026-12-03 (qwen lane, track ft-hf)
