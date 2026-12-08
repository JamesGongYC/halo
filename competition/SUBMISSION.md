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
Qwen3-4B-Instruct-2507 with Halo LoRA SFT on two kinds of rows.

12,000 rows are derivations that a program writes, with no teacher model: each answer reads the grid legend, builds
matched filters, counts and readouts step by step, writes each boolean rule as its truth table and then one hidden unit
per class-1 case, lists every kernel as a labelled block and ends with the JSON. Half the "A and not B" rows are the
same task with A and B swapped, worded "B appears and A does not", so training covers both one-sided units that xor
needs while xor itself stays held out.

The other 3,074 rows are our previous submission's own answers. `train-arch` holds train tasks that each ask for a
changed network: average pooling on lines, a wider motif network, a hidden layer on counts, three output classes on
colour, a spare hidden unit on compose. The previous submission, the v5 soup, wrote 4 answers for each of 3,000 of
them, and the answers that score 1.0, at most 2 per task, became rows (`rejection_rows.py`). They stand in for the
program-written rows on the same tasks that #108 tried, which lowered `val-arch` there. Every training row scores reward 1.0, and
rows come only from the train split. Three training seeds are then averaged, weight by weight, into the one model we
submit (a weight soup).

The task kit, the data generators (`derivations.py`, `rejection_rows.py`), the soup (`soup.py`), the eval and the
Modal launchers are in `scripts/environments/weight_programming/`; the recipe is
`examples/sft/qwen3/weight-programming-qwen3-4b-lora-derivation.yaml`.

## Result

Reward on the task kinds held out of training, test-ood: the written CNN's accuracy on hidden images, rescaled so
that chance is 0 and perfect is 1. The base model scores 0.002 and ours 0.842. Ours is the soup, the elementwise
mean of the weights of training seeds 1, 42 and 2. One H100, LoRA SFT, 3 samples per task at temperature 0.7, top-p
0.95, at most 4,096 new tokens, sampling seed 0, vLLM 0.32.0.

| point | base | ours |
|---|---|---|
| test-ood reward, the soup | 0.002 | 0.842 |
| test-id reward, the soup | 0.002 | 1.0 |
| test-ood, verified best-of-3 (pick by the visible examples), the soup | 0.003 | 0.851 |
| test-ood count-16, the soup | 0.008 | 0.997 |
| test-ood held-out motif, the soup | 0.0 | 1.0 |
| test-ood kernel-5, the soup | 0.0 | 0.945 |
| test-ood paraphrase, the soup | 0.004 | 0.983 |
| test-ood xor, the soup | 0.0 | 1.0 |
| test-ood dark motif, the soup | 0.0 | 0.114 |
| val reward, the soup | - | 0.974 |
| val-arch reward (300 tasks of network changes no training row writes; the rule selects on it), the soup | - | 0.359 |
| val-arch color-hidden (a hidden layer of two for colour), the soup | - | 0.381 |
| val-arch dark-motif-wide (two channels and two hidden units for a dark motif), the soup | - | 0.076 |
| val-arch line-three-channel (three conv channels for a line), the soup | - | 0.711 |
| val reward, mean of the soup's 3 seeds | - | 0.963 |
| val-arch reward, mean of the soup's 3 seeds | - | 0.362 |
| GSM8K-200 accuracy, forgetting check (the soup) | 0.955 | 0.867 |
| MMLU-200 accuracy, forgetting check (the soup) | 0.778 | 0.732 |
| fresh-ood reward (300 tasks built after the choice, scored once), the soup | 0.001 | 0.895 |
| fresh-ood, verified best-of-3, the soup | 0.003 | 0.908 |
| fresh-ood nor, the soup | 0.0 | 0.985 |
| fresh-ood xnor, the soup | 0.0 | 0.559 |
| fresh-ood kernel-7, the soup | 0.0 | 0.933 |
| fresh-ood count-20, the soup | 0.006 | 0.983 |
| fresh-ood fifth wording, the soup | 0.0 | 1.0 |
| fresh-arch reward (240 tasks of the training kinds whose network changes, built after the choice, scored once), the soup | 0.0 | 0.564 |
| fresh-arch, verified best-of-3, the soup | 0.0 | 0.629 |
| fresh-arch motif-avg-pool (average pooling in place of max), the soup | 0.0 | 1.0 |
| fresh-arch line-wide (a spare conv channel and hidden unit), the soup | 0.0 | 0.566 |
| fresh-arch count-3-class (three output logits), the soup | 0.0 | 0.024 |
| fresh-arch-2 reward (240 tasks of network changes no other split has, built after the choice, scored once), the soup | - | 0.153 |
| fresh-arch-2 count-4-class (four output logits), the soup | - | 0.027 |
| fresh-arch-2 motif-wider (three channels and four hidden units), the soup | - | 0.289 |
| fresh-arch-2 dark-motif-avg-pool (a dark motif under average pooling), the soup | - | 0.132 |
| train-arch reward, the v5 soup writing the own-answer rows (4 answers for each of 3,000 train-arch tasks; 3,074 that score 1.0, at most 2 per task, became training rows) | - | 0.435 |
| val reward, the v5 soup | - | 0.976 |
| val-arch reward (300 tasks of the network changes #108 selects on), the v5 soup, scored by the team lead in #108 | - | 0.283 |
| test-ood reward, the v5 soup | 0.002 | 0.832 |
| fresh-ood reward (300 tasks built after the choice, scored once), the v5 soup | 0.001 | 0.892 |
| fresh-arch reward (240 tasks of the training kinds whose network changes, built after the choice, scored once), the v5 soup | 0.0 | 0.438 |
| fresh-arch-2 reward (240 tasks of network changes no other split has, built after the choice, scored once), the v5 soup | - | 0.076 |
| GSM8K-200 accuracy, forgetting check (the v5 soup) | 0.955 | 0.878 |
| MMLU-200 accuracy, forgetting check (the v5 soup) | 0.778 | 0.732 |
| test-ood reward, the v4 soup (v4 rows, the candidate before v5) | 0.002 | 0.769 |
| fresh-ood reward, the v4 soup (v4 rows) | 0.001 | 0.726 |
| fresh-ood reward, v3 (frozen before test-ood shaped anything), mean of seeds 42, 1 and 2 | 0.001 | 0.629 |

This soup replaced the v5 soup by a rule fixed in issue #118 before any of its seeds trained: `val-arch` above
the v5 soup's 0.283 and val at least 0.9662. It scored 0.359 and 0.974. Its seeds score 0.458, 0.368 and
0.262 on `val-arch`. A bootstrap over tasks (10,000 resamples) puts its val-arch interval at 0.320 to 0.398, and, paired against the v5 soup, its val change at -0.002 (-0.014 to +0.009) and its test-ood change at +0.010 (+0.000 to +0.021). test-ood and the fresh splits played no part in the choice. The v5 soup had replaced the
v4 soup by issue #75's rule, at val 0.976 against 0.974; a paired bootstrap puts that val margin at +0.002 (95%
interval -0.009 to +0.014) and its test-ood gain at +0.062 (+0.044 to +0.082).

An audit of the 12,000 program rows found none that matches an eval prompt or uses a held-out kind, and the hidden
images come from a seed separate from the prompt's examples. The own-answer rows come only from `train-arch` prompts,
and `splits.py` gives each network change to one split, so no eval split asks for a change they write.

The derivation method is held-out-informed. v4's rows were designed after seeing which held-out axes v3 failed, and
the truth tables and swapped rows after seeing how v4 failed xor. v3, frozen before any of that, scores test-ood
0.655 over 3 seeds, 0.692, 0.647 and 0.627, and test-id 0.993.

fresh-ood checks the redesigns on tasks nobody tuned against: 300 tasks whose rules (nor, xnor), kernel size (7),
count range (20) and wording appear in no other split. It was built after the choice, each model was scored on it
once, and it chose nothing. v3 scores 0.629 over its 3 seeds, the v4 soup 0.726, the v5 soup 0.892 and ours 0.895.

The `fresh-arch` and `fresh-arch-2` splits, built later under the same rule, change only the network the model must
write. `fresh-arch` keeps the training tasks; `fresh-arch-2` asks for changes no split trains. Ours scores 0.564 and
0.153 there, against the v5 soup's 0.438 and 0.076. Limits says what that means.

After the v5 soup was submitted, six candidates were each tried under a rule fixed before its eval, and none met its
rule, so they appear only as points marked not submitted. The strongest reads each motif row by row through the
legend: test-ood 0.940 and dark motifs 0.741, but val 0.921 against a rule that needed above 0.976, because on the
colour pair held out of training it weights the colour the task doesn't count. Issue #108 then trained on v5's rows
plus 3,000 program derivations on `train-arch`; its seed 1 scored `val-arch` 0.187 and val 0.938 against a rule of
above 0.283 and at least 0.966, so no other seed was trained. Issue #118's first run, meant to train on own answers,
trained on #108's rows again by a file-name mistake. Those seeds, labelled `v10-arch-15k-rerun`, score val 0.967 and
`val-arch` 0.301 for seed 1, against the first run's 0.938 and 0.187: FlashAttention-3's backward pass is not
deterministic, so a fixed seed does not fix a run. Their soup would pass #108's rule, but it was built only because
seed 1 ran twice, so it is a point. The own-answer run came next, with the rule changed before it trained to decide on
the three-seed soup alone, and with its training file's hash and step count checked before any score.

`competition/artifacts/qwen/` holds the runs behind every point. `reports/` has each eval report, the forgetting reports,
the report of the v5 soup's `train-arch` samples and each soup's provenance. `logs/` has the training, soup and eval
logs, with local paths redacted. `answers/` has the val and test answer files of every model in the points, so the
scores can be checked without a GPU. The answer files of the late splits stay unopened until after the cutoff, as
their rules say, and go to the HF dataset.

## How to reproduce

Generation needs vLLM, so the eval runs in `public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0`. It builds the frozen splits
itself and checks them against `splits_manifest.json`. As written it scores the base model; swap the model id for our
checkpoint to score ours:

```bash
python -m scripts.environments.weight_programming.evaluate --model Qwen/Qwen3-4B-Instruct-2507 --splits /tmp/wp-splits --out /tmp/wp-eval
```

`--split fresh-ood`, `--split fresh-arch` and `--split fresh-arch-2` score those splits the same way.

One GPU; we measured on an H100. `run.command`, the same eval with `--limit 50 --n 1` on our checkpoint, takes about
4 minutes there with the download. It is added once the Hugging Face repos exist.

Training rows come in two parts, joined in this order into the file the recipe reads. The program's 12,000, then the
v5 soup's 3,074 own answers on `train-arch` (the v5 soup is published as its own HF model; sampling runs in the vLLM
image):

```bash
python -m scripts.environments.weight_programming.derivations --splits /tmp/wp-splits --out v5-rows.jsonl \
  --per-family 2400 --limit 12000 --seed 0 --compose-steps truth-table --swap-and-not-fraction 0.5
python -m scripts.environments.weight_programming.evaluate --model <the v5 soup> --splits /tmp/wp-splits \
  --split train-arch --limit 3000 --n 4 --out samples
python -m scripts.environments.weight_programming.rejection_rows --answers samples --splits /tmp/wp-splits \
  --split train-arch --turn-format plain --out own-arch.jsonl
cat v5-rows.jsonl own-arch.jsonl > /mnt/halo/data/train-derivation.jsonl   # 15,074 rows
```

The HF dataset holds both parts and the samples, so the rows also rebuild without sampling. Then each seed trains and
its final adapter is merged, and `soup.py` averages the three merged models:

```bash
for s in 1 42 2; do
  python scripts/training/sft.py examples/sft/qwen3/weight-programming-qwen3-4b-lora-derivation.yaml \
    --output_dir=/mnt/halo/runs/wp-sft-v12-own-arch-seed$s/checkpoint --report_to=none --seed=$s
  python scripts/after_training/merge_peft_adapters.py \
    --adapter_dir /mnt/halo/runs/wp-sft-v12-own-arch-seed$s/checkpoint/checkpoint-943 --output_dir /mnt/halo/runs/wp-sft-v12-own-arch-seed$s/merged
done
python -m scripts.environments.weight_programming.soup \
  --models /mnt/halo/runs/wp-sft-v12-own-arch-seed1/merged,/mnt/halo/runs/wp-sft-v12-own-arch-seed42/merged,/mnt/halo/runs/wp-sft-v12-own-arch-seed2/merged --out /mnt/halo/runs/wp-soup-v12-own-arch/merged
```

On Modal, `evaluate --modal` samples, `modal_train.py run_sft` trains and merges one seed (name the uploaded file
`train-derivation.jsonl`), and `modal_soup.py` runs the soup on a CPU container.

## What it builds on

Halo at `base_commit` and the Qwen3-4B-Instruct-2507 weights. GSM8K and MMLU are used only to measure forgetting.

## Limits

It learned the networks it trained on more than the skill of writing weights, and its own answers widen that only
where it already succeeded. `fresh-arch` keeps the training tasks and changes only the network asked for: average
pooling in place of max, a spare conv channel and hidden unit, or three output logits. There the soup scores 0.564
(verified best-of-3 0.629), against 0.895 on `fresh-ood`; the v5 soup scored 0.438. The gain is on average pooling,
1.000 from 0.671. The spare channel stays at 0.566 (v5 0.576) and the three-class pixel counter at 0.024 (0.013).

Every program-written row writes two output logits, and the own-answer rows come from the changes the v5 soup could
already handle: of 3,074, 6 are three-class colour and 4 are counts with a hidden layer, where it scored 0.096 and
0.008. Sampling its own answers cannot teach a change it almost never gets right. `fresh-arch-2`, three changes no
split trains (four output logits, a wider motif network, average pooling on dark motifs), puts the soup at 0.153 (v5
0.076), with four-class counts at 0.027.

Dark motifs, drawn with inverted polarity, stay unsolved: 0.114 on test-ood (v5 0.093) and 0.076 on `val-arch`'s
wider dark-motif network. The row-by-row recipe fixes most of that but missed its val rule on held-out colour pairs.
On `fresh-ood`, xnor is the weakest kind, 0.559.

The seeds disagree: `val-arch` 0.458, 0.368 and 0.262, val 0.981, 0.975 and 0.932. FlashAttention-3's backward pass
is not deterministic, so a fixed seed does not fix a run: #108's seed 1, trained twice on the same rows and code,
scored `val-arch` 0.187 and 0.301. The rule decided on the soup for that reason. Its `val-arch` interval, 0.320 to
0.398, clears the v5 soup's 0.283, but its test-ood gain over v5, +0.010 (95% +0.000 to +0.021), is barely above zero,
and its val is 0.002 lower. Training on `train-arch`'s changes as program derivations (#108, not submitted) raised
`fresh-arch` to 0.663 in one run but lost on `val-arch`.

General ability drops: GSM8K-200 from 0.955 to 0.867, MMLU-200 from 0.778 to 0.732 (the v5 soup 0.878 and 0.732).
Mixing the base's own chat answers back into training recovers most of that, but test-ood falls from 0.743 to 0.685
for v4 seed 1. Blending the v5 soup's weights toward the base doesn't: at 3 to 1, GSM8K-200 rises to 0.890 and
MMLU-200 falls to 0.730. Training on all 20k train tasks in place of 12k lowered val and test-ood. The soup is one
model with no seed spread of its own. Only one base model was trained.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @armorfaye, 2026-12-02 (team lead; App installed on the private copy under "Only select repositories")
- Rules read and accepted by: @userjackshi, 2026-12-03 (qwen lane, track ft-hf)
