# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: ft-inkling
- Model: thinkingmachines/Inkling-2-Mini
- Category (optimization tracks): not an optimization track
- Reference row (optimization tracks): none
- Best-use tracks: modal
- Team lead: @armorfaye
- Branch of the public fork that holds the final code: model/inkling

## What changed and why

The model reads a visual detection task in words, plus a few example images drawn as character grids, and writes the
literal weights of a tiny CNN that solves it. The network is then scored on hidden images. We post-train
Inkling-2-Mini with Halo LoRA SFT on 4,000 derivations that a program writes, with no teacher model. Each answer reads
the grid legend, builds matched filters, counts and readouts step by step, writes each boolean rule as its truth
table and then one hidden unit per class-1 case, lists every kernel as a labelled block and ends with the JSON. Every
training row scores reward 1.0 by construction. The adapter sits on the attention of the text tower, and the experts
stay frozen as released. It is folded into a copy of the release, which vLLM serves.

The task kit, the data generator (`derivations.py`), the eval and the Modal launchers are in
`scripts/environments/weight_programming/`; the recipe is
`examples/sft/inkling2/weight-programming-inkling2-mini-lora-derivation.yaml`. The lane owner is @mathingleft. A coding
agent drafted this manifest on the team lead's call in issue #79.

## Result

Reward on the task kinds held out of training, `test-ood`: the written CNN's accuracy on hidden images, rescaled so
that chance is 0 and perfect is 1. The base model scores 0.755 and ours 0.771. That gain of 0.016 is inside sampling
noise, roughly 0.04 at 600 tasks with the base at 1 sample, so we do not claim a `test-ood` gain over the base. On
`test-id` the base scores 0.816 and ours 0.971, and on `val` 0.919 and 0.959, which are well outside it.

Each eval ran on one B200 on Modal. Ours: 3 samples per task, temperature 0.7, top-p 0.95, at most 4,096 new tokens,
sampling seed 0. The base model and the RFT model reason at length and ran at 16,384 new tokens, the base at 1 sample.
Generation is vLLM's Inkling 2 build with the `vllm_inkling2_loop` plugin; `evaluate.py` scores the answers.

| point | base | ours |
|---|---|---|
| test-id reward, the SFT model | 0.816 | 0.971 |
| test-ood reward, the SFT model | 0.755 | 0.771 |
| test-ood, verified best-of-3 (pick by the visible examples), the SFT model | - | 0.812 |
| test-ood count-16, the SFT model | 0.888 | 0.948 |
| test-ood held-out motif, the SFT model | 0.865 | 0.974 |
| test-ood kernel-5, the SFT model | 0.795 | 0.95 |
| test-ood paraphrase, the SFT model | 0.756 | 0.868 |
| test-ood xor, the SFT model | 0.429 | 0.734 |
| test-ood dark motif, the SFT model | 0.874 | 0.188 |
| val reward, the SFT model | 0.919 | 0.959 |
| test-id reward, the same model in mathingleft's own eval (issue #73) | 0.816 | 0.973 |
| test-ood reward, the same model in mathingleft's own eval (issue #73) | 0.755 | 0.75 |
| val reward, the same model in mathingleft's own eval (issue #73) | 0.919 | 0.966 |
| test-ood xor, the same model in mathingleft's own eval (issue #73) | 0.429 | 0.69 |
| test-ood dark motif, the same model in mathingleft's own eval (issue #73) | 0.874 | 0.208 |
| val reward, not submitted: RFT on Mini's own shortest correct traces (issue #79) | 0.919 | 0.881 |
| test-id reward, not submitted: that RFT model | 0.816 | 0.794 |
| test-ood reward, not submitted: that RFT model | 0.755 | 0.694 |
| test-ood, verified best-of-3, not submitted: that RFT model | - | 0.833 |
| test-ood dark motif, not submitted: that RFT model | 0.874 | 0.88 |
| test-ood xor, not submitted: that RFT model | 0.429 | 0.339 |
| test-ood kernel-5, not submitted: that RFT model | 0.795 | 0.582 |
| fresh-ood reward (300 tasks built after the choice, scored once), the SFT model | 0.722 | 0.763 |
| fresh-ood, verified best-of-3, the SFT model | - | 0.874 |
| fresh-ood nor, the SFT model | 0.718 | 0.449 |
| fresh-ood xnor, the SFT model | 0.412 | 0.784 |
| fresh-ood kernel-7, the SFT model | 0.708 | 0.813 |
| fresh-ood count-20, the SFT model | 0.966 | 0.849 |
| fresh-ood fresh wording, the SFT model | 0.808 | 0.963 |
| fresh-arch reward (240 tasks of the training kinds in networks no other split asks for, scored once), the SFT model | 0.932 | 0.484 |
| fresh-arch, verified best-of-3, the SFT model | - | 0.638 |
| fresh-arch count-3-class, the SFT model | 1.000 | 0.034 |
| fresh-arch line-wide, the SFT model | 0.880 | 0.663 |
| fresh-arch motif-avg-pool, the SFT model | 0.921 | 0.703 |

The headline is our rerun of the eval, because its answers, logs and report are in the artifacts. mathingleft's own eval
of the same model and settings (issue #73) is the second block of rows; the two evals differ in sampling.

We chose this model by a rule fixed in issue #79 before the RFT eval: the RFT model, trained on Mini's own shortest
correct traces, replaces it only if its val beats 0.966. It scored 0.881, so this model stays. The RFT rows are marked
not submitted.

The `fresh-ood` split is 300 tasks whose rules, kernel size, count range and wording appear in no other split. It was
built after the choice, each model was scored on it once, and it chose nothing. The base ran at 1 sample and 16,384
tokens. Our 0.763 against the base's 0.722 is inside noise.

The `fresh-arch` split is 240 tasks of the training kinds in networks no other split asks for: a motif with average
pooling, a line with two channels and a hidden layer of two, a count with a third output class. It was scored the same
way. The base scores 0.932 and ours 0.484: the base reasons about the network it is asked for, and our model, trained
only on the standard networks, mostly does not. The 3-class count falls from 1.000 to 0.034. The answers stay unread, so
the cause is not traced.

The derivation method is held-out-informed: its rows were designed in the qwen lane after seeing which held-out axes
the earlier rows failed.

`competition/artifacts/inkling/` holds `reports/`, the evaluate report behind each of our points, the RFT model's, and
both models' on `fresh-ood` and `fresh-arch`, and `logs/`, their generation and scoring logs with local paths redacted.
The answer files are not in git; they go to the HF dataset, and the `fresh-ood` and `fresh-arch` ones stay unopened
until after the cutoff, as their rules say.

## How to reproduce

Generation needs vLLM's Inkling 2 build on a B200, so the eval runs on Modal. `evaluate.py` scores answers, and its own
`--modal` flag generates with the default engine, which cannot serve Inkling-2-Mini. The eval is therefore three steps:
build the splits, generate with `modal_generate.py --engine inkling2-loop`, score the directory. As written it scores the
base model; for ours, swap in the checkpoint and use `--max-tokens 4096 --max-model-len 8192`:

```bash
python -m scripts.environments.weight_programming.splits --out /tmp/wp-splits && \
modal run -m scripts.environments.weight_programming.modal_generate --splits /tmp/wp-splits --out /tmp/wp-eval \
  --model thinkingmachines/Inkling-2-Mini --engine inkling2-loop --split val,test-id,test-ood --max-tokens 16384 --max-model-len 20480 && \
python -m scripts.environments.weight_programming.evaluate --answers /tmp/wp-eval --splits /tmp/wp-splits --split val,test-id,test-ood --out /tmp/wp-eval
```

One B200. `run.command`, the same eval with `--limit 50 --n 1` on our checkpoint, is added once the Hugging Face repos
exist, with its minutes. Training: `derivations.py --per-family 800 --limit 4000` writes the rows; then the adapter
trains for 250 steps and is folded into the release. The fold is a Modal function with no plain entry point:

```bash
python scripts/training/sft.py examples/sft/inkling2/weight-programming-inkling2-mini-lora-derivation.yaml \
  --output_dir=/mnt/halo/runs/inkling-mini-deriv-v4-4k-s42/checkpoint --report_to=none --seed=42
modal run -m scripts.environments.weight_programming.modal_merge_inkling2_loop_adapter \
  --adapter /mnt/halo/runs/inkling-mini-deriv-v4-4k-s42/checkpoint/checkpoint-250 \
  --out /mnt/halo/runs/inkling-mini-deriv-v4-4k-s42/merged-native
```

On Modal, `modal_train.py run_sft --gpu B200` trains. Each of these steps ran on its own; the chained eval line has not
been run as one.

## What it builds on

Halo at `base_commit` and the Inkling-2-Mini weights. The derivation method comes from the qwen lane of this team.

## Limits

The gain over the base model is on the training kinds (`test-id`) and on `val`, not on the held-out kinds overall: `test-ood` 0.771
against the base's 0.755 is inside sampling noise. Dark motifs, drawn with inverted polarity, fall from the base's 0.874
to 0.188. The derivation rows hold no dark motifs, and SFT replaces the base's own reasoning with the template, so the
model gives up a skill the base had. xor rises from 0.429 to only 0.734. On `fresh-ood`, nor is the weakest kind, 0.449.

The RFT model keeps the base's dark-motif skill, 0.880, but loses elsewhere: xor 0.339 and `kernel-5` 0.582, and it was
not submitted. The base and the RFT model ran at 16,384 tokens and ours at 4,096, and the base at 1 sample against our
3, so the comparison mixes budgets and repeats. General ability was not measured for this model. Only one training
seed and one row count were run, so there is no seed spread. The methods were designed after seeing which held-out axes
qwen's rows failed, so `test-ood` is not a clean test of them; `fresh-ood`, built after the choice, is the cleaner one.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @armorfaye, 2026-12-02 (team lead; App installed on the private copy under "Only select repositories")
- Rules read and accepted by: @mathingleft, 2026-12-04 (inkling lane, track ft-inkling)
