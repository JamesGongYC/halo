# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: ft-gemma
- Model: google/gemma-4-26B-A4B-it
- Category (optimization tracks): not an optimization track
- Reference row (optimization tracks): none
- Best-use tracks: modal
- Team lead: @armorfaye
- Branch of the public fork that holds the final code: model/gemma

## What changed and why

The model reads a visual detection task in words, plus a few example images drawn as character grids, and writes the
literal weights of a tiny CNN that solves it. The network is then scored on hidden images. We post-train
Gemma-4 26B-A4B with Halo LoRA SFT on derivations that a program writes, with no teacher model. Each answer reads the
grid legend, builds each motif's matched filter row by row, works out counts and readouts step by step, writes each
boolean rule as its truth table and then one hidden unit per class-1 case, labels every kernel block with its role
and ends with the JSON. Every training row scores reward 1.0 by construction, and rows come only from the train
splits.

The adapter sits on the attention projections of the language model (`q/k/v/o_proj`, r=64). Gemma 4 wraps the vision
and audio towers' projections in `Gemma4ClippableLinear`, which Halo excludes from LoRA rather than failing on, so
the adapter lands on the language model alone; the routed experts stay frozen as released. The recipe is
`examples/sft/gemma4/weight-programming-gemma4-26b-a4b-lora-derivation.yaml`, and it states Gemma 4's constraints
explicitly: `moe_balancing: none` (the family has no aux-loss term and no EP bias-update path), `sdpa` attention
(the only viable backend at `global_head_dim=512`), and no `fp32_non_ep_params`, which is refused at model load.

The task kit, the data generator and the eval are in `scripts/environments/weight_programming/`, shared with this
team's other lanes.

## Result

On the held-out `test-ood` split, pass@1 over 600 prompts with 3 samples each, the adapter takes the model from
0.0669 to 0.4350. On `test-id`, 500 prompts, 0.1415 to 0.4405. Base is `google/gemma-4-26B-A4B-it` unmodified;
ours is that same model with the adapter merged in. The three samples give three measurements a side: base
0.0565 / 0.0817 / 0.0625, ours 0.4362 / 0.4450 / 0.4239, so the gap is far wider than the spread.

Sampling is temperature 0.7, top_p 0.95, max_tokens 4096, max_model_len 16384, vLLM on one H100. Reward is
max(0, (accuracy - chance) / (1 - chance)) on hidden images, and an answer that does not parse scores 0.

By axis on `test-ood`, base to ours: count-16 0.032 to 0.860, held-out-motif 0.011 to 0.600, kernel-5 0.252 to
0.655, paraphrase 0.126 to 0.493, xor 0.000 to 0.076, dark-motif 0.010 to 0.045. Answers that do not parse fall
from 1,582 of 1,800 to 221, so most of the gain is the model learning to emit a well-formed network at all, and
the rest is it getting the filters right on tasks whose motifs, kernel size or wording it never saw.

## How to reproduce

The splits are drawn, not committed, and `splits.py` exits if their hashes drift from `splits_manifest.json`. They
reproduce on x86_64 Linux with the image's numpy (2.4.6); they do **not** reproduce on Windows, where every split
drifts. Build the rows on Linux:

```bash
python -m scripts.environments.weight_programming.splits --out <splits>
python -m scripts.environments.weight_programming.derivations --splits <splits> --out rows.jsonl \
  --per-family 2400 --limit 12000 --seed 0 --compose-steps truth-table --swap-and-not-fraction 0.5 \
  --filter-steps rows --symbol-fraction 0.5 --color-steps roles
python -m scripts.environments.weight_programming.derivations --splits <splits> --split train-color-count \
  --out colour-count.jsonl --seed 0 --color-steps roles
cat rows.jsonl colour-count.jsonl > /mnt/halo/data/train-derivation.jsonl   # 13,200 rows
```

Then one seed trains and its final adapter is merged:

```bash
python scripts/training/sft.py examples/sft/gemma4/weight-programming-gemma4-26b-a4b-lora-derivation.yaml \
  --output_dir=/mnt/halo/runs/wp-gemma4-deriv-s42/checkpoint --report_to=none --seed=42
```

On Modal, `modal_train.py run_sft --gpu B200` uploads the rows, trains and merges on one B200.

One GPU either way. Training took 34.7 minutes on one B200; the scores were measured on one H100 serving the
merged model through vLLM, which is the hardware the manifest names. The short command in `run.command` scores 50
`test-ood` prompts at one sample each and takes 6 minutes end to end, image pull and model load included.

The writeup is at
[huggingface.co/spaces/jamesgongyc/halo-gemma4-weight-programming](https://huggingface.co/spaces/jamesgongyc/halo-gemma4-weight-programming),
open without signing in. The adapter is published at
[jamesgongyc/gemma-4-26b-a4b-weight-programming-lora](https://huggingface.co/jamesgongyc/gemma-4-26b-a4b-weight-programming-lora)
and the 13,200 training rows at
[jamesgongyc/weight-programming-derivations](https://huggingface.co/datasets/jamesgongyc/weight-programming-derivations),
whose `eval/` folder also holds the two splits the scores were measured on. The merged model, the released base with that adapter applied, is published at
[jamesgongyc/gemma-4-26b-a4b-weight-programming](https://huggingface.co/jamesgongyc/gemma-4-26b-a4b-weight-programming);
it is what the reproduction command scores, because the eval path loads a whole model and not an adapter.

`competition/artifacts/gemma/` holds the evidence for the numbers above: `reports/` has the eval report of each
model, `answers/` has every answer file behind them gzipped, so the scores can be rechecked without a GPU, and
`logs/` has the training log and the three eval logs with local paths redacted.

## What it builds on

The `weight_programming` task kit, data generator, eval and Modal launchers are this team's own shared work, first
written for the qwen and gpt-oss lanes; this lane reuses them unchanged and adds the Gemma 4 recipe. Nothing from
outside the team is reused, so `builds_on` is empty.

## Limits

Two axes stay near the floor. `xor` reaches 0.076 and `dark-motif` 0.045, against 0.000 and 0.010 for the base
model: writing a hidden layer per true case of a truth table, and inverting the polarity the grid legend implies,
are the two things the derivations teach least well. `compose` is the weakest family on both splits (0.113 on
test-ood), and it is also the largest, so the headline is held down mostly by it.

One training seed was run, seed 42. The three repeats vary sampling alone, so they bound sampling noise and say
nothing about run-to-run variance. Only `test-id` and `test-ood` were scored; the late `fresh-*` splits were
left unopened. The adapter was never compared against a full fine-tune, a larger rank, or expert adapters under
EP. No soup and no rejection-sampling pass were run. This is one clean pass, and a tuned result would take
several more.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @JamesGongYC, 2026-12-02
