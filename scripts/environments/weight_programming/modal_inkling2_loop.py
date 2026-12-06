"""Serve Inkling-2-Mini with vLLM's Inkling 2 build plus the ``vllm_inkling2_loop`` plugin on one B200, and check it
against transformers: greedy tokens and first-token logits on weight_programming prompts, then throughput.
    modal run -m scripts.environments.weight_programming.modal_inkling2_loop
``hf_reference`` (transformers on the hopper trainer image, one H100) writes its tokens and logits to the volume;
``vllm_check`` (one B200) compares against them, at each loop pass count, and times sampled generation."""

import json
import subprocess
import sys
import time
from pathlib import Path

import modal

MODEL = "thinkingmachines/Inkling-2-Mini"
VLLM_IMAGE = "public.ecr.aws/whitecircle/halo:vllm-0.1.dev25249-1.3.0"
HF_IMAGE = "public.ecr.aws/whitecircle/halo:hopper-1.3.0"
VOLUME_PATH = "/mnt/halo"
REFERENCE_PATH = f"{VOLUME_PATH}/inkling-lane/mini-vllm/hf_reference.pt"
VLLM_RESULT_PATH = VOLUME_PATH + "/inkling-lane/mini-vllm/vllm_passes{num_passes}.pt"
REPO_MOUNT = "/repo"
SPLITS_DIR = "/tmp/splits"
PLUGIN_DIR = "/opt/vllm-inkling2-loop"
MAX_MODEL_LEN = 8192
# Logits kept per greedy step of the reference, to measure its margin where vLLM picks another token.
TOP_K = 20

repo = Path(__file__).resolve().parents[3]
ignore = ["**/__pycache__", "**/*.pyc"]


def _base_image(tag: str) -> modal.Image:
    # Modal needs a ``python`` and its own deps on sys.path, which the vLLM image's sitecustomize shadows (see
    # modal_generate.py).
    return (
        modal.Image.from_registry(tag)
        .entrypoint([])
        .run_commands(
            "ln -sf $(command -v python3) /usr/local/bin/python",
            "echo /__modal/deps > $(python3 -c \"import sysconfig; print(sysconfig.get_paths()['purelib'])\")"
            "/modal_deps.pth",
        )
        .env({"HF_HOME": f"{VOLUME_PATH}/hf", "HF_HUB_OFFLINE": "1"})
    )


vllm_image = (
    _base_image(VLLM_IMAGE)
    .add_local_dir(Path(__file__).parent / "vllm_inkling2_loop", PLUGIN_DIR, copy=True, ignore=ignore)
    .run_commands(f"python3 -m pip install --no-deps {PLUGIN_DIR}")
    .add_local_dir(repo / "scripts", f"{REPO_MOUNT}/scripts", ignore=ignore)
)
hf_image = (
    _base_image(HF_IMAGE)
    .env({"PYTHONPATH": REPO_MOUNT})
    .add_local_dir(repo / "halo", f"{REPO_MOUNT}/halo", ignore=ignore)
    .add_local_dir(repo / "scripts", f"{REPO_MOUNT}/scripts", ignore=ignore)
)
app = modal.App("inkling2-loop-vllm")
volume = modal.Volume.from_name("halo-runs", version=2)


def _test_ood_records(limit: int) -> list[dict]:
    subprocess.run(
        [sys.executable, "-m", "scripts.environments.weight_programming.splits", "--out", SPLITS_DIR],
        cwd=REPO_MOUNT, check=True, capture_output=True,
    )  # fmt: skip
    with open(f"{SPLITS_DIR}/test-ood.jsonl") as f:
        return [json.loads(line) for line in f][:limit]


def _conversation(record: dict) -> list[dict]:
    # tasks.py needs numpy, which the local Modal client may lack.
    from scripts.environments.weight_programming.tasks import SYSTEM_PROMPT  # noqa: PLC0415

    return [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": record["prompt"]}]


@app.function(image=hf_image, gpu="H100", timeout=1200, volumes={VOLUME_PATH: volume})
def hf_reference(num_prompts: int = 4, max_new_tokens: int = 128, passes: tuple[int, ...] = (3, 1)) -> None:
    """Greedy tokens, per-step top-k logits and first-token logits of transformers' bf16 model, per pass count."""
    import torch  # noqa: PLC0415
    from transformers import AutoTokenizer, Inkling2LoopForConditionalGeneration  # noqa: PLC0415

    from halo.model_loading.finalization import finalize_loaded_model  # noqa: PLC0415

    records = _test_ood_records(num_prompts)
    tokenizer = AutoTokenizer.from_pretrained(MODEL)
    prompts = [
        tokenizer(
            tokenizer.apply_chat_template(
                _conversation(record), tokenize=False, add_generation_prompt=True, reasoning_effort="none"
            ),
            add_special_tokens=False,
        ).input_ids
        for record in records
    ]
    model = Inkling2LoopForConditionalGeneration.from_pretrained(MODEL, dtype=torch.bfloat16, device_map="cuda")
    finalize_loaded_model(model)
    model.eval()
    text_config = model.model.language_model.config
    reference = {"prompts": prompts, "passes": {}}
    for num_passes in passes:
        text_config.loop_num_passes = num_passes
        runs = []
        for prompt in prompts:
            with torch.no_grad():
                out = model.generate(
                    torch.tensor([prompt], device="cuda"),
                    do_sample=False,
                    max_new_tokens=max_new_tokens,
                    min_new_tokens=max_new_tokens,
                    output_logits=True,
                    return_dict_in_generate=True,
                )
            logits = torch.cat(out.logits).float().cpu()
            top = logits.topk(TOP_K, dim=-1)
            with torch.no_grad():
                forced = model(out.sequences, use_cache=False).logits[0, len(prompt) - 1 : -1].float()
            teacher = forced.log_softmax(-1).gather(-1, out.sequences[0, len(prompt) :, None])[:, 0]
            runs.append(
                {
                    "tokens": out.sequences[0, len(prompt) :].tolist(),
                    "first_logits": logits[0],
                    "top_values": top.values,
                    "top_indices": top.indices,
                    "teacher_logprobs": teacher.cpu(),
                }
            )
            print(f"passes={num_passes} prompt_len={len(prompt)} tokens={runs[-1]['tokens'][:16]}")
        reference["passes"][num_passes] = runs
    Path(REFERENCE_PATH).parent.mkdir(parents=True, exist_ok=True)
    torch.save(reference, REFERENCE_PATH)
    volume.commit()


def _logit_vector(logprobs: dict, size: int):
    import torch  # noqa: PLC0415

    vector = torch.full((size,), float("nan"))
    for token, entry in logprobs.items():
        if token < size:
            vector[token] = entry.logprob
    return vector


@app.function(image=vllm_image, gpu="B200", timeout=1800, volumes={VOLUME_PATH: volume})
def vllm_check(num_passes: int = 3, throughput: bool = True, enforce_eager: bool = False) -> dict:
    """First-token logits and greedy tokens on ``hf_reference``'s prompts at ``num_passes`` loop passes, saved for
    ``compare``; with ``throughput``, the tok/s of 64 sampled test-ood generations of up to 2048 tokens per reasoning
    effort."""
    import torch  # noqa: PLC0415
    from vllm import LLM, SamplingParams  # noqa: PLC0415
    from vllm.inputs import TokensPrompt  # noqa: PLC0415

    volume.reload()
    reference = torch.load(REFERENCE_PATH)
    t0 = time.time()
    llm = LLM(
        model=MODEL,
        max_model_len=MAX_MODEL_LEN,
        limit_mm_per_prompt={"image": 0},
        max_logprobs=-1,
        logprobs_mode="raw_logprobs",
        hf_overrides={"text_config": {"loop_num_passes": num_passes}},
        enforce_eager=enforce_eager,
        seed=0,
    )
    report = {"num_passes": num_passes, "load_s": round(time.time() - t0)}
    prompts = [TokensPrompt(prompt_token_ids=ids) for ids in reference["prompts"]]
    first = llm.generate(prompts, SamplingParams(max_tokens=1, temperature=0, logprobs=-1))
    max_new = len(reference["passes"][num_passes][0]["tokens"])
    greedy = llm.generate(prompts, SamplingParams(max_tokens=max_new, min_tokens=max_new, temperature=0))
    # Teacher-forced on transformers' greedy continuation: the log-prob of each of its tokens.
    forced = llm.generate(
        [
            TokensPrompt(prompt_token_ids=ids + run["tokens"])
            for ids, run in zip(reference["prompts"], reference["passes"][num_passes], strict=True)
        ],
        SamplingParams(max_tokens=1, temperature=0, prompt_logprobs=0),
    )
    vocab = reference["passes"][num_passes][0]["first_logits"].shape[0]
    result = [
        {
            "first_logprobs": _logit_vector(f.outputs[0].logprobs[0], vocab),
            "tokens": list(g.outputs[0].token_ids),
            "teacher_logprobs": torch.tensor(
                [t.prompt_logprobs[i][token].logprob for i, token in enumerate(t.prompt_token_ids) if i >= len(ids)]
            ),
        }
        for f, g, t, ids in zip(first, greedy, forced, reference["prompts"], strict=True)
    ]
    torch.save(result, VLLM_RESULT_PATH.format(num_passes=num_passes))
    volume.commit()
    if throughput:
        records = _test_ood_records(64)
        report["throughput"] = {}
        for effort in ("none", "medium"):
            t0 = time.time()
            outs = llm.chat(
                [_conversation(record) for record in records],
                SamplingParams(temperature=0.7, top_p=0.95, max_tokens=2048, seed=0),
                chat_template_kwargs={"reasoning_effort": effort},
            )
            seconds = time.time() - t0
            lengths = [len(out.outputs[0].token_ids) for out in outs]
            report["throughput"][effort] = {
                "tok_per_s": round(sum(lengths) / seconds),
                "seconds": round(seconds, 1),
                "mean_tokens": round(sum(lengths) / len(lengths)),
                "hit_limit": sum(out.outputs[0].finish_reason == "length" for out in outs),
            }
            print(effort, report["throughput"][effort])
            print(outs[0].outputs[0].text[:1500])
    return report


def _logprob_metrics(hf: dict, got: dict, hf_base: dict | None = None, got_base: dict | None = None) -> dict:
    """KL(hf || vllm) of the first token, the log-prob gaps on transformers' greedy continuation (teacher-forced),
    and with the one-pass runs the correlation of the loop's effect (three passes minus one) on the first token."""
    import torch  # noqa: PLC0415

    hf_first, got_first = hf["first_logits"].log_softmax(-1), got["first_logprobs"]
    teacher_gap = (hf["teacher_logprobs"] - got["teacher_logprobs"]).abs()
    metrics = {
        "first_kl": round(torch.sum(hf_first.exp() * (hf_first - got_first)).item(), 5),
        "first_top20_max_abs_diff": round((hf_first - got_first)[hf_first.topk(20).indices].abs().max().item(), 4),
        "teacher_mean_abs_diff": round(teacher_gap.mean().item(), 4),
        "teacher_max_abs_diff": round(teacher_gap.max().item(), 4),
        "hf_teacher_mean_logprob": round(hf["teacher_logprobs"].mean().item(), 4),
    }
    if hf_base is not None:
        top = hf_first.topk(1000).indices
        effects = torch.stack(
            [(hf_first - hf_base["first_logits"].log_softmax(-1))[top], (got_first - got_base["first_logprobs"])[top]]
        )
        metrics["loop_effect_corr"] = round(torch.corrcoef(effects)[0, 1].item(), 4)
    return metrics


@app.function(image=vllm_image, timeout=600, volumes={VOLUME_PATH: volume})
def compare(passes: tuple[int, ...] = (3, 1)) -> list[dict]:
    """Per pass count and prompt: the first greedy token where vLLM leaves transformers, transformers' margin there
    (its top logit minus its logit of vLLM's token, when in its top 20) and ``_logprob_metrics``."""
    import torch  # noqa: PLC0415

    volume.reload()
    reference = torch.load(REFERENCE_PATH)
    results = {count: torch.load(VLLM_RESULT_PATH.format(num_passes=count)) for count in passes}
    rows = []
    for count in passes:
        for k, (ref, got) in enumerate(zip(reference["passes"][count], results[count], strict=True)):
            pairs = zip(got["tokens"], ref["tokens"], strict=True)
            divergence = next((step for step, (a, b) in enumerate(pairs) if a != b), None)
            row = {"passes": count, "prompt": k, "first_divergence": divergence}
            if divergence is not None:
                values, indices = ref["top_values"][divergence], ref["top_indices"][divergence].tolist()
                if got["tokens"][divergence] in indices:
                    margin = values[0] - values[indices.index(got["tokens"][divergence])]
                    row["hf_margin_at_divergence"] = round(margin.item(), 4)
            base = {}
            if count != 1 and 1 in results:
                base = {"hf_base": reference["passes"][1][k], "got_base": results[1][k]}
            row |= _logprob_metrics(ref, got, **base)
            rows.append(row)
            print(row)
    return rows


@app.local_entrypoint()
def main(reference: bool = True, throughput: bool = True, passes: str = "3,1", enforce_eager: bool = False) -> None:
    """Writes the reference (unless ``--no-reference``), then checks vLLM at each pass count in parallel; the first
    count also measures throughput."""
    if reference:
        hf_reference.remote()
    counts = [int(count) for count in passes.split(",")]
    calls = [(count, throughput and k == 0, enforce_eager) for k, count in enumerate(counts)]
    for report in vllm_check.starmap(calls):
        print(json.dumps(report, indent=1))
    compare.remote(tuple(counts))
