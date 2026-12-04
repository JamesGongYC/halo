"""Halo training jobs of the weight_programming project on Modal. `run_grpo` is environmental GRPO in one H100:2
container: the trainer on GPU 0 and a vLLM server (an isolated venv replaying Dockerfile.vllm's release path) on GPU 1.
`run_sft` is LoRA SFT on one H100 on the hopper image, or with `--gpu B200` on one B200 on the blackwell image, whose
FA4 carries gpt-oss's live sinks without eager's full score matrix. Both merge the final LoRA adapter into <run>/merged.
    modal run scripts/environments/weight_programming/modal_train.py::run_grpo --config <yaml> --run-name <name>
    modal run scripts/environments/weight_programming/modal_train.py::run_sft --config <yaml> --run-name <name>"""

import json
import os
import shlex
import subprocess
import threading
import time
import urllib.request
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

import modal

TRAINER_IMAGE = "public.ecr.aws/whitecircle/halo:hopper-1.3.0"
BLACKWELL_TRAINER_IMAGE = "public.ecr.aws/whitecircle/halo:blackwell-1.3.0"
VENV = "/opt/vllm-env"
REPO_MOUNT = "/repo"
VOLUME_ROOT = "/mnt/halo"
SPLITS_DIR = "/tmp/wp-splits"
SERVER_PORT = 8000
VLLM_PYTHON = f"{VENV}/bin/python"
NCCL_SO_PATH = f"{VENV}/lib/python3.12/site-packages/nvidia/nccl/lib/libnccl.so.2"
# Dockerfile.vllm's release-path ENV, for the build-time checks and the server process alone.
SERVER_ENV = {
    "PYTHONPATH": "/opt/vllm_patches:/opt/nccl_compat",
    "PATH": f"{VENV}/bin:/usr/local/cuda/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin",
    "LD_LIBRARY_PATH": "/usr/local/nvidia/lib64:/usr/local/nvidia/lib",
    "VLLM_USE_V2_MODEL_RUNNER": "1",
    "VLLM_ENFORCE_STRICT_TOOL_CALLING": "0",
    "VLLM_SERVER_DEV_MODE": "1",
    "VLLM_NCCL_SO_PATH": NCCL_SO_PATH,
}
# docker-compose.vllm.yml's no-fabric recipe: both ends of the weight-sync group must agree.
NCCL_ENV = {"NCCL_DEBUG": "WARN", "NCCL_IB_DISABLE": "1", "NCCL_NET": "Socket", "NCCL_SOCKET_IFNAME": "^docker,veth"}
# One Hub cache on the volume for both processes, so the server's download is the trainer's too.
CACHE_ENV = {"HF_HOME": f"{VOLUME_ROOT}/hf", "HF_DATASETS_CACHE": f"{VOLUME_ROOT}/hf/datasets"}
WHEEL_INDEXES = " ".join(
    f"--extra-index-url {url}"
    for url in (
        "https://download.pytorch.org/whl/cu130",
        "https://flashinfer.ai/whl/cu130",
        "https://flashinfer.ai/whl",
    )
)
SERVER_PASSTHROUGH_PREFIXES = ("NVIDIA_", "CUDA_", "HF_")
SERVER_PASSTHROUGH = ("HOME", "TMPDIR", "TERM", "LANG", "LC_CTYPE")
COMMIT_INTERVAL_S = 120
HEALTH_POLL_S = 5
LOG_TAIL_LINES = 60


def _in_server_env(command: str) -> str:
    assignments = " ".join(f"{key}={shlex.quote(value)}" for key, value in SERVER_ENV.items())
    return f"env -i HOME=/root TMPDIR=/tmp {assignments} {command}"


def _build_trainer_base(tag: str = TRAINER_IMAGE) -> modal.Image:
    return modal.Image.from_registry(tag).entrypoint([])


def _build_image() -> modal.Image:
    repo = Path(__file__).resolve().parents[3]
    here = Path(__file__).resolve().parent
    docker = repo / "docker"
    patches = docker / "vllm" / "patches"
    plugins = docker / "vllm" / "plugins"
    patch_files = (
        "vllm_layerwise_reload_patch.py",
        "vllm_weight_transfer_reinit_patch.py",
        "vllm_reasoning_forced_end_patch.py",
        "vllm_thinking_budget_completion_patch.py",
        "vllm_image_identity_patch.py",
        "sitecustomize.py",
        "vllm_topp_split_guard_patch.py",
    )
    image = _build_trainer_base()
    for name, destination in (
        (repo / "LICENSE", "/opt/halo-license/LICENSE"),
        (repo / "APACHE-2.0.txt", "/opt/halo-license/APACHE-2.0.txt"),
        (docker / "engine_source_patch.py", "/opt/halo/engine_source_patch.py"),
        (patches / "patch_vllm_source.py", "/opt/halo/patch_vllm_source.py"),
        (plugins / "gpt_oss_text_tool_parser.py", "/opt/gpt_oss_text_tool_parser.py"),
        (plugins / "gpt_oss_reasoning_parser.py", "/opt/gpt_oss_reasoning_parser.py"),
        (repo / "uv.lock", "/tmp/uv.lock"),
        (docker / "nccl_pin.py", "/tmp/nccl_pin.py"),
        (here / "modal_vllm_requirements.txt", "/tmp/vllm_requirements.txt"),
        *((patches / name, f"/opt/vllm_patches/{name}") for name in patch_files),
        (docker / "vllm" / "verify_image.py", "/tmp/verify_image.py"),
        (patches / "verify_topp_split_guard.py", "/tmp/verify_topp_split_guard.py"),
        (plugins / "verify_gptoss_plugins.py", "/tmp/verify_gptoss_plugins.py"),
    ):
        image = image.add_local_file(name, destination, copy=True)
    image = image.add_local_dir(docker / "vllm" / "parity", "/tmp/parity", copy=True)
    shim = "/opt/nccl_compat/halo/weight_sync/transport"
    return image.run_commands(
        f"uv venv {VENV} --python /usr/bin/python3",
        # The complete freeze of vllm/vllm-openai:v0.32.0, so nothing resolves; single node, so no EFA and no deep_ep.
        f"uv pip install --python {VLLM_PYTHON} -r /tmp/vllm_requirements.txt vllm==0.32.0 {WHEEL_INDEXES}"
        " --index-strategy unsafe-best-match --no-deps",
        _in_server_env(f"{VLLM_PYTHON} /opt/halo/patch_vllm_source.py"),
        f"NCCL_V=$({VLLM_PYTHON} /tmp/nccl_pin.py /tmp/uv.lock)"
        f" && uv pip install --python {VLLM_PYTHON} nvidia-nccl-cu13==$NCCL_V --no-deps",
        _in_server_env(f"{VLLM_PYTHON} /tmp/nccl_pin.py /tmp/uv.lock --verify"),
        f"test -f {NCCL_SO_PATH}",
        f"mkdir -p {shim}"
        f" && touch /opt/nccl_compat/halo/__init__.py /opt/nccl_compat/halo/weight_sync/__init__.py {shim}/__init__.py"
        f" && echo 'from vllm.distributed.device_communicators.pynccl_wrapper import *' > {shim}/nccl_library.py",
        _in_server_env(f"{VLLM_PYTHON} /tmp/parity/check.py /tmp/parity"),
        _in_server_env(f"{VLLM_PYTHON} /tmp/verify_image.py release 0.32.0"),
        "cd /tmp && "
        + _in_server_env(f"CUDA_VISIBLE_DEVICES= TRITON_INTERPRET=1 {VLLM_PYTHON} /tmp/verify_topp_split_guard.py"),
        "cd /tmp && "
        + _in_server_env(f"CUDA_VISIBLE_DEVICES= TRITON_INTERPRET=1 {VLLM_PYTHON} /tmp/verify_gptoss_plugins.py /opt"),
    )


def _build_repo_mount(image: modal.Image) -> modal.Image:
    repo = Path(__file__).resolve().parents[3]
    ignore = ["**/__pycache__", "**/*.pyc"]
    for name in ("halo", "scripts", "examples", "jinja-templates"):
        image = image.add_local_dir(repo / name, f"{REPO_MOUNT}/{name}", ignore=ignore)
    return image


app = modal.App("halo-wp-train")
volume = modal.Volume.from_name("halo-runs", version=2, create_if_missing=True)
server_image = _build_image() if modal.is_local() else None
grpo_image = _build_repo_mount(server_image) if modal.is_local() else None
trainer_image = _build_repo_mount(_build_trainer_base()) if modal.is_local() else None
blackwell_trainer_image = _build_repo_mount(_build_trainer_base(BLACKWELL_TRAINER_IMAGE)) if modal.is_local() else None


def _server_environment() -> dict[str, str]:
    keep = {
        key: value
        for key, value in os.environ.items()
        if key in SERVER_PASSTHROUGH or key.startswith(SERVER_PASSTHROUGH_PREFIXES)
    }
    return {**keep, **SERVER_ENV, **NCCL_ENV, **CACHE_ENV, "CUDA_VISIBLE_DEVICES": "1"}


def _trainer_environment() -> dict[str, str]:
    # Modal's own PYTHONPATH entries (/pkg, /root) would shadow the image's packages in the trainer.
    return {
        **os.environ,
        **NCCL_ENV,
        "PYTHONPATH": REPO_MOUNT,
        **CACHE_ENV,
        "CUDA_VISIBLE_DEVICES": "0",
        "HALO_DATA_ROOT": VOLUME_ROOT,
        "TMPDIR": "/tmp/h",
        "WANDB_MODE": "disabled",
    }


def _tail(path: str) -> str:
    with open(path, errors="replace") as handle:
        return "".join(handle.readlines()[-LOG_TAIL_LINES:])


def _wait_for_server(server: subprocess.Popen, log_path: str, deadline: float) -> None:
    url = f"http://127.0.0.1:{SERVER_PORT}/health"
    while time.monotonic() < deadline:
        if server.poll() is not None:
            raise RuntimeError(f"vllm server exited with {server.returncode}:\n{_tail(log_path)}")
        try:
            with urllib.request.urlopen(url, timeout=5):
                return
        except OSError:
            time.sleep(HEALTH_POLL_S)
    raise TimeoutError(f"vllm server not healthy before the deadline:\n{_tail(log_path)}")


def _commit_periodically(stop: threading.Event) -> None:
    while not stop.wait(COMMIT_INTERVAL_S):
        volume.commit()


@contextmanager
def _committing_volume() -> Iterator[None]:
    stop = threading.Event()
    committer = threading.Thread(target=_commit_periodically, args=(stop,), daemon=True)
    committer.start()
    try:
        yield
    finally:
        stop.set()
        committer.join()
        volume.commit()


def _prepare_run(run_name: str) -> tuple[str, dict[str, str]]:
    """Creates the run directory and returns it with the trainer environment, after checking that ``halo`` resolves to
    the mounted checkout."""
    run_dir = f"{VOLUME_ROOT}/runs/{run_name}"
    os.makedirs(run_dir, exist_ok=True)
    os.makedirs("/tmp/h", exist_ok=True)
    trainer_env = _trainer_environment()
    probe = subprocess.run(
        ["python", "-c", "import halo; print(halo.__file__)"],
        cwd=REPO_MOUNT, env=trainer_env, capture_output=True, text=True, check=True,
    ).stdout.strip()  # fmt: skip
    if not probe.startswith(f"{REPO_MOUNT}/"):
        raise RuntimeError(f"halo resolves to {probe}, not the mounted checkout under {REPO_MOUNT}")
    return run_dir, trainer_env


def _run_logged(command: list[str], env: dict[str, str], log_path: str, deadline: float) -> int:
    """Runs ``command`` in the checkout, teeing its output to stdout and ``log_path``, killed at ``deadline``."""
    with open(log_path, "w") as log:
        process = subprocess.Popen(
            command, env=env, cwd=REPO_MOUNT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True
        )
        killer = threading.Timer(max(deadline - time.monotonic(), 0), process.kill)
        killer.start()
        try:
            for line in process.stdout:
                print(line, end="", flush=True)
                log.write(line)
                log.flush()
            return process.wait()
        finally:
            killer.cancel()


def _find_final_adapter(checkpoint_dir: str) -> str:
    """Returns the last ``checkpoint-N`` of a finished run; raises unless it holds an adapter and reached max_steps."""
    saved = sorted(
        (int(path.name.rsplit("-", 1)[1]), path)
        for path in Path(checkpoint_dir).glob("checkpoint-*")
        if (path / "trainer_state.json").is_file()
    )
    if not saved:
        raise RuntimeError(f"no complete checkpoint under {checkpoint_dir}: set save_strategy: steps so the run saves")
    step, final = saved[-1]
    state = json.loads((final / "trainer_state.json").read_text())
    if step != state["max_steps"]:
        raise RuntimeError(f"last checkpoint {final} is step {step} of {state['max_steps']}: the run ended short")
    if not (final / "adapter_config.json").is_file():
        raise RuntimeError(f"{final} holds no adapter_config.json: the run needs use_peft: true to produce an adapter")
    return str(final)


def _merge_final_adapter(run_dir: str, env: dict[str, str]) -> None:
    """Merges the run's final adapter, whose base is read from its adapter_config.json, into ``<run_dir>/merged``."""
    with _committing_volume():
        adapter_dir = _find_final_adapter(f"{run_dir}/checkpoint")
        print(f"final adapter {adapter_dir}", flush=True)
        subprocess.run(
            [
                "python", "scripts/after_training/merge_peft_adapters.py",
                "--adapter_dir", adapter_dir, "--output_dir", f"{run_dir}/merged",
            ],
            env=env, cwd=REPO_MOUNT, check=True,
        )  # fmt: skip


@app.function(image=server_image, cpu=1, timeout=600)
def check_server_image() -> str:
    """Builds the image (its steps are the verification) and reports the server venv's stack."""
    code = "import torch, vllm, flashinfer.jit; print(vllm.__version__, torch.__version__, torch.version.cuda)"
    return subprocess.run([VLLM_PYTHON, "-c", code], capture_output=True, text=True, check=True, env=SERVER_ENV).stdout


@app.function(
    image=grpo_image,
    gpu="H100:2",
    timeout=24 * 3600,
    volumes={VOLUME_ROOT: volume},
)
def grpo(
    config: str,
    run_name: str,
    model: str,
    overrides: list[str],
    tools: bool,
    max_model_len: int,
    gpu_memory_utilization: float,
    timeout_minutes: int,
    server_start_timeout_minutes: int,
    merge: bool,
) -> str:
    deadline = time.monotonic() + timeout_minutes * 60
    gpus = subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True, check=True).stdout.splitlines()
    if len(gpus) != 2:
        raise RuntimeError(f"the run needs exactly 2 GPUs (trainer 0, server 1), saw {len(gpus)}: {gpus}")
    run_dir, trainer_env = _prepare_run(run_name)
    subprocess.run(
        ["python", "-m", "scripts.environments.weight_programming.splits", "--out", SPLITS_DIR],
        cwd=REPO_MOUNT, env=trainer_env, check=True,
    )  # fmt: skip
    server_env = _server_environment()
    # One download before both processes read the cache, so they do not race on it; a model on the volume (an SFT
    # merge) is read in place.
    if not os.path.isdir(model):
        subprocess.run([f"{VENV}/bin/hf", "download", model], env=server_env, check=True)

    serve = [
        f"{VENV}/bin/vllm", "serve", model,
        "--host", "127.0.0.1", "--port", str(SERVER_PORT),
        "--max-model-len", str(max_model_len),
        "--gpu-memory-utilization", str(gpu_memory_utilization),
        "--weight-transfer-config", '{"backend":"nccl"}',
        "--return-tokens-as-token-ids",
        "--logprobs-mode", "processed_logprobs",
        "--enable-prefix-caching",
    ]  # fmt: skip
    if tools:
        serve += ["--enable-auto-tool-choice", "--tool-call-parser", "hermes"]
    server_log = f"{run_dir}/vllm.log"
    trainer_log = f"{run_dir}/train.log"
    server = None
    with _committing_volume():
        try:
            with open(server_log, "w") as log:
                server = subprocess.Popen(serve, env=server_env, stdout=log, stderr=subprocess.STDOUT, cwd="/tmp")
            server_deadline = min(deadline, time.monotonic() + server_start_timeout_minutes * 60)
            _wait_for_server(server, server_log, server_deadline)
            print(f"vllm server healthy; log {server_log}", flush=True)

            command = [
                "torchrun", "--nproc_per_node=1",
                "scripts/environments/weight_programming/train_grpo.py", config,
                f"--model_name_or_path={model}", f"--output_dir={run_dir}/checkpoint", "--report_to=none", *overrides,
            ]  # fmt: skip
            code = _run_logged(command, trainer_env, trainer_log, deadline)
            if code != 0:
                raise RuntimeError(
                    f"trainer exited with {code} (see {trainer_log}); vllm log tail:\n{_tail(server_log)}"
                )
        finally:
            if server is not None and server.poll() is None:
                server.terminate()
                try:
                    server.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    server.kill()
    if merge:
        _merge_final_adapter(run_dir, trainer_env)
    return run_dir


def _run_sft(config: str, run_name: str, overrides: list[str], merge: bool, timeout_minutes: int) -> str:
    deadline = time.monotonic() + timeout_minutes * 60
    run_dir, trainer_env = _prepare_run(run_name)
    checkpoint_dir = f"{run_dir}/checkpoint"
    command = [
        "python", "scripts/training/sft.py", config,
        f"--output_dir={checkpoint_dir}", "--report_to=none", *overrides,
    ]  # fmt: skip
    with _committing_volume():
        code = _run_logged(command, trainer_env, f"{run_dir}/train.log", deadline)
        if code != 0:
            raise RuntimeError(f"sft exited with {code} (see {run_dir}/train.log)")
    if merge:
        _merge_final_adapter(run_dir, trainer_env)
    return run_dir


# One function per GPU type: Modal fixes a function's image and GPU when it is declared.
sft = app.function(image=trainer_image, gpu="H100", timeout=24 * 3600, volumes={VOLUME_ROOT: volume}, name="sft")(
    _run_sft
)
sft_b200 = app.function(
    image=blackwell_trainer_image, gpu="B200", timeout=24 * 3600, volumes={VOLUME_ROOT: volume}, name="sft_b200"
)(_run_sft)
SFT_FUNCTIONS = {"H100": sft, "B200": sft_b200}


@app.local_entrypoint()
def run_grpo(
    config: str,
    run_name: str,
    model: str = "Qwen/Qwen3-4B-Instruct-2507",
    overrides: str = "",
    timeout_minutes: int = 60,
    tools: bool = False,
    max_model_len: int = 16384,
    gpu_memory_utilization: float = 0.85,
    server_start_timeout_minutes: int = 20,
    merge: bool = True,
):
    """``overrides`` is one shell-quoted string of ``--key=value`` trainer flags: Modal parses no repeated option.
    ``merge`` folds the final LoRA adapter into <run>/merged and raises for a run that trained none."""
    run_dir = grpo.remote(
        config=config,
        run_name=run_name,
        model=model,
        overrides=shlex.split(overrides),
        tools=tools,
        max_model_len=max_model_len,
        gpu_memory_utilization=gpu_memory_utilization,
        timeout_minutes=timeout_minutes,
        server_start_timeout_minutes=server_start_timeout_minutes,
        merge=merge,
    )
    print(f"run artifacts on volume halo-runs under {run_dir}")


@app.local_entrypoint()
def run_sft(
    config: str,
    run_name: str,
    data: str = "",
    overrides: str = "",
    merge: bool = True,
    timeout_minutes: int = 180,
    gpu: str = "H100",
):
    """``data`` is a local JSONL uploaded to the volume under /data/<file name> before the run; ``overrides`` is one
    shell-quoted string of ``--key=value`` trainer flags; ``gpu`` is one of ``SFT_FUNCTIONS``."""
    if gpu not in SFT_FUNCTIONS:
        raise ValueError(f"--gpu must be one of {sorted(SFT_FUNCTIONS)}, got {gpu!r}")
    if data:
        with volume.batch_upload(force=True) as batch:
            batch.put_file(data, f"/data/{Path(data).name}")
    run_dir = SFT_FUNCTIONS[gpu].remote(
        config=config,
        run_name=run_name,
        overrides=shlex.split(overrides),
        merge=merge,
        timeout_minutes=timeout_minutes,
    )
    print(f"run artifacts on volume halo-runs under {run_dir}")
