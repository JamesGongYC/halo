"""vLLM general plugin serving Inkling-2-Mini (``Inkling2LoopForConditionalGeneration``) on vLLM's Inkling 2 build:
registers the architecture, its config and parser, and the build's breakable CUDA graphs for it."""

import vllm.config.vllm as vllm_config_module
from vllm import ModelRegistry
from vllm.transformers_utils.config import _CONFIG_REGISTRY, register_config_parser

from .config import Inkling2LoopConfig, Inkling2LoopConfigParser

ARCHITECTURE = "Inkling2LoopForConditionalGeneration"


def register() -> None:
    """Idempotent: vLLM loads general plugins once in every process."""
    ModelRegistry.register_model(ARCHITECTURE, f"{__name__}.model:{ARCHITECTURE}")
    _CONFIG_REGISTRY[Inkling2LoopConfig.model_type] = Inkling2LoopConfig
    register_config_parser("hf")(Inkling2LoopConfigParser)
    # Inkling 2 runs without torch.compile, on breakable CUDA graphs; the build picks those by architecture.
    vllm_config_module.DEFAULT_BREAKABLE_CUDAGRAPH_ARCHITECTURES |= {ARCHITECTURE}
