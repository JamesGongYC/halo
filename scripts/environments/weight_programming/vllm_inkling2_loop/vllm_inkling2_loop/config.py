"""Inkling-2-Mini (``model_type: inkling2_loop``) configs for vLLM's Inkling 2 build, and the config parser that keeps
the checkpoint's precision metadata on ``hf_quant_config.json``."""

from pathlib import Path
from typing import Any, ClassVar

from transformers.configuration_utils import PreTrainedConfig
from vllm.models.inkling2.configs import Inkling2MMConfig, Inkling2ModelConfig
from vllm.transformers_utils.config import HFConfigParser

# transformers' Inkling2LoopTextConfig defaults, for a config built without a ``loop_config``.
DEFAULT_LOOP_CONFIG = {"core_start": 6, "core_end": 18, "num_passes": 3, "gate_rank": 64}


class Inkling2LoopModelConfig(Inkling2ModelConfig):
    """Inkling 2's text config plus the loop: layers ``[loop_layer_index_start, loop_layer_index_end)`` run
    ``loop_num_passes`` times."""

    model_type = "inkling2_loop_model"

    def __init__(self, *, loop_config: dict[str, Any] | None = None, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        loop_config = {**DEFAULT_LOOP_CONFIG, **(loop_config or {})}
        if loop_config.get("is_varloop"):
            raise ValueError("Inkling2Loop: variable-depth loops (loop_config.is_varloop) are not supported")
        self.loop_config = loop_config
        self.loop_layer_index_start = loop_config["core_start"]
        self.loop_layer_index_end = loop_config["core_end"]
        self.loop_num_passes = loop_config["num_passes"]
        self.loop_gate_rank = loop_config["gate_rank"]
        block = self.n_layers_per_attn_res_block
        if not 0 < self.loop_layer_index_start < self.loop_layer_index_end <= self.num_hidden_layers:
            raise ValueError(f"Inkling2Loop: invalid loop layer range {loop_config}")
        if self.loop_layer_index_start % block or self.loop_layer_index_end % block:
            raise ValueError(f"Inkling2Loop: the loop {loop_config} must start and end on a block of {block} layers")
        if self.loop_num_passes < 1:
            raise ValueError(f"Inkling2Loop: loop_num_passes ({self.loop_num_passes}) must be at least 1")


class Inkling2LoopConfig(Inkling2MMConfig):
    model_type = "inkling2_loop"
    sub_configs: ClassVar[dict[str, type[PreTrainedConfig]]] = {"text_config": Inkling2LoopModelConfig}

    def __init__(self, *, text_config: dict[str, Any] | Inkling2LoopModelConfig | None = None, **kwargs: Any) -> None:
        if not isinstance(text_config, Inkling2LoopModelConfig):
            text_config = Inkling2LoopModelConfig(**(text_config or {}))
        super().__init__(text_config=text_config, **kwargs)


class Inkling2LoopConfigParser(HFConfigParser):
    """The HF parser, minus config.json's ModelOpt ``quantization_config`` of an ``inkling2_loop`` checkpoint, so
    vLLM reads the per-tensor precisions from ``hf_quant_config.json`` (``Inkling2QuantConfig``) as it does for
    ``inkling2``."""

    def parse(
        self,
        model: str | Path,
        trust_remote_code: bool,
        revision: str | None = None,
        code_revision: str | None = None,
        **kwargs: Any,
    ) -> tuple[dict, PreTrainedConfig]:
        config_dict, config = super().parse(model, trust_remote_code, revision, code_revision, **kwargs)
        if config_dict.get("model_type") == Inkling2LoopConfig.model_type:
            config_dict = {key: value for key, value in config_dict.items() if key != "quantization_config"}
        return config_dict, config
