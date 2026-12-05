"""Inkling-2-Mini on vLLM's Inkling 2 model: the loop layers run ``loop_num_passes`` times, every pass after the first
from the pre-loop state, with message-gated inputs read from the previous pass.

The first pass runs the loop layers through Inkling 2's fused path. Each later pass runs its own copies of them (own
KV cache and short-conv state, the routed experts shared with the first pass) through a torch path, which needs the
block-residual mixes before their RMSNorm. Single GPU only (TP 1).
"""

import re
from collections.abc import Iterable, Iterator

import torch
from torch import nn
from vllm.config import VllmConfig
from vllm.distributed import get_tensor_model_parallel_world_size
from vllm.model_executor.layers.logits_processor import LogitsProcessor
from vllm.model_executor.layers.vocab_parallel_embedding import ParallelLMHead
from vllm.models.inkling2.model import Inkling2DecoderLayer, Inkling2ForConditionalGeneration, Inkling2Model
from vllm.models.inkling2.ops.attention import compute_log_scaling_tau
from vllm.models.inkling2.ops.linear import linear

from .config import Inkling2LoopModelConfig
from .expert_kernels import patch_expert_kernels

# The epsilon of the block attention residuals' value norm (transformers' Inkling2BlockAttentionResidual).
ATTN_RES_EPS = 1e-6
# The checkpoint's message-gate streams, in the order of the messages: query, key, value, MLP input.
MESSAGE_STREAMS = ("attn", "k", "v", "mlp")


def _unweighted_rms_norm(x: torch.Tensor, eps: float) -> torch.Tensor:
    return x * torch.rsqrt(x.square().mean(-1, keepdim=True) + eps)


def _attention_mix(sources: torch.Tensor, queries: torch.Tensor) -> torch.Tensor:
    """fp32 ``(Q, T, D)`` softmax mix of the RMS-normalized ``sources`` ``(N, T, D)`` for each pre-scaled query of
    ``queries`` ``(Q, D)``: ``ops.attn_res.attn_res`` before its output RMSNorm, with normalized values."""
    normed = _unweighted_rms_norm(sources.float(), ATTN_RES_EPS)
    probs = torch.einsum("ntd,qd->tqn", normed, queries).softmax(-1)
    return torch.einsum("tqn,ntd->qtd", probs, normed)


def _block_mix(
    stack: torch.Tensor, last: torch.Tensor, queries: torch.Tensor, addend: torch.Tensor | None = None
) -> torch.Tensor:
    """``_attention_mix`` of ``[*stack, last (+ addend)]``, the sources being summed in fp32."""
    last = last.float() if addend is None else last.float() + addend.float()
    return _attention_mix(torch.cat([stack.float(), last.unsqueeze(0)]), queries)


class Inkling2LoopMessageGate(nn.Module):
    """``(1 - tanh(forget)) * x + tanh(gain) * message``, both gates projected from the normalized ``[x, message]``
    through a rank-``rank`` bottleneck (transformers' ``Inkling2LoopMessageGate``, in fp32)."""

    def __init__(self, hidden_size: int, rank: int, eps: float) -> None:
        super().__init__()
        self.eps = eps
        self.down_weight = nn.Parameter(torch.empty(rank, 2 * hidden_size, dtype=torch.bfloat16), False)
        self.forget_weight = nn.Parameter(torch.empty(hidden_size, rank, dtype=torch.float32), False)
        self.gain_weight = nn.Parameter(torch.empty(hidden_size, rank, dtype=torch.float32), False)

    def forward(self, x: torch.Tensor, message: torch.Tensor) -> torch.Tensor:
        features = torch.cat([_unweighted_rms_norm(x, self.eps), _unweighted_rms_norm(message, self.eps)], dim=-1)
        features = nn.functional.linear(features.to(self.down_weight.dtype), self.down_weight).float()
        forget = torch.tanh(nn.functional.linear(features, self.forget_weight))
        gain = torch.tanh(nn.functional.linear(features, self.gain_weight))
        return (1 - forget) * x + gain * message


def _split_input_attention(
    layer: Inkling2DecoderLayer,
    positions: torch.Tensor,
    x_q: torch.Tensor,
    x_k: torch.Tensor,
    x_v: torch.Tensor,
    tau: torch.Tensor | None,
) -> torch.Tensor:
    """``Inkling2Attention.forward`` with separate query, key and value inputs on a local layer too (whose stock
    forward projects all three from one input)."""
    attn = layer.attn
    weight = attn.qkvr.weight
    q_side, kv_size = sum(attn.split_sizes[:4]), attn.split_sizes[4]
    k_end = q_side + kv_size
    q, r, gate, sinks = linear(x_q, weight[: sum(attn.q_side_splits)]).split(attn.q_side_splits, dim=-1)[:4]
    k = linear(x_k, weight[q_side:k_end])
    v = linear(x_v, weight[k_end : k_end + kv_size])
    output = torch.empty(gate.shape, dtype=q.dtype, device=q.device)
    attn._attention(
        positions,
        q,
        r,
        gate,
        sinks,
        k,
        v,
        attn.k_sconv.dynamic_taps(x_k),
        attn.v_sconv.dynamic_taps(x_v),
        None if layer.is_local else tau,
        output,
    )
    return linear(output, attn.wo_ud.weight)


class Inkling2LoopModel(Inkling2Model):
    def __init__(self, config: Inkling2LoopModelConfig, quant_config, prefix: str) -> None:
        patch_expert_kernels()
        super().__init__(config, quant_config, prefix)
        if get_tensor_model_parallel_world_size() != 1:
            raise ValueError("Inkling2Loop runs on one GPU only (tensor_parallel_size=1)")
        if not config.attn_res_normalize_values:
            raise ValueError("Inkling2Loop needs attn_res_normalize_values")
        self.loop_layer_ids = range(config.loop_layer_index_start, config.loop_layer_index_end)
        self.num_passes = config.loop_num_passes
        self.loop_layers = nn.ModuleList()
        for pass_idx in range(1, self.num_passes):
            copies = nn.ModuleList()
            for j, layer_id in enumerate(self.loop_layer_ids):
                copy = Inkling2DecoderLayer(config, layer_id, quant_config, f"{prefix}.loop_layers.{pass_idx - 1}.{j}")
                copy.mlp = self.layers[layer_id].mlp
                copies.append(copy)
            self.loop_layers.append(copies)
        num_loop_layers = len(self.loop_layer_ids)
        self.message_gates = nn.ModuleList(
            nn.ModuleDict(
                {
                    stream: Inkling2LoopMessageGate(config.hidden_size, config.loop_gate_rank, config.rms_norm_eps)
                    for stream in MESSAGE_STREAMS
                }
            )
            for _ in range(num_loop_layers)
        )
        # The checkpoint's message queries: [query, mlp] and [key, value] of each loop layer, pre-scaled at load.
        self.middle_cycle_cross_pass_queries, self.middle_cycle_cross_pass_kv_queries = (
            nn.Parameter(torch.zeros(2 * num_loop_layers, config.hidden_size, dtype=torch.float32), False)
            for _ in range(2)
        )
        for param in (self.middle_cycle_cross_pass_queries, self.middle_cycle_cross_pass_kv_queries):
            param.weight_loader = self._load_query

    def _load_query(self, param: nn.Parameter, weight: torch.Tensor) -> None:
        # Pre-scaled by hidden_size**-0.5, as Inkling2AttnRes stores the block-residual queries.
        param.data.copy_(weight).mul_(self.config.hidden_size**-0.5)

    def message_queries(self, j: int) -> torch.Tensor:
        """``(4, D)`` query, key, value and MLP message queries of loop layer ``j``."""
        queries, kv_queries = self.middle_cycle_cross_pass_queries, self.middle_cycle_cross_pass_kv_queries
        return torch.stack([queries[2 * j], kv_queries[2 * j], kv_queries[2 * j + 1], queries[2 * j + 1]])

    def forward(self, positions: torch.Tensor, inputs_embeds: torch.Tensor) -> torch.Tensor:
        if self.aux_hidden_state_layers:
            raise ValueError("Inkling2Loop does not export auxiliary hidden states (DSpark drafts)")
        num_tokens, hidden = inputs_embeds.shape
        max_blocks = -(-len(self.layers) // self.block_size)
        # One block stack per pass; stack[:num_blocks] are completed blocks, stack[num_blocks] the partial one.
        stacks = inputs_embeds.new_empty((self.num_passes, max_blocks + 1, num_tokens, hidden))
        stack = stacks[0]
        stack[0].copy_(inputs_embeds)
        tau = None
        if self.config.log_scaling_n_floor is not None:
            tau = compute_log_scaling_tau(positions, self.config.log_scaling_n_floor, self.config.log_scaling_alpha)
        loop_start, loop_end = self.loop_layer_ids.start, self.loop_layer_ids.stop
        num_blocks = 0
        for i in range(loop_start):
            num_blocks = self._fused_layer(i, self.layers[i], stack, num_blocks, positions, tau)
        num_pre_loop_blocks = num_blocks
        stacks[1:, : num_pre_loop_blocks + 1] = stack[: num_pre_loop_blocks + 1]
        for i in self.loop_layer_ids:
            num_blocks = self._fused_layer(i, self.layers[i], stack, num_blocks, positions, tau)
        for pass_idx in range(1, self.num_passes):
            previous = stacks[pass_idx - 1]
            # The previous pass's blocks after the one it appended first, and its output (partial block).
            sources = previous[num_pre_loop_blocks + 1 : num_blocks + 1]
            stack = stacks[pass_idx]
            num_blocks = num_pre_loop_blocks
            for j, layer in enumerate(self.loop_layers[pass_idx - 1]):
                messages = _attention_mix(sources, self.message_queries(j))
                num_blocks = self._messaged_layer(
                    loop_start + j, layer, self.message_gates[j], messages, stack, num_blocks, positions, tau
                )
        for i in range(loop_end, len(self.layers)):
            num_blocks = self._fused_layer(i, self.layers[i], stack, num_blocks, positions, tau)
        return self._mix(stack[:num_blocks], stack[num_blocks], self.attn_res.output_query, self.norm)[0]

    def _fused_layer(
        self,
        i: int,
        layer: Inkling2DecoderLayer,
        stack: torch.Tensor,
        num_blocks: int,
        positions: torch.Tensor,
        tau: torch.Tensor | None,
    ) -> int:
        """Run decoder layer ``i`` as ``Inkling2Model.forward`` does at TP 1; returns the new block count."""
        partial = stack[num_blocks]
        if num_blocks == 0:
            inputs = [layer.attn_norm(partial, j) for j in range(layer.num_attn_inputs)]
        else:
            inputs = self._mix(stack[:num_blocks], partial, self.attn_res.attn_queries[i - 1], layer.attn_norm)
        attn_out = layer.attn_sconv(layer.attention(positions, inputs, tau), positions)
        mlp_query = self.attn_res.mlp_queries[i]
        first = i % self.block_size == 0
        if first:
            mlp_in = self._mix(stack[: num_blocks + 1], attn_out, mlp_query, layer.mlp_norm)
        else:
            mlp_in = self._mix(stack[:num_blocks], partial, mlp_query, layer.mlp_norm, attn_out)
        return self._mlp(layer, mlp_in[0], attn_out, stack, num_blocks, first, positions)

    def _messaged_layer(
        self,
        i: int,
        layer: Inkling2DecoderLayer,
        gates: nn.ModuleDict,
        messages: torch.Tensor,
        stack: torch.Tensor,
        num_blocks: int,
        positions: torch.Tensor,
        tau: torch.Tensor | None,
    ) -> int:
        """Run loop layer ``i`` in a pass after the first: each sublayer input is its block mix, gated with its
        message, then normalized."""
        partial = stack[num_blocks]
        # A local layer has one attention input (mix and norm), gated three ways; a full layer has three.
        mixes = _block_mix(stack[:num_blocks], partial, self.attn_res.attn_queries[i - 1])
        q_in, k_in, v_in = (
            layer.attn_norm(gates[stream](mixes[0 if layer.is_local else j], messages[j]), 0 if layer.is_local else j)
            for j, stream in enumerate(MESSAGE_STREAMS[:3])
        )
        attn_out = layer.attn_sconv(_split_input_attention(layer, positions, q_in, k_in, v_in, tau), positions)
        mlp_query = self.attn_res.mlp_queries[i]
        first = i % self.block_size == 0
        if first:
            mlp_mix = _block_mix(stack[: num_blocks + 1], attn_out, mlp_query)
        else:
            mlp_mix = _block_mix(stack[:num_blocks], partial, mlp_query, attn_out)
        mlp_in = layer.mlp_norm(gates["mlp"](mlp_mix[0], messages[3]))
        return self._mlp(layer, mlp_in, attn_out, stack, num_blocks, first, positions)

    @staticmethod
    def _mlp(
        layer: Inkling2DecoderLayer,
        mlp_in: torch.Tensor,
        attn_out: torch.Tensor,
        stack: torch.Tensor,
        num_blocks: int,
        first: bool,
        positions: torch.Tensor,
    ) -> int:
        """Write the layer output (residual + attention + MLP short conv) as the partial block; a block's first
        layer completes the previous partial block."""
        residual = None if first else stack[num_blocks]
        num_blocks += first
        layer.mlp_sconv(layer.mlp(mlp_in), positions, addend=attn_out, residual=residual, out=stack[num_blocks])
        return num_blocks


class Inkling2LoopForConditionalGeneration(Inkling2ForConditionalGeneration):
    """Text only: build it with ``limit_mm_per_prompt={"image": 0}``."""

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        # Inkling2ForConditionalGeneration.__init__ minus the vision tower, with the loop model: building the parent's
        # model first would register its attention layers under the names the loop model takes.
        nn.Module.__init__(self)
        model_config = vllm_config.model_config
        if vllm_config.parallel_config.pipeline_parallel_size != 1:
            raise ValueError("Inkling2Loop does not support pipeline parallelism")
        if model_config.enable_prompt_embeds:
            raise ValueError("Inkling2Loop does not support prompt embeddings")
        mm_config = model_config.multimodal_config
        if mm_config is not None and mm_config.get_limit_per_prompt("image"):
            raise ValueError('Inkling2Loop serves text only: pass limit_mm_per_prompt={"image": 0}')
        self.config = model_config.hf_config
        self.text_config = text_config = self.config.text_config
        self.visual = None
        self.model = Inkling2LoopModel(text_config, vllm_config.quant_config, f"{prefix}model")
        self.lm_head = ParallelLMHead(text_config.padded_vocab_size, text_config.hidden_size)
        self.logits_processor = LogitsProcessor(
            text_config.padded_vocab_size,
            org_vocab_size=text_config.vocab_size,
            soft_cap=text_config.final_logit_softcapping,
        )

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        return super().load_weights(self._with_loop_copies(weights))

    def _with_loop_copies(self, weights: Iterable[tuple[str, torch.Tensor]]) -> Iterator[tuple[str, torch.Tensor]]:
        """The checkpoint, each loop layer's tensors repeated for its later-pass copies (except the shared experts)
        and its message gates renamed under ``message_gates``, their fp32 projections upcast."""
        model = self.model
        for name, weight in weights:
            match = re.fullmatch(r"model\.llm\.layers\.(\d+)\.(.+)", name)
            if match is None or int(match[1]) not in model.loop_layer_ids:
                yield name, weight
                continue
            j, rest = int(match[1]) - model.loop_layer_ids.start, match[2]
            if rest.startswith("controllers."):
                _, stream, kind = rest.split(".")
                yield (
                    f"model.llm.message_gates.{j}.{stream}.{kind}",
                    weight if kind == "down_weight" else weight.float(),
                )
                continue
            yield name, weight
            if not rest.startswith("mlp."):
                for copy_idx in range(model.num_passes - 1):
                    yield f"model.llm.loop_layers.{copy_idx}.{j}.{rest}", weight
