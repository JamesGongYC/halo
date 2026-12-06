"""Mini's expert widths on the Inkling 2 build's MoE kernels, which assume Small's (hidden 4608, intermediate 2304):
Mini's hidden 2304 is no multiple of 512 and its intermediate 1152 none of 256."""

import torch
from vllm.models.inkling2 import moe as inkling2_moe
from vllm.models.inkling2.ops import trtllm_bmm
from vllm.models.inkling2.ops.activation import LAUNCH_DEPENDENTS_MAX_ROWS, _situ_quantize_kernel
from vllm.models.inkling2.ops.moe import HALO_ROWS, LAUNCH_DEPENDENTS_MAX_TOKENS, _combine_kernel

# Columns per program of the combine kernel; Small's 512 does not divide Mini's hidden size.
COMBINE_BLOCK = 256


def combine(down: torch.Tensor, src2dst: torch.Tensor, topk: int, out_dtype: torch.dtype) -> torch.Tensor:
    """``ops.moe.combine`` (sum each token's rows of ``down``, rows -1 counting 0) in ``COMBINE_BLOCK`` columns."""
    tokens = src2dst.numel() // topk
    hidden = down.shape[1]
    if hidden % COMBINE_BLOCK:
        raise ValueError(f"Inkling2Loop: hidden size {hidden} is no multiple of {COMBINE_BLOCK}")
    out = torch.empty((tokens, hidden), dtype=out_dtype, device=down.device)
    _combine_kernel[(tokens, hidden // COMBINE_BLOCK)](
        down,
        src2dst,
        out,
        None,
        tokens,
        1,
        hidden,
        topk,
        COMBINE_BLOCK,
        tokens <= LAUNCH_DEPENDENTS_MAX_TOKENS,
        False,
        HALO_ROWS,
        num_warps=2,
        launch_pdl=True,
    )
    return out


def swiglu_quantize(
    x: torch.Tensor,
    gammas: torch.Tensor,
    gate_cap: float,
    up_cap: float,
    rows: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    tile: int,
    weight_amax: torch.Tensor | None = None,
    weight_denominator: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """``ops.activation.swiglu_quantize``, taking its whole-row head and tail program for MXFP8 rows too when the
    intermediate size is no multiple of the 256-column programs it gives few MXFP8 rows."""
    num_rows, n = x.shape[0], x.shape[1] // 2
    routed, num_routed, cta_expert = rows
    nvfp4 = weight_amax is not None
    max_rows = routed.numel()
    num_warps, maxnreg = (4, None) if max_rows <= 16384 else (2, 72)
    if not nvfp4 and max_rows <= 512 and n % 256 == 0:
        head, tail, num_warps = 256, 0, 2
    else:
        head = 1 << (n.bit_length() - 1)
        tail = n - head
        if tail & (tail - 1) or 0 < tail < 32:
            raise ValueError(f"Inkling2Loop: intermediate size {n} is no power of two plus one of at least 32")
        if not nvfp4:
            num_warps, maxnreg = 2, None
    if nvfp4:
        values = torch.empty((num_rows, n // 2), dtype=torch.uint8, device=x.device)
        scales = torch.empty((num_rows, n // 16), dtype=torch.float8_e4m3fn, device=x.device)
        row_scales = torch.empty(num_rows, dtype=torch.float32, device=x.device)
    else:
        values = torch.empty((num_rows, n), dtype=torch.float8_e4m3fn, device=x.device)
        scales = torch.empty((num_rows, n // 32), dtype=torch.uint8, device=x.device)
        row_scales = None
    _situ_quantize_kernel[(min(max_rows, 16384), n // (head + tail))](
        x,
        gammas,
        values,
        scales,
        row_scales,
        routed,
        num_routed,
        cta_expert,
        weight_amax,
        weight_denominator,
        N=n,
        GATE_CAP=gate_cap,
        UP_CAP=up_cap,
        HEAD=head,
        TAIL=tail,
        TILE=tile,
        NVFP4=nvfp4,
        LAUNCH_DEPENDENTS=max_rows <= LAUNCH_DEPENDENTS_MAX_ROWS,
        num_warps=num_warps,
        maxnreg=maxnreg,
        enable_fp_fusion=False,
        launch_pdl=True,
    )
    return values, scales, row_scales


def patch_expert_kernels() -> None:
    """Idempotent. The ``u2`` gate/up GEMMs unroll K to twice their tile, which Mini's hidden size does not divide,
    so their plans raise: their down-projection siblings run the same GEMM without the unroll."""
    for key, (gate_up, down) in trtllm_bmm._KERNELS.items():
        if "u2" in gate_up:
            trtllm_bmm._KERNELS[key] = (down, down)
    inkling2_moe.combine = combine
    inkling2_moe.swiglu_quantize = swiglu_quantize
