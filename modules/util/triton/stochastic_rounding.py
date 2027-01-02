"""Fused bf16 stochastic-rounding apply: weight decay + update + SR rounding
in a single kernel launch, with in-kernel Philox noise (see rng.py) that
reproduces torch's grid-stride philox randint draw bitwise.

Op order: weight decay and the update are computed in fp32 with no
intermediate rounding, then a single SR round writes bf16. This is
*deliberately* more accurate than the split torch path
(modules/util/bf16_stochastic_rounding.py), which SR-rounds after wd and
again after the update (two noise draws, bf16 intermediate store); the two
paths are not bitwise identical and consume different generator offsets
(one draw per apply here vs one per torch SR call).

Op forms (verified bitwise vs the torch primitives they mirror):

* wd alpha-add form (CAME ``add_stochastic_(p, p, alpha)``): ``tl.math.fma(alpha, p, p)``
  == ``Tensor.add_(input, alpha=alpha)`` in fp32 (torch contracts mul+add).
* addcdiv form (AdamW): ``tl.math.fma(b / c, value, a)`` == ``Tensor.addcdiv_(b, c, value)``
  (the quotient rounds to fp32 first, then the mul-add contracts into one fma);
  the divide is Triton's approximate one -- ~2**-16 of elements end up 1 bf16
  ulp off the IEEE-divided result, negligible under SR.
* SR rounding: ``(noise + bits(fp32)) & -65536`` with ``noise`` ==
  ``torch.randint(0, 2**16, generator=gen)`` draws (rng.py).

WD_MODE / UPDATE_MODE select the op forms:
  WD_MODE     0 none; 1 alpha-add fma in fp32 (CAME wd);
              2 fp32 mul (AdamW wd, no bf16 intermediate round)
  UPDATE_MODE 0 none (pure SR copy); 1 addcdiv fma; 2 subtract update
"""

from __future__ import annotations

import torch

import triton
import triton.language as tl

from .autotune import _autotune_do_bench, _RestoreState, sr_configs
from .rng import extract_philox_draws, philox_stride

# In-place writes into p: restore p around every autotune config trial.
_SR_STATE = _RestoreState()


@triton.jit
def _philox_noise_16(seed, offs, stride, ctr, BLOCK: tl.constexpr):
    """16-bit noise == torch.randint(0, 2**16) philox draw (rng.py layout)."""
    ctr_i = ctr + (offs // (stride * 4)).to(tl.int32)
    r0, r1, r2, r3 = tl.philox(
        seed,
        ctr_i + tl.zeros((BLOCK,), tl.int32),
        tl.zeros((BLOCK,), tl.int32),
        (offs % stride).to(tl.int32),
        tl.zeros((BLOCK,), tl.int32),
    )
    lane = ((offs // stride) % 4).to(tl.int32)
    noise = tl.where(
        lane == 0, r0,
        tl.where(lane == 1, r1, tl.where(lane == 2, r2, r3)),
    )
    return (noise & 0xFFFF).to(tl.int32)


@triton.autotune(
    configs=sr_configs(),
    key=["WD_MODE", "UPDATE_MODE"],
    pre_hook=_SR_STATE.pre, post_hook=_SR_STATE.post,
    do_bench=_autotune_do_bench,
    cache_results=True,
)
@triton.jit
def _sr_apply_kernel(
    p_ptr, src_ptr, upd_ptr, t1_ptr, t2_ptr,
    SEED, CTR, STRIDE,
    WD_MUL, WD_ALPHA, UPDATE_VALUE,
    numel,
    BLOCK: tl.constexpr,
    WD_MODE: tl.constexpr,
    UPDATE_MODE: tl.constexpr,
):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    m = offs < numel
    s = tl.load(src_ptr + offs, mask=m, other=0.0).to(tl.float32)

    # weight decay in fp32
    if WD_MODE == 2:
        t = s * WD_MUL
    elif WD_MODE == 1:
        # fma == Tensor.add_(p, alpha)
        t = tl.math.fma(WD_ALPHA, s, s)
    else:
        t = s

    # update
    if UPDATE_MODE == 1:
        t1 = tl.load(t1_ptr + offs, mask=m, other=0.0).to(tl.float32)
        t2 = tl.load(t2_ptr + offs, mask=m, other=0.0).to(tl.float32)
        # tl / is approximate on fp32, off by 1 ulp
        q = t1 / t2
        t = tl.math.fma(q, UPDATE_VALUE, t)
    elif UPDATE_MODE == 2:
        u = tl.load(upd_ptr + offs, mask=m, other=0.0).to(tl.float32)
        t = t - u

    # single SR round into bf16
    bits = t.to(tl.int32, bitcast=True)
    noise = _philox_noise_16(SEED, offs, STRIDE, CTR, BLOCK)
    out = ((noise + bits) & -65536).to(tl.float32, bitcast=True).to(tl.bfloat16)
    tl.store(p_ptr + offs, out, mask=m)


def sr_can_apply(p: torch.Tensor, generator) -> bool:
    """True when the fused SR path can serve parameter ``p`` with ``generator``
    (CUDA bf16 param + CUDA philox generator on the same device)."""
    return (
        p.is_cuda and p.dtype == torch.bfloat16 and p.is_contiguous()
        and generator is not None
        and generator.device == p.device
    )


def sr_apply_(
    p: torch.Tensor,
    source: torch.Tensor,
    *,
    wd_mode: int = 0,
    wd_mul: float = 1.0,
    wd_alpha: float = 0.0,
    update_mode: int = 0,
    update: torch.Tensor | None = None,
    t1: torch.Tensor | None = None,
    t2: torch.Tensor | None = None,
    update_value: float = 1.0,
    generator: torch.Generator,
) -> None:
    """Fused bf16 SR apply into ``p`` (bf16 CUDA contiguous, written in-place).

    ``source`` holds p's pre-update values (fp32 or bf16 CUDA contiguous;
    ``p`` itself for in-place wd/update, an fp32 master copy for a pure SR
    copy). wd_mode/update_mode select the op forms (kernel docstring): wd and
    update stay in fp32 and a single SR round writes bf16.

    Noise is generated in-kernel from ``generator`` (CUDA philox), consuming
    one draw per apply."""
    numel = p.numel()
    if numel == 0:
        return
    assert p.is_cuda and p.dtype == torch.bfloat16 and p.is_contiguous(), (
        "sr_apply_: p must be bf16 CUDA contiguous"
    )
    assert (
        source.is_cuda and source.is_contiguous()
        and source.dtype in (torch.float32, torch.bfloat16)
        and source.numel() == numel
    ), "sr_apply_: source must be fp32/bf16 CUDA contiguous with p's numel"
    if update_mode == 2:
        assert update is not None and update.is_cuda and update.is_contiguous() \
            and update.numel() == numel, "sr_apply_: update_mode=2 needs update"
    if update_mode == 1:
        assert t1 is not None and t2 is not None \
            and t1.is_cuda and t1.is_contiguous() and t1.numel() == numel \
            and t2.is_cuda and t2.is_contiguous() and t2.numel() == numel, (
            "sr_apply_: update_mode=1 needs t1/t2"
        )

    seeds, counters = extract_philox_draws(
        [numel], [p.device], lambda _dev: generator,
    )
    seed, ctr = seeds[0], counters[0]
    stride = philox_stride(numel, p.device)

    _SR_STATE.tensors = [p]
    _sr_apply_kernel[(lambda meta: (triton.cdiv(numel, meta["BLOCK"]),))](
        p, source,
        update if update is not None else p,
        t1 if t1 is not None else p,
        t2 if t2 is not None else p,
        seed, ctr, stride,
        wd_mul, wd_alpha, update_value,
        numel,
        WD_MODE=wd_mode, UPDATE_MODE=update_mode,
        enable_fp_fusion=False,
    )
