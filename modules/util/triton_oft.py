"""Triton fast paths for the OFT orthogonalization R(Q).

Dispatch lives in ``OFTRotationModule._cayley_batch`` / ``.forward``:

* ``TRITON_ORTHO_MIN_BLOCK <= block_size <= _MONOLITHIC_MAX_BLOCK`` -- fused
  kernels (``_orth_rot_fwd_kernel`` / ``_orth_rot_bwd_kernel``).  Block sizes
  that are not a power of two, or smaller than the ``tl.dot`` minimum of 16,
  are padded to ``BLOCK_SZ = next_pow2(max(16, block_size))``; the real size
  ``BS`` arrives as a runtime argument and every load/store is masked with
  it.  Padded rows/cols stay exactly zero (the identity term is masked the
  same way), so the polynomial / Newton-Schulz math is unaffected.

MODE selects the orthogonalization:
  0 -- Cayley-Neumann:    R = (I + 2Q + Q^2)(2I + 2Q + Q^2)
  1 -- matrix-exp:        R = (I + 2Q + Q^2)(2I + c*Q + d*Q^2)  (Pade [4/4])
  2 -- CANS:              R = NewtonSchulz(I + 2Q + Q^2)
  3 -- CANS + matrix-exp: R = NewtonSchulz(Pade(Q/8)^8)
"""

from __future__ import annotations

import math

import torch

import triton
import triton.language as tl

# Triton fast-path gate (shared with OFTRotationModule._cayley_batch).
TRITON_ORTHO_MIN_BLOCK = 2
# Above this block size the monolithic fused kernel cannot fit its fp32
# tiles; blocks > 64 must use the eager PyTorch fallback.
_MONOLITHIC_MAX_BLOCK = 64

# Pade [4/4] matrix-exponential constants: c = 4 - 2*sqrt(2), d = 6 - 4*sqrt(2).
# (tl.constexpr instances: Triton kernels may only read constexpr globals.)
_PAD_C = tl.constexpr(4.0 - 2.0 * math.sqrt(2.0))
_PAD_D = tl.constexpr(6.0 - 4.0 * math.sqrt(2.0))


def _fast_path_mode(use_cayley_neumann: bool, use_matrix_exp: bool, oft_cans: bool) -> int | None:
    """Orthogonalization mode index for the Triton fast path.

    Returns None when no fast-path mode applies (e.g. the exact
    ``linalg.solve`` parametrization), in which case callers must use the
    PyTorch implementation.
    """
    if oft_cans and use_matrix_exp:
        return 3
    if oft_cans:
        return 2
    if use_matrix_exp:
        return 1
    if use_cayley_neumann:
        return 0
    return None


def _padded_block_size(block_size: int) -> int:
    """BLOCK_SZ for the monolithic kernel: next pow2 >= max(16, block_size).

    16 is the minimum tile ``tl.dot`` accepts, so tiny blocks (2..15) are
    padded up to 16 and masked back down via the runtime ``BS`` arg.
    """
    p = 16
    while p < block_size:
        p *= 2
    return p


# Monolithic fused kernels (block_size <= 64)


@triton.jit
def _build_rotation(
    q_vec_ptr,
    scratch_ptr,
    f_ptr,
    gn_ptr,
    stride_qb,
    stride_sb,
    stride_fb,
    b,
    BS,
    inv_scale,
    BLOCK_SZ: tl.constexpr,
    MODE: tl.constexpr,
    CLIPPED: tl.constexpr,
    NSTEPS: tl.constexpr,
    USE_BF16: tl.constexpr,
):
    """Packed generator -> orthogonal rotation R (one fp32 (BLOCK_SZ, BLOCK_SZ)
    tile), shared by the plain rotation kernels and the fused rotation-apply
    kernels below.

    ``inv_scale`` folds the OFT weight scaling (1 / scaling_factor) into the
    skew build; ``USE_BF16`` mirrors the eager path's bf16 rounding of the
    effective weight before the polynomial (a no-op when ``q_vec`` is already
    bf16 and ``inv_scale`` is 1).  Modes 2/3 save the backward scratch
    (per-step X_k, plus P/P2/P4 for mode 3) and ``gn`` exactly as the original
    monolithic kernel did.
    """
    r = tl.arange(0, BLOCK_SZ)[:, None]
    c = tl.arange(0, BLOCK_SZ)[None, :]
    in_b = (r < BS) & (c < BS)

    # Per-batch scratch stride (must match the backward kernel): mode 3 also
    # saves P/P2/P4 in 3 extra slots after the NSTEPS X_k slots.
    SS = NSTEPS + 3 if MODE == 3 else NSTEPS

    # Upper-triangular packed index for r < c without needing index_put
    hi_r = tl.minimum(r, c)
    hi_c = tl.maximum(r, c)
    tri_idx = hi_r * BS - (hi_r * (hi_r + 1)) // 2 + (hi_c - hi_r - 1)
    valid = (r != c) & in_b
    vals = tl.load(q_vec_ptr + b * stride_qb + tri_idx, mask=valid, other=0.0).to(tl.float32)
    vals = vals * inv_scale
    if USE_BF16:
        vals = vals.to(tl.bfloat16).to(tl.float32)
    Q = tl.where(r < c, vals, tl.where(r > c, -vals, 0.0))

    eye = ((r == c) & (r < BS)).to(tl.float32)
    if CLIPPED:
        Q = Q * tl.load(f_ptr + b * stride_fb)

    if MODE == 2 or MODE == 3:
        if MODE == 2:
            if USE_BF16:
                Qb = Q.to(tl.bfloat16)
                G0 = eye + 2.0 * Q + tl.dot(Qb, Qb)
            else:
                G0 = eye + 2.0 * Q + tl.dot(Q, Q, input_precision="ieee")
        else:
            Qs = Q * 0.125
            if USE_BF16:
                Qsb = Qs.to(tl.bfloat16)
                Q2s = tl.dot(Qsb, Qsb)
                inner = (2.0 * eye + _PAD_C * Qs + _PAD_D * Q2s).to(tl.bfloat16)
                G0 = eye + 2.0 * Qs + tl.dot(Q2s.to(tl.bfloat16), inner)
            else:
                Q2s = tl.dot(Qs, Qs, input_precision="ieee")
                inner = 2.0 * eye + _PAD_C * Qs + _PAD_D * Q2s
                G0 = eye + 2.0 * Qs + tl.dot(Q2s, inner, input_precision="ieee")
            # G0 is now P = Pade(Q/8).  Save P and the two even squarings
            # P2 = P^2, P4 = P^4: the backward's adjoint of the 3 squarings +
            # the Pade map needs all three, and rebuilding them there kept 4+
            # full fp32 tiles live (spills up to ~2.3 KB/thread at BLOCK_SZ=64
            # fp32).  The third squaring produces the final G0^8 (R's input)
            # and is not saved.
            tl.store(scratch_ptr + (b * SS + NSTEPS) * BLOCK_SZ * BLOCK_SZ + r * BLOCK_SZ + c, G0)
            for s in range(3):
                if USE_BF16:
                    G0b = G0.to(tl.bfloat16)
                    G0 = tl.dot(G0b, G0b)
                else:
                    G0 = tl.dot(G0, G0, input_precision="ieee")
                if s < 2:
                    tl.store(
                        scratch_ptr + (b * SS + NSTEPS + 1 + s) * BLOCK_SZ * BLOCK_SZ + r * BLOCK_SZ + c,
                        G0,
                    )
        # Chebyshev-optimized Newton-Schulz iteration; the scalar coefficients
        # are recomputed identically (in fp32) by the backward kernel.
        # Padded rows/cols of G0 are exactly zero (masked identity + zero Q),
        # so they never contribute to the row-sum max.
        gn = tl.maximum(tl.max(tl.sum(tl.abs(G0), axis=1), axis=0), 1e-7)
        tl.store(gn_ptr + b, gn)  # backward loads gn instead of rebuilding G0
        X = G0 / gn
        lb = 1.0 / gn
        ub = 1.0
        for k in tl.static_range(NSTEPS):
            lb_ub = lb * ub
            e_sq = (lb * lb + lb_ub + ub * ub) / 3.0
            K = 2.0 * e_sq * tl.sqrt(e_sq)
            L = lb_ub * (lb + ub)
            denom = K + L
            alpha = 6.0 / denom
            c1 = alpha * e_sq
            c3 = -alpha / 3.0
            # save X_k for the backward pass (padded region stays zero)
            tl.store(
                scratch_ptr + (b * SS + k) * BLOCK_SZ * BLOCK_SZ + r * BLOCK_SZ + c,
                X,
            )
            if USE_BF16:
                Xb = X.to(tl.bfloat16)
                S = tl.dot(Xb, tl.trans(Xb))
                SX = tl.dot(S.to(tl.bfloat16), Xb)
            else:
                S = tl.dot(X, tl.trans(X), input_precision="ieee")
                SX = tl.dot(S, X, input_precision="ieee")
            X = c1 * X + c3 * SX
            eps_val = (K - L) / denom
            lb = 1.0 - eps_val
            ub = 1.0 + eps_val
        R = X
    elif MODE == 1:
        if USE_BF16:
            Qb = Q.to(tl.bfloat16)
            Q2 = tl.dot(Qb, Qb)
            inner = (2.0 * eye + _PAD_C * Q + _PAD_D * Q2).to(tl.bfloat16)
            R = eye + 2.0 * Q + tl.dot(Q2.to(tl.bfloat16), inner)
        else:
            Q2 = tl.dot(Q, Q, input_precision="ieee")
            inner = 2.0 * eye + _PAD_C * Q + _PAD_D * Q2
            R = eye + 2.0 * Q + tl.dot(Q2, inner, input_precision="ieee")
    else:
        if USE_BF16:
            Qb = Q.to(tl.bfloat16)
            Q2 = tl.dot(Qb, Qb)
            inner = (2.0 * eye + 2.0 * Q + Q2).to(tl.bfloat16)
            R = eye + 2.0 * Q + tl.dot(Q2.to(tl.bfloat16), inner)
        else:
            Q2 = tl.dot(Q, Q, input_precision="ieee")
            inner = 2.0 * eye + 2.0 * Q + Q2
            R = eye + 2.0 * Q + tl.dot(Q2, inner, input_precision="ieee")

    return R


@triton.jit
def _orth_rot_fwd_kernel(
    q_vec_ptr,
    r_out_ptr,
    scratch_ptr,
    f_ptr,
    gn_ptr,
    stride_qb,
    stride_rb,
    stride_sb,
    stride_fb,
    BS,
    BLOCK_SZ: tl.constexpr,
    MODE: tl.constexpr,
    CLIPPED: tl.constexpr,
    NSTEPS: tl.constexpr,
    USE_BF16: tl.constexpr,
):
    b = tl.program_id(0).to(tl.int64)
    R = _build_rotation(
        q_vec_ptr,
        scratch_ptr,
        f_ptr,
        gn_ptr,
        stride_qb,
        stride_sb,
        stride_fb,
        b,
        BS,
        1.0,
        BLOCK_SZ=BLOCK_SZ,
        MODE=MODE,
        CLIPPED=CLIPPED,
        NSTEPS=NSTEPS,
        USE_BF16=USE_BF16,
    )
    r = tl.arange(0, BLOCK_SZ)[:, None]
    c = tl.arange(0, BLOCK_SZ)[None, :]
    in_b = (r < BS) & (c < BS)
    out_offs = b * stride_rb + r * BS + c
    tl.store(r_out_ptr + out_offs, R.to(r_out_ptr.dtype.element_ty), mask=in_b)


@triton.jit
def _prec_dot(a, b, USE_BF16: tl.constexpr):
    """Matmul at the shared fwd/bwd precision: bf16 Tensor-Core dots when
    USE_BF16 (bf16 input or bf16 autocast), ieee fp32 dots otherwise (inputs
    cast to fp32, so bf16/fp16 activation tiles are safe on the ieee path)."""
    if USE_BF16:
        return tl.dot(a.to(tl.bfloat16), b.to(tl.bfloat16))
    return tl.dot(a.to(tl.float32), b.to(tl.float32), input_precision="ieee")


@triton.jit
def _adjoint_packed(
    G,
    q_vec_ptr,
    dq_vec_ptr,
    scratch_ptr,
    u_ptr,
    v_ptr,
    f_ptr,
    fp_ptr,
    gn_ptr,
    stride_qb,
    stride_dqb,
    stride_sb,
    stride_ub,
    stride_vb,
    stride_fb,
    b,
    BS,
    inv_scale,
    BLOCK_SZ: tl.constexpr,
    MODE: tl.constexpr,
    CLIPPED: tl.constexpr,
    NSTEPS: tl.constexpr,
    USE_BF16: tl.constexpr,
):
    """Adjoint of the rotation wrt the *raw* packed generator, writing the
    packed upper triangle straight out (same tri_idx mapping as the load).

    ``G`` is dL/dR (fp32 tile).  ``inv_scale`` is the chain factor from the raw
    weight through the effective weight (Q is built from W / scaling_factor):
    the skew build below reproduces the effective Q, so only the final packed
    store carries the extra factor.  Shared by the plain backward kernel and
    the fused rotation-apply backward.
    """
    r = tl.arange(0, BLOCK_SZ)[:, None]
    c = tl.arange(0, BLOCK_SZ)[None, :]
    in_b = (r < BS) & (c < BS)

    # Per-batch scratch stride (must match the forward kernel): mode 3 keeps
    # 3 extra slots (P, P2, P4) after the NSTEPS X_k slots.
    SS = NSTEPS + 3 if MODE == 3 else NSTEPS

    if MODE == 2 or MODE == 3:
        # gn was computed and saved by the forward kernel; no G0 rebuild needed
        # here (that rebuild blew the shared-memory budget at BLOCK_SZ=64).
        gn = tl.load(gn_ptr + b)
        # X_0 = G0 / gn and the fallback detaches gn, so the adjoint wrt G0 is
        # F*(g) / gn: a single division AFTER the reversed NS loop (below), not
        # one on each side of it.
        g = G
        # Reverse Newton-Schulz adjoint.  Step k maps
        #   X_{k+1} = c1_k X_k + c3_k (X_k X_k^T) X_k
        # so its adjoint is
        #   g <- c1_k g + c3_k (S_k g + g X_k^T X_k + X_k g^T X_k),  S_k = X_k X_k^T.
        # The scalar coefficient recurrence is deterministic, so it is recomputed
        # here up to step k (the outer loop runs backwards; both loops unroll).
        for i in range(NSTEPS):
            k = NSTEPS - 1 - i
            lb = 1.0 / gn
            ub = 1.0
            c1 = 0.0
            c3 = 0.0
            for _j in range(k + 1):
                lb_ub = lb * ub
                e_sq = (lb * lb + lb_ub + ub * ub) / 3.0
                K = 2.0 * e_sq * tl.sqrt(e_sq)
                L = lb_ub * (lb + ub)
                denom = K + L
                alpha = 6.0 / denom
                c1 = alpha * e_sq
                c3 = -alpha / 3.0
                eps_val = (K - L) / denom
                lb = 1.0 - eps_val
                ub = 1.0 + eps_val
            Xk = tl.load(scratch_ptr + (b * SS + k) * BLOCK_SZ * BLOCK_SZ + r * BLOCK_SZ + c)
            # Factored through M = X_k^T g -- 4 dots instead of 6 (and fewer
            # live tiles):  S_k g + X_k (g^T X_k) = X_k (M + M^T)  and
            #  g (X_k^T X_k) = (g X_k^T) X_k.
            M = _prec_dot(tl.trans(Xk), g, USE_BF16)
            gX = _prec_dot(g, tl.trans(Xk), USE_BF16)
            g = c1 * g + c3 * (_prec_dot(Xk, M + tl.trans(M), USE_BF16) + _prec_dot(gX, Xk, USE_BF16))
        g = g / gn  # single 1/gn factor: adjoint wrt X_0 = G0 / gn -> wrt G0

    # Build the skew generator + identity only AFTER the NS loop: they are
    # dead inside it, and keeping 2-3 extra full fp32 tiles live across the
    # loop blew the 255-register/thread budget at BLOCK_SZ=64.
    hi_r = tl.minimum(r, c)
    hi_c = tl.maximum(r, c)
    tri_idx = hi_r * BS - (hi_r * (hi_r + 1)) // 2 + (hi_c - hi_r - 1)
    valid = (r != c) & in_b
    vals = tl.load(q_vec_ptr + b * stride_qb + tri_idx, mask=valid, other=0.0).to(tl.float32)
    vals = vals * inv_scale
    if USE_BF16:
        vals = vals.to(tl.bfloat16).to(tl.float32)
    Q = tl.where(r < c, vals, tl.where(r > c, -vals, 0.0))
    eye = ((r == c) & (r < BS)).to(tl.float32)
    if CLIPPED:  # noqa: SIM108 — keep explicit: Triton traces IfExp differently
        Qc = Q * tl.load(f_ptr + b * stride_fb)
    else:
        Qc = Q

    if MODE == 2:
        # G0 = I + 2Q + Q^2 (Q skew): adjoint A = 2g - gQ - Qg
        A = 2.0 * g - _prec_dot(g, Qc, USE_BF16) - _prec_dot(Qc, g, USE_BF16)
    elif MODE == 3:
        # Undo the 3 squarings (adjoint of X -> X X is g -> g X^T + X^T g),
        # then the factored Pade [4/4] adjoint wrt Qs (Qs = Qc / 8): with
        # T = 2I + c*Qs + d*Qs^2 and T^T = 2I - c*Qs + d*Qs^2,
        #   dT = Qs^2 g,  dQ2 = g T^T + d*dT,
        #   A = 2g + c*dT - dQ2 Qs - Qs dQ2      (verified vs autograd)
        Qs = Qc * 0.125
        Q2s = _prec_dot(Qs, Qs, USE_BF16)
        if USE_BF16:
            # bf16: rebuild P = Pade(Q/8) from Qc -- 4 cheap Tensor-Core dots;
            # loading the forward-saved fp32 P/P2/P4 tiles instead costs more
            # live registers than it saves (measured 41 -> 53 us, S=64 b=16).
            inner = 2.0 * eye + _PAD_C * Qs + _PAD_D * Q2s
            P = eye + 2.0 * Qs + _prec_dot(Q2s, inner, USE_BF16)
            P2 = _prec_dot(P, P, USE_BF16)
            P4 = _prec_dot(P2, P2, USE_BF16)
        else:
            # fp32: load the forward-saved P, P2 = P^2, P4 = P^4 (slots
            # NSTEPS..NSTEPS+2).  The rebuild chain kept 4+ full fp32 tiles
            # live and spilled ~1.3 KB/thread at BLOCK_SZ=64; loading cuts it
            # to ~1.0 KB and the kernel ~1.4x.
            P = tl.load(scratch_ptr + (b * SS + NSTEPS) * BLOCK_SZ * BLOCK_SZ + r * BLOCK_SZ + c)
            P2 = tl.load(scratch_ptr + (b * SS + NSTEPS + 1) * BLOCK_SZ * BLOCK_SZ + r * BLOCK_SZ + c)
            P4 = tl.load(scratch_ptr + (b * SS + NSTEPS + 2) * BLOCK_SZ * BLOCK_SZ + r * BLOCK_SZ + c)
        g = _prec_dot(g, tl.trans(P4), USE_BF16) + _prec_dot(tl.trans(P4), g, USE_BF16)
        g = _prec_dot(g, tl.trans(P2), USE_BF16) + _prec_dot(tl.trans(P2), g, USE_BF16)
        g = _prec_dot(g, tl.trans(P), USE_BF16) + _prec_dot(tl.trans(P), g, USE_BF16)
        T_T = 2.0 * eye - _PAD_C * Qs + _PAD_D * Q2s
        dT = _prec_dot(Q2s, g, USE_BF16)
        dQ2 = _prec_dot(g, T_T, USE_BF16) + _PAD_D * dT
        A = (2.0 * g + _PAD_C * dT - _prec_dot(dQ2, Qs, USE_BF16) - _prec_dot(Qs, dQ2, USE_BF16)) / 8.0
    elif MODE == 1:
        # Factored Pade [4/4] adjoint of R = I + 2Q + Q^2 (2I + c Q + d Q^2)
        # (same derivation as MODE 0 with the Pade constants; verified vs autograd).
        Q2 = _prec_dot(Qc, Qc, USE_BF16)
        T_T = 2.0 * eye - _PAD_C * Qc + _PAD_D * Q2
        dT = _prec_dot(Q2, G, USE_BF16)
        dQ2 = _prec_dot(G, T_T, USE_BF16) + _PAD_D * dT
        A = 2.0 * G + _PAD_C * dT - _prec_dot(dQ2, Qc, USE_BF16) - _prec_dot(Qc, dQ2, USE_BF16)
    else:
        # MODE 0: Cayley-Neumann factored adjoint of
        # R = I + 2Q + Q^2 (2I + 2Q + Q^2)
        Q2 = _prec_dot(Qc, Qc, USE_BF16)
        T_T = 2.0 * eye - 2.0 * Qc + Q2
        dT = _prec_dot(Q2, G, USE_BF16)
        dQ2 = _prec_dot(G, T_T, USE_BF16) + dT
        A = 2.0 * G + 2.0 * dT - _prec_dot(dQ2, Qc, USE_BF16) - _prec_dot(Qc, dQ2, USE_BF16)

    A_skew = A - tl.trans(A)
    if CLIPPED:
        # dL/dQ = f * A + (fp * dL/df) * u v^T, with dL/df = sum(A * Q) over the
        # unscaled skew Q.  A_skew = A - A^T uses the no-1/2 packing convention,
        # so for skew Q: sum(A * Q) = 0.5 * sum(A_skew * Q).
        fp = tl.load(fp_ptr + b * stride_fb)
        f = tl.load(f_ptr + b * stride_fb)
        dotA = 0.5 * tl.sum(A_skew * Q)
        idx = tl.arange(0, BLOCK_SZ)
        u_vec = tl.load(u_ptr + b * stride_ub + idx, mask=idx < BS, other=0.0)
        v_vec = tl.load(v_ptr + b * stride_vb + idx, mask=idx < BS, other=0.0)
        # uv^T - vu^T is skew by construction; f * A_skew stays skew, so no
        # re-projection is needed (re-skewing would double the f * A_skew term).
        A_skew = f * A_skew + (fp * dotA) * (u_vec[:, None] * v_vec[None, :] - v_vec[:, None] * u_vec[None, :])
    # Write the packed upper triangle straight out (same tri_idx mapping as
    # the load): replaces the dense-matrix store + `dq_mat[:, rows, cols]`
    # gather (one less kernel + allocation per step).  The mask excludes the
    # padded region (c >= BS), whose tri_idx would exceed n_elements.
    tl.store(
        dq_vec_ptr + b * stride_dqb + tri_idx,
        (A_skew * inv_scale).to(dq_vec_ptr.dtype.element_ty),
        mask=(r < c) & (c < BS),
    )


@triton.jit
def _orth_rot_bwd_kernel(
    q_vec_ptr,
    dr_ptr,
    dq_vec_ptr,
    scratch_ptr,
    u_ptr,
    v_ptr,
    f_ptr,
    fp_ptr,
    gn_ptr,
    stride_qb,
    stride_drb,
    stride_dqb,
    stride_sb,
    stride_ub,
    stride_vb,
    stride_fb,
    BS,
    BLOCK_SZ: tl.constexpr,
    MODE: tl.constexpr,
    CLIPPED: tl.constexpr,
    NSTEPS: tl.constexpr,
    USE_BF16: tl.constexpr,
):
    b = tl.program_id(0).to(tl.int64)
    r = tl.arange(0, BLOCK_SZ)[:, None]
    c = tl.arange(0, BLOCK_SZ)[None, :]
    in_b = (r < BS) & (c < BS)
    G = tl.load(dr_ptr + b * stride_drb + r * BS + c, mask=in_b, other=0.0).to(tl.float32)
    _adjoint_packed(
        G,
        q_vec_ptr,
        dq_vec_ptr,
        scratch_ptr,
        u_ptr,
        v_ptr,
        f_ptr,
        fp_ptr,
        gn_ptr,
        stride_qb,
        stride_dqb,
        stride_sb,
        stride_ub,
        stride_vb,
        stride_fb,
        b,
        BS,
        1.0,
        BLOCK_SZ=BLOCK_SZ,
        MODE=MODE,
        CLIPPED=CLIPPED,
        NSTEPS=NSTEPS,
        USE_BF16=USE_BF16,
    )


# ---------------------------------------------------------------------------
# Spectral-clip power-iteration kernel
# ---------------------------------------------------------------------------


@triton.jit
def _spectral_clip_kernel(
    q_vec_ptr,
    u_ptr,
    v_ptr,
    u_out_ptr,
    v_out_ptr,
    f_ptr,
    fp_ptr,
    stride_qb,
    stride_ub,
    stride_ob,
    max_norm,
    scale,
    BS,
    TRAINING: tl.constexpr,
    BLOCK_SZ: tl.constexpr,
):
    """Fused spectral-clip power iteration (the Triton fast path's replacement
    for the eager skew-build + ``_spectral_norm`` + sigma/f/fp glue).

    One program per batch row: the skew Q is built *implicitly* from the
    packed upper-triangular generator (row matvecs via masked gathers -- no
    dense (BS, BS) tile, so it works up to BLOCK_SZ=512), one power-iteration
    step runs (v' = Q^T u, u' = Q v', with the 1e-6/1e-8 guards), then
    sigma = u' . (Q v'), f = max_norm / max(sigma, max_norm) and the fp
    derivative branch are formed.  When TRAINING, u'/v' are also written back
    into the u_state/v_state buffers in place (the eager ``_spectral_norm``
    semantics).  ``scale`` folds the OFT weight scaling (1 / scaling_factor)
    into the effective Q the power iteration sees (the fused rotation-apply
    path keeps raw weights; 1.0 elsewhere).
    """
    b = tl.program_id(0).to(tl.int64)
    idx = tl.arange(0, BLOCK_SZ)
    ok = idx < BS
    u = tl.load(u_ptr + b * stride_ub + idx, mask=ok, other=0.0).to(tl.float32)
    v = tl.load(v_ptr + b * stride_ub + idx, mask=ok, other=0.0).to(tl.float32)

    # Row rr of Q @ w straight from the packed generator:
    #   (Q w)[rr] = sum_{c>rr} vals[tri(rr, c)] w[c] - sum_{c<rr} vals[tri(c, rr)] w[c]
    # (masked-off lanes never dereference their addresses)
    v_raw = tl.zeros((BLOCK_SZ,), dtype=tl.float32)
    for rr in range(BS):
        cc = tl.arange(0, BLOCK_SZ)
        tri_hi = rr * BS - (rr * (rr + 1)) // 2 + (cc - rr - 1)
        whi = tl.load(q_vec_ptr + b * stride_qb + tri_hi, mask=cc > rr, other=0.0).to(tl.float32)
        tri_lo = cc * BS - (cc * (cc + 1)) // 2 + (rr - cc - 1)
        wlo = tl.load(q_vec_ptr + b * stride_qb + tri_lo, mask=cc < rr, other=0.0).to(tl.float32)
        # v_raw = Q^T u = -Q u  (Q is skew)
        v_raw = tl.where(idx == rr, -tl.sum((whi - wlo) * u * scale), v_raw)
    v_norm = tl.sqrt(tl.sum(v_raw * v_raw))
    v_new = tl.where(v_norm >= 1e-6, v_raw / tl.maximum(v_norm, 1e-8), v)

    u_raw = tl.zeros((BLOCK_SZ,), dtype=tl.float32)
    for rr in range(BS):
        cc = tl.arange(0, BLOCK_SZ)
        tri_hi = rr * BS - (rr * (rr + 1)) // 2 + (cc - rr - 1)
        whi = tl.load(q_vec_ptr + b * stride_qb + tri_hi, mask=cc > rr, other=0.0).to(tl.float32)
        tri_lo = cc * BS - (cc * (cc + 1)) // 2 + (rr - cc - 1)
        wlo = tl.load(q_vec_ptr + b * stride_qb + tri_lo, mask=cc < rr, other=0.0).to(tl.float32)
        u_raw = tl.where(idx == rr, tl.sum((whi - wlo) * v_new * scale), u_raw)
    u_norm = tl.sqrt(tl.sum(u_raw * u_raw))
    u_new = tl.where(u_norm >= 1e-6, u_raw / tl.maximum(u_norm, 1e-8), u)

    sigma = tl.sum(u_new * u_raw)  # sigma = u' . (Q v')
    f = max_norm / tl.maximum(sigma, max_norm)
    # tl.where evaluates both arms; sigma >= max_norm > 0 guards the division
    fp = tl.where(sigma >= max_norm, -max_norm / (sigma * sigma), 0.0)

    tl.store(u_out_ptr + b * stride_ob + idx, u_new, mask=ok)
    tl.store(v_out_ptr + b * stride_ob + idx, v_new, mask=ok)
    tl.store(f_ptr + b, f)
    tl.store(fp_ptr + b, fp)
    if TRAINING:
        # In-place power-iteration state update (the eager _spectral_norm's
        # self.training branch); stores cast to the buffer dtype.
        tl.store(u_ptr + b * stride_ub + idx, u_new, mask=ok)
        tl.store(v_ptr + b * stride_ub + idx, v_new, mask=ok)


def _spectral_clip(
    q_vec: torch.Tensor,
    u_state: torch.Tensor,
    v_state: torch.Tensor,
    block_size: int,
    max_norm: float,
    training: bool,
    scale: float = 1.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Single-kernel replacement for skew-build + power iteration + sigma/f/fp.

    Returns ``(u_n, v_n, f, fp)`` -- all fp32, shaped ``(b, BS)`` / ``(b,)``.
    When ``training`` the ``u_state``/``v_state`` buffers are updated in place
    (must be contiguous row-major; they are registered buffers).  ``scale`` is
    an extra runtime factor on the generator (the fused rotation-apply path
    passes 1 / scaling_factor so the clip sees the effective weights).
    """
    b = q_vec.shape[0]
    dev = q_vec.device
    u_out = torch.empty((b, block_size), device=dev, dtype=torch.float32)
    v_out = torch.empty((b, block_size), device=dev, dtype=torch.float32)
    f = torch.empty(b, device=dev, dtype=torch.float32)
    fp = torch.empty(b, device=dev, dtype=torch.float32)
    if b == 0:
        return u_out, v_out, f, fp
    q_c = q_vec.contiguous()
    _spectral_clip_kernel[(b,)](
        q_c,
        u_state,
        v_state,
        u_out,
        v_out,
        f,
        fp,
        q_c.stride(0),
        u_state.stride(0),
        block_size,
        float(max_norm),
        float(scale),
        block_size,
        TRAINING=training,
        BLOCK_SZ=_padded_block_size(block_size),
        num_warps=4,
    )
    return u_out, v_out, f, fp


# ---------------------------------------------------------------------------
# Plain rotation fast path (monolithic)
# ---------------------------------------------------------------------------


class _TritonOrthRotationFn(torch.autograd.Function):
    """Triton fast path for the OFT orthogonalization R(Q).

    ``mode``: 0 cayley | 1 matrix-exp | 2 CANS | 3 CANS+matrix-exp (see
    ``_fast_path_mode``).  ``clip``: optional ``(u, v, f, fp)`` spectral-
    clipping pack produced by ``OFTRotationModule._cayley_batch``.
    ``nsteps``: Newton-Schulz steps for modes 2/3 (ignored otherwise).

    Only the monolithic fused kernels are available here: block sizes
    ``TRITON_ORTHO_MIN_BLOCK .. _MONOLITHIC_MAX_BLOCK`` (any size, padded to
    the next pow2 >= 16); larger blocks must use the eager fallback.
    """

    @staticmethod
    def forward(
        ctx,
        q_vec: torch.Tensor,
        block_size: int,
        rows: torch.Tensor,
        cols: torch.Tensor,
        mode: int,
        clip: tuple | None,
        nsteps: int,
    ) -> torch.Tensor:
        q_c = q_vec.contiguous()
        b = q_c.shape[0]
        dev_type = q_c.device.type
        # Dot precision for the fused kernels: bf16 Tensor-Core dots when the
        # input is bf16 or bf16 autocast is active, ieee fp32 dots otherwise.
        # The backward reuses this flag (ctx.use_bf16) so fwd/bwd stay at the
        # same precision.
        use_bf16 = q_c.dtype == torch.bfloat16 or (
            torch.is_autocast_enabled(dev_type) and torch.get_autocast_dtype(dev_type) == torch.bfloat16
        )
        f = clip[2] if clip is not None else None
        scratch = None
        gn_buf = None
        if mode >= 2 and b > 0:
            p = _padded_block_size(block_size)
            # Mode 3 packs 3 extra backward slots (P, P2, P4) after the
            # NSTEPS X_k slots (see the kernels' SS scratch stride).
            nslots = nsteps + (3 if mode == 3 else 0)
            scratch = torch.empty((b, nslots, p, p), device=q_c.device, dtype=torch.float32)
            gn_buf = torch.empty(b, device=q_c.device, dtype=torch.float32)
        out = torch.empty((b, block_size, block_size), device=q_c.device, dtype=q_c.dtype)
        if b > 0:
            p = _padded_block_size(block_size)
            _orth_rot_fwd_kernel[(b,)](
                q_c,
                out,
                scratch if scratch is not None else q_c,
                f if f is not None else q_c,
                gn_buf,
                q_c.stride(0),
                block_size * block_size,
                scratch.stride(0) if scratch is not None else 0,
                f.stride(0) if f is not None else 0,
                block_size,
                BLOCK_SZ=p,
                MODE=mode,
                CLIPPED=clip is not None,
                NSTEPS=nsteps,
                USE_BF16=use_bf16,
                # 64x64 fp32 (ieee-dot) tiles spill badly at 4 warps
                # (255-reg cap); 8 warps halve the per-thread tile, and
                # 16 warps cut the remaining spills ~4x (measured faster
                # for the fp32 path).  bf16 dots don't spill at 8.
                num_warps=(16 if not use_bf16 else 8) if p >= 64 else 4,
            )
        ctx.save_for_backward(q_c, rows, cols)
        ctx.block_size = block_size
        ctx.mode = mode
        ctx.clip = clip
        ctx.nsteps = nsteps
        ctx.scratch = scratch
        ctx.gn_buf = gn_buf
        ctx.use_bf16 = use_bf16
        return out

    @staticmethod
    def backward(ctx, grad_r: torch.Tensor):
        if grad_r is None or not ctx.needs_input_grad[0]:
            return (None,) * 7
        q_c, rows, cols = ctx.saved_tensors
        block_size, mode, nsteps, clip = ctx.block_size, ctx.mode, ctx.nsteps, ctx.clip
        scratch, gn_buf = ctx.scratch, ctx.gn_buf
        b = q_c.shape[0]
        n_elements = block_size * (block_size - 1) // 2
        # The kernel writes the packed upper triangle directly (no dense
        # (b, S, S) intermediate + rows/cols gather).
        dq_vec = torch.empty((b, n_elements), device=q_c.device, dtype=q_c.dtype)
        if b > 0:
            dr = grad_r.contiguous()
            if dr.dtype != q_c.dtype:
                dr = dr.to(q_c.dtype)
            u, v, f, fp = clip if clip is not None else (None, None, None, None)
            p = _padded_block_size(block_size)
            _orth_rot_bwd_kernel[(b,)](
                q_c,
                dr,
                dq_vec,
                scratch if scratch is not None else q_c,
                u if u is not None else q_c,
                v if v is not None else q_c,
                f if f is not None else q_c,
                fp if fp is not None else q_c,
                gn_buf,
                q_c.stride(0),
                dr.stride(0),
                n_elements,
                scratch.stride(0) if scratch is not None else 0,
                u.stride(0) if u is not None else 0,
                v.stride(0) if v is not None else 0,
                f.stride(0) if f is not None else 0,
                block_size,
                BLOCK_SZ=p,
                MODE=mode,
                CLIPPED=clip is not None,
                NSTEPS=nsteps,
                USE_BF16=ctx.use_bf16,
                # 64x64 fp32 tiles need 32 regs/thread at num_warps=4 ->
                # local-memory spills against the 255-register budget;
                # 8 warps halve that to 16 (16 warps measured slower here).
                num_warps=8 if p >= 64 else 4,
            )
        return dq_vec, None, None, None, None, None, None


# ---------------------------------------------------------------------------
# Fused rotation-apply (monolithic): weight scaling + R(Q) + x @ R in one launch
# ---------------------------------------------------------------------------

# Row tile of the x-apply loops in the fused rotation-apply kernels.
_APPLY_BM = 64


@triton.jit
def _oft_rot_apply_fwd_kernel(
    q_vec_ptr,
    x_ptr,
    out_ptr,
    r_buf_ptr,
    mask_ptr,
    scratch_ptr,
    f_ptr,
    gn_ptr,
    stride_qb,
    stride_xb,
    stride_ob,
    stride_rb,
    stride_sb,
    stride_fb,
    M,
    BS,
    inv_scale,
    BLOCK_SZ: tl.constexpr,
    MODE: tl.constexpr,
    CLIPPED: tl.constexpr,
    DROPOUT: tl.constexpr,
    NSTEPS: tl.constexpr,
    USE_BF16: tl.constexpr,
    BM: tl.constexpr,
):
    """Fused OFT rotation application (one program per block row):
    R = R(Q) from the packed generator with the 1/scaling_factor weight scale
    folded into the skew build, multiplicative generator dropout applied to R
    (``DROPOUT``: per-block keep-mask replaces dropped blocks with the
    identity), R saved fp32 to ``r_buf`` for the backward's dx, then
    ``out[:, b*S:(b+1)*S] = x[:, b*S:(b+1)*S] @ R[b]`` tiled over the
    M activation rows.  One launch replaces the eager weight-scale + cayley +
    dropout + bmm + reshape/permute/cast glue.
    """
    b = tl.program_id(0).to(tl.int64)
    R = _build_rotation(
        q_vec_ptr,
        scratch_ptr,
        f_ptr,
        gn_ptr,
        stride_qb,
        stride_sb,
        stride_fb,
        b,
        BS,
        inv_scale,
        BLOCK_SZ=BLOCK_SZ,
        MODE=MODE,
        CLIPPED=CLIPPED,
        NSTEPS=NSTEPS,
        USE_BF16=USE_BF16,
    )
    if DROPOUT:
        # Multiplicative dropout: R_eff = m * R + (1 - m) * I with m in {0, 1}
        # per block row.  r_buf below therefore holds the *effective*
        # rotation, which is what the backward's dx must use.
        m = tl.load(mask_ptr + b).to(tl.float32)
        rd = tl.arange(0, BLOCK_SZ)[:, None]
        cd = tl.arange(0, BLOCK_SZ)[None, :]
        R = m * R + (1.0 - m) * ((rd == cd) & (rd < BS)).to(tl.float32)
    rr = tl.arange(0, BLOCK_SZ)
    rok = (rr[:, None] < BS) & (rr[None, :] < BS)
    tl.store(r_buf_ptr + b * stride_rb + rr[:, None] * BS + rr[None, :], R, mask=rok)

    cc = tl.arange(0, BLOCK_SZ)
    col_ok = cc < BS
    # Block b of the (M, H) activation lives at columns [b*BS, b*BS + BS).
    x_base = x_ptr + b * BS
    o_base = out_ptr + b * BS
    for m0 in range(0, M, BM):
        rm = m0 + tl.arange(0, BM)
        tmask = (rm < M)[:, None] & col_ok[None, :]
        xt = tl.load(x_base + rm[:, None] * stride_xb + cc[None, :], mask=tmask, other=0.0)
        o = _prec_dot(xt, R, USE_BF16)
        tl.store(
            o_base + rm[:, None] * stride_ob + cc[None, :],
            o.to(out_ptr.dtype.element_ty),
            mask=tmask,
        )


@triton.jit
def _oft_rot_apply_bwd_kernel(
    x_ptr,
    go_ptr,
    q_vec_ptr,
    dq_ptr,
    dx_ptr,
    r_buf_ptr,
    mask_ptr,
    scratch_ptr,
    u_ptr,
    v_ptr,
    f_ptr,
    fp_ptr,
    gn_ptr,
    stride_qb,
    stride_dqb,
    stride_sb,
    stride_ub,
    stride_vb,
    stride_fb,
    stride_rb,
    stride_xb,
    M,
    BS,
    inv_scale,
    BLOCK_SZ: tl.constexpr,
    MODE: tl.constexpr,
    CLIPPED: tl.constexpr,
    DROPOUT: tl.constexpr,
    NSTEPS: tl.constexpr,
    USE_BF16: tl.constexpr,
    BM: tl.constexpr,
):
    """Backward of ``_oft_rot_apply_fwd_kernel`` -- one program per block row
    produces BOTH outputs: g = sum_m x[m]^T go[m] feeds the rotation adjoint
    (packed dq, with the 1/scaling_factor chain factor folded into the final
    store), and dx[m] = go[m] @ R[b]^T using the forward-saved fp32 R (the
    masked/effective rotation when DROPOUT).  The dropout adjoint is just the
    keep-mask on g: the chain is linear in G, so masking G zeroes dq for
    dropped blocks.
    """
    b = tl.program_id(0).to(tl.int64)
    cc = tl.arange(0, BLOCK_SZ)
    col_ok = cc < BS
    x_base = x_ptr + b * BS
    go_base = go_ptr + b * BS
    dx_base = dx_ptr + b * BS
    # Adjoint of out = x @ R wrt R:  g = sum_m x[m]^T @ go[m]  (fp32 accum).
    g = tl.zeros((BLOCK_SZ, BLOCK_SZ), dtype=tl.float32)
    for m0 in range(0, M, BM):
        rm = m0 + tl.arange(0, BM)
        tmask = (rm < M)[:, None] & col_ok[None, :]
        xt = tl.load(x_base + rm[:, None] * stride_xb + cc[None, :], mask=tmask, other=0.0)
        gt = tl.load(go_base + rm[:, None] * stride_xb + cc[None, :], mask=tmask, other=0.0)
        g += _prec_dot(tl.trans(xt), gt, USE_BF16)
    if DROPOUT:
        # Dropped blocks have R_eff = I, independent of Q: zero their adjoint
        # before the chain (also kills the clipping term for those blocks).
        g = g * tl.load(mask_ptr + b).to(tl.float32)
    _adjoint_packed(
        g,
        q_vec_ptr,
        dq_ptr,
        scratch_ptr,
        u_ptr,
        v_ptr,
        f_ptr,
        fp_ptr,
        gn_ptr,
        stride_qb,
        stride_dqb,
        stride_sb,
        stride_ub,
        stride_vb,
        stride_fb,
        b,
        BS,
        inv_scale,
        BLOCK_SZ=BLOCK_SZ,
        MODE=MODE,
        CLIPPED=CLIPPED,
        NSTEPS=NSTEPS,
        USE_BF16=USE_BF16,
    )
    # dx[m] = go[m] @ R[b]^T (R was saved fp32 by the forward; recomputing it
    # here would rerun the whole Newton-Schulz / Pade chain for modes 2/3).
    rr = tl.arange(0, BLOCK_SZ)
    rok = (rr[:, None] < BS) & (rr[None, :] < BS)
    R = tl.load(r_buf_ptr + b * stride_rb + rr[:, None] * BS + rr[None, :], mask=rok, other=0.0)
    Rt = tl.trans(R)
    for m0 in range(0, M, BM):
        rm = m0 + tl.arange(0, BM)
        tmask = (rm < M)[:, None] & col_ok[None, :]
        gt = tl.load(go_base + rm[:, None] * stride_xb + cc[None, :], mask=tmask, other=0.0)
        d = _prec_dot(gt, Rt, USE_BF16)
        tl.store(dx_base + rm[:, None] * stride_xb + cc[None, :], d.to(dx_ptr.dtype.element_ty), mask=tmask)


class _TritonOFTRotateFn(torch.autograd.Function):
    """Fused monolithic OFT rotation-apply: weight scaling + R(Q) +
    multiplicative generator dropout + x @ R.

    ``inv_scale`` = 1 / scaling_factor (the OFT weight scale folded into the
    kernel's skew build); the backward emits the packed-generator gradient and
    the activation gradient from the same launch.  Spectral clipping
    (``clip_norm``) runs its fused power-iteration kernel inside ``forward``
    on the *effective* (scaled) weights, mirroring ``_cayley_batch``.
    ``mask`` (optional, contiguous, one entry per rotation block) is the
    MultiplicativeDropoutLayer keep-mask: 1 keeps the block's rotation, 0
    replaces it with the identity (applied to R in the forward, and to the
    rotation adjoint in the backward).
    """

    @staticmethod
    def forward(ctx, q_vec, x, block_size, mode, clip_norm, training, u_state, v_state, nsteps, inv_scale, mask=None):
        q_c = q_vec.contiguous()
        has_dropout = mask is not None
        b = q_c.shape[0]
        S = block_size
        H = b * S
        x2 = x.reshape(-1, H)
        if not x2.is_contiguous():
            x2 = x2.contiguous()
        M = x2.shape[0]
        clip = None
        if clip_norm is not None:
            with torch.no_grad():
                clip = _spectral_clip(q_c, u_state, v_state, S, float(clip_norm), bool(training), inv_scale)
        f = clip[2] if clip is not None else None
        dev_type = x.device.type
        # Dot precision mirrors OFTRotationModule.forward: bf16 Tensor-Core
        # dots for bf16 input or bf16 autocast, ieee fp32 dots otherwise.
        use_bf16 = x.dtype == torch.bfloat16 or (
            torch.is_autocast_enabled(dev_type) and torch.get_autocast_dtype(dev_type) == torch.bfloat16
        )
        p = _padded_block_size(S)
        scratch = None
        gn_buf = None
        if mode >= 2 and b > 0:
            # Mode 3 packs 3 extra backward slots (P, P2, P4) after the
            # NSTEPS X_k slots (see _build_rotation's SS scratch stride).
            nslots = nsteps + (3 if mode == 3 else 0)
            scratch = torch.empty((b, nslots, p, p), device=q_c.device, dtype=torch.float32)
            gn_buf = torch.empty(b, device=q_c.device, dtype=torch.float32)
        # fp32 R tiles for the backward's dx.
        r_buf = torch.empty((b, S, S), device=q_c.device, dtype=torch.float32)
        out = torch.empty_like(x2)
        if b > 0 and M > 0:
            _oft_rot_apply_fwd_kernel[(b,)](
                q_c,
                x2,
                out,
                r_buf,
                mask if has_dropout else q_c,
                scratch if scratch is not None else q_c,
                f if f is not None else q_c,
                gn_buf if gn_buf is not None else q_c,
                q_c.stride(0),
                x2.stride(0),
                out.stride(0),
                r_buf.stride(0),
                scratch.stride(0) if scratch is not None else 0,
                f.stride(0) if f is not None else 0,
                M,
                S,
                inv_scale,
                BLOCK_SZ=p,
                MODE=mode,
                CLIPPED=clip is not None,
                DROPOUT=has_dropout,
                NSTEPS=nsteps,
                USE_BF16=use_bf16,
                BM=_APPLY_BM,
                num_warps=(16 if not use_bf16 else 8) if p >= 64 else 4,
            )
        ctx.save_for_backward(q_c, x2)
        ctx.block_size = S
        ctx.mode = mode
        ctx.clip = clip
        ctx.nsteps = nsteps
        ctx.inv_scale = inv_scale
        ctx.mask = mask
        ctx.scratch = scratch
        ctx.gn_buf = gn_buf
        ctx.r_buf = r_buf
        ctx.use_bf16 = use_bf16
        return out.view(x.shape)

    @staticmethod
    def backward(ctx, grad_out):
        if grad_out is None:
            return (None,) * 11
        q_c, x2 = ctx.saved_tensors
        mask = ctx.mask
        has_dropout = mask is not None
        S, mode, nsteps = ctx.block_size, ctx.mode, ctx.nsteps
        b = q_c.shape[0]
        M, H = x2.shape
        n_elements = S * (S - 1) // 2
        dq_vec = torch.empty((b, n_elements), device=q_c.device, dtype=q_c.dtype)
        dx = torch.empty_like(x2)
        if b > 0 and M > 0:
            go = grad_out.reshape(-1, H)
            if not go.is_contiguous():
                go = go.contiguous()
            u, v, f, fp = ctx.clip if ctx.clip is not None else (None, None, None, None)
            p = _padded_block_size(S)
            _oft_rot_apply_bwd_kernel[(b,)](
                x2,
                go,
                q_c,
                dq_vec,
                dx,
                ctx.r_buf,
                mask if has_dropout else q_c,
                ctx.scratch if ctx.scratch is not None else q_c,
                u if u is not None else q_c,
                v if v is not None else q_c,
                f if f is not None else q_c,
                fp if fp is not None else q_c,
                ctx.gn_buf if ctx.gn_buf is not None else q_c,
                q_c.stride(0),
                n_elements,
                ctx.scratch.stride(0) if ctx.scratch is not None else 0,
                u.stride(0) if u is not None else 0,
                v.stride(0) if v is not None else 0,
                f.stride(0) if f is not None else 0,
                ctx.r_buf.stride(0),
                x2.stride(0),
                M,
                S,
                ctx.inv_scale,
                BLOCK_SZ=p,
                MODE=mode,
                CLIPPED=ctx.clip is not None,
                DROPOUT=has_dropout,
                NSTEPS=nsteps,
                USE_BF16=ctx.use_bf16,
                BM=_APPLY_BM,
                num_warps=8 if p >= 64 else 4,
            )
        return dq_vec, dx.view(grad_out.shape), None, None, None, None, None, None, None, None, None
