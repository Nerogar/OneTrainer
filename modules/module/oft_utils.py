import math

import torch
import torch.nn as nn

try:
    from modules.util.triton_oft import (
        _MONOLITHIC_MAX_BLOCK,
        TRITON_ORTHO_MIN_BLOCK,
        _fast_path_mode,
        _spectral_clip,
        _TritonOFTRotateFn,
        _TritonOrthRotationFn,
    )
except ImportError as e:
    # No triton (or triton import failure): the eager PyTorch path below is
    # the only implementation available.
    print(str(e) + ", continuing without triton OFT fast path")

    def _fast_path_mode(use_cayley_neumann: bool, use_matrix_exp: bool, oft_cans: bool):
        return None

    # Never dispatched to (mode is None above short-circuits every gate), but
    # keep the names bound so reordering conditions cannot raise NameError.
    TRITON_ORTHO_MIN_BLOCK = 0
    _MONOLITHIC_MAX_BLOCK = 0


class MultiplicativeDropoutLayer(nn.Module):
    """
    Implements the multiplicative dropout layer for OFT.
    This layer randomly replaces the learned rotation blocks with identity matrices during training.
    """

    def __init__(self, p=0.0):
        super().__init__()
        self.p = p

    def sample_mask(self, D, device, dtype):
        """Sample the per-block keep-mask of shape (D, 1, 1): 1s keep the
        learned rotation block, 0s replace it with the identity."""
        if not self.training or self.p <= 0 or D <= 1:
            return None
        keep_prob = 1.0 - self.p
        return torch.empty(D, 1, 1, device=device, dtype=dtype).bernoulli_(p=keep_prob)

    def forward(self, x):
        if self.training and self.p > 0:
            if x.shape[-1] != x.shape[-2]:
                raise ValueError("The last two dimensions of input should be the same!")

            D, H, _ = x.shape

            if D == 1:
                return x

            stochastic_mask = self.sample_mask(D, x.device, x.dtype)

            eye_matrix = torch.eye(H, device=x.device, dtype=x.dtype).unsqueeze(0)

            x = stochastic_mask * x + (1 - stochastic_mask) * eye_matrix

        return x


class OFTRotationModule(nn.Module):
    def __init__(
        self,
        r,
        n_elements,
        block_size,
        in_features,
        block_share=False,
        oft_scaled=False,
        use_cayley_neumann=True,
        use_matrix_exp=False,
        oft_cans=False,
        dropout_probability=0.0,
        oft_clipped_norm: float | None = None,
        use_oft_triton: bool = True,
    ):
        super().__init__()
        self.r = r
        self.n_elements = n_elements
        self.block_size = block_size
        self.in_features = in_features
        self.weight = nn.Parameter(torch.empty(r, n_elements))
        self.block_share = block_share
        # Kernel/compile-mode switch: False forces the eager PyTorch path even
        # when the Triton fast path would otherwise apply (CUDA + block size).
        self.use_oft_triton = bool(use_oft_triton)
        if oft_scaled:
            # Register a persistent buffer to indicate this module uses Scaled OFT.
            # This embeds the scaling configuration directly into the state_dict,
            # allowing inference tools to automatically detect scaled oft.
            self.register_buffer("scaled_oft", torch.tensor(True))
        self.oft_scaled = oft_scaled
        self.use_cayley_neumann = use_cayley_neumann
        self.oft_cans = oft_cans
        if oft_cans:
            self.register_buffer("cans_oft", torch.tensor(True))
        if use_matrix_exp:
            # Register a persistent buffer to indicate this module uses Matrix exp. mode.
            self.register_buffer("matrix_exp_oft", torch.tensor(True))
        self.use_matrix_exp = use_matrix_exp
        # Create indices for upper triangle (excluding diagonal)
        rows, cols = torch.triu_indices(block_size, block_size, 1)
        self.register_buffer("rows", rows, persistent=False)
        self.register_buffer("cols", cols, persistent=False)
        self.dropout = MultiplicativeDropoutLayer(p=dropout_probability)
        self.oft_clipped_norm = oft_clipped_norm
        if oft_clipped_norm is not None:
            self.register_buffer("clipped_oft", torch.tensor(self.oft_clipped_norm))
            # Initialize states for Spectral Normalization via Power Iteration
            u = torch.randn(r, block_size)
            u = u / u.norm(dim=1, keepdim=True).clamp_min(1e-12)
            self.register_buffer("u_state", u, persistent=False)
            v = torch.randn(r, block_size)
            v = v / v.norm(dim=1, keepdim=True).clamp_min(1e-12)
            self.register_buffer("v_state", v, persistent=False)

    def _pytorch_skew_symmetric(self, vec, block_size):
        batch_size = vec.shape[0]
        matrix = torch.zeros(batch_size, block_size, block_size, device=vec.device, dtype=vec.dtype)

        #the following two lines are equivalent to "matrix[:, self.rows, self.cols] = vec",
        #but they work around a pytorch issue: https://github.com/pytorch/pytorch/issues/169179
        batch_idx = torch.arange(batch_size, device=vec.device)[:, None]
        matrix = matrix.index_put((batch_idx, self.rows, self.cols), vec)

        matrix = matrix - matrix.transpose(-2, -1)
        return matrix

    def _pytorch_skew_symmetric_inv(self, matrix, block_size):
        # Extract the upper triangular elements
        vec = matrix[:, self.rows, self.cols]
        return vec

    def _cans_newton_schulz_iteration(
        self,
        G: torch.Tensor,
        steps: int = 7,
        eps: float = 1e-7,
    ) -> torch.Tensor:
        """
        Chebyshev-Optimized Newton-Schulz iteration with a dynamically computed Chebyshev lower bound.
        Optimized for G = I + Q (where Q is skew-symmetric).
        """
        original_dtype = G.dtype
        X = G

        # Max row sum is guaranteed to be >= the maximum singular value of X.
        g_norm = X.abs().sum(dim=-1, keepdim=True).amax(dim=-2, keepdim=True).clamp_min(eps).detach()
        X = X / g_norm

        # Since min_singular_value(I + Q) >= 1, the min_singular_value of normalized X
        # is guaranteed to be >= 1 / ||G||_F.
        lower_bound = (1.0 / g_norm)
        upper_bound = 1

        for _ in range(steps):
            lb, ub = lower_bound, upper_bound
            lb_ub = lb * ub
            e_sq = (lb**2 + lb_ub + ub**2) / 3.0
            K = 2.0 * e_sq**1.5
            L = lb_ub * (lb + ub)
            denom = K + L
            alpha = 6.0 / denom
            c1 = alpha * e_sq
            c3 = -alpha / 3.0

            A = torch.bmm(X, X.mT)
            X = c1 * X + c3 * torch.bmm(A, X)

            # Dynamically update bounds for the next step
            eps_val = (K - L) / denom

            # bmm acts as an opaque boundary, forcing Inductor to
            # materialize eps_val and severing the exponential AST tree.
            # Shape is (B, 1, 1), so ones_like acts as an identity.
            eps_val = torch.bmm(eps_val, torch.ones_like(eps_val))

            lower_bound = 1 - eps_val
            upper_bound = 1 + eps_val

        return X.to(original_dtype)

    @torch.no_grad()
    def _spectral_norm(self, Q_skew):
        u = self.u_state.unsqueeze(-1).to(Q_skew.dtype)
        v = self.v_state.unsqueeze(-1).to(Q_skew.dtype)
        # Update v (Right Singular Vector)
        v_raw = torch.bmm(Q_skew.mT, u)
        v_norm = torch.linalg.vector_norm(v_raw, dim=1, keepdim=True)
        candidate_v = v_raw / v_norm.clamp_min(1e-8)
        next_v = torch.where(v_norm >= 1e-6, candidate_v, v)
        # Update u (Left Singular Vector)
        u_raw = torch.bmm(Q_skew, next_v)
        u_norm = torch.linalg.vector_norm(u_raw, dim=1, keepdim=True)
        candidate_u = u_raw / u_norm.clamp_min(1e-8)
        next_u = torch.where(u_norm >= 1e-6, candidate_u, u)
        if self.training:
            self.v_state.copy_(next_v.squeeze(-1))
            self.u_state.copy_(next_u.squeeze(-1))
        return next_v, next_u

    def _cayley_batch(
        self, Q: torch.Tensor, block_size: int, use_cayley_neumann: bool = True, use_matrix_exp: bool = False, oft_cans: bool = False
    ) -> torch.Tensor:
        """
        Perform the Cayley parametrization on a batch of skew-symmetric matrices.
        """
        mode = _fast_path_mode(use_cayley_neumann, use_matrix_exp, oft_cans)
        if (
            mode is not None
            and self.use_oft_triton
            and Q.is_cuda
            and Q.dtype in (torch.float16, torch.bfloat16, torch.float32)
            and TRITON_ORTHO_MIN_BLOCK <= block_size <= _MONOLITHIC_MAX_BLOCK
        ):
            clip = None
            if self.oft_clipped_norm is not None:
                # One fused kernel: builds the skew Q implicitly from the
                # packed generator, runs the power-iteration step, forms
                # sigma/f/fp, and updates the u_state/v_state buffers in
                # place during training (mirroring the fallback's no_grad
                # _spectral_norm).  The vectors/factors are constants for the
                # rotation kernel.
                with torch.no_grad():
                    u_n, v_n, f, fp = _spectral_clip(
                        Q, self.u_state, self.v_state, block_size,
                        float(self.oft_clipped_norm), self.training,
                    )
                clip = (u_n, v_n, f, fp)
            nsteps = 0
            if mode >= 2:
                # step counts mirror the _cans_newton_schulz_iteration callers
                # (fewer steps in bf16; the kernel's coefficient recurrence is
                # deterministic, so any count stays consistent fwd vs bwd).
                bf16_steps, fp32_steps = (3, 5) if mode == 3 else (5, 7)
                nsteps = bf16_steps if Q.dtype == torch.bfloat16 else fp32_steps
            return _TritonOrthRotationFn.apply(Q, block_size, self.rows, self.cols, mode, clip, nsteps)

        b, _ = Q.shape
        previous_dtype = Q.dtype

        Q_skew = self._pytorch_skew_symmetric(Q, block_size)

        if self.oft_clipped_norm is not None:
            # The Neumann series only converges if the spectral norm ||Q||_2 < 1.
            # We estimate the spectral norm using a single step of Power Iteration.
            v_norm, u_norm = self._spectral_norm(Q_skew)
            # Estimate sigma (The spectral norm)
            u_raw_grad = torch.bmm(Q_skew, v_norm)
            sigma = torch.sum(u_norm * u_raw_grad, dim=1, keepdim=True)
            max_norm = self.oft_clipped_norm
            Q_skew = Q_skew * (max_norm / torch.clamp(sigma, min=max_norm))

        if oft_cans:
            eye_matrix = torch.eye(block_size, device=Q.device, dtype=Q.dtype).unsqueeze(0)
            if use_matrix_exp:
                # Scale down by 2^3 = 8
                k = 3
                Q_scaled = Q_skew / (2.0 ** k)
                Q_squared = torch.bmm(Q_scaled, Q_scaled)
                c = 4.0 - 2.0 * math.sqrt(2.0)
                d = 6.0 - 4.0 * math.sqrt(2.0)
                inner = eye_matrix * 2.0 + Q_scaled * c + Q_squared * d
                G = eye_matrix + Q_scaled * 2.0 + torch.bmm(Q_squared, inner)
                # Repeated squaring (restores 2*theta geodesic)
                for _ in range(k):
                    G = torch.bmm(G, G)
                # Empirically, 3 steps for BF16 (hits precision floor), 5 for FP32 (hits 1e-7)
                steps = 3 if G.dtype == torch.bfloat16 else 5
                R = self._cans_newton_schulz_iteration(G=G, steps=steps)
            else:
                # Cayley path
                Q_squared = torch.bmm(Q_skew, Q_skew)
                # Compute G = (I + Q)^2 = I + 2Q + Q^2
                # Squaring the matrix doubles the rotation range and matches Cayley (I + 2Q).
                G = eye_matrix + 2 * Q_skew + Q_squared
                # Empirically, BF16 requires 5 steps to converge to ortho error ~1e-2 (its limit)
                # While FP32 takes 7 steps to converge to ortho error ~1e-6
                steps = 5 if G.dtype == torch.bfloat16 else 7
                R = self._cans_newton_schulz_iteration(G=G, steps=steps)
        elif use_matrix_exp:
            eye_matrix = torch.eye(block_size, device=Q.device, dtype=Q.dtype).unsqueeze(0)
            Q_squared = torch.bmm(Q_skew, Q_skew)
            c = 4.0 - 2.0 * math.sqrt(2.0)
            d = 6.0 - 4.0 * math.sqrt(2.0)
            inner = eye_matrix * 2.0 + Q_skew * c + Q_squared * d
            R = eye_matrix + Q_skew * 2.0 + torch.bmm(Q_squared, inner)
        elif use_cayley_neumann:
            eye_matrix = torch.eye(block_size, device=Q.device, dtype=Q.dtype).unsqueeze(0)
            Q_squared = torch.bmm(Q_skew, Q_skew)
            # inner = 2I + 2Q + Q^2
            inner = eye_matrix * 2.0 + Q_skew * 2.0 + Q_squared
            # R = I + 2Q + Q^2 * inner
            R = eye_matrix + Q_skew * 2.0 + torch.bmm(Q_squared, inner)
        else:
            id_mat = (torch.eye(block_size).unsqueeze(0).expand(self.r, block_size, block_size))
            R = torch.linalg.solve(id_mat + Q_skew, id_mat - Q_skew, left=False)

        return R.to(previous_dtype)

    def forward(self, x):
        required_dtype = x.dtype
        mode = _fast_path_mode(self.use_cayley_neumann, self.use_matrix_exp, self.oft_cans)
        # Fused rotation-apply fast path (monolithic kernels, block <= 64):
        # the weight scaling, the orthogonalization R(Q), the multiplicative
        # generator dropout and the x @ R application collapse into one Triton
        # launch (its backward emits the packed-generator and activation
        # gradients together).  Gated off for block_share (the repeat would
        # need a segmented dq reduction); that keeps the _cayley_batch +
        # einsum path below.
        if (
            mode is not None
            and self.use_oft_triton
            and self.weight.is_cuda
            and x.is_cuda
            and TRITON_ORTHO_MIN_BLOCK <= self.block_size <= _MONOLITHIC_MAX_BLOCK
            and not self.block_share
            and x.shape[-1] == self.in_features
        ):
            inv_scale = 1.0 / (2.0 * math.sqrt(self.block_size - 1)) if self.oft_scaled else 1.0
            use_bf16 = required_dtype == torch.bfloat16 or (
                torch.is_autocast_enabled(x.device.type)
                and torch.get_autocast_dtype(x.device.type) == torch.bfloat16
            )
            bf16_steps, fp32_steps = (3, 5) if mode == 3 else (5, 7)
            clipped = self.oft_clipped_norm is not None
            dropout_mask = self.dropout.sample_mask(self.r, x.device, x.dtype)
            return _TritonOFTRotateFn.apply(
                self.weight, x, self.block_size, mode,
                self.oft_clipped_norm, self.training,
                self.u_state if clipped else None,
                self.v_state if clipped else None,
                bf16_steps if use_bf16 else fp32_steps,
                inv_scale,
                dropout_mask,
            )
        if required_dtype != self.weight.dtype:
            x = x.to(self.weight.dtype)

        orig_shape = x.shape

        # Avoid `self.weight / 1` when unscaled: PyTorch 2.15's remove_no_ops pass folds
        # scalar `/ 1` onto the weight placeholder and copies activation-checkpointing
        # `recompute` metadata onto it, breaking backward partitioning.
        # TODO check if still necessary on pytorch update after 2.15
        effective_weight = (
            self.weight / (2 * math.sqrt(self.block_size - 1)) if self.oft_scaled else self.weight
        )

        orth_rotate = self._cayley_batch(
            effective_weight, self.block_size, self.use_cayley_neumann, self.use_matrix_exp, self.oft_cans
        )
        orth_rotate = self.dropout(orth_rotate)

        rank = self.in_features // self.block_size if self.block_share else self.r
        batch_dims = x.shape[:-1]
        x_reshaped = x.reshape(*batch_dims, rank, self.block_size)

        # Ensure rotation matrix matches the input activation dtype
        orth_rotate = orth_rotate.to(x_reshaped.dtype)

        if self.block_share:
            orth_rotate = orth_rotate.expand(rank, -1, -1)
            x_rotated_reshaped = torch.einsum("...rk,rkc->...rc", x_reshaped, orth_rotate)
        else:
            x_rotated_reshaped = torch.einsum("...rk,rkc->...rc", x_reshaped, orth_rotate)

        x_rotated = x_rotated_reshaped.reshape(*orig_shape)

        return x_rotated.to(required_dtype)
