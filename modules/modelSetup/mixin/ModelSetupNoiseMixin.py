import collections.abc
import math
from abc import ABCMeta
from contextlib import contextmanager

from modules.util.config.TrainConfig import TrainConfig
from modules.util.enum.TimestepDistribution import TimestepDistribution

import torch
import torch.distributions
from torch import Generator, Tensor


class ModelSetupNoiseMixin(metaclass=ABCMeta):

    def __init__(self):
        super().__init__()

        self._offset_noise_psi_schedule: Tensor | None = None
        # timestep used for deterministic predictions, from 0 to 1000
        self.__deterministic_timestep = 500.0

    @contextmanager
    def deterministic_timestep(self, timestep: float) -> collections.abc.Generator[None, None, None]:
        previous_timestep = self.__deterministic_timestep
        self.__deterministic_timestep = timestep
        try:
            yield
        finally:
            self.__deterministic_timestep = previous_timestep

    def _compute_and_cache_offset_noise_psi_schedule(self, betas: Tensor) -> Tensor:
        """
        Computes the time-dependent psi_t coefficients for generalized offset noise.
        This implementation follows the paper "Generalized Diffusion Model with Adjusted Offset Noise",
        specifically Equation (34) and the logic of Algorithm 1 for the "balanced-phi_t, psi_t strategy".
        """
        if self._offset_noise_psi_schedule is not None and self._offset_noise_psi_schedule.shape[0] == betas.shape[0]:
            return self._offset_noise_psi_schedule.to(betas.device).to(torch.float64)

        betas = betas.to(torch.float64)
        T = betas.shape[0]
        alphas = 1.0 - betas
        alphas_cumprod = torch.cumprod(alphas, dim=0)

        # From paper footnote 4: "we introduce α_0 = 1 for convenience".
        alphas_cumprod_prev = torch.cat([torch.tensor([1.0], device=betas.device, dtype=betas.dtype), alphas_cumprod[:-1]])

        # --- Start of Algorithm 1 ---
        gammas = torch.zeros(T, device=betas.device, dtype=betas.dtype)

        # Step 1: Set gamma_1 = 1
        gammas[0] = 1.0

        # This sum is `Σ_{i=1 to t-1} γ_i/√¯αᵢ₋₁` which we build iteratively.
        cumulative_sum_term = gammas[0] / torch.sqrt(alphas_cumprod_prev[0])

        # Step 2-4: Loop for t = 2 to T (in code: t = 1 to T-1)
        for t in range(1, T):
            alpha_t = alphas[t]
            alpha_cumprod_tm1 = alphas_cumprod_prev[t]

            # Denominator from the paper's formula for C_t.
            c_t_denominator = alpha_t * (1 - alpha_cumprod_tm1)
            c_t = (1 - alpha_t) * torch.sqrt(alpha_cumprod_tm1) / c_t_denominator

            # Paper's recursive formula uses the full cumulative sum.
            gammas[t] = c_t * cumulative_sum_term

            # Update the sum for the next iteration.
            cumulative_sum_term += gammas[t] / torch.sqrt(alphas_cumprod_prev[t])

        # Step 5: Calculate normalization factor psi_T
        psi_T_denominator = torch.sqrt(1 - alphas_cumprod[-1])
        psi_T = cumulative_sum_term / psi_T_denominator

        # Step 6-8: Normalize gammas
        gammas_normalized = gammas / psi_T
        # --- End of Algorithm 1 ---

        # Finally, calculate the psi schedule for all timesteps t using Equation (22)
        terms = gammas_normalized / torch.sqrt(alphas_cumprod_prev)
        s_cumulative = torch.cumsum(terms, dim=0)
        psi_schedule = s_cumulative / torch.sqrt(1 - alphas_cumprod)

        self._offset_noise_psi_schedule = psi_schedule.to(betas.device)
        return self._offset_noise_psi_schedule


    def _create_noise(
            self,
            source_tensor: Tensor,
            config: TrainConfig,
            generator: Generator,
            timestep: Tensor | None = None,
            betas: Tensor | None = None,
    ) -> Tensor:
        noise = torch.randn(
            source_tensor.shape,
            generator=generator,
            device=config.train_device,
            dtype=source_tensor.dtype
        )

        if config.offset_noise_weight > 0:
            offset_noise = torch.randn(
                (source_tensor.shape[0], source_tensor.shape[1], *[1 for _ in range(source_tensor.ndim - 2)]),
                generator=generator,
                device=config.train_device,
                dtype=source_tensor.dtype
            )
            # Use the time-dependent generalized method if enabled.
            # This will only be true for Diffusion models (which uses betas)
            if config.generalized_offset_noise and timestep is not None and betas is not None:
                psi_schedule = self._compute_and_cache_offset_noise_psi_schedule(betas).to(timestep.device)
                psi_t = psi_schedule[timestep]
                psi_t = psi_t.view(psi_t.shape[0], *[1 for _ in range(source_tensor.ndim - 1)])
                # Scale by the time-dependent psi_t factor
                noise = noise + (psi_t * config.offset_noise_weight * offset_noise)
            else: # Otherwise, use the normal offset noise.
                noise = noise + (config.offset_noise_weight * offset_noise)

        if config.perturbation_noise_weight > 0:
            perturbation_noise = torch.randn(
                source_tensor.shape,
                generator=generator,
                device=config.train_device,
                dtype=source_tensor.dtype
            )
            noise = noise + (config.perturbation_noise_weight * perturbation_noise)

        return noise

    def _get_timestep_discrete(
            self,
            deterministic: bool,
            generator: Generator,
            batch_size: int,
            config: TrainConfig,
            shift: float | None = None,
    ) -> Tensor:
        timestep = self._get_timestep_continuous(
            deterministic=deterministic,
            generator=generator,
            batch_size=batch_size,
            config=config,
            shift=shift,
        )
        # Discrete timesteps are indices from 0 to 999. int() rounds down, so each index covers an interval of the same
        # size: [0, 1) is 0, and [999, 1000) is 999. The clamp only affects a timestep of exactly 1000. That is the
        # result of a validation timestep of 1000, but practically never drawn, so 999 is not more likely than others.
        return timestep.int().clamp(0, 999)

    def _get_timestep_continuous(
            self,
            deterministic: bool,
            generator: Generator,
            batch_size: int,
            config: TrainConfig,
            shift: float | None = None,
    ) -> Tensor:
        """
        Returns continuous timesteps from 0 (clean) to 1000 (noisiest).
        """
        if shift is None:
            shift = config.timestep_shift

        if deterministic:
            return torch.full(
                size=(batch_size,),
                fill_value=self.__deterministic_timestep,
                dtype=torch.float32,
                device=generator.device,
            )

        if config.timestep_distribution == TimestepDistribution.UNIFORM:
            u = torch.rand(batch_size, generator=generator, device=generator.device)
        elif config.timestep_distribution == TimestepDistribution.LOGIT_NORMAL:
            std = config.timestep_logit_normal_std
            normal = torch.normal(0.0, std, size=(batch_size,), generator=generator, device=generator.device)
            u = normal.sigmoid()
        elif config.timestep_distribution == TimestepDistribution.BETA:
            alpha = config.timestep_beta_alpha
            beta = config.timestep_beta_beta

            # B-TTDM Paper optimization (Section 3.3): inverse transform sampling when Beta=1 or Alpha=1
            # so torch.rand respects the caller's generator.
            if abs(beta - 1.0) < 1e-5:
                u = torch.rand(batch_size, generator=generator, device=generator.device).pow(1.0 / alpha)
            elif abs(alpha - 1.0) < 1e-5:
                u = 1.0 - torch.rand(batch_size, generator=generator, device=generator.device).pow(1.0 / beta)
            else:
                # PyTorch's Beta distribution does not accept a generator, so these timesteps
                # are not reproducible from the seed.
                m = torch.distributions.Beta(
                    torch.tensor(alpha, device=generator.device),
                    torch.tensor(beta, device=generator.device),
                )
                u = m.sample((batch_size,))
        elif config.timestep_distribution == TimestepDistribution.INVERTED_PARABOLA:
            # The density is 2 - curvature * z^2, with z = timestep - 0.5 on a scale from 0 to 1, cut off where it
            # would be negative. Same as for the other distributions, a uniform random number is converted by the
            # inverse of the cumulative distribution:
            #
            # - With r = sqrt(2 / curvature), the density is proportional to 1 - (z / r)^2. It is 0 at z = +-r.
            # - Its integral from the center to z is z - z^3 / (3 * r^2).
            # - Substituting z = 2 * r * sin(a) simplifies that to 2 / 3 * r * sin(3 * a),
            #   because sin(3 * a) = 3 * sin(a) - 4 * sin(a)^3. This can be inverted using asin.
            # - z_max is the end of the distribution: either the end of the timestep range, or r.
            # - sin_max is sin(3 * a) at z_max. A uniform sin(3 * a) from -sin_max to sin_max results in the parabola.
            curvature = config.timestep_parabola_curvature
            u = torch.rand(batch_size, generator=generator, device=generator.device)
            if curvature != 0:  # 0 is a uniform distribution
                r = math.sqrt(2.0 / curvature)
                z_max = min(0.5, r)
                sin_max = 1.5 * (z_max / r) - 0.5 * (z_max / r) ** 3
                u = 0.5 + 2.0 * r * torch.sin(torch.asin(sin_max * (2.0 * u - 1.0)) / 3.0)
        else:
            raise NotImplementedError(f"Timestep distribution {config.timestep_distribution} not implemented")

        u = u.clamp(0.0, 1.0)
        min_strength = float(config.min_noising_strength)
        max_strength = float(config.max_noising_strength)
        strength = (min_strength + (max_strength - min_strength) * u).clamp(0.0, 1.0)

        strength = (shift * strength) / ((shift - 1.0) * strength + 1.0)
        return strength.clamp(0.0, 1.0).to(dtype=torch.float32) * 1000
