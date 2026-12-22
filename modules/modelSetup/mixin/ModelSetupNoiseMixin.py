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

        self.__weights = None
        self.__weights_key = None
        self._offset_noise_psi_schedule: Tensor | None = None
        # timestep used for deterministic predictions, as a fraction of the timestep range
        self.__deterministic_timestep = 0.5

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

    @staticmethod
    def _apply_ciop(
            noisy_latent: Tensor,
            target: Tensor,
            config: TrainConfig,
            generator: Generator,
    ) -> tuple[Tensor, Tensor]:
        """
        Applies Coordinated Input-Output Perturbation (CIOP) as per Equation (6), Theorem 1,
        and Algorithm 1 of "Bidirectional Noise Injection: Enhancing Diffusion Models via
        Coordinated Input-Output Perturbation".

        Independently for each sample in the batch with probability `config.ciop_p`, injects
        independent zero-mean Gaussian noise N(0, ciop_noise_weight^2 * I) into both the
        noisy latent input and the prediction target. `config.ciop_noise_weight` is the
        standard deviation (delta_inj), not the variance (delta_inj^2).
        """
        ciop_noise_weight = config.ciop_noise_weight
        if ciop_noise_weight > 0 and config.ciop_p > 0:
            batch_size = noisy_latent.shape[0]
            prob_threshold = torch.rand((batch_size,), generator=generator, device=noisy_latent.device)
            apply_mask = prob_threshold < config.ciop_p

            in_mask = apply_mask.view((batch_size,) + (1,) * (noisy_latent.ndim - 1))
            out_mask = apply_mask.view((batch_size,) + (1,) * (target.ndim - 1))

            eps_in = torch.randn(
                noisy_latent.shape,
                generator=generator,
                device=noisy_latent.device,
                dtype=noisy_latent.dtype,
            ) * (ciop_noise_weight * in_mask.to(dtype=noisy_latent.dtype))

            eps_out = torch.randn(
                target.shape,
                generator=generator,
                device=target.device,
                dtype=target.dtype,
            ) * (ciop_noise_weight * out_mask.to(dtype=target.dtype))

            noisy_latent = noisy_latent + eps_in
            target = target + eps_out

        return noisy_latent, target

    def _get_timestep_discrete(
            self,
            num_train_timesteps: int,
            deterministic: bool,
            generator: Generator,
            batch_size: int,
            config: TrainConfig,
            shift: float | None = None,
    ) -> Tensor:
        if deterministic:
            # -1 is for zero-based indexing
            value = max(0, min(num_train_timesteps - 1, round(num_train_timesteps * self.__deterministic_timestep) - 1))
            return torch.full(
                size=(batch_size,),
                fill_value=value,
                dtype=torch.long,
                device=generator.device,
            )

        continuous = self._get_timestep_continuous(
            deterministic=False,
            generator=generator,
            batch_size=batch_size,
            config=config,
            shift=shift,
        )
        return (continuous * num_train_timesteps).clamp(0, num_train_timesteps - 1).int()

    def _get_timestep_continuous(
            self,
            deterministic: bool,
            generator: Generator,
            batch_size: int,
            config: TrainConfig,
            shift: float | None = None,
    ) -> Tensor:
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
            bias = config.noising_bias
            scale = config.noising_weight + 1.0
            normal = torch.normal(bias, scale, size=(batch_size,), generator=generator, device=generator.device)
            u = normal.sigmoid()
        elif config.timestep_distribution == TimestepDistribution.HEAVY_TAIL:
            scale = config.noising_weight
            u = torch.rand(size=(batch_size,), generator=generator, device=generator.device)
            u = 1.0 - u - scale * (torch.cos(math.pi / 2.0 * u) ** 2.0 - 1.0 + u)
        elif config.timestep_distribution == TimestepDistribution.BETA:
            # B-TTDM Configuration: Noising Weight -> Alpha, Noising Bias -> Beta
            alpha = max(1e-4, config.noising_weight)
            beta = max(1e-4, config.noising_bias)

            # B-TTDM Paper optimization (Section 3.3): inverse transform sampling when Beta=1 or Alpha=1
            # so torch.rand respects the caller's generator.
            if abs(beta - 1.0) < 1e-5:
                u = torch.rand(batch_size, generator=generator, device=generator.device).pow(1.0 / alpha)
            elif abs(alpha - 1.0) < 1e-5:
                u = 1.0 - torch.rand(batch_size, generator=generator, device=generator.device).pow(1.0 / beta)
            else:
                m = torch.distributions.Beta(
                    torch.tensor(alpha, device=generator.device),
                    torch.tensor(beta, device=generator.device),
                )
                u = m.sample((batch_size,))
        elif config.timestep_distribution == TimestepDistribution.COS_MAP:
            u = torch.rand(batch_size, generator=generator, device=generator.device)
            u = 0.5 * (1.0 + torch.tan(math.pi * 0.5 * (u - 0.5)))
        elif config.timestep_distribution in (
            TimestepDistribution.SIGMOID,
            TimestepDistribution.INVERTED_PARABOLA,
        ):
            grid_size = 4096
            cache_key = (config.timestep_distribution, config.noising_weight, config.noising_bias, generator.device)
            if self.__weights is None or self.__weights_key != cache_key:
                x = torch.linspace(0.5 / grid_size, 1.0 - 0.5 / grid_size, grid_size, device=generator.device)
                bias = config.noising_bias + 0.5
                weight = config.noising_weight
                if config.timestep_distribution == TimestepDistribution.SIGMOID:
                    weights = 1.0 / (1.0 + torch.exp(-weight * (x - bias)))
                else:
                    weights = torch.clamp(-weight * ((x - bias) ** 2) + 2.0, min=0.0)
                self.__weights = weights
                self.__weights_key = cache_key

            samples = torch.multinomial(self.__weights, num_samples=batch_size, replacement=True, generator=generator)
            jitter = torch.rand(batch_size, generator=generator, device=generator.device)
            u = (samples.to(dtype=torch.float32) + jitter) / grid_size
        else:
            raise NotImplementedError(f"Timestep distribution {config.timestep_distribution} not implemented")

        u = u.clamp(0.0, 1.0)
        min_strength = float(config.min_noising_strength)
        max_strength = float(config.max_noising_strength)
        timestep = (min_strength + (max_strength - min_strength) * u).clamp(0.0, 1.0)

        timestep = (shift * timestep) / ((shift - 1.0) * timestep + 1.0)
        return timestep.clamp(0.0, 1.0).to(dtype=torch.float32)
