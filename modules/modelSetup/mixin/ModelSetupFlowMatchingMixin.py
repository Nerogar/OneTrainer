from abc import ABCMeta

import torch
from torch import Tensor


class ModelSetupFlowMatchingMixin(metaclass=ABCMeta):

    def __init__(self):
        super().__init__()

    def _add_noise_continuous(
            self,
            scaled_latent_image: Tensor,
            latent_noise: Tensor,
            sigma: Tensor,
    ) -> tuple[Tensor, Tensor]:
        orig_dtype = scaled_latent_image.dtype

        sigmas = sigma.to(device=scaled_latent_image.device, dtype=torch.float32)
        while sigmas.dim() < scaled_latent_image.dim():
            sigmas = sigmas.unsqueeze(-1)
        one_minus_sigmas = 1.0 - sigmas

        scaled_noisy_latent_image = (
            latent_noise.to(dtype=sigmas.dtype) * sigmas
            + scaled_latent_image.to(dtype=sigmas.dtype) * one_minus_sigmas
        )

        return scaled_noisy_latent_image.to(dtype=orig_dtype), sigmas
