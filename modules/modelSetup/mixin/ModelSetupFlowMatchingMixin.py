from abc import ABCMeta

from torch import Tensor


class ModelSetupFlowMatchingMixin(metaclass=ABCMeta):

    def __init__(self):
        super().__init__()

    def _add_noise_continuous(
            self,
            scaled_latent_image: Tensor,
            latent_noise: Tensor,
            timestep: Tensor,
    ) -> Tensor:
        orig_dtype = scaled_latent_image.dtype
        # for flow matching models, sigma = timestep / 1000
        sigma = timestep / 1000
        sigma_view = sigma.view(-1, *[1] * (scaled_latent_image.dim() - 1))

        scaled_noisy_latent_image = latent_noise.to(dtype=sigma.dtype) * sigma_view \
                                    + scaled_latent_image.to(dtype=sigma.dtype) * (1.0 - sigma_view)

        return scaled_noisy_latent_image.to(dtype=orig_dtype)

    def _predicted_scaled_latent_image(
            self,
            scaled_noisy_latent_image: Tensor,
            predicted_flow: Tensor,  # noise - image. models that predict the opposite direction have to pass -predicted_flow
            timestep: Tensor,
    ) -> Tensor:
        # for flow matching models, sigma = timestep / 1000
        sigma = timestep / 1000
        sigma_view = sigma.view(-1, *[1] * (predicted_flow.dim() - 1))

        return scaled_noisy_latent_image - predicted_flow * sigma_view
