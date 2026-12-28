import copy
import inspect
from collections.abc import Callable

from modules.model.MossModel import MossModel
from modules.modelSampler.BaseModelSampler import BaseModelSampler, ModelSamplerOutput
from modules.util import factory
from modules.util.config.SampleConfig import SampleConfig, parse_override_shift
from modules.util.enum.AudioFormat import AudioFormat
from modules.util.enum.FileType import FileType
from modules.util.enum.ImageFormat import ImageFormat
from modules.util.enum.ModelType import ModelType
from modules.util.enum.NoiseScheduler import NoiseScheduler
from modules.util.enum.VideoFormat import VideoFormat

import torch

from tqdm import tqdm


@factory.register(BaseModelSampler, ModelType.MOSS)
class MossSampler(BaseModelSampler):
    def __init__(
            self,
            train_device: torch.device,
            temp_device: torch.device,
            model: MossModel,
            model_type: ModelType,
    ):
        super().__init__(train_device, temp_device)

        self.model = model
        self.model_type = model_type
        self.pipeline = model.create_pipeline()

    @torch.no_grad()
    def __sample_base(
            self,
            prompt: str,
            negative_prompt: str,
            height: int,
            width: int,
            seed: int,
            random_seed: bool,
            diffusion_steps: int,
            cfg_scale: float,
            noise_scheduler: NoiseScheduler,
            override_shift: float | None = None,
            on_update_progress: Callable[[int, int], None] = lambda _, __: None,
    ) -> ModelSamplerOutput:
        with self.model.autocast_context:
            generator = torch.Generator(device=self.train_device)
            if random_seed:
                generator.seed()
            else:
                generator.manual_seed(seed)

            noise_scheduler = copy.deepcopy(self.model.noise_scheduler)
            # MOSSImageScheduler derives its sigma grid from config.shift; rebuild it
            # with the per-sample override instead of mutating the model scheduler
            shift = parse_override_shift(override_shift)
            if shift is not None:
                noise_scheduler = type(noise_scheduler).from_config(noise_scheduler.config, shift=shift)
            image_processor = self.pipeline.image_processor

            transformer = self.pipeline.transformer
            vae = self.pipeline.vae
            vae_scale_factor = 16
            num_latent_channels = 128

            # prepare prompt
            self.model.materialize_only("text_encoder")

            batch_size = 2 if cfg_scale > 1.0 else 1
            texts = [prompt, negative_prompt] if cfg_scale > 1.0 else [prompt]
            combined_prompt_embedding, text_attention_mask = self.model.encode_text(
                text=texts,
                batch_size=batch_size,
                train_device=self.train_device,
            )

            # prepare latent image: the MOSS transformer consumes the 2x2-packed VAE latents
            # at 1/16 image scale, 128 channels, 4D
            latent_image = torch.randn(
                size=(1, num_latent_channels, height // vae_scale_factor, width // vae_scale_factor),
                generator=generator,
                device=self.train_device,
                dtype=torch.float32,
            )

            # the MOSS scheduler bakes its shift into the config and snaps to the training grid
            noise_scheduler.set_timesteps(diffusion_steps, device=self.train_device)
            timesteps = noise_scheduler.timesteps

            # denoising loop
            extra_step_kwargs = {}
            if "generator" in set(inspect.signature(noise_scheduler.step).parameters.keys()):
                extra_step_kwargs["generator"] = generator

            self.model.materialize_only("transformer")
            # the reference pipeline skips DiT block 22 in the negative branch only,
            # which needs separate forwards (skip_layers applies to a whole call);
            # the transformer loops over samples internally, so this costs nothing
            positive_embedding, negative_embedding = combined_prompt_embedding.chunk(2) if cfg_scale > 1.0 else (combined_prompt_embedding, None)
            positive_mask, negative_mask = text_attention_mask.chunk(2) if cfg_scale > 1.0 else (text_attention_mask, None)

            def _predict(encoder_hidden_states, encoder_attention_mask, skip_layers=None):
                return transformer(
                    hidden_states=latent_image.to(dtype=self.model.train_dtype.torch_dtype()),
                    encoder_hidden_states=encoder_hidden_states.to(dtype=self.model.train_dtype.torch_dtype()),
                    timestep=timestep,
                    encoder_attention_mask=encoder_attention_mask,
                    return_dict=False,
                    skip_layers=skip_layers,
                )[0].float()

            for i, timestep in enumerate(tqdm(timesteps, desc="sampling")):
                noise_pred = _predict(positive_embedding, positive_mask)

                if cfg_scale > 1.0:
                    # CFG against the weakened unconditional prediction, as the reference does
                    noise_pred_negative = _predict(negative_embedding, negative_mask, skip_layers=(22,))
                    noise_pred = noise_pred_negative + cfg_scale * (noise_pred - noise_pred_negative)

                latent_image = noise_scheduler.step(noise_pred, timestep, latent_image, return_dict=False, **extra_step_kwargs)[0]

                on_update_progress(i + 1, len(timesteps))

            self.model.materialize_only("vae")

            # decode: unscale_latents denormalizes with the VAE's batch-norm statistics and
            # unpacks the 128-channel latents into 32 channels at 2x spatial resolution
            latents = self.model.unscale_latents(latent_image).to(dtype=vae.dtype)
            image = vae.decode(latents, return_dict=False)[0].clamp(-1, 1)

            do_denormalize = [True] * image.shape[0]
            image = image_processor.postprocess(image, output_type='pil', do_denormalize=do_denormalize)

            return ModelSamplerOutput(
                file_type=FileType.IMAGE,
                data=image[0],
            )

    def sample(
            self,
            sample_config: SampleConfig,
            destination: str,
            image_format: ImageFormat | None = None,
            video_format: VideoFormat | None = None,
            audio_format: AudioFormat | None = None,
            on_sample: Callable[[ModelSamplerOutput], None] = lambda _: None,
            on_update_progress: Callable[[int, int], None] = lambda _, __: None,
    ):
        sampler_output = self.__sample_base(
            prompt=sample_config.prompt,
            negative_prompt=sample_config.negative_prompt,
            height=self.quantize_resolution(sample_config.height, 16),
            width=self.quantize_resolution(sample_config.width, 16),
            seed=sample_config.seed,
            random_seed=sample_config.random_seed,
            diffusion_steps=sample_config.diffusion_steps,
            cfg_scale=sample_config.cfg_scale,
            noise_scheduler=sample_config.noise_scheduler,
            override_shift=sample_config.override_shift,
            on_update_progress=on_update_progress,
        )

        self.save_sampler_output(
            sampler_output, destination,
            image_format, video_format, audio_format,
        )

        on_sample(sampler_output)
