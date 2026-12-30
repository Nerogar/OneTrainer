import math
from contextlib import nullcontext
from random import Random

from modules.model.BaseModel import BaseModel
from modules.model.moss.pipeline_moss_image import (
    MOSSImagePipeline,
    MOSSImageScheduler,
    MOSSImageTransformer,
)
from modules.module.LoRAModule import LoRAModuleWrapper
from modules.util.enum.ModelType import ModelType

import torch
import torch.nn.functional as F
from torch import Tensor

from diffusers import AutoencoderKLFlux2, DiffusionPipeline
from transformers import Qwen2Tokenizer, Qwen3_5Model

# Maximum number of tokens for a chat-templated prompt (template overhead + user content).
PROMPT_MAX_LENGTH = 4096


def format_moss_prompt(tokenizer: Qwen2Tokenizer, prompt: str) -> str:
    """Render a caption through the MOSS chat template (matches the official pipeline's encode_prompt)."""
    return tokenizer.apply_chat_template(
        [{'role': 'user', 'content': prompt}],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=True,
    )


class MossModel(BaseModel):
    supports_caption_dropout = True

    # base model data
    tokenizer: Qwen2Tokenizer | None
    noise_scheduler: MOSSImageScheduler | None
    text_encoder: Qwen3_5Model | None
    vae: AutoencoderKLFlux2 | None
    transformer: MOSSImageTransformer | None

    # autocast context
    text_encoder_autocast_context: torch.autocast | nullcontext

    # persistent lora training data
    transformer_lora: LoRAModuleWrapper | None
    lora_state_dict: dict | None

    def __init__(
            self,
            model_type: ModelType,
    ):
        super().__init__(
            model_type=model_type,
        )

        self.tokenizer = None
        self.noise_scheduler = None
        self.text_encoder = None
        self.vae = None
        self.transformer = None

        self.text_encoder_autocast_context = nullcontext()

        self.transformer_lora = None
        self.lora_state_dict = None

    def fusion_groups(self) -> list | None:
        # MOSS fuses the DiT block q/k/v into one qkv Linear per layer; everything else in the
        # transformer -- text_embedder, time_embedding, shared_block_modulation, proj.o, ffn_up_gate,
        # ffn_down, final layers -- already matches the native checkpoint's naming.
        return [
            ("layers.{i}.proj", ["q", "k", "v"], "qkv", "qkv"),
        ]

    def diffusers_to_original(self) -> list | None:
        # MOSS's native (ComfyUI/original) checkpoint is identical to diffusers except for the q/k/v
        # fusion handled by the checkpoint pre-stage (fusion_groups above, proj.q/k/v -> proj.qkv).
        # After that fusion, every name already matches the native layout, so a single catch-all
        # identity pattern covers the body.
        return [
            ("{path}", "{path}"),
        ]

    def create_pipeline(self) -> DiffusionPipeline:
        return MOSSImagePipeline(
            transformer=self.transformer,
            scheduler=self.noise_scheduler,
            vae=self.vae,
            text_encoder=self.text_encoder,
            tokenizer=self.tokenizer,
        )

    def encode_text(
            self,
            train_device: torch.device,
            batch_size: int = 1,
            rand: Random | None = None,
            text: str | list[str] = None,
            tokens: Tensor = None,
            tokens_mask: Tensor = None,
            text_encoder_dropout_probability: float | None = None,
            text_encoder_output: Tensor = None,
    ) -> tuple[Tensor, Tensor]:
        if tokens is None and text is not None:
            if isinstance(text, str):
                text = [text]

            # the encoder is causal, so real-token hidden states are identical with or
            # without padding -- pad only to the batch max ('longest') instead of
            # PROMPT_MAX_LENGTH to avoid encoding ~4000 pad tokens per caption.
            tokens_out = self.tokenizer(
                [format_moss_prompt(self.tokenizer, t) for t in text],
                truncation=True,
                padding='longest',
                max_length=PROMPT_MAX_LENGTH,
                return_tensors='pt',
            )
            tokens = tokens_out.input_ids.to(self.text_encoder.device)
            tokens_mask = tokens_out.attention_mask.to(self.text_encoder.device)

        text_encoder_dropout_mask, tokens, tokens_mask = self._prepare_caption_dropout(
            "text_encoder", text_encoder_dropout_probability, rand, text_encoder_output,
            tokens, tokens_mask,
        )

        if text_encoder_output is not None:
            text_encoder_output = text_encoder_output.to(device=train_device)
        if tokens_mask is not None:
            tokens_mask = tokens_mask.to(device=train_device)

        if text_encoder_output is None:
            with self.text_encoder_autocast_context:
                outputs = self.text_encoder(
                    tokens,
                    attention_mask=tokens_mask,
                    output_hidden_states=True,
                )
                # single last hidden state → (B, T, H)
                text_encoder_output = outputs.hidden_states[-1]

        # only the encoder output is swapped (not the attention mask, which is derived
        # from the real captions' lengths)
        text_encoder_output = self._apply_caption_dropout(
            "text_encoder", text_encoder_dropout_mask, text_encoder_output,
        )[0]

        # real tokens are a contiguous prefix (padding sits at the end), so gather the
        # unmasked tokens per sample, then re-pad the batch
        seq_lengths = tokens_mask.sum(dim=1)
        pruned_hidden_states = [text_encoder_output[i][tokens_mask[i].bool()] for i in range(text_encoder_output.shape[0])]

        text_encoder_output = torch.nn.utils.rnn.pad_sequence(pruned_hidden_states, batch_first=True)
        max_seq_length = text_encoder_output.shape[1]

        # pad to a multiple of 16 to keep cuDNN's fused-attention shape cache hot across steps
        if max_seq_length % 16 != 0 and (seq_lengths != seq_lengths[0]).any():
            padded_length = max_seq_length + (16 - max_seq_length % 16)
            text_encoder_output = F.pad(text_encoder_output, (0, 0, 0, padded_length - max_seq_length))
            max_seq_length = padded_length

        bool_attention_mask = torch.arange(max_seq_length, device=train_device).unsqueeze(0) < seq_lengths.unsqueeze(1)

        return (text_encoder_output, bool_attention_mask)

    def _apply_caption_dropout(self, encoder: str, mask: Tensor | None, *outputs):
        if self._recording_unconditional:
            from modules.model.util.ModelCaptionDropoutMixin import _map_tensors
            self._unconditional_outputs[encoder] = _map_tensors(outputs, lambda t: t.detach().cpu())
            return outputs
        if mask is None:
            return outputs
        # MOSS pads to the batch max instead of a fixed length, so the cached empty
        # output rarely matches the batch's sequence length - align it (padding
        # positions are masked out by the attention mask, so the fill values don't matter)
        return tuple(
            self._pad_unconditional(value, empty, mask)
            for value, empty in zip(outputs, self._unconditional_outputs[encoder], strict=True)
        )

    @staticmethod
    def _pad_unconditional(value: Tensor, unconditional: Tensor, mask: Tensor) -> Tensor:
        unconditional = unconditional[..., :value.shape[-2], :]
        if unconditional.shape[-2] < value.shape[-2]:
            unconditional = F.pad(unconditional, (0, 0, 0, value.shape[-2] - unconditional.shape[-2]))
        unconditional = unconditional.to(device=value.device, dtype=value.dtype)
        return torch.where(mask.to(value.device).view(-1, 1, 1), unconditional, value)

    def scale_latents(self, latents: Tensor) -> Tensor:
        # the FLUX.2 VAE emits 32-channel latents at 1/8 image scale, but the transformer
        # consumes a 2x2-packed 128-channel latent at 1/16 scale, normalized with the VAE's
        # batch-norm running statistics (its bn has 128 channels - one per packed channel).
        # Pack the 2x2 spatial blocks into 4x channels, then normalize in packed space.
        b, c, h, w = latents.shape
        packed = latents.view(b, c, h // 2, 2, w // 2, 2).permute(0, 1, 3, 5, 2, 4).reshape(b, c * 4, h // 2, w // 2)
        bn = self.vae.bn
        eps = self.vae.config.batch_norm_eps
        mean = bn.running_mean.to(device=packed.device, dtype=packed.dtype).view(1, -1, 1, 1)
        std = (bn.running_var + eps).sqrt().to(device=packed.device, dtype=packed.dtype).view(1, -1, 1, 1)
        return (packed - mean) / std

    def unscale_latents(self, latents: Tensor) -> Tensor:
        # reverse of scale_latents: denormalize in packed 128-channel space, then unpack
        # the 2x2 blocks back to 32 channels at 2x spatial resolution for the VAE decoder.
        b, c, h, w = latents.shape
        bn = self.vae.bn
        eps = self.vae.config.batch_norm_eps
        mean = bn.running_mean.to(device=latents.device, dtype=latents.dtype).view(1, -1, 1, 1)
        std = (bn.running_var + eps).sqrt().to(device=latents.device, dtype=latents.dtype).view(1, -1, 1, 1)
        denormed = latents * std + mean
        return denormed.view(b, c // 4, 2, 2, h, w).permute(0, 1, 4, 2, 5, 3).reshape(b, c // 4, 2 * h, 2 * w)

    def calculate_timestep_shift(self, latent_width: int, latent_height: int):
        base_seq_len = self.noise_scheduler.config.base_image_seq_len
        max_seq_len = self.noise_scheduler.config.max_image_seq_len
        base_shift = self.noise_scheduler.config.base_shift
        max_shift = self.noise_scheduler.config.max_shift

        # the MOSS transformer consumes the VAE latents at full spatial resolution
        # (VAE scale factor 16, 128 channels), so the image sequence length is the
        # latent grid size as-is.
        image_seq_len = latent_width * latent_height
        m = (max_shift - base_shift) / (max_seq_len - base_seq_len)
        b = base_shift - m * base_seq_len
        mu = image_seq_len * m + b
        return math.exp(mu)
