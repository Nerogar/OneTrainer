import math
from contextlib import nullcontext
from random import Random

from modules.model.BaseModel import BaseModel
from modules.module.LoRAModule import LoRAModuleWrapper
from modules.util.enum.DataType import DataType
from modules.util.enum.ModelFormat import ModelFormat
from modules.util.enum.ModelType import ModelType

import torch
from torch import Tensor

from diffusers import (
    AutoencoderKLQwenImage21,
    DiffusionPipeline,
    FlowMatchEulerDiscreteScheduler,
    QwenImage21Pipeline,
    QwenImage21Transformer2DModel,
)
from transformers import Qwen3VLForConditionalGeneration, Qwen3VLProcessor

SYSTEM_PROMPT = "Comprehend and analyze the provided prompt."
DEFAULT_PROMPT_TEMPLATE_T2I = f"<|im_start|>system\n{SYSTEM_PROMPT}<|im_end|>\n<|im_start|>user\n{{}}<|im_end|>\n<|im_start|>assistant\n"
DEFAULT_PROMPT_TEMPLATE_I2I = f"<|im_start|>system\n{SYSTEM_PROMPT}<|im_end|>\n<|im_start|>user\n<image1><|vision_start|><|image_pad|><|vision_end|>{{}}<|im_end|>\n<|im_start|>assistant\n"
DEFAULT_PROMPT_TEMPLATE_CROP_START = 14
PROMPT_MAX_LENGTH = 512


class Qwen21Model(BaseModel):
    # base model data
    processor: Qwen3VLProcessor | None
    noise_scheduler: FlowMatchEulerDiscreteScheduler | None
    text_encoder: Qwen3VLForConditionalGeneration | None
    vae: AutoencoderKLQwenImage21 | None
    transformer: QwenImage21Transformer2DModel | None

    # autocast context
    text_encoder_autocast_context: torch.autocast | nullcontext

    text_encoder_train_dtype: DataType

    # persistent lora training data
    text_encoder_lora: LoRAModuleWrapper | None
    transformer_lora: LoRAModuleWrapper | None
    lora_state_dict: dict | None

    # cached data
    img_token_id: int | None

    def __init__(
            self,
            model_type: ModelType,
    ):
        super().__init__(
            model_type=model_type,
        )

        self.processor = None
        self.noise_scheduler = None
        self.text_encoder = None
        self.vae = None
        self.transformer = None

        self.text_encoder_autocast_context = nullcontext()

        self.text_encoder_train_dtype = DataType.FLOAT_32

        self.text_encoder_lora = None
        self.transformer_lora = None
        self.lora_state_dict = None

        self.img_token_id = None

    def fusion_groups(self) -> list | None:
        # Qwen Image 2.1 joins two linear layers in the img_mlp into a single block.
        return [
            ("transformer_blocks.{i}", ["img_mlp.gate_layer", "img_mlp.proj"], "img_mlp.gate_up", "img_mlp.gate_up"),
        ]

    def lora_text_encoders(self) -> list[tuple[torch.nn.Module | None, dict[ModelFormat, str]]]:
        # Single Qwen2.5-VL TE (Comfy's QwenImageTEModel is a single qwen25_7b).
        return [
            (self.text_encoder, {
                ModelFormat.DIFFUSERS_LORA: "text_encoder",
                ModelFormat.KOHYA_LORA: "lora_te",
                ModelFormat.COMFY_LORA: "text_encoders.qwen25_7b.transformer",
            }),
        ]

    def create_pipeline(self) -> DiffusionPipeline:
        return QwenImage21Pipeline(
            transformer=self.transformer,
            scheduler=self.noise_scheduler,
            vae=self.vae,
            text_encoder=self.text_encoder,
            processor=self.processor,
        )

    def encode_text(
            self,
            train_device: torch.device,
            batch_size: int = 1,
            rand: Random | None = None,
            text: str | list[str] = None,
            tokens: Tensor = None,
            tokens_mask: Tensor = None,
            image_pad_mask: Tensor = None,
            text_encoder_layer_skip: int = 0,
            text_encoder_dropout_probability: float | None = None,
            text_encoder_output: Tensor = None,
    ) -> tuple[Tensor, Tensor, Tensor]:
        if self.img_token_id is None:
            self.img_token_id = self.processor.tokenizer.encode("<|image_pad|>")[0]

        if tokens is None and text is not None:
            if isinstance(text, str):
                text = [text]

            text = [DEFAULT_PROMPT_TEMPLATE_T2I.format(t) for t in text]
            tokenizer_output = self.processor(
                text=text,
                max_length=PROMPT_MAX_LENGTH + DEFAULT_PROMPT_TEMPLATE_CROP_START,
                padding=True,
                padding_side="left",
                return_tensors="pt"
            )
            tokens = tokenizer_output.input_ids.to(train_device)
            tokens_mask = tokenizer_output.attention_mask.to(train_device)
            mm_token_type_ids = tokenizer_output.mm_token_type_ids.to(train_device)

        if text_encoder_output is None:
            with self.text_encoder_autocast_context:
                # TODO: method copied from diffusers, QwenImage21Pipeline._get_qwen_prompt_embeds
                text_model = getattr(self.text_encoder.model, "language_model", self.text_encoder.model)
                handle = text_model.norm.register_forward_hook(lambda module, args, output: args[0])
                try:
                    text_encoder_output = self.text_encoder(
                        input_ids=tokens,
                        attention_mask=tokens_mask,
                        output_hidden_states=True,
                        mm_token_type_ids=mm_token_type_ids,
                    )
                finally:
                    handle.remove()

                text_encoder_output = text_encoder_output.hidden_states[-1]

                tokens_mask = tokens_mask[:, DEFAULT_PROMPT_TEMPLATE_CROP_START:]
                text_encoder_output = text_encoder_output[:, DEFAULT_PROMPT_TEMPLATE_CROP_START:]

        if image_pad_mask is None:
            image_pad_mask = tokens == self.img_token_id
            image_pad_mask = image_pad_mask[:, DEFAULT_PROMPT_TEMPLATE_CROP_START:]

        if text_encoder_dropout_probability is not None and text_encoder_dropout_probability > 0.0:
            raise NotImplementedError  # https://github.com/Nerogar/OneTrainer/issues/957

        # prune tokens that are masked in all batch samples:
        # this is good for efficiency, but also FIXME currently required by the diffusers pipeline:
        # https://github.com/huggingface/diffusers/issues/12344
        seq_lengths = tokens_mask.sum(dim=1)
        max_seq_length = seq_lengths.max().item()

        # pad to 16 because attention processors and/or torch.compile can have issues with uneven sequence lengths, but only pad if an attention mask has to be used anyway:
        # TODO the second condition could trigger https://github.com/pytorch/pytorch/issues/165506 again, but try like this because no attention mask
        # is preferable: https://github.com/Nerogar/OneTrainer/pull/1109
        if max_seq_length % 16 > 0 and (seq_lengths != max_seq_length).any():
            max_seq_length += (16 - max_seq_length % 16)

        text_encoder_output = text_encoder_output[:, :max_seq_length, :]
        bool_attention_mask = tokens_mask[:, :max_seq_length].bool()
        image_pad_mask = image_pad_mask[:, :max_seq_length]

        return (text_encoder_output, bool_attention_mask, image_pad_mask)

    @staticmethod
    def pack_latents(latents: Tensor) -> Tensor:
        batch_size, channels, frames, height, width = latents.shape
        assert frames == 1

        # 2.1 consumes latents unpatched, so packing is a plain spatial flatten.
        return latents.view(batch_size, channels, height * width).transpose(1, 2)

    @staticmethod
    def unpack_latents(latents, height: int, width: int) -> Tensor:
        batch_size, _, channels = latents.shape

        return latents.transpose(1, 2).reshape(batch_size, channels, 1, height, width)

    def scale_latents(self, latents: Tensor) -> Tensor:
        latents_mean = torch.tensor(self.vae.config.latents_mean, device=latents.device, dtype=latents.dtype).view(1, self.vae.config.z_dim, 1, 1, 1)
        latents_std = 1.0 / torch.tensor(self.vae.config.latents_std, device=latents.device, dtype=latents.dtype).view(1, self.vae.config.z_dim, 1, 1, 1)
        return (latents - latents_mean) * latents_std

    def unscale_latents(self, latents: Tensor) -> Tensor:
        latents_mean = torch.tensor(self.vae.config.latents_mean, device=latents.device, dtype=latents.dtype).view(1, self.vae.config.z_dim, 1, 1, 1)
        latents_std = 1.0 / torch.tensor(self.vae.config.latents_std, device=latents.device, dtype=latents.dtype).view(1, self.vae.config.z_dim, 1, 1, 1)
        return latents / latents_std + latents_mean

    def calculate_timestep_shift(self, latent_width: int, latent_height: int):
        base_seq_len = self.noise_scheduler.config.base_image_seq_len
        max_seq_len = self.noise_scheduler.config.max_image_seq_len
        base_shift = self.noise_scheduler.config.base_shift
        max_shift = self.noise_scheduler.config.max_shift
        patch_size = 1

        image_seq_len = (latent_width // patch_size) * (latent_height // patch_size)
        m = (max_shift - base_shift) / (max_seq_len - base_seq_len)
        b = base_shift - m * base_seq_len
        mu = image_seq_len * m + b
        return math.exp(mu)
