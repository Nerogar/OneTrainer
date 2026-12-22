import json
import math
import os
import re
import uuid
from copy import deepcopy
from pathlib import Path
from typing import Any

from modules.util.config.BaseConfig import BaseConfig
from modules.util.config.CloudConfig import CloudConfig
from modules.util.config.ConceptConfig import ConceptConfig
from modules.util.config.SampleConfig import SampleConfig
from modules.util.config.SecretsConfig import SecretsConfig
from modules.util.enum.AttentionMechanism import AttentionMechanism
from modules.util.enum.AudioFormat import AudioFormat
from modules.util.enum.ConfigPart import ConfigPart
from modules.util.enum.DataType import DataType
from modules.util.enum.EMAMode import EMAMode
from modules.util.enum.GradientReducePrecision import GradientReducePrecision
from modules.util.enum.ImageFormat import ImageFormat
from modules.util.enum.LearningRateScaler import LearningRateScaler
from modules.util.enum.LearningRateScheduler import LearningRateScheduler
from modules.util.enum.LossScaler import LossScaler
from modules.util.enum.LossWeight import LossWeight
from modules.util.enum.ModelFormat import ModelFormat
from modules.util.enum.ModelType import ModelType, PeftType
from modules.util.enum.Optimizer import Optimizer
from modules.util.enum.RunNameMode import RunNameMode
from modules.util.enum.TensorboardMode import TensorboardMode
from modules.util.enum.TimestepDistribution import TimestepDistribution
from modules.util.enum.TimeUnit import TimeUnit
from modules.util.enum.TrainingMethod import TrainingMethod
from modules.util.enum.VideoFormat import VideoFormat
from modules.util.ModelNames import EmbeddingName, ModelNames
from modules.util.ModelWeightDtypes import ModelWeightDtypes
from modules.util.time_util import get_string_timestamp
from modules.util.torch_util import default_device

import friendlywords


class RemovedOptimizerError(ValueError):
    pass


def parse_validation_timesteps(value: str) -> list[int]:
    try:
        timesteps = [int(part.strip()) for part in value.split(',')]
    except ValueError as e:
        raise ValueError("Enter comma-separated whole numbers between 0 and 1000 (for example, 100,500,900)") from e
    if any(timestep < 0 or timestep > 1000 for timestep in timesteps):
        raise ValueError("Validation timesteps must be between 0 and 1000")
    return list(dict.fromkeys(timesteps))


TIMESTAMP_SUFFIX_RE = re.compile(r"(\d{4}-\d{2}-\d{2}_\d{2}-\d{2}-\d{2})$")


def generate_run_name(training_method, run_name_mode: RunNameMode = RunNameMode.DEFAULT) -> str:
    mode = str(run_name_mode)

    if mode == str(RunNameMode.FRIENDLY):
        return friendlywords.generate(2, separator="_")

    method = str(training_method).lower().replace(" ", "_")
    return f"{method}_{get_string_timestamp()}"


def is_auto_run_name_mode(run_name_mode: RunNameMode | str | None) -> bool:
    return str(run_name_mode or RunNameMode.DEFAULT) != str(RunNameMode.CUSTOM)


def prepare_run_name(
    training_method,
    run_name_mode: RunNameMode = RunNameMode.DEFAULT,
    current_run_name: str | None = None,
    *,
    is_new_invocation: bool = False,
) -> str:
    """Choose the run name to use now, reusing an existing one when allowed and regenerating auto names for a new run."""
    if is_new_invocation and is_auto_run_name_mode(run_name_mode):
        return generate_run_name(training_method, run_name_mode)

    if (current_run_name or "").strip():
        return current_run_name or ""

    return generate_run_name(training_method, run_name_mode)


def get_output_model_destination(
    final_output_dir: str,
    run_name: str,
    output_model_format: ModelFormat,
) -> str:
    """Build the path for final model output (non workspace ones)"""
    return os.path.join(final_output_dir, f"{run_name}{output_model_format.file_extension()}")


class TrainOptimizerConfig(BaseConfig):
    optimizer: Optimizer
    adam_w_mode: bool
    alpha: float
    amsgrad: bool
    beta1: float
    beta2: float
    beta3: float
    bias_correction: bool
    capturable: bool
    centered: bool
    clip_threshold: float
    d0: float
    d_coef: float
    dampening: float
    decay_rate: float
    decouple: bool
    differentiable: bool
    eps: float
    eps2: float
    foreach: bool
    fsdp_in_use: bool
    fused: bool
    fused_back_pass: bool
    growth_rate: float
    is_paged: bool
    lr_decay: float
    max_unorm: float
    maximize: bool
    min_8bit_size: int
    quant_block_size: int
    momentum: float
    nesterov: bool
    optim_bits: int
    r: float
    relative_step: bool
    safeguard_warmup: bool
    scale_parameter: bool
    stochastic_rounding: bool
    use_bias_correction: bool
    use_triton: bool
    warmup_init: bool
    weight_decay: float
    weight_lr_power: float
    decoupled_decay: bool
    fixed_decay: bool
    weight_decouple: bool
    rectify: bool
    degenerated_to_sgd: bool
    k: int
    xi: float
    n_sma_threshold: int
    ams_bound: bool
    adanorm: bool
    adam_debias: bool
    slice_p: int
    cautious: bool
    weight_decay_by_lr: True
    prodigy_steps: 0
    use_speed: False
    split_groups: True
    split_groups_mean: True
    factored: True
    factored_fp32: True
    use_stableadamw: True
    use_cautious: False
    use_grams: False
    use_adopt: False
    d_limiter: True
    use_schedulefree: True
    use_orthograd: False
    nnmf_factor: False
    orthogonal_gradient: str
    use_atan2: False
    beta1_warmup: int
    min_beta1: float
    kourkoutas_beta: False
    schedulefree_c: float
    ns_steps: int
    MuonWithAuxAdam: False
    muon_hidden_layers: str
    muon_adam_regex: False
    muon_adam_lr: float
    muon_te1_adam_lr: float
    muon_te2_adam_lr: float
    muon_adam_config: dict
    rms_rescaling: True
    normuon_variant: False
    beta2_normuon: float
    low_rank_ortho: False
    ortho_rank: int
    accelerated_ns: False
    cautious_wd: False
    approx_mars: False
    compile: False
    spectral_normalization: bool
    stochastic_sign: bool
    centered_wd: float
    centered_wd_mode: str
    factored_2nd: bool
    fisher_wd: bool
    state_precision: str
    orthogonal_sinkhorn: bool
    sinkhorn_iterations: int
    normed_momentum: bool
    nesterov_coef: float
    geometric_wd: bool
    scaled_wd: bool
    oft_mode: bool

    def __init__(self, data: list[(str, Any, type, bool)]):
        super().__init__(
            data,
            config_version=1,
            config_migrations={
                0: self.__migration_0,
            }
        )

    def __migration_0(self, data: dict) -> dict:
        def migrate_settings(settings: dict, optimizer) -> dict:
            settings = settings.copy()
            sp = settings.get("state_precision")
            valid_sp = {"auto", "factored", "fp32", "fp16", "bf16_sr", "int8_sr"}
            if sp is not None and sp not in valid_sp:
                print(f"WARN: invalid optimizer state_precision '{sp}' in config, falling back to 'auto'.")
                settings["state_precision"] = "auto"

            # orthogonal_gradient was a bool before adv_optm 2.5 made it a mode string.
            ortho = settings.get("orthogonal_gradient")
            if isinstance(ortho, bool):
                settings["orthogonal_gradient"] = "flattened" if ortho else "disabled"

            if str(optimizer) in {
                "ADAMW_ADV", "ADOPT_ADV", "SIGNSGD_ADV", "MUON_ADV", "ADAMUON_ADV", "LION_ADV",
            } and settings.get("nnmf_factor", False):
                # Preserve an explicitly selected non-default storage format.
                if settings.get("state_precision", "auto") in (None, "auto"):
                    settings["state_precision"] = "factored"
                settings["nnmf_factor"] = False
            return settings

        migrated_data = migrate_settings(data, data.get("optimizer", self.optimizer))

        # plain dict, so BaseConfig doesnt run migrations
        adam_config = migrated_data.get("muon_adam_config")
        if isinstance(adam_config, dict) and adam_config and adam_config.get("__version", 0) < 1:
            adam_config = migrate_settings(adam_config, Optimizer.ADAMW_ADV)
            adam_config["__version"] = 1
            migrated_data["muon_adam_config"] = adam_config

        return migrated_data

    @staticmethod
    def default_values():
        data = []

        # name, default value, data type, nullable
        data.append(("optimizer", Optimizer.ADAMW, Optimizer, False))
        data.append(("adam_w_mode", False, bool, False))
        data.append(("alpha", None, float, True))
        data.append(("amsgrad", False, bool, False))
        data.append(("beta1", None, float, True))
        data.append(("beta2", None, float, True))
        data.append(("beta3", None, float, True))
        data.append(("bias_correction", False, bool, False))
        data.append(("capturable", False, bool, False))
        data.append(("centered", False, bool, False))
        data.append(("clip_threshold", None, float, True))
        data.append(("d0", None, float, True))
        data.append(("d_coef", None, float, True))
        data.append(("dampening", None, float, True))
        data.append(("decay_rate", None, float, True))
        data.append(("decouple", False, bool, False))
        data.append(("differentiable", False, bool, False))
        data.append(("eps", None, float, True))
        data.append(("eps2", None, float, True))
        data.append(("foreach", False, bool, True))  # Disabled, because it uses too much VRAM
        data.append(("fsdp_in_use", False, bool, False))
        data.append(("fused", False, bool, False))
        data.append(("fused_back_pass", False, bool, False))
        data.append(("growth_rate", None, float, True))
        data.append(("is_paged", False, bool, False))
        data.append(("lr_decay", None, float, True))
        data.append(("max_unorm", None, float, True))
        data.append(("maximize", False, bool, False))
        data.append(("min_8bit_size", None, int, True))
        data.append(("quant_block_size", None, int, True))
        data.append(("momentum", None, float, True))
        data.append(("nesterov", False, bool, False))
        data.append(("optim_bits", None, int, True))
        data.append(("r", None, float, True))
        data.append(("relative_step", False, bool, False))
        data.append(("safeguard_warmup", False, bool, False))
        data.append(("scale_parameter", False, bool, False))
        data.append(("stochastic_rounding", True, bool, False))
        data.append(("use_bias_correction", False, bool, False))
        data.append(("use_triton", False, bool, False))
        data.append(("warmup_init", False, bool, False))
        data.append(("weight_decay", None, float, True))
        data.append(("weight_lr_power", None, float, True))
        data.append(("decoupled_decay", False, bool, False))
        data.append(("fixed_decay", False, bool, False))
        data.append(("rectify", False, bool, False))
        data.append(("degenerated_to_sgd", False, bool, False))
        data.append(("k", None, int, True))
        data.append(("xi", None, float, True))
        data.append(("n_sma_threshold", None, int, True))
        data.append(("ams_bound", False, bool, False))
        data.append(("adanorm", False, bool, False))
        data.append(("adam_debias", False, bool, False))
        data.append(("slice_p", None, int, True))
        data.append(("cautious", False, bool, False))
        data.append(("weight_decay_by_lr", True, bool, False))
        data.append(("prodigy_steps", None, int, True))
        data.append(("use_speed", False, bool, False))
        data.append(("split_groups", True, bool, False))
        data.append(("split_groups_mean", True, bool, False))
        data.append(("factored", True, bool, False))
        data.append(("factored_fp32", True, bool, False))
        data.append(("use_stableadamw", True, bool, False))
        data.append(("use_cautious", False, bool, False))
        data.append(("use_grams", False, bool, False))
        data.append(("use_adopt", False, bool, False))
        data.append(("d_limiter", True, bool, True))
        data.append(("use_schedulefree", True, bool, True))
        data.append(("use_orthograd", False, bool, False))
        data.append(("nnmf_factor", False, bool, False))
        data.append(("orthogonal_gradient", "disabled", str, False))
        data.append(("use_atan2", False, bool, False))
        data.append(("beta1_warmup", None, int, True))
        data.append(("min_beta1", None, float, True))
        data.append(("kourkoutas_beta", False, bool, False))
        data.append(("schedulefree_c", None, float, True))
        data.append(("ns_steps", None, int, True))
        data.append(("MuonWithAuxAdam", False, bool, False))
        data.append(("muon_hidden_layers", None, str, True))
        data.append(("muon_adam_regex", False, bool, False))
        data.append(("muon_adam_lr", None, float, True))
        data.append(("muon_te1_adam_lr", None, float, True))
        data.append(("muon_te2_adam_lr", None, float, True))
        data.append(("muon_adam_config", {}, dict, True))
        data.append(("rms_rescaling", True, bool, True))
        data.append(("normuon_variant", False, bool, False))
        data.append(("beta2_normuon", None, float, True))
        data.append(("low_rank_ortho", False, bool, False))
        data.append(("ortho_rank", None, int, True))
        data.append(("accelerated_ns", False, bool, False))
        data.append(("cautious_wd", False, bool, False))
        data.append(("approx_mars", False, bool, False))
        data.append(("compile", False, bool, False))
        data.append(("spectral_normalization", False, bool, False))
        data.append(("stochastic_sign", False, bool, False))
        data.append(("centered_wd", 0.0, float, False))
        data.append(("centered_wd_mode", "full", str, False))
        data.append(("factored_2nd", False, bool, False))
        data.append(("fisher_wd", False, bool, False))
        data.append(("state_precision", "auto", str, False))
        data.append(("orthogonal_sinkhorn", False, bool, False))
        data.append(("sinkhorn_iterations", None, int, True))
        data.append(("normed_momentum", False, bool, False))
        data.append(("nesterov_coef", None, float, True))
        data.append(("geometric_wd", False, bool, False))
        data.append(("scaled_wd", False, bool, False))
        data.append(("oft_mode", False, bool, False))

        return TrainOptimizerConfig(data)


class TrainModelPartConfig(BaseConfig):
    model_name: str
    include: bool
    train: bool
    stop_training_after: int
    stop_training_after_unit: TimeUnit
    learning_rate: float
    weight_dtype: DataType
    dropout_probability: float #this is text encoder caption dropout!
    train_embedding: bool
    attention_mask: bool
    guidance_scale: float
    gradient_checkpointing: bool
    offload_fraction: float
    simplex_offloading: bool
    activation_offloading: bool
    cache_in_ram: bool

    def __init__(self, data: list[(str, Any, type, bool)]):
        super().__init__(data)

    def offloading_enabled(self) -> bool:
        # a conductor should exist iff this is True. Not gated on train: activations are built and cost
        # VRAM whenever grad flows through a part, not only when it is trained (e.g. embedding training
        # runs grad through the frozen denoiser and TE), so both layer and activation offloading apply to
        # frozen grad-carrying parts too.
        return self.offload_fraction > 0 or self.activation_offloading

    def checkpointing_enabled(self) -> bool:
        # the inner torch checkpoint() should run iff this is True. Not gated on train: grad can flow
        # through a frozen part (e.g. embedding training runs grad through the frozen denoiser and TE),
        # and checkpointing then still saves VRAM. On a part with no grad flow the wrapper is a no-op.
        return self.gradient_checkpointing

    def checkpointing_or_offloading_enabled(self) -> bool:
        # whether the checkpoint layer wrapper needs to be installed for this part at all
        return self.checkpointing_enabled() or self.offloading_enabled()

    @staticmethod
    def default_values():
        data = []

        # name, default value, data type, nullable
        data.append(("model_name", "", str, False))
        data.append(("include", True, bool, False))
        data.append(("train", True, bool, False))
        data.append(("stop_training_after", None, int, True))
        data.append(("stop_training_after_unit", TimeUnit.NEVER, TimeUnit, False))
        data.append(("learning_rate", None, float, True))
        data.append(("weight_dtype", DataType.FLOAT_32, DataType, False))
        data.append(("dropout_probability", 0.0, float, False))
        data.append(("train_embedding", True, bool, False))
        data.append(("attention_mask", False, bool, False))
        data.append(("guidance_scale", 1.0, float, False))
        data.append(("gradient_checkpointing", True, bool, False))
        data.append(("offload_fraction", 0.0, float, False))
        data.append(("simplex_offloading", False, bool, False))
        data.append(("activation_offloading", False, bool, False))
        data.append(("cache_in_ram", True, bool, False))

        return TrainModelPartConfig(data)


class TrainEmbeddingConfig(BaseConfig):
    uuid: str
    model_name: str
    placeholder: str
    train: bool
    stop_training_after: int
    stop_training_after_unit: TimeUnit
    token_count: int | None
    initial_embedding_text: str
    is_output_embedding: bool

    def __init__(self, data: list[(str, Any, type, bool)]):
        super().__init__(data)

    @staticmethod
    def default_values():
        data = []

        # name, default value, data type, nullable
        data.append(("uuid", str(uuid.uuid4()), str, False))
        data.append(("model_name", "", str, False))
        data.append(("placeholder", "<embedding>", str, False))
        data.append(("train", True, bool, False))
        data.append(("stop_training_after", None, int, True))
        data.append(("stop_training_after_unit", TimeUnit.NEVER, TimeUnit, False))
        data.append(("token_count", 1, int, True))
        data.append(("initial_embedding_text", "*", str, False))
        data.append(("is_output_embedding", False, bool, False))

        return TrainEmbeddingConfig(data)

class QuantizationConfig(BaseConfig):
    layer_filter: str
    layer_filter_preset: str
    layer_filter_regex: bool
    fallback_dtype: DataType
    svd_dtype: DataType
    svd_rank: int
    cache_dir: str

    @staticmethod
    def default_values():
        data = []

        # name, default value, data type, nullable
        data.append(("layer_filter", "", str, False))
        data.append(("layer_filter_preset", "full", str, False))
        data.append(("layer_filter_regex", False, bool, False))
        data.append(("fallback_dtype", DataType.BFLOAT_16, DataType, False))
        data.append(("svd_dtype", DataType.NONE, DataType, False))
        data.append(("svd_rank", 16, int, False))
        data.append(("cache_dir", None, str, True))
        return QuantizationConfig(data)

class TrainConfig(BaseConfig):
    training_method: TrainingMethod
    model_type: ModelType
    debug_mode: bool
    debug_dir: str
    workspace_dir: str
    cache_dir: str
    huggingface_cache_dir: str
    offline_mode: bool
    tensorboard_mode: TensorboardMode
    tensorboard_expose: bool
    tensorboard_port: int
    validation: bool
    validation_timesteps: str
    validation_report_per_concept: bool
    validate_after: float
    validate_after_unit: TimeUnit
    early_stopping_patience: int
    early_stopping_min_delta: float | None
    continue_last_backup: bool
    prevent_overwrites: bool
    auto_correct_input: bool
    run_name_mode: RunNameMode
    include_train_config: ConfigPart

    # multi-GPU
    multi_gpu: bool
    device_indexes: str
    gradient_reduce_prevision: GradientReducePrecision
    fused_gradient_reduce: bool
    async_gradient_reduce: bool
    async_gradient_reduce_buffer: int

    # model settings
    base_model_name: str
    output_dtype: DataType
    output_model_format: ModelFormat
    run_name: str
    final_output_dir: str
    async_offloading: bool
    force_circular_padding: bool
    compile: bool
    stream_from_disk: bool

    # data settings
    concept_file_name: str
    concepts: list[ConceptConfig]
    aspect_ratio_bucketing: bool
    latent_caching: bool
    clear_cache_before_training: bool
    skip_corrupt_images: bool

    # training settings
    learning_rate_scheduler: LearningRateScheduler
    custom_learning_rate_scheduler: str | None
    # Dict keys are literally called "key" and "value"; not a tuple because
    # of restrictions with ConfigList.
    scheduler_params: list[dict[str, str]]
    learning_rate: float
    learning_rate_warmup_steps: float
    learning_rate_cycles: float
    learning_rate_min_factor: float
    epochs: int
    batch_size: int
    gradient_accumulation_steps: int
    ema: EMAMode
    ema_decay: float
    ema_update_step_interval: int
    ema_stochastic_rounding: bool
    dataloader_threads: int
    train_device: str
    temp_device: str
    train_dtype: DataType
    fallback_train_dtype: DataType
    enable_autocast_cache: bool
    only_cache: bool
    resolution: str
    frames: str
    attention_mechanism: AttentionMechanism
    mse_strength: float
    mae_strength: float
    log_cosh_strength: float
    huber_strength: float
    huber_delta: float
    vb_loss_strength: float
    loss_weight_fn: LossWeight
    loss_weight_strength: float
    dropout_probability: float #this is LoRA dropout!
    loss_scaler: LossScaler
    learning_rate_scaler: LearningRateScaler
    clip_grad_norm: float

    #layer filter
    layer_filter: str  # comma-separated
    layer_filter_preset: str
    layer_filter_regex: bool

    # noise
    offset_noise_weight: float
    generalized_offset_noise: bool
    perturbation_noise_weight: float
    rescale_noise_scheduler_to_zero_terminal_snr: bool
    force_v_prediction: bool
    force_epsilon_prediction: bool
    timestep_distribution: TimestepDistribution
    min_noising_strength: float
    max_noising_strength: float

    timestep_logit_normal_std: float
    timestep_beta_alpha: float
    timestep_beta_beta: float
    timestep_parabola_curvature: float

    timestep_shift: float
    dynamic_timestep_shifting: bool

    # unet
    unet: TrainModelPartConfig

    # prior
    prior: TrainModelPartConfig

    # transformer
    transformer: TrainModelPartConfig
    unconditional_transformer: TrainModelPartConfig
    quantization: QuantizationConfig

    # text encoder
    text_encoder: TrainModelPartConfig
    text_encoder_layer_skip: int

    # text encoder 2
    text_encoder_2: TrainModelPartConfig
    text_encoder_2_layer_skip: int
    text_encoder_2_sequence_length: int

    # text encoder 3
    text_encoder_3: TrainModelPartConfig
    text_encoder_3_layer_skip: int

    # text encoder 4
    text_encoder_4: TrainModelPartConfig
    text_encoder_4_layer_skip: int

    # vae
    vae: TrainModelPartConfig

    # effnet encoder
    effnet_encoder: TrainModelPartConfig

    # decoder
    decoder: TrainModelPartConfig

    # decoder text encoder
    decoder_text_encoder: TrainModelPartConfig

    # decoder vqgan
    decoder_vqgan: TrainModelPartConfig

    # masked training
    masked_training: bool
    unmasked_probability: float
    unmasked_weight: float
    normalize_masked_area_loss: bool
    masked_prior_preservation_weight: float

    # custom conditioning image
    custom_conditioning_image: bool

    # embedding
    embedding_learning_rate: float
    preserve_embedding_norm: bool
    embedding: TrainEmbeddingConfig
    additional_embeddings: list[TrainEmbeddingConfig]
    embedding_weight_dtype: DataType

    # lora
    peft_type: PeftType
    lora_model_name: str
    lora_rank: int
    lora_alpha: float
    lora_decompose: bool
    lora_decompose_norm_epsilon: bool
    lora_decompose_output_axis: bool
    lora_weight_dtype: DataType
    bundle_additional_embeddings: bool

    # oft
    oft_block_size: int
    oft_block_share: bool
    dora_oft: bool
    oft_scaled: bool
    oft_clipped_norm: float | None
    oft_matrix_exp: bool

    # lokr
    lokr_dim: int
    lokr_decompose_both: bool
    lokr_decompose_factor: int
    lokr_use_tucker: bool
    lokr_weight_decompose: bool
    lokr_dora_on_output: bool
    lokr_full_matrix: bool
    lokr_vec_trick: bool

    # optimizer
    optimizer: TrainOptimizerConfig
    optimizer_defaults: dict[str, TrainOptimizerConfig]

    # sample settings
    sample_definition_file_name: str
    samples: list[SampleConfig]
    sample_after: float
    sample_after_unit: TimeUnit
    sample_skip_first: int
    sample_image_format: ImageFormat
    sample_video_format: VideoFormat
    sample_audio_format: AudioFormat
    samples_to_tensorboard: bool
    non_ema_sampling: bool

    # cloud settings
    cloud: CloudConfig

    # backup settings
    backup_after: float
    backup_after_unit: TimeUnit
    rolling_backup: bool
    rolling_backup_count: int
    backup_before_save: bool
    save_every: int
    save_every_unit: TimeUnit
    save_skip_first: int

    # secrets - not saved into config file
    secrets: SecretsConfig

    def __init__(self, data: list[(str, Any, type, bool)]):
        super().__init__(
            data,
            config_version=15,
            config_migrations={
                0: self.__migration_0,
                1: self.__migration_1,
                2: self.__migration_2,
                3: self.__migration_3,
                4: self.__migration_4,
                5: self.__migration_5,
                6: self.__migration_6,
                7: self.__migration_7,
                8: self.__migration_8,
                9: self.__migration_9,
                10: self.__migration_10,
                11: self.__migration_11,
                12: self.__migration_12,
                13: self.__migration_13,
                14: self.__migration_14,
            }
        )

    def from_dict(self, data: dict, migrate: bool = True) -> 'TrainConfig':
        optimizer = data.get('optimizer')
        if isinstance(optimizer, dict):
            optimizer = optimizer.get('optimizer')
        if isinstance(optimizer, str) and optimizer in {
            'DADAPT_ADA_GRAD', 'DADAPT_ADAM', 'DADAPT_ADAN', 'DADAPT_LION', 'DADAPT_SGD',
            'ADAGRAD', 'ADAGRAD_8BIT', 'TIGER', 'YOGI',
            'ADAM', 'ADAM_8BIT', 'SGD_8BIT', 'SCHEDULE_FREE_SGD',
        }:
            raise RemovedOptimizerError(
                f"Optimizer '{optimizer}' is no longer supported. "
                "Choose a supported optimizer and review its learning rate before loading this config."
            )
        super().from_dict(data, migrate=migrate)
        return self

    def __migration_0(self, data: dict) -> dict:
        optimizer_settings = {}
        migrated_data = {}
        for key, value in data.items():
            # move optimizer settings to sub object
            if key == 'optimizer':
                optimizer_settings['optimizer'] = value
            elif key.startswith('optimizer'):
                optimizer_settings[key.removeprefix('optimizer_')] = value
            else:
                migrated_data[key] = value

        if 'optimizer' in optimizer_settings:
            migrated_data['optimizer'] = optimizer_settings
            migrated_data['optimizer_defaults'] = {
                optimizer_settings['optimizer']: deepcopy(optimizer_settings)
            }

        return migrated_data

    def __migration_1(self, data: dict) -> dict:
        migrated_data = {
            "unet": {},
            "prior": {},
            "text_encoder": {},
            "text_encoder_2": {},
            "vae": {},
            "effnet_encoder": {},
            "decoder": {},
            "decoder_text_encoder": {},
            "decoder_vqgan": {},
            "embeddings": [{}],
        }

        for key, value in data.items():
            if key == "train_unet":
                migrated_data["unet"]["train"] = value
            elif key == "train_unet_epochs":
                migrated_data["unet"]["stop_training_after"] = value
                migrated_data["unet"]["stop_training_after_unit"] = TimeUnit.EPOCH
            elif key == "unet_learning_rate":
                migrated_data["unet"]["learning_rate"] = value
            elif key == "unet_weight_dtype":
                migrated_data["unet"]["weight_dtype"] = value

            elif key == "train_prior":
                migrated_data["prior"]["train"] = value
            elif key == "prior_model_name":
                migrated_data["prior"]["model_name"] = value
            elif key == "train_prior_epochs":
                migrated_data["prior"]["stop_training_after"] = value
                migrated_data["prior"]["stop_training_after_unit"] = TimeUnit.EPOCH
            elif key == "prior_learning_rate":
                migrated_data["prior"]["learning_rate"] = value
            elif key == "prior_weight_dtype":
                migrated_data["prior"]["weight_dtype"] = value

            elif key == "train_text_encoder":
                migrated_data["text_encoder"]["train"] = value
            elif key == "train_text_encoder_epochs":
                migrated_data["text_encoder"]["stop_training_after"] = value
                migrated_data["text_encoder"]["stop_training_after_unit"] = TimeUnit.EPOCH
            elif key == "text_encoder_learning_rate":
                migrated_data["text_encoder"]["learning_rate"] = value
            elif key == "text_encoder_weight_dtype":
                migrated_data["text_encoder"]["weight_dtype"] = value

            elif key == "train_text_encoder_2":
                migrated_data["text_encoder_2"]["train"] = value
            elif key == "train_text_encoder_2_epochs":
                migrated_data["text_encoder_2"]["stop_training_after"] = value
                migrated_data["text_encoder_2"]["stop_training_after_unit"] = TimeUnit.EPOCH
            elif key == "text_encoder_2_learning_rate":
                migrated_data["text_encoder_2"]["learning_rate"] = value
            elif key == "text_encoder_2_weight_dtype":
                migrated_data["text_encoder_2"]["weight_dtype"] = value

            elif key == "vae_model_name":
                migrated_data["vae"]["model_name"] = value
            elif key == "vae_weight_dtype":
                migrated_data["vae"]["weight_dtype"] = value

            elif key == "effnet_encoder_model_name":
                migrated_data["effnet_encoder"]["model_name"] = value
            elif key == "effnet_encoder_weight_dtype":
                migrated_data["effnet_encoder"]["weight_dtype"] = value

            elif key == "decoder_model_name":
                migrated_data["decoder"]["model_name"] = value
            elif key == "decoder_weight_dtype":
                migrated_data["decoder"]["weight_dtype"] = value

            elif key == "decoder_text_encoder_weight_dtype":
                migrated_data["decoder_text_encoder"]["weight_dtype"] = value

            elif key == "decoder_vqgan_weight_dtype":
                migrated_data["decoder_vqgan"]["weight_dtype"] = value

            elif key == "embedding_model_names" and len(value) > 0:
                migrated_data["embeddings"][0]["model_name"] = value[0]
            elif key == "token_count":
                migrated_data["embeddings"][0]["token_count"] = value
            elif key == "initial_embedding_text":
                migrated_data["embeddings"][0]["initial_embedding_text"] = value

            else:
                migrated_data[key] = value

        return migrated_data

    def __migration_2(self, data: dict) -> dict:
        migrated_data = data.copy()
        min_snr_gamma = migrated_data.pop("min_snr_gamma", 0.0)
        model_type = ModelType(migrated_data.get("model_type", ModelType.STABLE_DIFFUSION_15))
        if min_snr_gamma:
            migrated_data["loss_weight_fn"] = LossWeight.MIN_SNR_GAMMA
            migrated_data["loss_weight_strength"] = min_snr_gamma
        elif model_type.is_wuerstchen():
            migrated_data["loss_weight_fn"] = LossWeight.P2
            migrated_data["loss_weight_strength"] = 1.0

        return migrated_data

    def __migration_3(self, data: dict) -> dict:
        migrated_data = data.copy()

        noising_weight = migrated_data.pop("noising_weight", 0.0)
        noising_bias = migrated_data.pop("noising_bias", 0.5)

        if noising_weight != 0:
            migrated_data["timestep_distribution"] = "SIGMOID"
            migrated_data["noising_weight"] = noising_weight
            migrated_data["noising_bias"] = noising_bias - 0.5
        else:
            migrated_data["timestep_distribution"] = TimestepDistribution.UNIFORM
            migrated_data["noising_weight"] = 0.0
            migrated_data["noising_bias"] = 0.0

        return migrated_data

    def __migration_4(self, data: dict) -> dict:
        migrated_data = data.copy()

        # Translate the old bool form of gradient_checkpointing into the v5..v10
        # string/enum form. __migration_10 later fans this out per-component.
        gradient_checkpointing = migrated_data.pop("gradient_checkpointing", True)

        if gradient_checkpointing:
            migrated_data["gradient_checkpointing"] = "ON"
        else:
            migrated_data["gradient_checkpointing"] = "OFF"

        return migrated_data

    def __migration_5(self, data: dict) -> dict:
        migrated_data = data.copy()

        if "save_after" in migrated_data:
            migrated_data["save_every"] = migrated_data.pop("save_after")
        if "save_after_unit" in migrated_data:
            migrated_data["save_every_unit"] = migrated_data.pop("save_after_unit")

        return migrated_data

    def __migration_6(self, data: dict) -> dict:
        migrated_data = data.copy()

        # None is not a valid value, but there was a bug that allowed it, so old config files can have it set to None:
        if (
            "lora_layer_preset" in migrated_data
            and migrated_data["lora_layer_preset"] is None
        ):
            migrated_data["lora_layer_preset"] = "full"

        return migrated_data

    def __migration_7(self, data: dict) -> dict:
        migrated_data = data.copy()

        if "lora_layers" in migrated_data:
            migrated_data["layer_filter"] = migrated_data.pop("lora_layers")
        if "lora_layer_preset" in migrated_data:
            migrated_data["layer_filter_preset"] = migrated_data.pop("lora_layer_preset")
        if "lora_layers_regex" in migrated_data:
            migrated_data["layer_filter_regex"] = migrated_data.pop("lora_layers_regex")

        return migrated_data

    def __migration_8(self, data: dict) -> dict:
        migrated_data = data.copy()

        if migrated_data["model_type"] != "STABLE_CASCADE_1" and migrated_data["model_type"] != "WUERSTCHEN_2":
            migrated_data["transformer"] = migrated_data["prior"]

        return migrated_data

    def __migration_9(self, data: dict) -> dict:
        migrated_data = data.copy()

        def replace_dtype(part: str):
            if part in migrated_data and migrated_data[part]["weight_dtype"] == "NONE":
                migrated_data[part]["weight_dtype"] = migrated_data["weight_dtype"]
        replace_dtype("unet")
        replace_dtype("prior")
        replace_dtype("transformer")
        replace_dtype("text_encoder")
        replace_dtype("text_encoder_2")
        replace_dtype("text_encoder_3")
        replace_dtype("text_encoder_4")
        replace_dtype("vae")
        replace_dtype("effnet_encoder")
        replace_dtype("decoder")
        replace_dtype("decoder_text_encoder")
        replace_dtype("decoder_vqgan")
        migrated_data.pop("weight_dtype")

        return migrated_data

    def __migration_10(self, data: dict) -> dict:
        migrated_data = data.copy()

        # Fan the four old global offload/checkpointing settings out per-component.
        # After __migration_4 gradient_checkpointing is a string "OFF"/"ON"/"CPU_OFFLOADED".
        gc = migrated_data.pop("gradient_checkpointing", "ON")
        act = migrated_data.pop("enable_activation_offloading", True)
        frac = migrated_data.pop("layer_offload_fraction", 0.0)
        migrated_data["async_offloading"] = migrated_data.pop("enable_async_offloading", True)

        def fan_out(part: str):
            if part in migrated_data:
                migrated_data[part]["gradient_checkpointing"] = gc != "OFF"
                migrated_data[part]["activation_offloading"] = (gc == "CPU_OFFLOADED") and act
                migrated_data[part]["offload_fraction"] = frac if gc == "CPU_OFFLOADED" else 0.0

        fan_out("unet")
        fan_out("prior")
        fan_out("transformer")
        fan_out("text_encoder")
        fan_out("text_encoder_2")
        fan_out("text_encoder_3")
        fan_out("text_encoder_4")
        fan_out("vae")
        fan_out("effnet_encoder")
        fan_out("decoder")
        fan_out("decoder_text_encoder")
        fan_out("decoder_vqgan")

        if migrated_data.get("output_model_format") == "SAFETENSORS":
            training_method = migrated_data.get("training_method")
            if training_method == "LORA":
                migrated_data["output_model_format"] = "LEGACY_LORA"
            elif training_method != "EMBEDDING":
                migrated_data["output_model_format"] = "LEGACY_SAFETENSORS"

        return migrated_data

    def __migration_11(self, data: dict) -> dict:
        migrated = deepcopy(data)
        # The input-tooltips branch also used v11, before per-component offloading.
        if any(key in migrated for key in (
            "gradient_checkpointing", "enable_activation_offloading",
            "enable_async_offloading", "layer_offload_fraction",
        )):
            migrated = self.__migration_10(migrated)

        destination = migrated.pop("output_model_destination", "")
        prefix = migrated.pop("save_filename_prefix", "").rstrip("-").strip()
        migrated.pop("output_name_as_run_name", None)
        path = Path(destination)
        directory_output = migrated.get("output_model_format") in ("DIFFUSERS", "INTERNAL")
        if not directory_output and (destination.endswith(("/", "\\")) or os.path.isdir(destination)):
            name, directory = "", str(path)
        else:
            name = path.name if directory_output else path.stem
            directory = str(path.parent) if destination else "models"
        migrated.setdefault("run_name", prefix or (name if destination else ""))
        migrated.setdefault("final_output_dir", directory)
        migrated.setdefault("run_name_mode", "CUSTOM" if migrated["run_name"] else "DEFAULT")
        return migrated

    def __migration_12(self, data: dict) -> dict:
        migrated_data = data.copy()
        # older OFT checkpoints do not contain the persistent clipping buffer
        migrated_data.setdefault("oft_clipped_norm", None)
        return migrated_data

    def __migration_13(self, data: dict) -> dict:
        migrated_data = data.copy()
        tensorboard = migrated_data.pop("tensorboard", True)
        tensorboard_always_on = migrated_data.pop("tensorboard_always_on", False)
        if "tensorboard_mode" not in migrated_data:
            if tensorboard_always_on:
                migrated_data["tensorboard_mode"] = str(TensorboardMode.ALWAYS_ON)
            elif tensorboard:
                migrated_data["tensorboard_mode"] = str(TensorboardMode.TRAIN_ONLY)
            else:
                migrated_data["tensorboard_mode"] = str(TensorboardMode.OFF)
        return migrated_data

    def __migration_14(self, data: dict) -> dict:
        migrated_data = data.copy()

        # noising_weight and noising_bias had a different meaning for each distribution
        noising_weight = migrated_data.pop("noising_weight", 0.0)
        noising_bias = migrated_data.pop("noising_bias", 0.0)

        timestep_distribution = str(migrated_data.get("timestep_distribution"))
        match timestep_distribution:
            case "SIGMOID" | "HEAVY_TAIL" | "COS_MAP":
                migrated_data.pop("timestep_distribution")
                print(f"WARN: timestep distribution '{timestep_distribution}' was removed, using the default instead.")
            case "LOGIT_NORMAL":
                migrated_data["timestep_logit_normal_std"] = noising_weight + 1.0
                if noising_bias != 0:
                    # the mean of a logit normal distribution is equivalent to a timestep shift of e^mean
                    migrated_data["timestep_shift"] = migrated_data.get("timestep_shift", 1.0) * math.exp(noising_bias)
                    print(f"WARN: noising bias {noising_bias} of the LOGIT_NORMAL timestep distribution was converted to "
                          f"timestep shift {migrated_data['timestep_shift']:.4g}. This is not equivalent when using "
                          "dynamic timestep shifting, or min/max noising strength.")
            case "BETA":
                # values of 0 were never usable, keep the defaults instead
                if noising_weight > 0:
                    migrated_data["timestep_beta_alpha"] = noising_weight
                if noising_bias > 0:
                    migrated_data["timestep_beta_beta"] = noising_bias
            case "INVERTED_PARABOLA":
                if noising_weight >= 0:
                    migrated_data["timestep_parabola_curvature"] = noising_weight
                else:
                    print(f"WARN: negative noising weight {noising_weight} is no longer supported for the "
                          "INVERTED_PARABOLA timestep distribution, using the default curvature instead.")
                if noising_bias != 0:
                    print(f"WARN: noising bias {noising_bias} is no longer supported for the INVERTED_PARABOLA "
                          "timestep distribution and was removed. The distribution is now always centered.")

        return migrated_data

    def model_part_configs(self) -> list[TrainModelPartConfig]:
        # the per-part configs for the components this model_type actually has. Avoids "phantom" parts whose
        # fields keep their defaults (train=True) or migrated offload values but don't exist in the model.
        return [getattr(self, name) for name in self.model_type.model_parts()]

    def weight_dtypes(self) -> ModelWeightDtypes:
        return ModelWeightDtypes(
            self.train_dtype,
            self.fallback_train_dtype,
            self.unet.weight_dtype,
            self.prior.weight_dtype,
            self.transformer.weight_dtype,
            self.unconditional_transformer.weight_dtype,
            self.text_encoder.weight_dtype,
            self.text_encoder_2.weight_dtype,
            self.text_encoder_3.weight_dtype,
            self.text_encoder_4.weight_dtype,
            self.vae.weight_dtype,
            self.effnet_encoder.weight_dtype,
            self.decoder.weight_dtype,
            self.decoder_text_encoder.weight_dtype,
            self.decoder_vqgan.weight_dtype,
            self.lora_weight_dtype,
            self.embedding_weight_dtype,
        )

    def cache_in_ram(self) -> dict[str, bool]:
        return {part: getattr(self, part).cache_in_ram for part in self.model_type.model_parts()}

    def part_trained_in_place(self, part: TrainModelPartConfig) -> bool:
        # True iff a FINE_TUNE run updates this part's base weights. 'train' defaults True even for parts the
        # architecture can't train (e.g. a frozen text encoder), so also require the model type to list the part as
        # trainable. Gates the offload/streaming modes that would silently discard in-place weight updates.
        if self.training_method != TrainingMethod.FINE_TUNE or not part.train:
            return False
        name = next((p for p in self.model_type.model_parts() if getattr(self, p) is part), None)
        return name in self.model_type.trainable_parts()

    def model_names(self) -> ModelNames:
        return ModelNames(
            base_model=self.base_model_name,
            prior_model=self.prior.model_name,
            transformer_model=self.transformer.model_name,
            effnet_encoder_model=self.effnet_encoder.model_name,
            decoder_model=self.decoder.model_name,
            text_encoder_4=self.text_encoder_4.model_name,
            vae_model=self.vae.model_name,
            lora=self.lora_model_name,
            embedding=EmbeddingName(self.embedding.uuid, self.embedding.model_name) \
                if self.training_method == TrainingMethod.EMBEDDING else None,
            additional_embeddings=[EmbeddingName(embedding.uuid, embedding.model_name) for embedding in
                                   self.additional_embeddings],
            include_text_encoder=self.text_encoder.include,
            include_text_encoder_2=self.text_encoder_2.include,
            include_text_encoder_3=self.text_encoder_3.include,
            include_text_encoder_4=self.text_encoder_4.include,
            include_unconditional_transformer=self.unconditional_transformer.include,
        )

    def train_any_embedding(self) -> bool:
        return ((self.training_method == TrainingMethod.EMBEDDING) and not self.embedding.is_output_embedding) \
            or any((embedding.train and not embedding.is_output_embedding) for embedding in self.additional_embeddings)

    def train_any_output_embedding(self) -> bool:
        return ((self.training_method == TrainingMethod.EMBEDDING) and self.embedding.is_output_embedding) \
            or any((embedding.train and embedding.is_output_embedding) for embedding in self.additional_embeddings)

    def train_text_encoder_or_embedding(self) -> bool:
        return (self.text_encoder.train and self.training_method != TrainingMethod.EMBEDDING
                and not self.embedding.is_output_embedding) \
            or ((self.text_encoder.train_embedding or not self.model_type.has_multiple_text_encoders())
                and self.train_any_embedding())

    def train_text_encoder_2_or_embedding(self) -> bool:
        return (self.text_encoder_2.train and self.training_method != TrainingMethod.EMBEDDING
                and not self.embedding.is_output_embedding) \
            or ((self.text_encoder_2.train_embedding or not self.model_type.has_multiple_text_encoders())
                and self.train_any_embedding())

    def train_text_encoder_3_or_embedding(self) -> bool:
        return (self.text_encoder_3.train and self.training_method != TrainingMethod.EMBEDDING
                and not self.embedding.is_output_embedding) \
            or ((self.text_encoder_3.train_embedding or not self.model_type.has_multiple_text_encoders())
                and self.train_any_embedding())

    def train_text_encoder_4_or_embedding(self) -> bool:
        return (self.text_encoder_4.train and self.training_method != TrainingMethod.EMBEDDING
                and not self.embedding.is_output_embedding) \
            or ((self.text_encoder_4.train_embedding or not self.model_type.has_multiple_text_encoders())
                and self.train_any_embedding())

    def all_embedding_configs(self):
        if self.training_method == TrainingMethod.EMBEDDING:
            return self.additional_embeddings + [self.embedding]
        else:
            return self.additional_embeddings

    def parse_validation_timesteps(self) -> list[int]:
        return parse_validation_timesteps(self.validation_timesteps)

    def get_timestamped_run_name(self) -> str:
        """Name a saved artifact by its save time without duplicating the default run timestamp."""
        timestamp = get_string_timestamp()
        if self.run_name_mode == RunNameMode.DEFAULT and TIMESTAMP_SUFFIX_RE.search(self.run_name):
            return TIMESTAMP_SUFFIX_RE.sub(timestamp, self.run_name)
        return f"{self.run_name}-{timestamp}"

    def _backup_sort_key(self, backup_path: str) -> tuple[str, int, int, int, str]:
        """Sort by the backup name's embedded timestamp/progress (not mtime), so copied backups and prefixes dont change which backup is considered latest."""
        backup_name = os.path.basename(backup_path)
        prefix_and_timestamp, separator, progress_suffix = backup_name.rpartition("-backup-")

        if separator:
            timestamp_match = TIMESTAMP_SUFFIX_RE.search(prefix_and_timestamp)
            progress_parts = progress_suffix.split("-")

            if timestamp_match and len(progress_parts) == 3 and all(part.isdigit() for part in progress_parts):
                global_step, epoch, epoch_step = (int(part) for part in progress_parts)
                return (timestamp_match.group(1), global_step, epoch, epoch_step, backup_name)

        return ("", -1, -1, -1, backup_name)

    def get_backup_paths(self) -> list[str]:
        backups_path = os.path.join(self.workspace_dir, "backup")
        if not os.path.exists(backups_path):
            return []

        backup_paths = [
            os.path.join(backups_path, path)
            for path in os.listdir(backups_path)
            if os.path.isdir(os.path.join(backups_path, path))
        ]
        backup_paths.sort(key=self._backup_sort_key, reverse=True)

        return backup_paths

    def get_last_backup_path(self) -> str | None:
        backup_paths = self.get_backup_paths()
        return backup_paths[0] if backup_paths else None

    def to_settings_dict(self, secrets: bool) -> dict:
        config = TrainConfig.default_values().from_dict(self.to_dict())

        config.concepts = None
        config.samples = None

        config_dict = config.to_dict()
        if not secrets:
            config_dict.pop('secrets',None)
        return config_dict

    def to_pack_dict(self, secrets: bool) -> dict:
        config = TrainConfig.default_values().from_dict(self.to_dict())

        if config.concepts is None:
            with open(config.concept_file_name, 'r') as f:
                concepts = json.load(f)
                for i in range(len(concepts)):
                    concepts[i] = ConceptConfig.default_values().from_dict(concepts[i])
                config.concepts = concepts

        if config.samples is None:
            with open(config.sample_definition_file_name, 'r') as f:
                samples = json.load(f)
                for i in range(len(samples)):
                    samples[i] = SampleConfig.default_values(config.model_type).from_dict(samples[i])
                config.samples = samples

        config_dict = config.to_dict()
        if not secrets:
            config_dict.pop('secrets',None)
        return config_dict

    def to_unpacked_config(self) -> 'TrainConfig':
        config = TrainConfig.default_values().from_dict(self.to_dict())
        config.concepts = None
        config.samples = None
        return config

    @staticmethod
    def default_values() -> 'TrainConfig':
        data = []

        # name, default value, data type, nullable

        # general settings
        data.append(("training_method", TrainingMethod.FINE_TUNE, TrainingMethod, False))
        data.append(("model_type", ModelType.STABLE_DIFFUSION_15, ModelType, False))
        data.append(("debug_mode", False, bool, False))
        data.append(("debug_dir", "debug", str, False))
        data.append(("workspace_dir", "workspace/run", str, False))
        data.append(("cache_dir", "workspace-cache/run", str, False))
        data.append(("huggingface_cache_dir", "", str, False))
        data.append(("offline_mode", False, bool, False))
        data.append(("tensorboard_mode", TensorboardMode.TRAIN_ONLY, TensorboardMode, False))
        data.append(("tensorboard_expose", False, bool, False))
        data.append(("tensorboard_port", 6006, int, False))
        data.append(("validation", False, bool, False))
        data.append(("validation_timesteps", "500", str, False))
        data.append(("validation_report_per_concept", False, bool, False))
        data.append(("validate_after", 1, int, False))
        data.append(("validate_after_unit", TimeUnit.EPOCH, TimeUnit, False))
        data.append(("early_stopping_patience", 0, int, False))
        data.append(("early_stopping_min_delta", None, float, True))
        data.append(("continue_last_backup", False, bool, False))
        data.append(("prevent_overwrites", False, bool, False))
        data.append(("auto_correct_input", True, bool, False))
        data.append(("run_name_mode", RunNameMode.DEFAULT, RunNameMode, False))
        data.append(("include_train_config", ConfigPart.NONE, ConfigPart, False))

        #multi-GPU
        data.append(("multi_gpu", False, bool, False))
        data.append(("device_indexes", "", str, False))
        data.append(("gradient_reduce_precision", GradientReducePrecision.FLOAT_32_STOCHASTIC, GradientReducePrecision, False))
        data.append(("fused_gradient_reduce", True, bool, False))
        data.append(("async_gradient_reduce", True, bool, False))
        data.append(("async_gradient_reduce_buffer", 100, int, False))

        # model settings
        data.append(("base_model_name", "stable-diffusion-v1-5/stable-diffusion-v1-5", str, False))
        data.append(("output_dtype", DataType.FLOAT_32, DataType, False))
        data.append(("output_model_format", ModelFormat.SAFETENSORS, ModelFormat, False))
        data.append(("run_name", "", str, False))
        data.append(("final_output_dir", "models", str, False))
        data.append(("async_offloading", True, bool, False))
        data.append(("force_circular_padding", False, bool, False))
        data.append(("compile", False, bool, False))
        data.append(("stream_from_disk", True, bool, False))

        # data settings
        data.append(("concept_file_name", "training_concepts/concepts.json", str, False))
        data.append(("concepts", None, list[ConceptConfig], True))
        data.append(("aspect_ratio_bucketing", True, bool, False))
        data.append(("latent_caching", True, bool, False))
        data.append(("clear_cache_before_training", True, bool, False))
        data.append(("skip_corrupt_images", True, bool, False))

        # training settings
        data.append(("learning_rate_scheduler", LearningRateScheduler.CONSTANT, LearningRateScheduler, False))
        data.append(("custom_learning_rate_scheduler", None, str, True))
        data.append(("scheduler_params", [], list[dict[str, str]], True))
        data.append(("learning_rate", 3e-6, float, False))
        data.append(("learning_rate_warmup_steps", 200.0, float, False))
        data.append(("learning_rate_cycles", 1.0, float, False))
        data.append(("learning_rate_min_factor", 0.0, float, False))
        data.append(("epochs", 100, int, False))
        data.append(("batch_size", 1, int, False))
        data.append(("gradient_accumulation_steps", 1, int, False))
        data.append(("ema", EMAMode.OFF, EMAMode, False))
        data.append(("ema_decay", 0.999, float, False))
        data.append(("ema_update_step_interval", 5, int, False))
        data.append(("ema_stochastic_rounding", True, bool, False))
        data.append(("dataloader_threads", 2, int, False))
        data.append(("train_device", default_device.type, str, False))
        data.append(("temp_device", "cpu", str, False))
        data.append(("train_dtype", DataType.FLOAT_16, DataType, False))
        data.append(("fallback_train_dtype", DataType.BFLOAT_16, DataType, False))
        data.append(("enable_autocast_cache", True, bool, False))
        data.append(("only_cache", False, bool, False))
        data.append(("resolution", "512", str, False))
        data.append(("frames", "25", str, False))
        data.append(("attention_mechanism", AttentionMechanism.SDP, AttentionMechanism, False))
        data.append(("mse_strength", 1.0, float, False))
        data.append(("mae_strength", 0.0, float, False))
        data.append(("log_cosh_strength", 0.0, float, False))
        data.append(("huber_strength", 0.0, float, False))
        data.append(("huber_delta", 1.0, float, False))
        data.append(("vb_loss_strength", 1.0, float, False))
        data.append(("loss_weight_fn", LossWeight.CONSTANT, LossWeight, False))
        data.append(("loss_weight_strength", 5.0, float, False))
        data.append(("dropout_probability", 0.0, float, False))
        data.append(("loss_scaler", LossScaler.NONE, LossScaler, False))
        data.append(("learning_rate_scaler", LearningRateScaler.NONE, LearningRateScaler, False))
        data.append(("clip_grad_norm", 1.0, float, True))

        # noise
        data.append(("offset_noise_weight", 0.0, float, False))
        data.append(("generalized_offset_noise", False, bool, False))
        data.append(("perturbation_noise_weight", 0.0, float, False))
        data.append(("rescale_noise_scheduler_to_zero_terminal_snr", False, bool, False))
        data.append(("force_v_prediction", False, bool, False))
        data.append(("force_epsilon_prediction", False, bool, False))
        data.append(("min_noising_strength", 0.0, float, False))
        data.append(("max_noising_strength", 1.0, float, False))
        data.append(("timestep_distribution", TimestepDistribution.UNIFORM, TimestepDistribution, False))
        data.append(("timestep_logit_normal_std", 1.0, float, False))
        data.append(("timestep_beta_alpha", 0.8, float, False))
        data.append(("timestep_beta_beta", 1.0, float, False))
        data.append(("timestep_parabola_curvature", 7.7, float, False))
        data.append(("timestep_shift", 1.0, float, False))
        data.append(("dynamic_timestep_shifting", False, bool, False))


        # unet
        unet = TrainModelPartConfig.default_values()
        unet.train = True
        unet.stop_training_after = 0
        unet.learning_rate = None
        data.append(("unet", unet, TrainModelPartConfig, False))

        # prior
        prior = TrainModelPartConfig.default_values()
        prior.model_name = ""
        prior.train = True
        prior.stop_training_after = 0
        prior.learning_rate = None
        data.append(("prior", prior, TrainModelPartConfig, False))

        # transformer
        transformer = TrainModelPartConfig.default_values()
        transformer.model_name = ""
        transformer.train = True
        transformer.stop_training_after = 0
        transformer.learning_rate = None
        data.append(("transformer", transformer, TrainModelPartConfig, False))

        unconditional_transformer = TrainModelPartConfig.default_values()
        unconditional_transformer.model_name = ""
        unconditional_transformer.train = False
        unconditional_transformer.gradient_checkpointing = False
        unconditional_transformer.activation_offloading = False
        data.append(("unconditional_transformer", unconditional_transformer, TrainModelPartConfig, False))

        #quantization layer filter
        quantization = QuantizationConfig.default_values()
        data.append(("quantization", quantization, QuantizationConfig, False))

        # text encoder
        text_encoder = TrainModelPartConfig.default_values()
        text_encoder.train = True
        text_encoder.stop_training_after = 30
        text_encoder.stop_training_after_unit = TimeUnit.EPOCH
        text_encoder.learning_rate = None
        data.append(("text_encoder", text_encoder, TrainModelPartConfig, False))
        data.append(("text_encoder_layer_skip", 0, int, False))
        data.append(("text_encoder_sequence_length", 512, int, True))

        # text encoder 2
        text_encoder_2 = TrainModelPartConfig.default_values()
        text_encoder_2.train = True
        text_encoder_2.stop_training_after = 30
        text_encoder_2.stop_training_after_unit = TimeUnit.EPOCH
        text_encoder_2.learning_rate = None
        data.append(("text_encoder_2", text_encoder_2, TrainModelPartConfig, False))
        data.append(("text_encoder_2_layer_skip", 0, int, False))
        data.append(("text_encoder_2_sequence_length", 77, int, True))

        # text encoder 3
        text_encoder_3 = TrainModelPartConfig.default_values()
        text_encoder_3.train = True
        text_encoder_3.stop_training_after = 30
        text_encoder_3.stop_training_after_unit = TimeUnit.EPOCH
        text_encoder_3.learning_rate = None
        data.append(("text_encoder_3", text_encoder_3, TrainModelPartConfig, False))
        data.append(("text_encoder_3_layer_skip", 0, int, False))

        # text encoder 4
        text_encoder_4 = TrainModelPartConfig.default_values()
        text_encoder_4.train = True
        text_encoder_4.stop_training_after = 30
        text_encoder_4.stop_training_after_unit = TimeUnit.EPOCH
        text_encoder_4.learning_rate = None
        data.append(("text_encoder_4", text_encoder_4, TrainModelPartConfig, False))
        data.append(("text_encoder_4_layer_skip", 0, int, False))

        # vae
        vae = TrainModelPartConfig.default_values()
        vae.model_name = ""
        data.append(("vae", vae, TrainModelPartConfig, False))

        # effnet encoder
        effnet_encoder = TrainModelPartConfig.default_values()
        effnet_encoder.model_name = ""
        data.append(("effnet_encoder", effnet_encoder, TrainModelPartConfig, False))

        # decoder
        decoder = TrainModelPartConfig.default_values()
        decoder.model_name = ""
        data.append(("decoder", decoder, TrainModelPartConfig, False))

        # decoder text encoder
        decoder_text_encoder = TrainModelPartConfig.default_values()
        data.append(("decoder_text_encoder", decoder_text_encoder, TrainModelPartConfig, False))

        # decoder vqgan
        decoder_vqgan = TrainModelPartConfig.default_values()
        data.append(("decoder_vqgan", decoder_vqgan, TrainModelPartConfig, False))

        # masked training
        data.append(("masked_training", False, bool, False))
        data.append(("unmasked_probability", 0.1, float, False))
        data.append(("unmasked_weight", 0.1, float, False))
        data.append(("normalize_masked_area_loss", False, bool, False))
        data.append(("masked_prior_preservation_weight", 0.0, float, False))
        data.append(("custom_conditioning_image", False, bool, False))

        #layer filter
        data.append(("layer_filter", "", str, False))
        data.append(("layer_filter_preset", "full", str, False))
        data.append(("layer_filter_regex", False, bool, False))

        # embedding
        data.append(("embedding_learning_rate", None, float, True))
        data.append(("preserve_embedding_norm", False, bool, False))
        data.append(("embedding", TrainEmbeddingConfig.default_values(), TrainEmbeddingConfig, False))
        data.append(("additional_embeddings", [], list[TrainEmbeddingConfig], False))
        data.append(("embedding_weight_dtype", DataType.FLOAT_32, DataType, False))

        # cloud
        data.append(("cloud", CloudConfig.default_values(), CloudConfig, False))

        # lora
        data.append(("peft_type", PeftType.LORA, PeftType, False))
        data.append(("lora_model_name", "", str, False))
        data.append(("lora_rank", 16, int, False))
        data.append(("lora_alpha", 1.0, float, False))
        data.append(("lora_decompose", False, bool, False))
        data.append(("lora_decompose_norm_epsilon", True, bool, False))
        data.append(("lora_decompose_output_axis", False, bool, False))
        data.append(("lora_weight_dtype", DataType.FLOAT_32, DataType, False))
        data.append(("bundle_additional_embeddings", True, bool, False))

        # oft
        data.append(("oft_block_size", 32, int, False))
        data.append(("oft_block_share", False, bool, False))
        data.append(("dora_oft", False, bool, False))
        data.append(("oft_scaled", False, bool, False))
        data.append(("oft_clipped_norm", None, float, True))
        data.append(("oft_matrix_exp", False, bool, False))

        # lokr
        data.append(("lokr_dim", 16, int, False))
        data.append(("lokr_decompose_both", False, bool, False))
        data.append(("lokr_decompose_factor", -1, int, False))
        data.append(("lokr_use_tucker", False, bool, False))
        data.append(("lokr_weight_decompose", False, bool, False))
        data.append(("lokr_dora_on_output", True, bool, False))
        data.append(("lokr_full_matrix", False, bool, False))
        data.append(("lokr_vec_trick", True, bool, False))

        # optimizer
        data.append(("optimizer", TrainOptimizerConfig.default_values(), TrainOptimizerConfig, False))
        data.append(("optimizer_defaults", {}, dict[str, TrainOptimizerConfig], False))

        # sample settings
        data.append(("sample_definition_file_name", "training_samples/samples.json", str, False))
        data.append(("samples", None, list[SampleConfig], True))
        data.append(("sample_after", 10, int, False))
        data.append(("sample_after_unit", TimeUnit.MINUTE, TimeUnit, False))
        data.append(("sample_skip_first", 0, int, False))
        data.append(("sample_image_format", ImageFormat.JPG, ImageFormat, False))
        data.append(("sample_video_format", VideoFormat.MP4, VideoFormat, False))
        data.append(("sample_audio_format", AudioFormat.MP3, AudioFormat, False))
        data.append(("samples_to_tensorboard", True, bool, False))
        data.append(("non_ema_sampling", True, bool, False))

        # backup settings
        data.append(("backup_after", 30, int, False))
        data.append(("backup_after_unit", TimeUnit.MINUTE, TimeUnit, False))
        data.append(("rolling_backup", False, bool, False))
        data.append(("rolling_backup_count", 3, int, False))
        data.append(("backup_before_save", True, bool, False))
        data.append(("save_every", 0, int, False))
        data.append(("save_every_unit", TimeUnit.NEVER, TimeUnit, False))
        data.append(("save_skip_first", 0, int, False))

        # secrets
        secrets = SecretsConfig.default_values()
        data.append(("secrets", secrets, SecretsConfig, False))

        return TrainConfig(data)
