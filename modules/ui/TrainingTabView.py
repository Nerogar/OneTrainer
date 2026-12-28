from abc import ABC, abstractmethod

from modules.ui.OptimizerParamsWindowController import OptimizerParamsWindowController
from modules.ui.OptimizerParamsWindowView import OptimizerParamsWindowView
from modules.ui.SchedulerParamsWindowController import SchedulerParamsWindowController
from modules.ui.SchedulerParamsWindowView import SchedulerParamsWindowView
from modules.ui.TimestepDistributionWindowController import TimestepDistributionWindowController
from modules.ui.TimestepDistributionWindowView import TimestepDistributionWindowView
from modules.ui.TrainingTabController import TrainingTabController
from modules.util.enum.DataType import DataType
from modules.util.enum.EMAMode import EMAMode
from modules.util.enum.LearningRateScaler import LearningRateScaler
from modules.util.enum.LearningRateScheduler import LearningRateScheduler
from modules.util.enum.LossScaler import LossScaler
from modules.util.enum.LossWeight import LossWeight
from modules.util.enum.Optimizer import Optimizer
from modules.util.enum.TimestepDistribution import TimestepDistribution
from modules.util.ui import pyside6_components
from modules.util.ui.pyside6_util import QtABCMeta, fit_form
from modules.util.ui.validation_helpers import check_range, validate_resolution

from PySide6.QtWidgets import QScrollArea, QWidget


class BaseTrainingTabView(ABC):
    def __init__(self, components):
        self.components = components

    @abstractmethod
    def restore_optimizer_config(self, variable: str): pass

    @abstractmethod
    def open_optimizer_params(self): pass

    @abstractmethod
    def restore_scheduler(self, variable): pass

    @abstractmethod
    def open_scheduler_params(self): pass

    @abstractmethod
    def open_timestep_distribution(self): pass

    def build(self, column_0, column_1, column_2, controller, ui_state):
        model_type = controller.config.model_type
        if model_type.is_stable_diffusion():
            self.__setup_stable_diffusion_ui(column_0, column_1, column_2, controller, ui_state)
        if model_type.is_stable_diffusion_3():
            self.__setup_stable_diffusion_3_ui(column_0, column_1, column_2, controller, ui_state)
        elif model_type.is_stable_diffusion_xl():
            self.__setup_stable_diffusion_xl_ui(column_0, column_1, column_2, controller, ui_state)
        elif model_type.is_wuerstchen():
            self.__setup_wuerstchen_ui(column_0, column_1, column_2, controller, ui_state)
        elif model_type.is_pixart():
            self.__setup_pixart_alpha_ui(column_0, column_1, column_2, controller, ui_state)
        elif model_type.is_flux_1():
            self.__setup_flux_ui(column_0, column_1, column_2, controller, ui_state)
        elif model_type.is_flux_2():
            self.__setup_flux_2_ui(column_0, column_1, column_2, controller, ui_state)
        elif model_type.is_chroma():
            self.__setup_chroma_ui(column_0, column_1, column_2, controller, ui_state)
        elif model_type.is_qwen():
            self.__setup_qwen_ui(column_0, column_1, column_2, controller, ui_state)
        elif model_type.is_anima():
            self.__setup_anima_ui(column_0, column_1, column_2, controller, ui_state)
        elif model_type.is_krea2():
            self.__setup_krea2_ui(column_0, column_1, column_2, controller, ui_state)
        elif model_type.is_moss():
            self.__setup_moss_ui(column_0, column_1, column_2, controller, ui_state)
        elif model_type.is_sana():
            self.__setup_sana_ui(column_0, column_1, column_2, controller, ui_state)
        elif model_type.is_hunyuan_video():
            self.__setup_hunyuan_video_ui(column_0, column_1, column_2, controller, ui_state)
        elif model_type.is_hi_dream():
            self.__setup_hi_dream_ui(column_0, column_1, column_2, controller, ui_state)
        elif model_type.is_z_image():
            self.__setup_z_image_ui(column_0, column_1, column_2, controller, ui_state)
        elif model_type.is_ernie():
            self.__setup_ernie_ui(column_0, column_1, column_2, controller, ui_state)
        elif model_type.is_ideogram():
            self.__setup_ideogram_ui(column_0, column_1, column_2, controller, ui_state)

    def __setup_stable_diffusion_ui(self, column_0, column_1, column_2, controller, ui_state):
        self.__create_base_frame(column_0, 0, controller, ui_state)
        self.__create_text_encoder_frame(column_0, 1, ui_state, supports_layer_offloading=False)
        self.__create_embedding_frame(column_0, 2, ui_state)

        self.__create_base2_frame(column_1, 0, controller, ui_state, supports_circular_padding=True)
        self.__create_unet_frame(column_1, 1, ui_state)
        self.__create_noise_frame(column_1, 2, ui_state, supports_generalized_offset_noise=True)

        self.__create_masked_frame(column_2, 1, ui_state)
        self.__create_loss_frame(column_2, 2, controller, ui_state)
        self.__create_layer_frame(column_2, 3, controller, ui_state)

    def __setup_stable_diffusion_3_ui(self, column_0, column_1, column_2, controller, ui_state):
        self.__create_base_frame(column_0, 0, controller, ui_state)
        self.__create_text_encoder_n_frame(column_0, 1, ui_state, i=1, supports_include=True, supports_layer_offloading=False)
        self.__create_text_encoder_n_frame(column_0, 2, ui_state, i=2, supports_include=True, supports_layer_offloading=False)
        self.__create_text_encoder_n_frame(column_0, 3, ui_state, i=3, supports_include=True)
        self.__create_embedding_frame(column_0, 4, ui_state)

        self.__create_base2_frame(column_1, 0, controller, ui_state)
        self.__create_transformer_frame(column_1, 1, ui_state)
        self.__create_noise_frame(column_1, 2, ui_state)

        self.__create_masked_frame(column_2, 1, ui_state)
        self.__create_loss_frame(column_2, 2, controller, ui_state)
        self.__create_layer_frame(column_2, 3, controller, ui_state)

    def __setup_stable_diffusion_xl_ui(self, column_0, column_1, column_2, controller, ui_state):
        self.__create_base_frame(column_0, 0, controller, ui_state)
        self.__create_text_encoder_n_frame(column_0, 1, ui_state, i=1, supports_layer_offloading=False)
        self.__create_text_encoder_n_frame(column_0, 2, ui_state, i=2, supports_layer_offloading=False)
        self.__create_embedding_frame(column_0, 3, ui_state)

        self.__create_base2_frame(column_1, 0, controller, ui_state, supports_circular_padding=True)
        self.__create_unet_frame(column_1, 1, ui_state)
        self.__create_noise_frame(column_1, 2, ui_state, supports_generalized_offset_noise=True)

        self.__create_masked_frame(column_2, 1, ui_state)
        self.__create_loss_frame(column_2, 2, controller, ui_state)
        self.__create_layer_frame(column_2, 3, controller, ui_state)

    def __setup_wuerstchen_ui(self, column_0, column_1, column_2, controller, ui_state):
        self.__create_base_frame(column_0, 0, controller, ui_state)
        self.__create_text_encoder_frame(column_0, 1, ui_state, supports_layer_offloading=False)
        self.__create_embedding_frame(column_0, 2, ui_state)

        self.__create_base2_frame(column_1, 0, controller, ui_state, supports_circular_padding=True)
        self.__create_prior_frame(column_1, 1, ui_state)
        self.__create_noise_frame(column_1, 2, ui_state)

        self.__create_masked_frame(column_2, 0, ui_state)
        self.__create_loss_frame(column_2, 1, controller, ui_state)
        self.__create_layer_frame(column_2, 2, controller, ui_state)

    def __setup_pixart_alpha_ui(self, column_0, column_1, column_2, controller, ui_state):
        self.__create_base_frame(column_0, 0, controller, ui_state)
        self.__create_text_encoder_frame(column_0, 1, ui_state)
        self.__create_embedding_frame(column_0, 2, ui_state)

        self.__create_base2_frame(column_1, 0, controller, ui_state)
        self.__create_transformer_frame(column_1, 1, ui_state)
        self.__create_noise_frame(column_1, 2, ui_state)

        self.__create_masked_frame(column_2, 1, ui_state)
        self.__create_loss_frame(column_2, 2, controller, ui_state, supports_vb_loss=True)
        self.__create_layer_frame(column_2, 3, controller, ui_state)

    def __setup_flux_ui(self, column_0, column_1, column_2, controller, ui_state):
        self.__create_base_frame(column_0, 0, controller, ui_state)
        self.__create_text_encoder_n_frame(column_0, 1, ui_state, i=1, supports_include=True, supports_layer_offloading=False)
        self.__create_text_encoder_n_frame(column_0, 2, ui_state, i=2, supports_include=True, supports_sequence_length=True)
        self.__create_embedding_frame(column_0, 4, ui_state)

        self.__create_base2_frame(column_1, 0, controller, ui_state)
        self.__create_transformer_frame(column_1, 1, ui_state, supports_guidance_scale=True)
        self.__create_noise_frame(column_1, 2, ui_state, supports_dynamic_timestep_shifting=True)

        self.__create_masked_frame(column_2, 1, ui_state)
        self.__create_loss_frame(column_2, 2, controller, ui_state)
        self.__create_layer_frame(column_2, 3, controller, ui_state)

    def __setup_flux_2_ui(self, column_0, column_1, column_2, controller, ui_state):
        self.__create_base_frame(column_0, 0, controller, ui_state)
        self.__create_text_encoder_frame(column_0, 1, ui_state, supports_clip_skip=False, supports_training=False, supports_sequence_length=True)

        self.__create_base2_frame(column_1, 0, controller, ui_state)
        self.__create_transformer_frame(column_1, 1, ui_state, supports_guidance_scale=True, supports_force_attention_mask=False)
        self.__create_noise_frame(column_1, 2, ui_state, supports_dynamic_timestep_shifting=True)

        self.__create_masked_frame(column_2, 1, ui_state)
        self.__create_loss_frame(column_2, 2, controller, ui_state)
        self.__create_layer_frame(column_2, 3, controller, ui_state)

    def __setup_chroma_ui(self, column_0, column_1, column_2, controller, ui_state):
        self.__create_base_frame(column_0, 0, controller, ui_state)
        self.__create_text_encoder_frame(column_0, 1, ui_state)
        self.__create_embedding_frame(column_0, 4, ui_state)

        self.__create_base2_frame(column_1, 0, controller, ui_state)
        self.__create_transformer_frame(column_1, 1, ui_state, supports_guidance_scale=False, supports_force_attention_mask=False)
        self.__create_noise_frame(column_1, 2, ui_state)

        self.__create_masked_frame(column_2, 1, ui_state)
        self.__create_loss_frame(column_2, 2, controller, ui_state)
        self.__create_layer_frame(column_2, 3, controller, ui_state)

    def __setup_qwen_ui(self, column_0, column_1, column_2, controller, ui_state):
        self.__create_base_frame(column_0, 0, controller, ui_state)
        self.__create_text_encoder_frame(column_0, 1, ui_state, supports_clip_skip=False)

        self.__create_base2_frame(column_1, 0, controller, ui_state)
        self.__create_transformer_frame(column_1, 1, ui_state, supports_guidance_scale=False, supports_force_attention_mask=False)
        self.__create_noise_frame(column_1, 2, ui_state, supports_dynamic_timestep_shifting=True)

        self.__create_masked_frame(column_2, 1, ui_state)
        self.__create_loss_frame(column_2, 2, controller, ui_state)
        self.__create_layer_frame(column_2, 3, controller, ui_state)

    def __setup_anima_ui(self, column_0, column_1, column_2, controller, ui_state):
        self.__create_base_frame(column_0, 0, controller, ui_state)
        self.__create_text_encoder_frame(column_0, 1, ui_state, supports_clip_skip=False, supports_training=False)

        self.__create_base2_frame(column_1, 0, controller, ui_state)
        self.__create_transformer_frame(column_1, 1, ui_state, supports_guidance_scale=False, supports_force_attention_mask=False)
        self.__create_noise_frame(column_1, 2, ui_state, supports_dynamic_timestep_shifting=True)

        self.__create_masked_frame(column_2, 1, ui_state)
        self.__create_loss_frame(column_2, 2, controller, ui_state)
        self.__create_layer_frame(column_2, 3, controller, ui_state)

    def __setup_krea2_ui(self, column_0, column_1, column_2, controller, ui_state):
        self.__create_base_frame(column_0, 0, controller, ui_state)
        self.__create_text_encoder_frame(column_0, 1, ui_state, supports_clip_skip=False, supports_training=False)

        self.__create_base2_frame(column_1, 0, controller, ui_state)
        self.__create_transformer_frame(column_1, 1, ui_state, supports_guidance_scale=False, supports_force_attention_mask=False)
        self.__create_noise_frame(column_1, 2, ui_state, supports_dynamic_timestep_shifting=True)

        self.__create_masked_frame(column_2, 1, ui_state)
        self.__create_loss_frame(column_2, 2, controller, ui_state)
        self.__create_layer_frame(column_2, 3, controller, ui_state)

    def __setup_moss_ui(self, column_0, column_1, column_2, controller, ui_state):
        self.__create_base_frame(column_0, 0, controller, ui_state)
        self.__create_text_encoder_frame(column_0, 1, ui_state, supports_clip_skip=False, supports_training=False)
        self.__create_embedding_frame(column_0, 2, ui_state)

        self.__create_base2_frame(column_1, 0, controller, ui_state)
        self.__create_transformer_frame(column_1, 1, ui_state, supports_guidance_scale=False, supports_force_attention_mask=False)
        self.__create_noise_frame(column_1, 2, ui_state, supports_dynamic_timestep_shifting=True)

        self.__create_masked_frame(column_2, 1, ui_state)
        self.__create_loss_frame(column_2, 2, controller, ui_state)
        self.__create_layer_frame(column_2, 3, controller, ui_state)

    def __setup_z_image_ui(self, column_0, column_1, column_2, controller, ui_state):
        self.__create_base_frame(column_0, 0, controller, ui_state)
        self.__create_text_encoder_frame(column_0, 1, ui_state, supports_clip_skip=False, supports_training=False)

        self.__create_base2_frame(column_1, 0, controller, ui_state)
        self.__create_transformer_frame(column_1, 1, ui_state, supports_guidance_scale=False, supports_force_attention_mask=False)
        self.__create_noise_frame(column_1, 2, ui_state, supports_dynamic_timestep_shifting=True)

        self.__create_masked_frame(column_2, 1, ui_state)
        self.__create_loss_frame(column_2, 2, controller, ui_state)
        self.__create_layer_frame(column_2, 3, controller, ui_state)

    def __setup_ernie_ui(self, column_0, column_1, column_2, controller, ui_state):
        self.__create_base_frame(column_0, 0, controller, ui_state)
        self.__create_text_encoder_frame(column_0, 1, ui_state, supports_clip_skip=False, supports_training=False)

        self.__create_base2_frame(column_1, 0, controller, ui_state)
        self.__create_transformer_frame(column_1, 1, ui_state, supports_guidance_scale=False, supports_force_attention_mask=False)
        self.__create_noise_frame(column_1, 2, ui_state, supports_dynamic_timestep_shifting=True)

        self.__create_masked_frame(column_2, 1, ui_state)
        self.__create_loss_frame(column_2, 2, controller, ui_state)
        self.__create_layer_frame(column_2, 3, controller, ui_state)

    def __setup_ideogram_ui(self, column_0, column_1, column_2, controller, ui_state):
        self.__create_base_frame(column_0, 0, controller, ui_state)
        self.__create_text_encoder_frame(column_0, 1, ui_state, supports_clip_skip=False, supports_training=False, supports_dropout=False)

        self.__create_base2_frame(column_1, 0, controller, ui_state)
        self.__create_transformer_frame(column_1, 1, ui_state, supports_guidance_scale=False, supports_force_attention_mask=False)
        self.__create_unconditional_transformer_frame(column_1, 2, ui_state)
        self.__create_noise_frame(column_1, 3, ui_state, supports_dynamic_timestep_shifting=True)

        self.__create_masked_frame(column_2, 1, ui_state)
        self.__create_loss_frame(column_2, 2, controller, ui_state)
        self.__create_layer_frame(column_2, 3, controller, ui_state)

    def __setup_sana_ui(self, column_0, column_1, column_2, controller, ui_state):
        self.__create_base_frame(column_0, 0, controller, ui_state)
        self.__create_text_encoder_frame(column_0, 1, ui_state)
        self.__create_embedding_frame(column_0, 2, ui_state)

        self.__create_base2_frame(column_1, 0, controller, ui_state)
        self.__create_transformer_frame(column_1, 1, ui_state)
        self.__create_noise_frame(column_1, 2, ui_state)

        self.__create_masked_frame(column_2, 1, ui_state)
        self.__create_loss_frame(column_2, 2, controller, ui_state)
        self.__create_layer_frame(column_2, 3, controller, ui_state)

    def __setup_hunyuan_video_ui(self, column_0, column_1, column_2, controller, ui_state):
        self.__create_base_frame(column_0, 0, controller, ui_state)
        self.__create_text_encoder_n_frame(column_0, 1, ui_state, i=1, supports_include=True)
        self.__create_text_encoder_n_frame(column_0, 2, ui_state, i=2, supports_include=True, supports_layer_offloading=False)
        self.__create_embedding_frame(column_0, 4, ui_state)

        self.__create_base2_frame(column_1, 0, controller, ui_state, video_training_enabled=True)
        self.__create_transformer_frame(column_1, 1, ui_state, supports_guidance_scale=True)
        self.__create_noise_frame(column_1, 2, ui_state)

        self.__create_masked_frame(column_2, 1, ui_state)
        self.__create_loss_frame(column_2, 2, controller, ui_state)
        self.__create_layer_frame(column_2, 3, controller, ui_state)

    def __setup_hi_dream_ui(self, column_0, column_1, column_2, controller, ui_state):
        self.__create_base_frame(column_0, 0, controller, ui_state)
        self.__create_text_encoder_n_frame(column_0, 1, ui_state, i=1, supports_include=True, supports_layer_offloading=False)
        self.__create_text_encoder_n_frame(column_0, 2, ui_state, i=2, supports_include=True, supports_layer_offloading=False)
        self.__create_text_encoder_n_frame(column_0, 3, ui_state, i=3, supports_include=True)
        self.__create_text_encoder_n_frame(column_0, 4, ui_state, i=4, supports_include=True, supports_layer_skip=False)
        self.__create_embedding_frame(column_0, 5, ui_state)

        self.__create_base2_frame(column_1, 0, controller, ui_state, video_training_enabled=True)
        self.__create_transformer_frame(column_1, 1, ui_state)
        self.__create_noise_frame(column_1, 2, ui_state)

        self.__create_masked_frame(column_2, 1, ui_state)
        self.__create_loss_frame(column_2, 2, controller, ui_state)
        self.__create_layer_frame(column_2, 3, controller, ui_state)

    def __create_base_frame(self, master, row, controller, ui_state):
        frame = self.components.section_frame(master, row)

        # optimizer
        self.components.label(frame, 0, 0, "Optimizer",
                              tooltip="The type of optimizer")
        self.components.options_adv(frame, 0, 1, [str(x) for x in Optimizer.available()], ui_state, "optimizer.optimizer",
                                    command=self.restore_optimizer_config,
                                    adv_command=self.open_optimizer_params, fit_to_selection=True)

        # learning rate scheduler
        # Wackiness will ensue when reloading configs if we don't check and clear this first.
        if hasattr(self, "lr_scheduler_comp"):
            delattr(self, "lr_scheduler_comp")
            delattr(self, "lr_scheduler_adv_comp")
        self.components.label(frame, 1, 0, "LR Scheduler",
                              tooltip="Learning rate scheduler that automatically changes the learning rate during training")
        _, d = self.components.options_adv(frame, 1, 1, [str(x) for x in list(LearningRateScheduler)], ui_state,
                                           "learning_rate_scheduler",
                                           command=self.restore_scheduler,
                                           adv_command=self.open_scheduler_params, fit_to_selection=True)
        self.lr_scheduler_comp = d['component']
        self.lr_scheduler_adv_comp = d['button_component']
        # Initial call requires the presence of self.lr_scheduler_adv_comp.
        self.restore_scheduler(ui_state.get_var("learning_rate_scheduler").get())

        # learning rate
        self.components.label(frame, 2, 0, "Learning Rate (LR)",
                              tooltip="The base learning rate")
        self.components.entry(frame, 2, 1, ui_state, "learning_rate", max_width=7, required=True)

        # learning rate warmup steps
        self.components.label(frame, 3, 0, "LR Warmup Steps",
                              tooltip="The number of steps it takes to gradually increase the learning rate from 0 to the specified learning rate. Values >1 are interpeted as a fixed number of steps, values <=1 are intepreted as a percentage of the total training steps (ex. 0.2 = 20% of the total step count)")
        self.components.entry(frame, 3, 1, ui_state, "learning_rate_warmup_steps", max_width=7)

        # learning rate min factor
        self.components.label(frame, 4, 0, "LR Min Factor",
                              tooltip="Unit = float. Method = percentage. For a factor of 0.1, the final LR will be 10% of the initial LR. If the initial LR is 1e-4, the final LR will be 1e-5.")
        self.components.entry(frame, 4, 1, ui_state, "learning_rate_min_factor", max_width=7,
                              extra_validate=check_range(lower=0, upper=0.99, message="Learning rate min factor must be between 0 and 0.99"))

        # learning rate cycles
        self.components.label(frame, 5, 0, "LR Cycles",
                              tooltip="The number of learning rate cycles. This is only applicable if the learning rate scheduler supports cycles")
        self.components.entry(frame, 5, 1, ui_state, "learning_rate_cycles", max_width=7)

        # epochs
        self.components.label(frame, 6, 0, "Epochs",
                              tooltip="The number of epochs for a full training run")
        self.components.entry(frame, 6, 1, ui_state, "epochs", max_width=7, required=True)

        # batch size
        self.components.label(frame, 7, 0, "Local Batch Size",
                              tooltip="The batch size of one training step. If you use multiple GPUs, this is the batch size of each GPU (local batch size).")
        self.components.entry(frame, 7, 1, ui_state, "batch_size", max_width=7, required=True)

        # accumulation steps
        self.components.label(frame, 8, 0, "Accumulation Steps",
                              tooltip="Number of accumulation steps. Increase this number to trade batch size for training speed")
        self.components.entry(frame, 8, 1, ui_state, "gradient_accumulation_steps", max_width=7, required=True)

        # Learning Rate Scaler
        self.components.label(frame, 9, 0, "LR Scaler",
                              tooltip="Selects the type of learning rate scaling to use during training. Functionally equated as: LR * SQRT(selection)")
        self.components.options(frame, 9, 1, [str(x) for x in list(LearningRateScaler)], ui_state,
                                "learning_rate_scaler", fit_to_selection=True)

        # clip grad norm
        self.components.label(frame, 10, 0, "Clip Grad Norm",
                              tooltip="Clips the gradient norm. Leave empty to disable gradient clipping.")
        self.components.entry(frame, 10, 1, ui_state, "clip_grad_norm", max_width=7)

    def __create_base2_frame(self, master, row, controller, ui_state, video_training_enabled: bool = False,
                              supports_circular_padding: bool = False):
        frame = self.components.section_frame(master, row)
        row = 0

        # attention mechanism
        self.components.label(frame, row, 0, "Attention",
                              tooltip="The attention mechanism used during training. Use `torch SDPA` on linux. On windows, `flash-attn` can be faster, but it has to be installed manually and does not support all models. `torch cuDNN` is an alternative backend some models require or benefit from.")
        self.components.options_kv(frame, row, 1, controller.get_attention_mechanisms(), ui_state,
                                   "attention_mechanism")
        row += 1

        # ema
        self.components.label(frame, row, 0, "EMA",
                              tooltip="EMA averages the training progress over many steps, better preserving different concepts in big datasets")
        self.components.options(frame, row, 1, [str(x) for x in list(EMAMode)], ui_state, "ema", max_width=7)
        row += 1

        # ema decay
        self.components.label(frame, row, 0, "EMA Decay",
                              tooltip="Decay parameter of the EMA model. Higher numbers will average more steps. For datasets of hundreds or thousands of images, set this to 0.9999. For smaller datasets, set it to 0.999 or even 0.998")
        self.components.entry(frame, row, 1, ui_state, "ema_decay", max_width=7,
                              extra_validate=check_range(lower=0.5, upper=1,
                                                        message="EMA decay must be between 0.5 and 1"))
        row += 1

        # ema update step interval
        self.components.label(frame, row, 0, "EMA Update Step Interval",
                              tooltip="Number of steps between EMA update steps")
        self.components.entry(frame, row, 1, ui_state, "ema_update_step_interval", max_width=7)
        row += 1

        # ema stochastic rounding
        self.components.label(frame, row, 0, "EMA Stochastic Rounding",
                              tooltip="Enables stochastic rounding for BFloat16 EMA. Intended for full-finetuning unless you modified LoRA weights to bf16.")
        self.components.switch(frame, row, 1, ui_state, "ema_stochastic_rounding")
        row += 1

        # train dtype
        self.components.label(frame, row, 0, "Train Data Type",
                              tooltip="The mixed precision data type used for training. This can increase training speed, but reduces precision")
        self.components.options_kv(frame, row, 1, [
            ("float32", DataType.FLOAT_32),
            ("float16", DataType.FLOAT_16),
            ("bfloat16", DataType.BFLOAT_16),
            ("tfloat32", DataType.TFLOAT_32),
        ], ui_state, "train_dtype")
        row += 1

        # fallback train dtype
        self.components.label(frame, row, 0, "Fallback Train Data Type",
                              tooltip="The mixed precision data type used for training stages that don't support float16 data types. This can increase training speed, but reduces precision")
        self.components.options_kv(frame, row, 1, [
            ("float32", DataType.FLOAT_32),
            ("bfloat16", DataType.BFLOAT_16),
        ], ui_state, "fallback_train_dtype")
        row += 1

        # autocast cache
        self.components.label(frame, row, 0, "Autocast Cache",
                              tooltip="Enables the autocast cache. Disabling this reduces memory usage, but increases training time")
        self.components.switch(frame, row, 1, ui_state, "enable_autocast_cache")
        row += 1

        # resolution
        self.components.label(frame, row, 0, "Resolution",
                              tooltip="The resolution used for training. Optionally specify multiple resolutions separated by a comma, or a single exact resolution in the format <width>x<height>")
        self.components.entry(frame, row, 1, ui_state, "resolution", max_width=22, required=True,
                              extra_validate=validate_resolution())
        row += 1

        # frames
        if video_training_enabled:
            self.components.label(frame, row, 0, "Frames",
                                  tooltip="The number of frames used for training.")
            self.components.entry(frame, row, 1, ui_state, "frames", required=True)
            row += 1

        # force circular padding
        if supports_circular_padding:
            self.components.label(frame, row, 0, "Force Circular Padding",
                                  tooltip="Enables circular padding for all conv layers to better train seamless images")
            self.components.switch(frame, row, 1, ui_state, "force_circular_padding")

    def __create_offloading_widgets(self, frame, row, ui_state, part, supports_checkpointing=True,
                                    supports_activation_offloading=False, supports_layer_offloading=True):
        if supports_checkpointing:
            self.components.label(frame, row, 0, "Gradient Checkpointing",
                                  tooltip="Enables gradient checkpointing for this component. Reduces VRAM usage at the cost of training speed")
            self.components.switch(frame, row, 1, ui_state, f"{part}.gradient_checkpointing")
            row += 1

        if supports_layer_offloading:
            self.components.label(frame, row, 0, "Layer Offload Fraction",
                                  tooltip="Fraction of this component's layers to offload to CPU to reduce VRAM usage. Increases training time and RAM usage. 0=disabled, 1=all layers")
            self.components.entry(frame, row, 1, ui_state, f"{part}.offload_fraction", max_width=7)
            row += 1

            self.components.label(frame, row, 0, "Simplex Offloading",
                                  tooltip="Holds this component's weights in a single RAM buffer, so an offloaded layer never has to be copied back to RAM. Faster, but costs RAM for the whole component instead of only its offloaded layers. Not available for a fully fine-tuned component.")
            self.components.switch(frame, row, 1, ui_state, f"{part}.simplex_offloading")
            row += 1

        if supports_activation_offloading:
            self.components.label(frame, row, 0, "Offload Activations",
                                  tooltip="Offloads this component's activations to CPU during training to reduce VRAM usage")
            self.components.switch(frame, row, 1, ui_state, f"{part}.activation_offloading")
            row += 1

        self.components.label(frame, row, 0, "Cache In RAM",
                              tooltip="Keeps this model part's streamed weights in RAM between uses instead of re-reading them from disk on every use, trading RAM for loading speed. Only has an effect when \"Stream From Disk\" (model page) is enabled.")
        self.components.switch(frame, row, 1, ui_state, f"{part}.cache_in_ram")
        row += 1

        return row

    def __create_text_encoder_frame(self, master, row, ui_state, supports_clip_skip=True, supports_training=True,
                                    supports_sequence_length=False, supports_dropout=True, supports_layer_offloading=True):
        frame = self.components.section_frame(master, row)
        row = 0

        if supports_training:
            self.components.label(frame, row, 0, "Train Text Encoder",
                                  tooltip="Enables training the text encoder model")
            self.components.switch(frame, row, 1, ui_state, "text_encoder.train")
            row += 1
        else:
            # no Train switch to act as the frame's header, so add an explicit one
            self.components.header_label(frame, row, 0, "Text Encoder")
            row += 1

        row = self.__create_offloading_widgets(frame, row, ui_state, "text_encoder", supports_checkpointing=supports_training,
                                               supports_layer_offloading=supports_layer_offloading)

        if supports_dropout:
            # dropout
            self.components.label(frame, row, 0, "Caption Dropout Probability",
                                  tooltip="The Probability for dropping the text encoder conditioning")
            self.components.entry(frame, row, 1, ui_state, "text_encoder.dropout_probability", max_width=7)
            row += 1

        if supports_training:
            # train text encoder epochs
            self.components.label(frame, row, 0, "Stop Training After",
                                  tooltip="When to stop training the text encoder")
            self.components.time_entry(frame, row, 1, ui_state, "text_encoder.stop_training_after",
                                       "text_encoder.stop_training_after_unit", supports_time_units=False)
            row += 1

            # text encoder learning rate
            self.components.label(frame, row, 0, "Text Encoder Learning Rate",
                                  tooltip="The learning rate of the text encoder. Overrides the base learning rate")
            self.components.entry(frame, row, 1, ui_state, "text_encoder.learning_rate")
            row += 1

        if supports_clip_skip:
            # text encoder layer skip (clip skip)
            self.components.label(frame, row, 0, "Clip Skip",
                                  tooltip="The number of additional clip layers to skip. 0 = the model default")
            self.components.entry(frame, row, 1, ui_state, "text_encoder_layer_skip")
            row += 1

        if supports_sequence_length:
            # text encoder sequence length
            self.components.label(frame, row, 0, "Text Encoder Sequence Length",
                                  tooltip="Number of tokens for captions")
            self.components.entry(frame, row, 1, ui_state, "text_encoder_sequence_length")
            row += 1

    def __create_text_encoder_n_frame(
            self,
            master,
            row: int,
            ui_state,
            i: int,
            supports_include: bool = False,
            supports_layer_skip: bool = True,
            supports_sequence_length: bool = False,
            supports_layer_offloading: bool = True,
    ):
        frame = self.components.section_frame(master, row)
        row = 0

        suffix = f"_{i}" if i > 1 else ""

        if supports_include:
            # include text encoder
            self.components.label(frame, row, 0, f"Include Text Encoder {i}",
                                  tooltip=f"Includes text encoder {i} in the training run")
            self.components.switch(frame, row, 1, ui_state, f"text_encoder{suffix}.include")
            row += 1

        # train text encoder
        self.components.label(frame, row, 0, f"Train Text Encoder {i}",
                              tooltip=f"Enables training the text encoder {i} model")
        self.components.switch(frame, row, 1, ui_state, f"text_encoder{suffix}.train")
        row += 1

        row = self.__create_offloading_widgets(frame, row, ui_state, f"text_encoder{suffix}",
                                               supports_layer_offloading=supports_layer_offloading)

        # train text encoder embedding
        self.components.label(frame, row, 0, f"Train Text Encoder {i} Embedding",
                              tooltip=f"Enables training embeddings for the text encoder {i} model")
        self.components.switch(frame, row, 1, ui_state, f"text_encoder{suffix}.train_embedding")
        row += 1

        # dropout
        self.components.label(frame, row, 0, "Dropout Probability",
                              tooltip=f"The Probability for dropping the text encoder {i} conditioning")
        self.components.entry(frame, row, 1, ui_state, f"text_encoder{suffix}.dropout_probability", max_width=7)
        row += 1

        # train text encoder epochs
        self.components.label(frame, row, 0, "Stop Training After",
                              tooltip=f"When to stop training the text encoder {i}")
        self.components.time_entry(frame, row, 1, ui_state, f"text_encoder{suffix}.stop_training_after",
                                   f"text_encoder{suffix}.stop_training_after_unit", supports_time_units=False)
        row += 1

        # text encoder learning rate
        self.components.label(frame, row, 0, f"Text Encoder {i} Learning Rate",
                              tooltip=f"The learning rate of the text encoder {i}. Overrides the base learning rate")
        self.components.entry(frame, row, 1, ui_state, f"text_encoder{suffix}.learning_rate")
        row += 1

        if supports_layer_skip:
            # text encoder layer skip (clip skip)
            self.components.label(frame, row, 0, f"Text Encoder {i} Clip Skip",
                                  tooltip="The number of additional clip layers to skip. 0 = the model default")
            self.components.entry(frame, row, 1, ui_state, f"text_encoder{suffix}_layer_skip")
            row += 1

        if supports_sequence_length:
            # text encoder sequence length
            self.components.label(frame, row, 0, f"Text Encoder {i} Sequence Length",
                                  tooltip="Overrides the number of tokens used for captions. If empty, the model default is used, which is 512 on Flux. Comfy samples with 256 tokens though. 77 is the default only for backwards compatibility.")
            self.components.entry(frame, row, 1, ui_state, f"text_encoder{suffix}_sequence_length")
            row += 1

    def __create_embedding_frame(self, master, row, ui_state):
        frame = self.components.section_frame(master, row)

        # embedding learning rate
        self.components.label(frame, 0, 0, "Embeddings Learning Rate",
                              tooltip="The learning rate of embeddings. Overrides the base learning rate")
        self.components.entry(frame, 0, 1, ui_state, "embedding_learning_rate")

        # preserve embedding norm
        self.components.label(frame, 1, 0, "Preserve Embedding Norm",
                              tooltip="Rescales each trained embedding to the median embedding norm")
        self.components.switch(frame, 1, 1, ui_state, "preserve_embedding_norm")

    def __create_unet_frame(self, master, row, ui_state):
        frame = self.components.section_frame(master, row)
        row = 0

        # train unet
        self.components.label(frame, row, 0, "Train UNet",
                              tooltip="Enables training the UNet model")
        self.components.switch(frame, row, 1, ui_state, "unet.train")
        row += 1

        row = self.__create_offloading_widgets(frame, row, ui_state, "unet", supports_layer_offloading=False)

        # train unet epochs
        self.components.label(frame, row, 0, "Stop Training After",
                              tooltip="When to stop training the UNet")
        self.components.time_entry(frame, row, 1, ui_state, "unet.stop_training_after", "unet.stop_training_after_unit",
                                   supports_time_units=False)
        row += 1

        # unet learning rate
        self.components.label(frame, row, 0, "UNet Learning Rate",
                              tooltip="The learning rate of the UNet. Overrides the base learning rate")
        self.components.entry(frame, row, 1, ui_state, "unet.learning_rate", max_width=7)
        row += 1

        # rescale noise scheduler to zero terminal SNR
        self.components.label(frame, row, 0, "Rescale Noise Scheduler + V-pred",
                              tooltip="Rescales the noise scheduler to a zero terminal signal to noise ratio and switches the model to a v-prediction target",
                              wraplength=130)
        self.components.switch(frame, row, 1, ui_state, "rescale_noise_scheduler_to_zero_terminal_snr")
        row += 1

    def __create_prior_frame(self, master, row, ui_state):
        frame = self.components.section_frame(master, row)
        row = 0

        # train prior
        self.components.label(frame, row, 0, "Train Prior",
                              tooltip="Enables training the Prior model")
        self.components.switch(frame, row, 1, ui_state, "prior.train")
        row += 1

        row = self.__create_offloading_widgets(frame, row, ui_state, "prior", supports_layer_offloading=False)

        # train prior epochs
        self.components.label(frame, row, 0, "Stop Training After",
                              tooltip="When to stop training the Prior")
        self.components.time_entry(frame, row, 1, ui_state, "prior.stop_training_after",
                                   "prior.stop_training_after_unit", supports_time_units=False)
        row += 1

        # prior learning rate
        self.components.label(frame, row, 0, "Prior Learning Rate",
                              tooltip="The learning rate of the Prior. Overrides the base learning rate")
        self.components.entry(frame, row, 1, ui_state, "prior.learning_rate")
        row += 1

    def __create_transformer_frame(self, master, row, ui_state, supports_guidance_scale: bool = False,
                                   supports_force_attention_mask: bool = True):
        frame = self.components.section_frame(master, row)
        row = 0

        # train transformer
        self.components.label(frame, row, 0, "Train Transformer",
                              tooltip="Enables training the Transformer model")
        self.components.switch(frame, row, 1, ui_state, "transformer.train")
        row += 1

        row = self.__create_offloading_widgets(frame, row, ui_state, "transformer", supports_activation_offloading=True)

        # train transformer epochs
        self.components.label(frame, row, 0, "Stop Training After",
                              tooltip="When to stop training the Transformer")
        self.components.time_entry(frame, row, 1, ui_state, "transformer.stop_training_after",
                                   "transformer.stop_training_after_unit", supports_time_units=False)
        row += 1

        # transformer learning rate
        self.components.label(frame, row, 0, "Transformer Learning Rate",
                              tooltip="The learning rate of the Transformer. Overrides the base learning rate")
        self.components.entry(frame, row, 1, ui_state, "transformer.learning_rate", max_width=7)
        row += 1

        if supports_force_attention_mask:
            # transformer learning rate
            self.components.label(frame, row, 0, "Force Attention Mask",
                                  tooltip="Force enables passing of a text embedding attention mask to the transformer. This can improve training on shorter captions.")
            self.components.switch(frame, row, 1, ui_state, "transformer.attention_mask")
            row += 1

        if supports_guidance_scale:
            # guidance scale
            self.components.label(frame, row, 0, "Guidance Scale",
                                  tooltip="The guidance scale of guidance distilled models passed to the transformer during training.")
            self.components.entry(frame, row, 1, ui_state, "transformer.guidance_scale")
            row += 1

    def __create_unconditional_transformer_frame(self, master, row, ui_state):
        frame = self.components.section_frame(master, row)
        row = 0

        # include unconditional transformer
        self.components.label(frame, row, 0, "Include Unconditional Transformer",
                              tooltip="Loads the dedicated unconditional transformer used for the negative branch of CFG "
                                      "during sampling. If disabled, CFG above 1.0 still works by running an empty prompt "
                                      "through the conditional transformer instead, at reduced VRAM and load time")
        self.components.switch(frame, row, 1, ui_state, "unconditional_transformer.include")
        row += 1

        row = self.__create_offloading_widgets(frame, row, ui_state, "unconditional_transformer", supports_checkpointing=False)

    def __create_noise_frame(self, master, row, ui_state,
                              supports_generalized_offset_noise: bool = False,
                              supports_dynamic_timestep_shifting: bool = False):
        frame = self.components.section_frame(master, row)
        row = 0

        # offset noise weight
        self.components.label(frame, row, 0, "Offset Noise Weight",
                              tooltip="The weight of offset noise added to each training step")
        self.components.entry(frame, row, 1, ui_state, "offset_noise_weight", max_width=7)
        row += 1

        if supports_generalized_offset_noise:
            # generalized offset noise weight
            self.components.label(frame, row, 0, "Generalized Offset Noise",
                                  tooltip="Per-timestep 'brightness knob' instead of a fixed offset - steadier training, better starts, and improved very dark/bright images. Compatible with V-pred and Eps-pred. Start with 0.02 and adjust as needed.",
                                  wraplength=130)
            self.components.switch(frame, row, 1, ui_state, "generalized_offset_noise")
            row += 1

        # perturbation noise weight
        self.components.label(frame, row, 0, "Perturbation Noise Weight",
                              tooltip="The weight of perturbation noise added to each training step")
        self.components.entry(frame, row, 1, ui_state, "perturbation_noise_weight", max_width=7)
        row += 1

        # timestep distribution
        self.components.label(frame, row, 0, "Timestep Distribution",
                              tooltip="Selects the function to sample timesteps during training",
                              wide_tooltip=True)
        self.components.options_adv(frame, row, 1, [str(x) for x in list(TimestepDistribution)], ui_state,
                                    "timestep_distribution",
                                    adv_command=self.open_timestep_distribution)
        row += 1

        # min noising strength
        self.components.label(frame, row, 0, "Min Noising Strength",
                              tooltip="Specifies the minimum noising strength used during training. This can help to improve composition, but prevents finer details from being trained")
        self.components.entry(frame, row, 1, ui_state, "min_noising_strength", max_width=7, required=True)
        row += 1

        # max noising strength
        self.components.label(frame, row, 0, "Max Noising Strength",
                              tooltip="Specifies the maximum noising strength used during training. This can be useful to reduce overfitting, but also reduces the impact of training samples on the overall image composition")
        self.components.entry(frame, row, 1, ui_state, "max_noising_strength", max_width=7, required=True)
        row += 1

        # noising weight
        self.components.label(frame, row, 0, "Noising Weight",
                              tooltip="Controls the weight parameter of the timestep distribution function. Use the preview to see more details.")
        self.components.entry(frame, row, 1, ui_state, "noising_weight", max_width=7, required=True)
        row += 1

        # noising bias
        self.components.label(frame, row, 0, "Noising Bias",
                              tooltip="Controls the bias parameter of the timestep distribution function. Use the preview to see more details.")
        self.components.entry(frame, row, 1, ui_state, "noising_bias", max_width=7, required=True)
        row += 1

        # timestep shift
        self.components.label(frame, row, 0, "Timestep Shift",
                              tooltip="Shift the timestep distribution. Use the preview to see more details.")
        self.components.entry(frame, row, 1, ui_state, "timestep_shift", max_width=7, required=True)
        row += 1

        if supports_dynamic_timestep_shifting:
            # dynamic timestep shifting
            self.components.label(frame, row, 0, "Dynamic Timestep Shifting",
                                  tooltip="Dynamically shift the timestep distribution based on resolution. If enabled, the shifting parameters are taken from the model's scheduler configuration and Timestep Shift is ignored. For Ideogram, the shifting instead follows the model's own resolution-aware sampling schedule. Note: For Z-Image, the dynamic shifting parameters are likely wrong and unknown. Use with care or set your own, fixed shift.", wide_tooltip=True)
            self.components.switch(frame, row, 1, ui_state, "dynamic_timestep_shifting")
            row += 1

        # CEP gamma
        self.components.label(frame, row, 0, "CEP Gamma",
                              tooltip="Conditional Embedding Perturbation. Inject a slight noise into the TEs outputs to enhance the quality, diversity, and fidelity of the generated images. Gamma controls perturbation noise magnitude, recommended value: 2. Range of 0-15")
        self.components.entry(frame, row, 1, ui_state, "cep_gamma", max_width=7, required=True,
                              extra_validate=check_range(lower=0, upper=15, message="CEP Gamma must be between 0 and 15"))
        row += 1

    def __create_masked_frame(self, master, row, ui_state):
        frame = self.components.section_frame(master, row)

        # Masked Training
        self.components.label(frame, 0, 0, "Masked Training",
                              tooltip="Masks the training samples to let the model focus on certain parts of the image. When enabled, one mask image is loaded for each training sample.")
        self.components.switch(frame, 0, 1, ui_state, "masked_training")

        # unmasked probability
        self.components.label(frame, 1, 0, "Unmasked Probability",
                              tooltip="When masked training is enabled, specifies the number of training steps done on unmasked samples")
        self.components.entry(frame, 1, 1, ui_state, "unmasked_probability", max_width=7,
                              extra_validate=check_range(lower=0, upper=1, message="Unmasked probability must be between 0 and 1"))

        # unmasked weight
        self.components.label(frame, 2, 0, "Unmasked Weight",
                              tooltip="When masked training is enabled, specifies the loss weight of areas outside the masked region")
        self.components.entry(frame, 2, 1, ui_state, "unmasked_weight", max_width=7,
                              extra_validate=check_range(lower=0, upper=1, message="Unmasked weight must be between 0 and 1"))

        # normalize masked area loss
        self.components.label(frame, 3, 0, "Normalize Masked Area Loss",
                              tooltip="When masked training is enabled, normalizes the loss for each sample based on the sizes of the masked region")
        self.components.switch(frame, 3, 1, ui_state, "normalize_masked_area_loss")

        # masked prior preservation
        self.components.label(frame, 4, 0, "Masked Prior Preservation Weight",
                              tooltip="Preserves regions outside the mask using the original untrained model output as a target. Only available for LoRA training. If enabled, use a low unmasked weight.")
        self.components.entry(frame, 4, 1, ui_state, "masked_prior_preservation_weight", max_width=7,
                              extra_validate=check_range(lower=0, upper=1, message="Masked prior preservation weight must be between 0 and 1"))

        # use custom conditioning image
        self.components.label(frame, 5, 0, "Custom Conditioning Image",
                              tooltip="When custom conditioning image is enabled, will use png postfix with -condlabel instead of automatically generated.It's suitable for special scenarios, such as object removal, allowing the model to learn a certain behavior concept")
        self.components.switch(frame, 5, 1, ui_state, "custom_conditioning_image")

    def __create_loss_frame(self, master, row, controller, ui_state,
                            supports_vb_loss: bool = False):
        frame = self.components.section_frame(master, row)

        # MSE Strength
        self.components.label(frame, 0, 0, "MSE Strength",
                              tooltip="Mean Squared Error strength for custom loss settings. Strengths should generally sum to 1.")
        self.components.entry(frame, 0, 1, ui_state, "mse_strength", max_width=7, required=True)

        # MAE Strength
        self.components.label(frame, 1, 0, "MAE Strength",
                              tooltip="Mean Absolute Error strength for custom loss settings. Strengths should generally sum to 1.")
        self.components.entry(frame, 1, 1, ui_state, "mae_strength", max_width=7, required=True)

        # log-cosh Strength
        self.components.label(frame, 2, 0, "log-cosh Strength",
                              tooltip="Log - Hyperbolic cosine Error strength for custom loss settings. Strengths should generally sum to 1.")
        self.components.entry(frame, 2, 1, ui_state, "log_cosh_strength", max_width=7, required=True)

        # Huber Strength
        self.components.label(frame, 3, 0, "Huber Strength",
                              tooltip="Huber loss strength for custom loss settings. Less sensitive to outliers than MSE. Strengths should generally sum to 1.")
        self.components.entry(frame, 3, 1, ui_state, "huber_strength", max_width=7, required=True)

        # Huber Delta
        self.components.label(frame, 4, 0, "Huber Delta",
                              tooltip="Delta parameter for huber loss")
        self.components.entry(frame, 4, 1, ui_state, "huber_delta", max_width=7, required=True)

        if supports_vb_loss:
            # VB Strength
            self.components.label(frame, 5, 0, "VB Strength",
                                  tooltip="Variational lower-bound strength for custom loss settings. Should be set to 1 for variational diffusion models")
            self.components.entry(frame, 5, 1, ui_state, "vb_loss_strength", max_width=7, required=True)

        # Loss Weight function
        self.components.label(frame, 6, 0, "Loss Weight Function",
                              tooltip="Choice of loss weight function. Can help the model learn details more accurately.")
        self.components.options(frame, 6, 1, [str(x) for x in list(LossWeight)
                                              if x.supports_flow_matching() == controller.is_flow_matching()
                                              or x == LossWeight.CONSTANT
                                              ],
                                ui_state, "loss_weight_fn")

        row = 7

        # Loss weight strength
        if not controller.is_flow_matching():
            self.components.label(frame, row, 0, "Gamma",
                                  tooltip="Inverse strength of loss weighting. Range: 1-20, only applies to Min SNR and P2.")
            self.components.entry(frame, row, 1, ui_state, "loss_weight_strength", max_width=7,
                                  extra_validate=check_range(lower=1, upper=20, message="Gamma must be between 1 and 20"))
            row += 1

        # Loss Scaler
        self.components.label(frame, row, 0, "Loss Scaler",
                              tooltip="Selects the type of loss scaling to use during training. Functionally equated as: Loss * selection")
        self.components.options(frame, row, 1, [str(x) for x in list(LossScaler)], ui_state, "loss_scaler")
        row += 1

    def __create_layer_frame(self, master, row, controller, ui_state):
        presets = controller.get_layer_presets()
        self.components.layer_filter_entry(master, row, 0, ui_state,
                                           preset_var_name="layer_filter_preset", presets=presets,
                                           preset_label="Layer Filter",
                                           preset_tooltip="Select a preset defining which layers to train, or select 'Custom' to define your own.\nA blank 'custom' field or 'Full' will train all layers.",
                                           entry_var_name="layer_filter",
                                           entry_tooltip="Comma-separated list of diffusion layers to train. Regular expressions (if toggled) are supported. Any model layer with a matching name will be trained",
                                           regex_var_name="layer_filter_regex",
                                           regex_tooltip="If enabled, layer filter patterns are interpreted as regular expressions. Otherwise, simple substring matching is used.",
                                           )


class TrainingTabView(BaseTrainingTabView, QWidget, metaclass=QtABCMeta):

    def __init__(self, master, controller: TrainingTabController, ui_state):
        QWidget.__init__(self, master)
        BaseTrainingTabView.__init__(self, pyside6_components)

        self.master = master
        self.controller = controller
        self.ui_state = ui_state
        self.scroll_frame = None
        self.refresh_ui()

    def refresh_ui(self):
        if self.scroll_frame is not None:
            self.scroll_frame.hide()
            self.scroll_frame.deleteLater()

        scroll = QScrollArea(self)
        scroll.setWidgetResizable(True)
        pyside6_components._layout(self).addWidget(scroll, 0, 0)
        self.scroll_frame = scroll

        frame = QWidget()
        scroll.setWidget(frame)

        lo = pyside6_components._layout(frame)
        lo.setContentsMargins(pyside6_components.PAD, pyside6_components.PAD, pyside6_components.PAD, pyside6_components.PAD)
        lo.setColumnStretch(0, 1)
        lo.setColumnStretch(1, 1)
        lo.setColumnStretch(2, 1)

        column_0 = QWidget(frame)
        pyside6_components._layout(frame).addWidget(column_0, 0, 0)
        pyside6_components._layout(column_0).setColumnStretch(0, 1)

        column_1 = QWidget(frame)
        pyside6_components._layout(frame).addWidget(column_1, 0, 1)
        pyside6_components._layout(column_1).setColumnStretch(0, 1)

        column_2 = QWidget(frame)
        pyside6_components._layout(frame).addWidget(column_2, 0, 2)
        pyside6_components._layout(column_2).setColumnStretch(0, 1)

        self.build(column_0, column_1, column_2, self.controller, self.ui_state)
        fit_form(frame)

        for col_widget in (column_0, column_1, column_2):
            lo = pyside6_components._layout(col_widget)
            lo.setRowStretch(lo.rowCount(), 1)

    def restore_optimizer_config(self, variable: str):
        self.controller.restore_optimizer_config(self.ui_state)

    def restore_scheduler(self, variable: str):
        if not hasattr(self, 'lr_scheduler_adv_comp'):
            return
        self.lr_scheduler_adv_comp.setEnabled(self.controller.is_custom_scheduler_value(variable))

    def open_optimizer_params(self):
        OptimizerParamsWindowView(self, OptimizerParamsWindowController(self.controller.config), self.ui_state).exec()

    def open_scheduler_params(self):
        SchedulerParamsWindowView(self, SchedulerParamsWindowController(self.controller.config), self.ui_state).exec()

    def open_timestep_distribution(self):
        TimestepDistributionWindowView(self, TimestepDistributionWindowController(self.controller.config), self.ui_state).exec()
