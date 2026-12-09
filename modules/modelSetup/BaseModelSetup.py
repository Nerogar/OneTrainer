from abc import ABCMeta, abstractmethod
from collections.abc import Callable
from contextlib import contextmanager

from modules.model.BaseModel import BaseModel
from modules.modelSetup.mixin.ModelSetupNoiseMixin import ModelSetupNoiseMixin
from modules.util.config.TrainConfig import TrainConfig, TrainEmbeddingConfig, TrainModelPartConfig
from modules.util.dtype_util import create_autocast_context, disable_fp16_autocast_context
from modules.util.enum.AttentionMechanism import AttentionMechanism
from modules.util.enum.TrainingMethod import TrainingMethod
from modules.util.ModuleFilter import ModuleFilter
from modules.util.NamedParameterGroup import NamedParameterGroup, NamedParameterGroupCollection
from modules.util.quantization_util import quantize_layers
from modules.util.TimedActionMixin import TimedActionMixin
from modules.util.TrainProgress import TrainProgress

import torch
from torch import Tensor
from torch.optim.lr_scheduler import LRScheduler
from torch.utils.tensorboard import SummaryWriter


class BaseModelSetup(
    TimedActionMixin,
    metaclass=ABCMeta,
):
    def __init__(
            self,
            train_device: torch.device,
            temp_device: torch.device,
            debug_mode: bool,
    ):
        super().__init__()

        self.train_device = train_device
        self.temp_device = temp_device
        self.debug_mode = debug_mode
        self.frozen_parameters = {}

    @abstractmethod
    def create_parameters(
            self,
            model: BaseModel,
            config: TrainConfig,
    ) -> NamedParameterGroupCollection:
        pass

    @abstractmethod
    def setup_optimizations(
            self,
            model: BaseModel,
            config: TrainConfig,
    ):
        # Leaves call super() first, so model.train_dtype is set before their _setup_model_part calls read it.
        model.train_dtype = config.train_dtype
        model.autocast_context = create_autocast_context(self.train_device, config.train_dtype, config.enable_autocast_cache)

    @abstractmethod
    def setup_model(
            self,
            model: BaseModel,
            config: TrainConfig,
    ):
        pass

    @abstractmethod
    def setup_train_device(
            self,
            model: BaseModel,
            config: TrainConfig,
    ):
        pass

    @abstractmethod
    def predict(
            self,
            model: BaseModel,
            batch: dict,
            config: TrainConfig,
            train_progress: TrainProgress,
            *,
            deterministic: bool = False,
    ) -> dict:
        pass

    @abstractmethod
    def calculate_loss(
            self,
            model: BaseModel,
            batch: dict,
            data: dict,
            config: TrainConfig,
    ) -> Tensor:
        pass

    @torch.no_grad()
    def calculate_validation_losses(
            self,
            model: BaseModel,
            batch: dict,
            config: TrainConfig,
            train_progress: TrainProgress,
    ) -> dict[str, float]:
        # returns the validation losses of a batch, keyed by a label suffix
        if config.training_method == TrainingMethod.FINE_TUNE_VAE or not isinstance(self, ModelSetupNoiseMixin):
            return {"": self.__calculate_validation_loss(model, batch, config, train_progress)}

        timesteps = config.parse_validation_timesteps()
        losses = {}
        for timestep in timesteps:
            # timesteps are configured as 0-based indices into 1000 discrete timesteps
            with self.deterministic_timestep((timestep + 1) / 1000):
                loss = self.__calculate_validation_loss(model, batch, config, train_progress)
            losses[f"-{timestep}"] = loss
        return losses

    def __calculate_validation_loss(
            self,
            model: BaseModel,
            batch: dict,
            config: TrainConfig,
            train_progress: TrainProgress,
    ) -> float:
        model_output_data = self.predict(model, batch, config, train_progress, deterministic=True)
        return self.calculate_loss(model, batch, model_output_data, config).item()

    @abstractmethod
    def after_optimizer_step(
            self,
            model: BaseModel,
            config: TrainConfig,
            train_progress: TrainProgress,
    ):
        pass

    def report_to_tensorboard(
            self,
            model: BaseModel,
            config: TrainConfig,
            scheduler: LRScheduler,
            tensorboard: SummaryWriter,
            on_scalar: Callable[[str, float, int], None] | None = None,
    ):
        lrs = scheduler.get_last_lr()
        parameters = model.parameters.display_name_mapping

        reported_learning_rates = {}

        # Handle MuonWithAuxAdam's split parameter groups
        if any('optim_type' in g for g in model.optimizer.param_groups):
            for group in model.optimizer.param_groups:
                name = group.get('name')
                if not name or not group['params']:
                    continue
                # For MuonWithAuxAdam, parameter groups are split for Muon and Adam,
                # but might retain the same base name (e.g., 'unet').
                optim_type = group.get('optim_type', 'unknown')
                unique_name = f"{name}_{optim_type}"
                if unique_name not in reported_learning_rates:
                    reported_learning_rates[unique_name] = group['lr']
        else:
            for lr, parameter in zip(lrs, parameters, strict=True):
                # only use the prefix. this prevents multiple embedding reports. TODO: find a better solution
                name = parameter.split('/')[0]

                if name not in reported_learning_rates:
                    reported_learning_rates[name] = lr

        reported_learning_rates = config.optimizer.optimizer.maybe_adjust_lrs(reported_learning_rates, model.optimizer)

        for name, lr in reported_learning_rates.items():
            tensorboard.add_scalar(
                f"lr/{name}", lr, model.train_progress.global_step
            )
            if on_scalar is not None:
                on_scalar(f"lr/{name}", lr, model.train_progress.global_step)

        if hasattr(model.optimizer, 'kourkoutas_helper') and model.optimizer.kourkoutas_helper is not None:
            stats = model.optimizer.kourkoutas_helper.last_beta2_stats
            if stats:
                tensorboard.add_scalar("kourkoutas/beta2_mean", stats['mean'], model.train_progress.global_step)

    def stop_embedding_training_elapsed(
            self,
            config: TrainEmbeddingConfig,
            train_progress: TrainProgress,
    ):
        return self.single_action_elapsed(
            "stop_embedding_training_" + str(config.uuid),
            config.stop_training_after,
            config.stop_training_after_unit,
            train_progress,
        )

    def __stop_model_part_training_elapsed(
            self,
            unique_name: str,
            config: TrainModelPartConfig,
            train_progress: TrainProgress,
    ):
        return self.single_action_elapsed(
            "stop_" + unique_name + "_training",
            config.stop_training_after,
            config.stop_training_after_unit,
            train_progress,
        )

    @contextmanager
    def prior_model(self, model: BaseModel, config: TrainConfig):
        if config.training_method is not TrainingMethod.LORA:
            raise NotImplementedError("Prior model is only available with LoRA training")

        for adapter in model.adapters():
            adapter.remove_hook_from_module()
        try:
            yield
        finally:
            for adapter in model.adapters():
                adapter.hook_to_module()

    def _create_model_part_parameters(
        self,
        parameter_group_collection: NamedParameterGroupCollection,
        unique_name: str,
        model: torch.nn.Module,
        config: TrainModelPartConfig,
        freeze: list[ModuleFilter] | None = None,
        debug: bool = False,
    ):
        if not config.train:
            return

        if freeze is not None and len(freeze) > 0:
            selected = []
            deselected = []
            parameters = []
            self.frozen_parameters[unique_name] = []
            for name, param in model.named_parameters():
                if any(f.matches(name) for f in freeze):
                    parameters.append(param)
                    selected.append(name)
                else:
                    self.frozen_parameters[unique_name].append(param)
                    deselected.append(name)

            if debug:
                print(f"Selected layers: {selected}")
                print(f"Deselected layers: {deselected}")
            else:
                print(f"Selected layers: {len(selected)}")
                print(f"Deselected layers: {len(deselected)}")
                print("Note: Enable Debug mode to see the full list of layer names")
        else:
            parameters = model.parameters()

        parameter_group_collection.add_group(NamedParameterGroup(
            unique_name=unique_name,
            parameters=parameters,
            learning_rate=config.learning_rate,
        ))

    def _setup_model_part_requires_grad(
        self,
        unique_name: str,
        model: torch.nn.Module,
        config: TrainModelPartConfig,
        train_progress: TrainProgress,
    ):
        if model is not None:
            train_model_part = config.train and \
                               not self.__stop_model_part_training_elapsed(unique_name, config, train_progress)
            model.requires_grad_(train_model_part)

            # a streamed part (loaded as a meta skeleton) with cache-in-ram off is dropped to meta and re-streamed from
            # the checkpoint on every reload, so training it would discard the update. Refuse the combination early.
            if train_model_part and not config.cache_in_ram and any(p.is_meta for p in model.parameters()):
                raise ValueError(
                    f"'{unique_name}' is trained with 'stream from disk' on and 'cache in ram' off -- the trained "
                    f"weights would be re-streamed from the checkpoint and lost. Enable 'cache in ram' for this part.")

            #even if frozen parameters are not passed to the optimizer, required_grad has to be False.
            #otherwise, gradients accumulate in param.grad and waste vram
            if unique_name in self.frozen_parameters:
                for param in self.frozen_parameters[unique_name]:
                    param.requires_grad_(False)

    def _setup_model_part(
            self,
            model,
            config: TrainConfig,
            attr: str,
            config_part: TrainModelPartConfig,
            checkpointing_fn=None,
            *,
            disable_fp16_autocast: bool = False,
    ):
        module = getattr(model, attr)
        if module is None:
            return

        materialize_fn = model.materialize_fn.get(attr)

        if checkpointing_fn is not None:
            conductor = checkpointing_fn(module, config, config_part)
            if conductor is not None:
                model.offload_conductor[attr] = conductor

        if disable_fp16_autocast:
            autocast_context, train_dtype = disable_fp16_autocast_context(
                self.train_device, config.train_dtype, config.fallback_train_dtype, config.enable_autocast_cache)
            setattr(model, f"{attr}_autocast_context", autocast_context)
            setattr(model, f"{attr}_train_dtype", train_dtype)
        else:
            train_dtype = model.train_dtype

        # a streamed module (materialize_fn set) stays on meta until materialized and is quantized per-materialize,
        # so there is nothing to quantize here; a non-streamed module is quantized now.
        if materialize_fn is None:
            quantize_layers(module, self.train_device, train_dtype, config)

    @staticmethod
    def _set_attention_backend(component, attn: AttentionMechanism, mask: bool):
        match attn:
            case AttentionMechanism.SDP:
                component.set_attention_backend("native")
            case AttentionMechanism.FLASH:
                if mask:
                    print("Warning: FLASH attention might fail for this model, depending on other configuration (batch size > 1, etc.)")
                component.set_attention_backend("flash")
            case AttentionMechanism.CUDNN:
                component.set_attention_backend("_native_cudnn")
            case AttentionMechanism.FLEX:
                component.set_attention_backend("flex")
            case _:
                raise NotImplementedError(f"attention mechanism {str(attn)} not implemented")
