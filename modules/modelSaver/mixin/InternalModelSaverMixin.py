import json
import os
from abc import ABCMeta

from modules.model.BaseModel import BaseModel
from modules.modelLoader.mixin.InternalModelLoaderMixin import InternalModelLoaderMixin
from modules.util.enum.ModelFormat import ModelFormat
from modules.util.enum.ModelType import ModelType
from modules.util.enum.TrainingMethod import TrainingMethod
from modules.util.quantization_util import is_quantized_module

import torch

from transformers import T5EncoderModel


class InternalModelSaverMixin(metaclass=ABCMeta):
    def __init__(self):
        super().__init__()

    def _save_lean_backup_parts(
            self,
            model: BaseModel,
            model_type: ModelType,
            output_model_format: ModelFormat,
            destination: str,
    ) -> list[str] | None:
        if output_model_format != ModelFormat.INTERNAL or model.train_config is None:
            return None

        is_vae_ft = model.train_config.training_method == TrainingMethod.FINE_TUNE_VAE
        to_save: list[tuple[str, torch.nn.Module]] = []
        for part in model_type.model_parts():
            component = getattr(model, model.component_attr(part), None)
            if component is None:
                continue
            is_trained = (
                part == "vae"
                if is_vae_ft
                else model.train_config.part_trained_in_place(getattr(model.train_config, part))
            )
            if is_trained or (
                part in model.backup_saved_parts
                and not any(is_quantized_module(m) for m in component.modules())
            ):
                to_save.append((part, component))

        parts = [part for part, _ in to_save]
        with model.materialized_on_temp(*parts):
            for part, component in to_save:
                component.to("cpu")
                save_kwargs = {"max_shard_size": "2GB"} if isinstance(component, T5EncoderModel) else {}
                component.save_pretrained(os.path.join(destination, part), **save_kwargs)
        return parts

    def _save_internal_data(
            self,
            model: BaseModel,
            destination: str,
            saved_parts: list[str] | None = None,
    ):
        os.makedirs(destination, exist_ok=True)

        # optimizer
        os.makedirs(os.path.join(destination, "optimizer"), exist_ok=True)
        optimizer_state_dict = model.optimizer.state_dict()
        optimizer_state_dict["param_group_mapping"] = model.param_group_mapping
        optimizer_state_dict["param_group_optimizer_mapping"] = \
            [str(model.train_config.optimizer.optimizer) for _ in model.param_group_mapping]

        torch.save(optimizer_state_dict, os.path.join(destination, "optimizer", "optimizer.pt"))

        # ema
        if model.ema:
            os.makedirs(os.path.join(destination, "ema"), exist_ok=True)
            torch.save(model.ema.state_dict(), os.path.join(destination, "ema", "ema.pt"))

        # meta
        meta: dict = {
            'train_progress': {
                'epoch': model.train_progress.epoch,
                'epoch_step': model.train_progress.epoch_step,
                'epoch_sample': model.train_progress.epoch_sample,
                'global_step': model.train_progress.global_step,
            },
        }
        if saved_parts is not None:
            meta["saved_parts"] = saved_parts
            base_model_name = model.train_config.base_model_name if model.train_config is not None else ""
            if not base_model_name or InternalModelLoaderMixin.is_lean_backup(base_model_name):
                base_model_name = model.backup_base_model_name or ""
            if base_model_name:
                meta["base_model_name"] = base_model_name

        with open(os.path.join(destination, "meta.json"), "w") as meta_file:
            json.dump(meta, meta_file)
