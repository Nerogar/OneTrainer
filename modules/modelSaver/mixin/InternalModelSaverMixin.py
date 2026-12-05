import json
import os
from abc import ABCMeta

from modules.model.BaseModel import BaseModel
from modules.modelLoader.mixin.InternalModelLoaderMixin import InternalModelLoaderMixin
from modules.util.enum.ModelType import ModelType
from modules.util.enum.TrainingMethod import TrainingMethod
from modules.util.quantization_util import is_quantized_module

import torch

from transformers import T5EncoderModel


class InternalModelSaverMixin(metaclass=ABCMeta):
    def __init__(self):
        super().__init__()

    def _backup_trained_parts(
            self,
            model: BaseModel,
            model_type: ModelType,
    ) -> list[str] | None:
        if model.train_config is None:
            return None

        if model.train_config.training_method == TrainingMethod.FINE_TUNE_VAE:
            trained = {"vae"}
        else:
            trained = {
                part
                for part in model_type.model_parts()
                if model.train_config.part_trained_in_place(getattr(model.train_config, part))
            }

        parts: list[str] = []
        for part in model_type.model_parts():
            component = getattr(model, model.component_attr(part), None)
            if component is None:
                continue
            if part in trained or (
                part in model.backup_saved_parts
                and not any(is_quantized_module(m) for m in component.modules())
            ):
                parts.append(part)
        return parts

    def _save_internal_model_parts(
            self,
            model: BaseModel,
            destination: str,
            parts: list[str],
    ):
        os.makedirs(destination, exist_ok=True)
        with model.materialized_on_temp(*parts):
            for part in parts:
                component = getattr(model, model.component_attr(part), None)
                if component is None:
                    continue
                component.to("cpu")
                save_kwargs = {"max_shard_size": "2GB"} if isinstance(component, T5EncoderModel) else {}
                component.save_pretrained(os.path.join(destination, part), **save_kwargs)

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
            meta["saved_parts"] = list(saved_parts)
            if (
                model.train_config is not None
                and model.train_config.base_model_name
                and not InternalModelLoaderMixin.is_lean_backup(model.train_config.base_model_name)
            ):
                base_model_name = model.train_config.base_model_name
            else:
                base_model_name = model.backup_base_model_name or ""
            if base_model_name:
                meta["base_model_name"] = base_model_name

        with open(os.path.join(destination, "meta.json"), "w") as meta_file:
            json.dump(meta, meta_file)
