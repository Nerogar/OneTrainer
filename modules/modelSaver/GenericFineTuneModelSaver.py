from modules.model.BaseModel import BaseModel
from modules.modelSaver.BaseModelSaver import BaseModelSaver
from modules.modelSaver.mixin.InternalModelSaverMixin import InternalModelSaverMixin
from modules.util import factory
from modules.util.enum.ModelFormat import ModelFormat
from modules.util.enum.ModelType import ModelType
from modules.util.enum.TrainingMethod import TrainingMethod

import torch


def make_fine_tune_model_saver(
    model_types: list[ModelType] | ModelType,
    model_class: type[BaseModel],
    model_saver_class: type,
    embedding_saver_class: type | None,
):
    if not isinstance(model_types, list):
        model_types = [model_types]

    class GenericFineTuneModelSaver(
        BaseModelSaver,
        InternalModelSaverMixin,
    ):
        def __init__(self):
            super().__init__()

        def save(
                self,
                model: model_class,
                model_type: ModelType,
                output_model_format: ModelFormat,
                output_model_destination: str,
                dtype: torch.dtype | None,
        ):
            saved_parts = (
                self._backup_trained_parts(model, model_type)
                if output_model_format == ModelFormat.INTERNAL
                else None
            )
            if saved_parts is not None:
                self._save_internal_model_parts(model, output_model_destination, saved_parts)
            else:
                transformer_only = output_model_format in (ModelFormat.ORIGINAL_TRANSFORMER, ModelFormat.COMFY_TRANSFORMER) or (
                    output_model_format == ModelFormat.LEGACY_SAFETENSORS
                    and ModelFormat.ORIGINAL_TRANSFORMER in model_type.supported_full_model_formats()
                )
                parts_to_save = (model_type.denoising_model_part(),) if transformer_only else model_type.model_parts()

                base_model_saver = model_saver_class()
                with model.materialized_on_temp(*parts_to_save):
                    base_model_saver.save(model, output_model_format, output_model_destination, dtype)

            if embedding_saver_class is not None:
                embedding_model_saver = embedding_saver_class()
                embedding_model_format = ModelFormat.INTERNAL if output_model_format == ModelFormat.INTERNAL \
                    else ModelFormat.SAFETENSORS
                embedding_model_saver.save_multiple(model, embedding_model_format, output_model_destination, dtype)

            if output_model_format == ModelFormat.INTERNAL:
                self._save_internal_data(model, output_model_destination, saved_parts=saved_parts)

    for model_type in model_types:
        factory.register(BaseModelSaver, GenericFineTuneModelSaver, model_type, TrainingMethod.FINE_TUNE)

    return GenericFineTuneModelSaver
