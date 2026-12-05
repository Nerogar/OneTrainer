from modules.model.StableDiffusionModel import StableDiffusionModel
from modules.modelSaver.BaseModelSaver import BaseModelSaver
from modules.modelSaver.mixin.InternalModelSaverMixin import InternalModelSaverMixin
from modules.modelSaver.stableDiffusion.StableDiffusionEmbeddingSaver import StableDiffusionEmbeddingSaver
from modules.modelSaver.stableDiffusion.StableDiffusionModelSaver import StableDiffusionModelSaver
from modules.util import factory
from modules.util.enum.ModelFormat import ModelFormat
from modules.util.enum.ModelType import ModelType
from modules.util.enum.TrainingMethod import TrainingMethod

import torch


class StableDiffusionFineTuneModelSaver(
    BaseModelSaver,
    InternalModelSaverMixin,
):
    def __init__(self):
        super().__init__()

    def save(
            self,
            model: StableDiffusionModel,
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
            base_model_saver = StableDiffusionModelSaver()
            base_model_saver.save(model, model_type, output_model_format, output_model_destination, dtype)

        embedding_model_saver = StableDiffusionEmbeddingSaver()
        embedding_model_format = ModelFormat.INTERNAL if output_model_format == ModelFormat.INTERNAL \
            else ModelFormat.SAFETENSORS
        embedding_model_saver.save_multiple(model, embedding_model_format, output_model_destination, dtype)

        if output_model_format == ModelFormat.INTERNAL:
            self._save_internal_data(model, output_model_destination, saved_parts=saved_parts)


model_types = [ModelType.STABLE_DIFFUSION_15, ModelType.STABLE_DIFFUSION_15_INPAINTING, ModelType.STABLE_DIFFUSION_20, ModelType.STABLE_DIFFUSION_20_BASE,
              ModelType.STABLE_DIFFUSION_20_INPAINTING, ModelType.STABLE_DIFFUSION_20_DEPTH, ModelType.STABLE_DIFFUSION_21, ModelType.STABLE_DIFFUSION_21_BASE]

for model_type in model_types:
    factory.register(BaseModelSaver, StableDiffusionFineTuneModelSaver, model_type, TrainingMethod.FINE_TUNE)
    factory.register(BaseModelSaver, StableDiffusionFineTuneModelSaver, model_type, TrainingMethod.FINE_TUNE_VAE)
