import copy
import os

from modules.model.BaseModel import BaseModel
from modules.modelLoader.BaseModelLoader import BaseModelLoader
from modules.modelLoader.mixin.InternalModelLoaderMixin import InternalModelLoaderMixin
from modules.modelLoader.mixin.ModelSpecModelLoaderMixin import ModelSpecModelLoaderMixin
from modules.util import factory
from modules.util.config.TrainConfig import QuantizationConfig
from modules.util.enum.ModelType import ModelType
from modules.util.enum.TrainingMethod import TrainingMethod
from modules.util.ModelNames import ModelNames
from modules.util.ModelWeightDtypes import ModelWeightDtypes

from transformers import PreTrainedModel, T5EncoderModel


def make_fine_tune_model_loader(
    model_spec_map: dict[ModelType, str],
    model_class: type[BaseModel],
    model_loader_class: type,
    embedding_loader_class: type | None,
    training_methods: list[TrainingMethod] = None,
):
    if training_methods is None:
        training_methods = [TrainingMethod.FINE_TUNE]

    class GenericFineTuneModelLoader(
        BaseModelLoader,
        ModelSpecModelLoaderMixin,
        InternalModelLoaderMixin,
    ):
        def __init__(self):
            super().__init__()

        def _default_model_spec_name(
                self,
                model_type: ModelType,
        ) -> str | None:
            return model_spec_map.get(model_type)

        @staticmethod
        def _overlay_unloaded_backup_parts(
                base_model_loader,
                model: BaseModel,
                model_type: ModelType,
                backup_path: str,
                weight_dtypes: ModelWeightDtypes,
                quantization: QuantizationConfig,
                stream_from_disk: bool,
        ):
            for part in model_type.model_parts():
                if part in base_model_loader._loaded_backup_subfolders:
                    continue
                if not os.path.isdir(os.path.join(backup_path, part)):
                    continue

                attr = model.component_attr(part)
                existing = getattr(model, attr, None)
                if existing is None:
                    continue

                module_type = type(existing)
                is_transformers = isinstance(existing, PreTrainedModel)
                is_t5 = isinstance(existing, T5EncoderModel)
                is_denoising = part == model_type.denoising_model_part()
                part_dtype = getattr(weight_dtypes, part)
                part_train_dtype = (
                    weight_dtypes.fallback_train_dtype
                    if is_t5 or (part == "vae" and model_type.is_stable_diffusion_xl())
                    else weight_dtypes.train_dtype
                )
                part_stream = stream_from_disk if attr in model.materialize_fn else None

                setattr(model, attr, None)
                del existing

                if is_transformers:
                    loaded = base_model_loader._load_transformers_sub_module(
                        module_type,
                        part_dtype,
                        part_train_dtype,
                        backup_path,
                        part,
                        stream_from_disk=part_stream,
                    )
                else:
                    loaded = base_model_loader._load_diffusers_sub_module(
                        module_type,
                        part_dtype,
                        part_train_dtype,
                        backup_path,
                        part,
                        quantization if is_denoising else None,
                        stream_from_disk=part_stream,
                    )

                if part_stream is not None:
                    loaded_module, materialize_fn = loaded
                    setattr(model, attr, loaded_module)
                    model.materialize_fn[attr] = materialize_fn
                else:
                    setattr(model, attr, loaded)

        def load(
                self,
                model_type: ModelType,
                model_names: ModelNames,
                weight_dtypes: ModelWeightDtypes,
                quantization: QuantizationConfig,
                stream_from_disk: bool = False,
                cache_in_ram: dict[str, bool] | None = None,
        ) -> model_class | None:
            base_model_loader = model_loader_class()
            if embedding_loader_class is not None:
                embedding_loader = embedding_loader_class()

            model = model_class(model_type=model_type)
            cache_in_ram = cache_in_ram or {}
            if not stream_from_disk and any(not cache_in_ram.get(part, False) for part in model_type.model_parts()):
                print("Warning: 'stream from disk' is off, so every component stays fully in RAM; disabling "
                      "'cache in ram' cannot free it without streaming.")
            model.cache_in_ram = {
                part: not stream_from_disk or cache_in_ram.get(part, False)
                for part in model_type.model_parts()
            }

            load_names = copy.copy(model_names)
            backup_path = load_names.backup
            if not backup_path and InternalModelLoaderMixin.is_lean_backup(load_names.base_model):
                backup_path = load_names.base_model
                meta = InternalModelLoaderMixin.read_internal_meta(backup_path)
                load_names.base_model = meta.get("base_model_name", "") if meta is not None else ""
                load_names.backup = backup_path
                load_names.clear_overrides_for_backup(backup_path)
            elif backup_path and not load_names.base_model:
                meta = InternalModelLoaderMixin.read_internal_meta(backup_path)
                if meta is not None:
                    load_names.base_model = meta.get("base_model_name", "")

            if backup_path and not load_names.base_model:
                raise ValueError(
                    f"Backup '{backup_path}' only contains trained components and requires a base model "
                    "to load frozen components from."
                )

            internal_source = backup_path or load_names.base_model
            self._load_internal_data(model, internal_source)
            if backup_path and load_names.base_model and not model.backup_base_model_name:
                model.backup_base_model_name = load_names.base_model
            model.model_spec = self._load_default_model_spec(model_type)

            # auth check before tokenizer loading etc
            base_model_loader._validate_hf_repo_access(load_names.base_model)
            if backup_path and hasattr(base_model_loader, "set_backup_context"):
                base_model_loader.set_backup_context(backup_path, load_names.base_model)
            base_model_loader.load(model, model_type, load_names, weight_dtypes, quantization, stream_from_disk)
            if backup_path and hasattr(base_model_loader, "_loaded_backup_subfolders"):
                self._overlay_unloaded_backup_parts(
                    base_model_loader,
                    model,
                    model_type,
                    backup_path,
                    weight_dtypes,
                    quantization,
                    stream_from_disk,
                )
            if embedding_loader_class is not None:
                embedding_loader.load(model, internal_source, load_names)

            return model

    for model_type in model_spec_map:
        for method in training_methods:
            factory.register(BaseModelLoader, GenericFineTuneModelLoader, model_type, method)
    return GenericFineTuneModelLoader
