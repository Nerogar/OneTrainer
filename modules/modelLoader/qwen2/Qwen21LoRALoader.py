from modules.model.Qwen21Model import Qwen21Model
from modules.modelLoader.mixin.LoRALoaderMixin import LoRALoaderMixin
from modules.util.ModelNames import ModelNames


class Qwen21LoRALoader(
    LoRALoaderMixin
):
    def __init__(self):
        super().__init__()


    def load(
            self,
            model: Qwen21Model,
            model_names: ModelNames,
    ):
        return self._load(model, model_names)
