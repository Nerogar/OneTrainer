from modules.model.Qwen21Model import Qwen21Model
from modules.modelLoader.GenericFineTuneModelLoader import make_fine_tune_model_loader
from modules.modelLoader.qwen2.Qwen21ModelLoader import Qwen21ModelLoader
from modules.util.enum.ModelType import ModelType

Qwen21FineTuneModelLoader = make_fine_tune_model_loader(
    model_spec_map={ModelType.QWEN_21: "resources/sd_model_spec/qwen_2.1.json"},
    model_class=Qwen21Model,
    model_loader_class=Qwen21ModelLoader,
    embedding_loader_class=None,
)
