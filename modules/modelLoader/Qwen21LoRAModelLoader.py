from modules.model.Qwen21Model import Qwen21Model
from modules.modelLoader.GenericLoRAModelLoader import make_lora_model_loader
from modules.modelLoader.qwen2.Qwen21LoRALoader import Qwen21LoRALoader
from modules.modelLoader.qwen2.Qwen21ModelLoader import Qwen21ModelLoader
from modules.util.enum.ModelType import ModelType

Qwen21LoRAModelLoader = make_lora_model_loader(
    model_spec_map={ModelType.QWEN_21: "resources/sd_model_spec/qwen_2.1-lora.json"},
    model_class=Qwen21Model,
    model_loader_class=Qwen21ModelLoader,
    embedding_loader_class=None,
    lora_loader_class=Qwen21LoRALoader,
)
