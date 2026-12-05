from modules.model.Qwen21Model import Qwen21Model
from modules.modelSaver.GenericLoRAModelSaver import make_lora_model_saver
from modules.modelSaver.qwen2.Qwen21LoRASaver import Qwen21LoRASaver
from modules.util.enum.ModelType import ModelType

Qwen21LoRAModelSaver = make_lora_model_saver(
    ModelType.QWEN_21,
    model_class=Qwen21Model,
    lora_saver_class=Qwen21LoRASaver,
    embedding_saver_class=None,
)
