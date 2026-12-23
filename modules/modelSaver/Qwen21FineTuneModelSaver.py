from modules.model.Qwen21Model import Qwen21Model
from modules.modelSaver.GenericFineTuneModelSaver import make_fine_tune_model_saver
from modules.modelSaver.qwen2.Qwen21ModelSaver import Qwen21ModelSaver
from modules.util.enum.ModelType import ModelType

Qwen21FineTuneModelSaver = make_fine_tune_model_saver(
    ModelType.QWEN_21,
    model_class=Qwen21Model,
    model_saver_class=Qwen21ModelSaver,
    embedding_saver_class=None,
)
