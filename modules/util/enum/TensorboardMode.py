from enum import Enum


class TensorboardMode(Enum):
    OFF = "OFF"
    TRAIN_ONLY = "TRAIN_ONLY"
    ALWAYS_ON = "ALWAYS_ON"

    def __str__(self):
        return self.value
