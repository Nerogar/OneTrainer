from enum import Enum


class TimestepDistribution(Enum):
    UNIFORM = 'UNIFORM'
    LOGIT_NORMAL = 'LOGIT_NORMAL'
    INVERTED_PARABOLA = 'INVERTED_PARABOLA'
    BETA = 'BETA'

    def __str__(self):
        return self.value
