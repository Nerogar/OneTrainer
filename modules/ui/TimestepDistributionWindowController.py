
from modules.modelSetup.mixin.ModelSetupNoiseMixin import ModelSetupNoiseMixin
from modules.util.config.TrainConfig import TrainConfig
from modules.util.enum.TimestepDistribution import TimestepDistribution

import torch
from torch import Tensor


class TimestepGenerator(ModelSetupNoiseMixin):

    def generate(self, config: TrainConfig) -> Tensor:
        generator = torch.Generator()
        generator.seed()

        return self._get_timestep_continuous(
            deterministic=False,
            generator=generator,
            batch_size=1000000,
            config=config,
        )


class TimestepDistributionWindowController:
    def __init__(self, config: TrainConfig):
        self.train_config = config

    def get_distribution_options(self) -> list[str]:
        return [str(x) for x in list(TimestepDistribution)]

    def generate_preview_data(self) -> Tensor:
        return TimestepGenerator().generate(self.train_config)
