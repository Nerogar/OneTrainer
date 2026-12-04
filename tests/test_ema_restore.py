import unittest

from modules.module.EMAModule import EMAModuleWrapper

import torch


class TestEMARestore(unittest.TestCase):
    def test_preview_preserves_cpu_training_weights(self):
        parameter = torch.nn.Parameter(torch.tensor([2.0]))
        ema = EMAModuleWrapper([parameter])
        parameter.data.fill_(7.0)
        for _ in range(2):
            ema.copy_ema_to([parameter])
            self.assertEqual(parameter.item(), 2.0)
            ema.copy_temp_to([parameter])
            self.assertEqual(parameter.item(), 7.0, "EMA preview overwrote training weight")

    def test_preview_accepts_parameter_iterator(self):
        layer = torch.nn.Linear(2, 1)
        ema = EMAModuleWrapper(layer.parameters())
        ema.copy_ema_to(layer.parameters())
        ema.copy_temp_to(layer.parameters())
