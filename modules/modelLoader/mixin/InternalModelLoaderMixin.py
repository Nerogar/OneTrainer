import contextlib
import json
import os
from abc import ABCMeta

from modules.model.BaseModel import BaseModel
from modules.util.TrainProgress import TrainProgress

import torch


class InternalModelLoaderMixin(metaclass=ABCMeta):
    def __init__(self):
        super().__init__()

    @staticmethod
    def read_internal_meta(model_name: str) -> dict | None:
        if not model_name:
            return None
        meta_path = os.path.join(model_name, "meta.json")
        if not os.path.isfile(meta_path):
            return None
        with open(meta_path, "r") as meta_file:
            return json.load(meta_file)

    @staticmethod
    def is_lean_backup(model_name: str) -> bool:
        meta = InternalModelLoaderMixin.read_internal_meta(model_name)
        return meta is not None and "saved_parts" in meta

    def _load_internal_data(
            self,
            model: BaseModel,
            model_name: str,
    ):
        meta = self.read_internal_meta(model_name)
        if meta is None:
            return

        # train progress
        train_progress = TrainProgress(
            epoch=meta['train_progress']['epoch'],
            epoch_step=meta['train_progress']['epoch_step'],
            epoch_sample=meta['train_progress']['epoch_sample'],
            global_step=meta['train_progress']['global_step'],
        )

        # optimizer
        with contextlib.suppress(FileNotFoundError):
            model.optimizer_state_dict = torch.load(os.path.join(model_name, "optimizer", "optimizer.pt"),
                                                    weights_only=True)

        # ema
        with contextlib.suppress(FileNotFoundError):
            model.ema_state_dict = torch.load(os.path.join(model_name, "ema", "ema.pt"), weights_only=True)

        # meta
        model.train_progress = train_progress
        if "base_model_name" in meta:
            model.backup_base_model_name = meta["base_model_name"]
        if "saved_parts" in meta:
            model.backup_saved_parts = set(meta["saved_parts"])
