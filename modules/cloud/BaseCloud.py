import json
import traceback
from abc import ABCMeta, abstractmethod
from collections.abc import Callable
from pathlib import Path

from modules.util import path_util
from modules.util.callbacks.TrainCallbacks import TrainCallbacks
from modules.util.commands.TrainCommands import TrainCommands
from modules.util.config.CloudConfig import CloudConfig
from modules.util.config.TrainConfig import (
    TrainConfig,
    get_output_model_destination,
)
from modules.util.enum.TensorboardMode import TensorboardMode
from modules.util.time_util import get_string_timestamp


class BaseCloud(metaclass=ABCMeta):
    def __init__(self, config: TrainConfig):
        super().__init__()
        self.config = config
        self.file_sync=None
        self.on_tensorboard_error: Callable[[str], None] | None = None

    def _report_tensorboard_error(self, message: str):
        print(message)
        if self.on_tensorboard_error is not None:
            self.on_tensorboard_error(message)

    def setup(self):
        self._connect()

        if (self.config.cloud.install_onetrainer or self.config.cloud.update_onetrainer) and not self.can_reattach():
            self._install_onetrainer(update=self.config.cloud.update_onetrainer)

        if self.config.cloud.tensorboard_tunnel and self.config.tensorboard_mode != TensorboardMode.OFF:
            try:
                self._make_tensorboard_tunnel()
            except Exception as exc:
                traceback.print_exc()
                self._report_tensorboard_error(
                    f"Failed to start TensorBoard tunnel on port {self.config.tensorboard_port}: {exc}"
                )

    def download_output_model(self, local_output_dir: str):
        remote = Path(get_output_model_destination(
            self.config.final_output_dir,
            self.config.run_name,
            self.config.output_model_format,
        ))
        local = Path(get_output_model_destination(
            local_output_dir,
            self.config.run_name,
            self.config.output_model_format,
        ))

        if self.config.output_model_format.is_single_file():
            self.file_sync.sync_down_file(local=local, remote=remote)
        else:
            self.file_sync.sync_down_dir(local=local, remote=remote)

        self.file_sync.sync_down_dir(
            local=Path(f"{local}_embeddings"),
            remote=Path(f"{remote}_embeddings"),
        )

    def upload_config(self,commands : TrainCommands=None):
        local_config_path=Path(self.config.local_workspace_dir,f"remote_config-{get_string_timestamp()}.json")
        local_config_path.parent.mkdir(parents=True, exist_ok=True)
        #no need to upload secrets - hugging face token is transferred via environment variable:
        with local_config_path.open(mode="w") as f:
            json.dump(self.config.to_pack_dict(secrets=False), f, indent=4)
        self._upload_config_file(local_config_path)

        if hasattr(self.config,"local_base_model_name"):
            self.file_sync.sync_up(local=Path(self.config.local_base_model_name),remote=Path(self.config.base_model_name))
        if hasattr(self.config.prior,"local_model_name"):
            self.file_sync.sync_up(local=Path(self.config.prior.local_model_name),remote=Path(self.config.prior.model_name))
        if hasattr(self.config.transformer,"local_model_name"):
            self.file_sync.sync_up(local=Path(self.config.transformer.local_model_name),remote=Path(self.config.transformer.model_name))
        if hasattr(self.config,"local_lora_model_name"):
            self.file_sync.sync_up(local=Path(self.config.local_lora_model_name),remote=Path(self.config.lora_model_name))

        if hasattr(self.config.embedding,"local_model_name"):
            self.file_sync.sync_up(local=Path(self.config.embedding.local_model_name),remote=Path(self.config.embedding.model_name))
        for add_embedding in self.config.additional_embeddings:
            if hasattr(add_embedding,"local_model_name"):
                self.file_sync.sync_up(local=Path(add_embedding.local_model_name),remote=Path(add_embedding.model_name))

        concept_extensions = path_util.supported_image_extensions() | path_util.supported_video_extensions() | path_util.supported_caption_extensions()
        for concept in self.config.concepts:
            print(f"uploading concept {concept.name}...")
            if commands and commands.get_stop_command():
                return

            if hasattr(concept,"local_path"):
                self.file_sync.sync_up_dir(
                    local=Path(concept.local_path),
                    remote=Path(concept.path),
                    recursive=concept.include_subdirectories,
                    skip_hidden=True,
                    allowed_extensions=concept_extensions)

            if hasattr(concept.text,"local_prompt_path"):
                self.file_sync.sync_up_file(local=Path(concept.text.local_prompt_path),remote=Path(concept.text.prompt_path))

            if hasattr(concept.text,"local_tag_dropout_special_tags"):
                self.file_sync.sync_up_file(local=Path(concept.text.local_tag_dropout_special_tags),remote=Path(concept.text.tag_dropout_special_tags))

    @staticmethod
    def _filter_download(config : CloudConfig,path : Path):
        if 'samples' in path.parts:
            return config.download_samples
        elif 'save' in path.parts:
            return config.download_saves
        elif 'backup' in path.parts:
            return config.download_backups
        elif 'tensorboard' in path.parts:
            return config.download_tensorboard
        else:
            return True


    @abstractmethod
    def run_trainer(self):
        pass

    @abstractmethod
    def close(self):
        pass

    @abstractmethod
    def exec_callback(self,callbacks : TrainCallbacks):
        pass

    @abstractmethod
    def send_commands(self,commands : TrainCommands):
        pass

    @abstractmethod
    def sync_workspace(self):
        pass

    @abstractmethod
    def can_reattach(self):
        pass

    def _create(self):
        raise NotImplementedError("creating clouds not supported for this cloud type")

    def delete(self):
        raise NotImplementedError("deleting this cloud type not supported")

    def stop(self):
        raise NotImplementedError("stopping this cloud type not supported")

    @abstractmethod
    def _install_onetrainer(self, update: bool=False):
        pass

    @abstractmethod
    def _make_tensorboard_tunnel(self):
        raise NotImplementedError("Tensorboard tunnel not supported on this cloud type")

    @abstractmethod
    def _upload_config_file(self,local : Path):
        pass

    @abstractmethod
    def delete_workspace(self):
        pass
