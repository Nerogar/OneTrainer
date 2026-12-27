import datetime as dt
import json
import os
import threading
import time
import traceback
from functools import cached_property
from pathlib import Path
from typing import TYPE_CHECKING

import scripts.generate_debug_report
from modules.ui.CaptionUIController import CaptionUIController
from modules.ui.ConvertModelUIController import ConvertModelUIController
from modules.ui.GeneralTabController import get_multi_gpu_availability
from modules.ui.SampleWindowController import SampleWindowController
from modules.ui.VideoToolUIController import VideoToolUIController
from modules.util import create
from modules.util.callbacks.TrainCallbacks import TrainCallbacks
from modules.util.commands.TrainCommands import TrainCommands
from modules.util.config.TrainConfig import TrainConfig, prepare_run_name
from modules.util.profiling_util import PeakMemoryRecorder
from modules.util.tensorboard_util import TensorboardManager
from modules.util.torch_util import print_fragmentation, torch_gc
from modules.util.TrainProgress import TrainProgress
from modules.util.ui.validation import flush_and_validate_all

import torch

from huggingface_hub import parse_hf_uri
from huggingface_hub.errors import GatedRepoError

if TYPE_CHECKING:
    from modules.ui.TrainUIView import BaseTrainUIView


class TrainUIController:
    def __init__(self, config: TrainConfig):
        self.train_config = config
        self.view: BaseTrainUIView | None = None

        self.training_thread = None
        self.training_callbacks: TrainCallbacks | None = None
        self.training_commands: TrainCommands | None = None
        self.tensorboard = TensorboardManager(persistent=True, on_error=self._on_tensorboard_error)
        self.start_time: float | None = None
        self.start_total_steps: int | None = None

        # the currently open sample window, or None. Tracked so a second click doesn't spawn a
        # second (non-modal) window - the sample tool isn't designed to run two instances at once.
        self.sample_window = None
        self.queue_controller = None

    @cached_property
    def _local_gpu_count(self) -> int | None:
        try:
            return torch.cuda.device_count()
        except Exception:
            return None

    def on_update_train_progress(self, train_progress: TrainProgress, max_step: int, max_epoch: int):
        # capture session start on first progress update
        if self.start_total_steps is None:
            self.start_total_steps = train_progress.epoch * max_step + train_progress.epoch_step
        eta_str = self._calculate_eta_string(train_progress, max_step, max_epoch)
        self.view.on_update_progress(train_progress.epoch_step, max_step, train_progress.epoch, max_epoch, eta_str)

    def on_update_status(self, status: str):
        self.view.on_update_status(status)

    def _calculate_eta_string(self, train_progress: TrainProgress, max_step: int, max_epoch: int) -> str | None:
        assert self.start_time is not None and self.start_total_steps is not None

        spent_total = time.monotonic() - self.start_time

        # calculate steps done in THIS SESSION only
        current_total_steps = train_progress.epoch * max_step + train_progress.epoch_step
        steps_done_this_session = current_total_steps - self.start_total_steps

        remaining_steps = (max_epoch - train_progress.epoch - 1) * max_step + (max_step - train_progress.epoch_step)

        if steps_done_this_session <= 30:
            return "Estimating ..."

        total_eta = spent_total / steps_done_this_session * remaining_steps

        td = dt.timedelta(seconds=total_eta)
        days = td.days
        hours, remainder = divmod(td.seconds, 3600)
        minutes, seconds = divmod(remainder, 60)
        if days > 0:
            return f"{days}d {hours}h"
        elif hours > 0:
            return f"{hours}h {minutes}m"
        elif minutes > 0:
            return f"{minutes}m {seconds}s"
        else:
            return f"{seconds}s"

    def _on_tensorboard_error(self, message: str):
        if self.view is not None:
            self.view.schedule_on_main_thread(
                lambda msg=message: self.view.show_warning("TensorBoard Warning", msg)
            )

    def open_tensorboard(self):
        self.tensorboard.open_in_browser(self.train_config)

    def open_dataset_tool(self, parent, view_cls):
        return CaptionUIController(None, False).create_window(parent, view_cls)

    def open_video_tool(self, parent, view_cls):
        return VideoToolUIController().create_window(parent, view_cls)

    def open_queue_tool(self, parent, view_cls):
        from modules.ui.QueueTrainingUIController import QueueTrainingUIController
        if self.queue_controller is None:
            self.queue_controller = QueueTrainingUIController(self.train_config)
        self.queue_controller.train_config = self.train_config
        return self.queue_controller.create_window(parent, view_cls)

    def open_convert_model_tool(self, parent, view_cls):
        return ConvertModelUIController(
            model_type=self.train_config.model_type,
            base_model_name=self.train_config.base_model_name,
            huggingface_token=self.train_config.secrets.huggingface_token,
        ).create_window(parent, view_cls)

    def open_sampling_tool(self, parent, view_cls):
        if self.sample_window is not None:
            if not self.sample_window.controller.use_external_model:
                parent.show_window(self.sample_window)  # re-focus the one already open
                return
            stale_window = self.sample_window
            self.sample_window = None
            stale_window.close()
        if not self.training_callbacks and not self.training_commands:
            controller = SampleWindowController(
                self.train_config,
                use_external_model=False,
            )
            window = view_cls(parent, controller)
            self.sample_window = window
            parent.show_window(window)
            def on_closed():
                if self.sample_window is window:
                    self.sample_window = None
            parent.connect_window_closed(window, on_closed)

    def open_manual_sample_window(self, parent, view_cls):
        training_callbacks = self.training_callbacks
        training_commands = self.training_commands

        if self.sample_window is not None:
            if (
                self.sample_window.controller.use_external_model
                and self.sample_window.controller.commands is training_commands
            ):
                parent.show_window(self.sample_window)  # re-focus the one already open
                return
            stale_window = self.sample_window
            self.sample_window = None
            stale_window.close()

        if training_callbacks and training_commands and not training_commands.get_stop_command():
            controller = SampleWindowController(
                self.train_config,
                use_external_model=True,
                callbacks=training_callbacks,
                commands=training_commands,
            )
            window = view_cls(parent, controller)
            self.sample_window = window
            parent.show_window(window)
            def on_closed():
                if self.sample_window is window:
                    self.sample_window = None
                training_callbacks.set_on_sample_custom()
                training_callbacks.set_on_update_sample_custom_progress()
            parent.connect_window_closed(window, on_closed)

    def sample_now(self):
        train_commands = self.training_commands
        if train_commands:
            train_commands.sample_default()

    def backup_now(self):
        train_commands = self.training_commands
        if train_commands:
            train_commands.backup()

    def save_now(self):
        train_commands = self.training_commands
        if train_commands:
            train_commands.save()

    def export_training(self, file_path: str):
        with open(file_path, "w") as f:
            json.dump(self.train_config.to_pack_dict(secrets=False), f, indent=4)

    def generate_debug_package(self, zip_path: Path):
        self.view.on_update_status("Generating debug package...")
        try:
            config_json_string = json.dumps(self.train_config.to_pack_dict(secrets=False))
            scripts.generate_debug_report.create_debug_package(str(zip_path), config_json_string)
            self.view.on_update_status(f"Debug package saved to {zip_path.name}")
        except Exception as e:
            traceback.print_exc()
            self.view.on_update_status(f"Error generating debug package: {e}")

    def __report_gated_repo_error(self) -> str:
        model_name = self.train_config.base_model_name
        if not os.path.exists(model_name):
            model_name = parse_hf_uri(model_name if "://" in model_name else f"hf://{model_name}").id
        concise_auth_error = f"Cannot access {Path(model_name).name} on HuggingFace.\nAccess is gated and you are not in the authorized list."
        print(concise_auth_error)
        return concise_auth_error

    def __training_thread_function(self):
        with PeakMemoryRecorder("training run", enabled=False):
            self.__training_thread_function_impl()

    def __training_thread_function_impl(self):
        error_caught = False
        error_message = "Error: check the console for details"

        trainer = None
        try:
            self.tensorboard.begin_training(
                self.train_config,
                use_tunnel=self.train_config.cloud.enabled and self.train_config.cloud.tensorboard_tunnel,
            )
            try:
                trainer = create.create_trainer(
                    self.train_config,
                    self.training_callbacks,
                    self.training_commands,
                    reattach=self.view.get_cloud_reattach(),
                    on_tensorboard_error=self.tensorboard.report_error,
                )
                trainer.start()
                if self.train_config.cloud.enabled:
                    self.view.sync_cloud_secrets()

                # Reset session tracking - actual values captured on first progress callback
                self.start_total_steps = None
                self.start_time = time.monotonic()
                trainer.train()
            except Exception as e:
                if self.train_config.cloud.enabled:
                    self.view.sync_cloud_secrets()
                error_caught = True
                if isinstance(e, GatedRepoError):
                    error_message = self.__report_gated_repo_error()
                else:
                    traceback.print_exc()

            # The exception handler has exited, releasing the traceback and batch tensors
            # before fragmentation reporting, backup, and final model saving.
            if self.train_config.debug_mode or os.environ.get("OT_DEBUG_PROFILES") == "1":
                print_fragmentation("training run, at stop")

            if trainer is not None:
                try:
                    trainer.end()
                except Exception:
                    if self.train_config.cloud.enabled:
                        self.view.sync_cloud_secrets()
                    error_caught = True
                    traceback.print_exc()
        except BaseException:
            error_caught = True
            raise
        finally:
            self.tensorboard.end_training(self.train_config, failed=error_caught)

            # clear gpu memory
            del trainer

            self.training_thread = None
            self.training_commands = None
            self.training_callbacks = None
            torch.clear_autocast_cache()
            torch_gc()

        # after trainer.end() + torch_gc: quantifies the reserved-but-unallocated that persists through unload
        if self.train_config.debug_mode or os.environ.get("OT_DEBUG_PROFILES") == "1":
            print_fragmentation("training run, after unload")

        if error_caught:
            self.on_update_status(error_message)
        else:
            self.on_update_status("Stopped")

        # queue UI update on main thread; on_training_stopped applies shared styles, avoid potential race/crash
        self.view.schedule_on_main_thread(lambda: self.view.on_training_stopped(error_caught))

    def sync_run_name(self, *, is_new_invocation: bool = False):
        name = prepare_run_name(self.train_config.training_method, self.train_config.run_name_mode,
                                self.train_config.run_name, is_new_invocation=is_new_invocation)
        self.view.ui_state.get_var("run_name").set(name)

    def start_training(self):
        if self.training_thread is None:
            errors = flush_and_validate_all()
            if self.train_config.multi_gpu:
                available, reason = get_multi_gpu_availability(self._local_gpu_count, self.train_config.cloud.enabled)
                if not available:
                    errors.append(f"Multi-GPU: {reason}")
            if errors:
                self.view.show_validation_errors(errors)
                return

            self.sync_run_name()

            if self.train_config.clear_cache_before_training and self.train_config.latent_caching \
                    and not self.view.confirm("Clear Cache Before Training", "Clear cache?"):
                return

            self.view.save_default()
            self.view.on_training_started()

            self.training_callbacks = TrainCallbacks(
                on_update_train_progress=self.on_update_train_progress,
                on_update_status=self.on_update_status,
            )
            self.training_commands = TrainCommands()
            torch_gc()

            self.training_thread = threading.Thread(target=self.__training_thread_function)
            self.training_thread.start()
        else:
            self.view.on_training_stopping()
            self.on_update_status("Stopping ...")
            self.training_commands.stop()
