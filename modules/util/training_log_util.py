import contextlib
import logging
from typing import TYPE_CHECKING

from modules.util.tensorboard_util import TensorboardManager
from modules.util.wandb_util import WandbLogger

if TYPE_CHECKING:
    from modules.util.config.TrainConfig import TrainConfig


class TrainingLogManager(TensorboardManager):
    """Extend the centralized TensorBoard lifecycle with optional scalar logging."""

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self._wandb_logger: WandbLogger | None = None

    def begin_training(self, config: "TrainConfig", *, use_tunnel: bool = False):
        with self._lock:
            if self._wandb_logger is not None:
                raise RuntimeError("A W&B training session is already active")
            super().begin_training(config, use_tunnel=use_tunnel)
            try:
                # Cloud jobs own their logger in train_remote, on the training
                # host. Worker ranks get callbacks without a scalar sink.
                if config.wandb and not config.cloud.enabled and not config.only_cache:
                    logger = WandbLogger(
                        enabled=True, project=config.wandb_project, name=config.run_name,
                        directory=config.workspace_dir,
                        offline=config.wandb_offline or config.offline_mode,
                    )
                    self._wandb_logger = logger.__enter__()
            except BaseException:
                super().end_training(config, failed=True)
                raise

    def add_scalar(self, tag: str, value: float, global_step: int):
        with self._lock:
            if self._wandb_logger is not None:
                self._wandb_logger.add_scalar(tag, value, global_step)

    def _finish_wandb(self, *, failed: bool):
        logger, self._wandb_logger = self._wandb_logger, None
        if logger is not None:
            try:
                logger.close(exit_code=1 if failed else 0)
            except Exception:
                if not failed:
                    raise
                logging.getLogger(__name__).warning("Could not finish W&B logging", exc_info=True)

    def end_training(self, config: "TrainConfig", *, failed: bool = False):
        with self._lock:
            try:
                self._finish_wandb(failed=failed)
            except BaseException:
                failed = True
                raise
            finally:
                # A training thread can finish after the UI has shut down.
                # Do not resurrect an Always-On process in that case.
                if not self._is_shutdown:
                    super().end_training(config, failed=failed)

    @contextlib.contextmanager
    def training_session(self, config: "TrainConfig", *, use_tunnel: bool = False):
        # Rejected initialization must not end a session owned by another caller.
        self.begin_training(config, use_tunnel=use_tunnel)
        try:
            yield
        except BaseException:
            self.end_training(config, failed=True)
            raise
        else:
            self.end_training(config)

    def shutdown(self):
        with self._lock:
            try:
                self._finish_wandb(failed=True)
            finally:
                super().shutdown()
