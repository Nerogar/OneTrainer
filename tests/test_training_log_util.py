import tempfile
import unittest
import warnings
from types import SimpleNamespace
from unittest.mock import Mock, patch

from modules.util.callbacks.TrainCallbacks import TrainCallbacks
from modules.util.enum.TensorboardMode import TensorboardMode
from modules.util.training_log_util import TrainingLogManager


class TrainingLogManagerTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.config = SimpleNamespace(
            wandb=True, wandb_project="test", wandb_offline=True, offline_mode=False,
            workspace_dir=directory.name, run_name="first", only_cache=False,
            cloud=SimpleNamespace(enabled=False), tensorboard_mode=TensorboardMode.OFF,
            tensorboard_port=6006, tensorboard_expose=False,
        )
        self.sdk = Mock()
        self.process = Mock()
        self.process.poll.return_value = None
        self.start_process = self.enterContext(patch("modules.util.tensorboard_util.TensorboardProcess", return_value=self.process))
        self.load = self.enterContext(patch("modules.util.wandb_util.importlib.import_module", return_value=self.sdk))

    def manager(self, **kwargs):
        manager = TrainingLogManager(**kwargs)
        self.addCleanup(manager.shutdown)
        return manager

    def test_idle_has_no_wandb_run_and_session_owns_scalars_and_finish(self):
        manager = self.manager(persistent=True)
        manager.sync(self.config)
        self.load.assert_not_called()
        with manager.training_session(self.config):
            callbacks = TrainCallbacks(on_log_scalar=manager.add_scalar)
            callbacks.on_log_scalar("loss/train_step", 0.5, 10)
            self.sdk.init.return_value.finish.assert_not_called()
        self.sdk.init.return_value.log.assert_called_once_with({"training/global_step": 10, "loss/train_step": 0.5})
        self.sdk.init.return_value.finish.assert_called_once_with(exit_code=0)
        manager.shutdown()
        self.sdk.init.return_value.finish.assert_called_once()

    def test_disabled_cache_and_cloud_client_never_initialize_sdk(self):
        for name, value in (("wandb", False), ("only_cache", True), ("cloud", SimpleNamespace(enabled=True))):
            with self.subTest(field=name):
                previous = getattr(self.config, name)
                setattr(self.config, name, value)
                with self.manager().training_session(self.config):
                    pass
                setattr(self.config, name, previous)
        self.load.assert_not_called()

    def test_tensorboard_train_only_starts_and_stops_without_wandb(self):
        self.config.wandb = False
        self.config.tensorboard_mode = TensorboardMode.TRAIN_ONLY
        manager = self.manager()
        manager.sync(self.config)
        self.start_process.assert_not_called()
        with manager.training_session(self.config):
            self.start_process.assert_called_once()
            self.process.stop.assert_not_called()
        self.process.stop.assert_called_once_with()
        self.load.assert_not_called()

    def test_always_on_tensorboard_survives_two_wandb_sessions(self):
        self.config.tensorboard_mode = TensorboardMode.ALWAYS_ON
        manager = self.manager(persistent=True)
        manager.sync(self.config)
        self.start_process.assert_called_once()
        self.load.assert_not_called()
        with manager.training_session(self.config):
            pass
        self.config.run_name = "second"
        with manager.training_session(self.config):
            pass
        self.assertEqual([c.kwargs["name"] for c in self.sdk.init.call_args_list], ["first", "second"])
        self.assertEqual(self.sdk.init.return_value.finish.call_count, 2)
        self.start_process.assert_called_once()
        self.process.stop.assert_not_called()
        manager.shutdown()
        self.process.stop.assert_called_once_with()

    def test_failed_startup_rolls_back_tensorboard_and_releases_session(self):
        self.config.tensorboard_mode = TensorboardMode.TRAIN_ONLY
        self.load.side_effect = ModuleNotFoundError(name="wandb")
        manager = self.manager()
        with self.assertRaises(RuntimeError), manager.training_session(self.config):
            self.fail("A failed session must not enter the training body")
        self.process.stop.assert_called_once_with()
        self.assertFalse(manager._training)
        self.assertIsNone(manager._wandb_logger)

    def test_failed_training_preserved_even_if_finish_fails(self):
        manager = self.manager()
        error = ValueError("training failed")
        self.sdk.init.return_value.finish.side_effect = OSError("finish failed")
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            with (
                self.assertLogs("modules.util.training_log_util", level="WARNING"),
                self.assertRaises(ValueError) as raised,
                manager.training_session(self.config),
            ):
                raise error
        self.assertIs(raised.exception, error)
        self.sdk.init.return_value.finish.assert_called_once_with(exit_code=1)
        self.assertFalse(manager._training)

    def test_successful_training_reports_finish_failure_and_stops_tensorboard(self):
        self.config.tensorboard_mode = TensorboardMode.TRAIN_ONLY
        self.sdk.init.return_value.finish.side_effect = OSError("finish failed")
        manager = self.manager()
        with self.assertRaisesRegex(OSError, "finish failed"), manager.training_session(self.config):
            pass
        self.process.stop.assert_called_once_with()
        self.assertIsNone(manager._wandb_logger)

    def test_shutdown_finishes_active_run_as_failed_once(self):
        manager = self.manager()
        manager.begin_training(self.config)
        manager.shutdown()
        manager.shutdown()
        manager.end_training(self.config)
        self.sdk.init.return_value.finish.assert_called_once_with(exit_code=1)

    def test_late_session_end_cannot_restart_always_on_after_shutdown(self):
        self.config.tensorboard_mode = TensorboardMode.ALWAYS_ON
        manager = self.manager(persistent=True)
        manager.begin_training(self.config)
        manager.shutdown()
        manager.end_training(self.config)
        self.start_process.assert_called_once()
        self.process.stop.assert_called_once_with()
        self.assertIsNone(manager.process)

    def test_offline_mode_forces_wandb_offline(self):
        self.config.wandb_offline = False
        self.config.offline_mode = True
        with self.manager().training_session(self.config):
            pass
        self.assertEqual(self.sdk.init.call_args.kwargs["mode"], "offline")

    def test_worker_callbacks_have_no_sink_and_sink_errors_propagate(self):
        TrainCallbacks().on_log_scalar("loss/train_step", 0.5, 10)
        callbacks = TrainCallbacks()
        sink = Mock(side_effect=OSError("log failed"))
        callbacks.set_on_log_scalar(sink)
        with self.assertRaisesRegex(OSError, "log failed"):
            callbacks.on_log_scalar("loss/train_step", 0.5, 10)

    def test_interrupted_training_finishes_as_failed(self):
        with self.assertRaises(KeyboardInterrupt), self.manager().training_session(self.config):
            raise KeyboardInterrupt
        self.sdk.init.return_value.finish.assert_called_once_with(exit_code=1)

    def test_overlapping_session_rejected_without_losing_first_run(self):
        manager = self.manager()
        manager.begin_training(self.config)
        with self.assertRaisesRegex(RuntimeError, "already active"):
            manager.begin_training(self.config)
        self.sdk.init.assert_called_once()
        manager.end_training(self.config)
        self.sdk.init.return_value.finish.assert_called_once_with(exit_code=0)

    def test_nested_context_rejection_does_not_finish_outer_session(self):
        manager = self.manager()
        with manager.training_session(self.config):
            with self.assertRaisesRegex(RuntimeError, "already active"), manager.training_session(self.config):
                self.fail("Nested session was allowed")
            self.sdk.init.return_value.finish.assert_not_called()
        self.sdk.init.return_value.finish.assert_called_once_with(exit_code=0)


if __name__ == "__main__":
    unittest.main()
