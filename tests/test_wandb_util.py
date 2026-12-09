import unittest
import warnings
from unittest.mock import Mock, patch

from modules.util.wandb_util import WandbLogger


class WandbLoggerTests(unittest.TestCase):
    def make_logger(self, **overrides):
        options = {"enabled": True, "project": "test-project", "name": "test-run", "directory": "."}
        return WandbLogger(**(options | overrides))

    def test_disabled_does_not_import_or_initialize_sdk(self):
        with patch("modules.util.wandb_util.importlib.import_module") as load:
            with self.make_logger(enabled=False) as logger:
                logger.add_scalar("loss/train_step", 0.5, 10)
            load.assert_not_called()

    def test_delayed_loss_and_final_loss_keep_training_step(self):
        sdk = Mock()
        run = sdk.init.return_value
        with (
            patch("modules.util.wandb_util.importlib.import_module", return_value=sdk),
            self.make_logger(offline=True) as logger,
        ):
            logger.add_scalar("lr/unet", 0.001, 11)
            logger.add_scalar("loss/train_step", 0.5, 10)
            logger.add_scalar("smooth_loss/train_step", 0.6, 10)
            logger.add_scalar("lr/unet", 0.0009, 12)
            logger.add_scalar("loss/train_step", 0.4, 11)
        self.assertEqual(sdk.init.call_args.kwargs["mode"], "offline")
        self.assertEqual(sdk.init.call_args.kwargs["project"], "test-project")
        self.assertNotIn("config", sdk.init.call_args.kwargs)
        sdk.Settings.assert_called_once_with(disable_git=True, disable_code=True)
        calls = run.log.call_args_list
        self.assertEqual([c.args[0]["training/global_step"] for c in calls], [11, 10, 10, 12, 11])
        self.assertEqual(calls[-1].args[0]["loss/train_step"], 0.4)
        self.assertTrue(all(not c.kwargs for c in calls))
        for pattern in ("loss/*", "smooth_loss/*", "lr/*"):
            run.define_metric.assert_any_call(pattern, step_metric="training/global_step")
        run.finish.assert_called_once_with(exit_code=0)
        logger.close()
        run.finish.assert_called_once()

    def test_default_mode_leaves_sdk_environment_controls_intact(self):
        sdk = Mock()
        with patch("modules.util.wandb_util.importlib.import_module", return_value=sdk), self.make_logger():
            pass
        self.assertIsNone(sdk.init.call_args.kwargs["mode"])

    def test_empty_project_rejected_before_sdk_import(self):
        with patch("modules.util.wandb_util.importlib.import_module") as load:
            with self.assertRaisesRegex(ValueError, "W&B Project"), self.make_logger(project="  "):
                pass
            load.assert_not_called()

    def test_missing_sdk_has_actionable_error(self):
        with (
            patch("modules.util.wandb_util.importlib.import_module", side_effect=ModuleNotFoundError(name="wandb")),
            self.assertRaisesRegex(RuntimeError, "optional wandb dependency"),
            self.make_logger(),
        ):
            pass

    def test_broken_transitive_dependency_not_reported_as_missing_wandb(self):
        error = ModuleNotFoundError(name="some_dependency")
        with (
            patch("modules.util.wandb_util.importlib.import_module", side_effect=error),
            self.assertRaises(ModuleNotFoundError) as raised,
            self.make_logger(),
        ):
            pass
        self.assertIs(raised.exception, error)

    def test_partial_initialization_finishes_failed_run(self):
        sdk = Mock()
        sdk.init.return_value.define_metric.side_effect = ValueError("bad metric")
        with (
            patch("modules.util.wandb_util.importlib.import_module", return_value=sdk),
            self.assertRaisesRegex(ValueError, "bad metric"),
            self.make_logger(),
        ):
            pass
        sdk.init.return_value.finish.assert_called_once_with(exit_code=1)

    def test_training_exception_or_interrupt_is_preserved_when_finish_fails(self):
        for error in (ValueError("training failed"), KeyboardInterrupt()):
            with self.subTest(error=type(error)):
                sdk = Mock()
                sdk.init.return_value.finish.side_effect = OSError("finish failed")
                with (
                    patch("modules.util.wandb_util.importlib.import_module", return_value=sdk),
                    self.assertLogs("modules.util.wandb_util", level="WARNING"),
                    self.assertRaises(type(error)) as raised,
                    self.make_logger(),
                ):
                    raise error
                self.assertIs(raised.exception, error)
                sdk.init.return_value.finish.assert_called_once_with(exit_code=1)

    def test_logging_error_finishes_failed_run(self):
        sdk = Mock()
        sdk.init.return_value.log.side_effect = OSError("log failed")
        with (
            patch("modules.util.wandb_util.importlib.import_module", return_value=sdk),
            self.assertRaisesRegex(OSError, "log failed"),
            self.make_logger() as logger,
        ):
            logger.add_scalar("loss/train_step", 0.5, 10)
        sdk.init.return_value.finish.assert_called_once_with(exit_code=1)

    def test_cleanup_does_not_mask_training_error_when_warnings_are_errors(self):
        sdk = Mock()
        sdk.init.return_value.finish.side_effect = OSError("finish failed")
        original = ValueError("training failed")
        with (
            patch("modules.util.wandb_util.importlib.import_module", return_value=sdk),
            warnings.catch_warnings(),
        ):
            warnings.simplefilter("error")
            with (
                self.assertLogs("modules.util.wandb_util", level="WARNING"),
                self.assertRaises(ValueError) as raised,
                self.make_logger(),
            ):
                raise original
        self.assertIs(raised.exception, original)


if __name__ == "__main__":
    unittest.main()
