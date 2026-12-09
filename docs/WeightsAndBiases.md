# Weights & Biases logging

W&B logging is optional and disabled by default. TensorBoard continues to work
as before. This integration logs training loss, smoothed training loss and the
learning rate of each parameter group. It does not upload images, datasets,
models, configuration files or source code.

Install `wandb==0.31.3` in the Python environment used to run OneTrainer. The
package is also declared as the optional `wandb` extra in `pyproject.toml`.

In the General tab, enable **Enable W&B** and choose a **W&B Project**.
For online logging, authenticate separately using W&B's `wandb login` command
or the `WANDB_API_KEY` environment variable. Do not put API keys in training
presets. Online logging sends metrics to the selected W&B project.

Enable **Offline W&B** to save metrics under the workspace directory without
logging in or uploading. The model's existing **Offline Mode** also forces W&B
offline. Otherwise, the SDK's `WANDB_MODE` environment setting is respected;
it defaults to online. Offline runs can be uploaded later with W&B's tools if desired;
OneTrainer does not sync them automatically.

CLI training configurations use the same fields:

```json
{
  "wandb": true,
  "wandb_project": "onetrainer",
  "wandb_offline": true
}
```

These are additional fields in a complete training configuration. Old presets
default to W&B disabled. Logging runs only in the master process and is skipped
for cache-only runs. Each invocation creates a new W&B run; resuming a checkpoint
does not resume the previous W&B run.

Metrics use `training/global_step` as their x-axis. Training loss is reported
one update behind the learning rate, so W&B's internal step counter is not used
as the training step. The final delayed loss is logged before the run finishes.

The centralized `TrainingLogManager` extends #1800's `TensorboardManager`.
GUI, CLI and remote-host entrypoints own the session; trainers only report
scalars through callbacks. A W&B run covers startup, training and final model
saving, and is finished when that session ends. It is not kept alive by
TensorBoard's Always On mode. Worker callbacks have no scalar sink, so only
the main process logs to W&B.

For cloud training, the local client does not start a W&B run. The remote
training host owns it. Configure W&B credentials on that host for online use,
or enable Offline W&B. W&B credentials are not transferred by this integration.

W&B initialization and logging errors propagate to the training caller. The
session marks errors, interrupts and final-save failures as failed. If cleanup
also fails while training raises, a warning is logged and the original training
exception is preserved.

## Focused tests

Run `python -m unittest discover -s tests -p test_wandb_util.py -v` from the
repository root. These tests use a fake SDK and do not need a W&B account,
network access, GPU or the optional wandb package.
