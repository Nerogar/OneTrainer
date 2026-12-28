# Training from CLI

All training functionality is available through the CLI command `python scripts/train.py`. The training configuration is
stored in a `.json` file that is passed to this script.

Some options require specifying paths to files with a specific
layout. These files can be created using the create_train_files.py script. You can call the script like
this `python scripts/create_train_files.py -h`.

To simplify the creation of the training config, you can export your settings from the UI by using the export button.
This will create a single file that contains every setting.

### Overriding Configuration Values

You can override individual configuration fields from the command line with `--config-value KEY=VALUE` (can be passed multiple times, with dot notation for nested settings such as `cloud.tensorboard_tunnel=false`).

For TensorBoard:
- `tensorboard_mode`: `OFF`, `TRAIN_ONLY`, or `ALWAYS_ON` (for example, `--config-value tensorboard_mode=OFF`). In CLI training, `ALWAYS_ON` behaves like `TRAIN_ONLY` (TensorBoard stops when the CLI script exits).
- `tensorboard_port`: Port number for TensorBoard.
- Note: the legacy `tensorboard` and `tensorboard_always_on` keys have been replaced by `tensorboard_mode`.
