import importlib
import logging


class WandbLogger:
    """Optional scalar logging with training steps independent of W&B's step counter."""

    def __init__(self, *, enabled: bool, project: str, name: str, directory: str, offline: bool = False):
        self.enabled = enabled
        self.project = project
        self.name = name
        self.directory = directory
        self.offline = offline
        self.run = None

    def __enter__(self):
        if not self.enabled:
            return self
        if not self.project.strip():
            raise ValueError("Set a W&B Project before enabling Weights & Biases logging")
        try:
            wandb = importlib.import_module("wandb")
        except ModuleNotFoundError as exc:
            if exc.name != "wandb":
                raise
            raise RuntimeError("W&B logging requires wandb. Install the optional wandb dependency or disable W&B.") from exc

        self.run = wandb.init(
            project=self.project.strip(),
            name=self.name,
            dir=self.directory,
            mode="offline" if self.offline else None,
            settings=wandb.Settings(disable_git=True, disable_code=True),
        )
        try:
            self.run.define_metric("training/global_step")
            for pattern in ("loss/*", "smooth_loss/*", "lr/*"):
                self.run.define_metric(pattern, step_metric="training/global_step")
        except BaseException as exc:
            self.__exit__(type(exc), exc, exc.__traceback__)
            raise
        return self

    def add_scalar(self, tag: str, value: float, global_step: int):
        if self.run is not None:
            # Loss arrives one update behind learning rates. Passing step= here
            # would discard older steps; log the training step as a custom axis.
            self.run.log({"training/global_step": global_step, tag: value})

    def close(self, exit_code: int = 0):
        if self.run is not None:
            run, self.run = self.run, None
            run.finish(exit_code=exit_code)

    def __exit__(self, exc_type, exc_value, traceback):
        if exc_type is None:
            self.close()
        else:
            try:
                self.close(exit_code=1)
            except Exception as exc:
                # A logging cleanup error must not replace the training error.
                logging.getLogger(__name__).warning("Could not finish W&B logging: %s", exc)
        return False
