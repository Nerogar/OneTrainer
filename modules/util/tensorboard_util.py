import contextlib
import os
import re
import subprocess
import sys
import threading
import traceback
import webbrowser
from collections import deque
from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING

from modules.util.enum.TensorboardMode import TensorboardMode
from modules.util.tqdm_util import tqdm

if TYPE_CHECKING:
    from modules.util.config.TrainConfig import TrainConfig
    from modules.util.ui.UIState import BaseUIState

# Match only known startup notices; unknown output must remain visible.
_QUIET_LINES = {
    "",
    "TensorFlow installation not found - running with reduced feature set.",
    "NOTE: Using experimental fast data loading logic. To disable, pass",
    '"--load_fast=false" and report issues on GitHub. More details:',
    "https://github.com/tensorflow/tensorboard/issues/4784",
    "Serving TensorBoard on localhost; to expose to the network, use a proxy or pass --bind_all",
}
_PKG_RESOURCES_WARNING = re.compile(
    r".*[\\/]tensorboard[\\/]default\.py:\d+: UserWarning: pkg_resources is deprecated as an API\..*"
)


def validate_tensorboard_port(port) -> int:
    if isinstance(port, bool) or not isinstance(port, int) or not 1 <= port <= 65535:
        raise ValueError(f"TensorBoard port must be an integer between 1 and 65535 (got {port!r}).")
    return port


def build_tensorboard_args(workspace_dir: str, port: int | str, expose: bool) -> list[str]:
    tensorboard_log_dir = os.path.join(workspace_dir, "tensorboard")
    args = [
        "--logdir",
        tensorboard_log_dir,
        "--port",
        str(port),
        "--samples_per_plugin=images=100,scalars=10000",
    ]
    args.append("--bind_all" if expose else "--host=localhost")
    return args


class TensorboardProcess(subprocess.Popen):
    """Drain TensorBoard output without hiding failures or blocking the UI."""

    def __init__(self, args, *, on_exit: Callable[["TensorboardProcess", int, str], None] | None = None):
        self._stopping = False
        self._debug = bool(os.environ.get("OT_DEBUG_WARNINGS"))
        self._on_exit = on_exit
        self._recent_output: deque[str] = deque(maxlen=5)
        super().__init__(
            [sys.executable, "-m", "modules.util.tensorboard_main", *args],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            errors="replace",
        )
        self._reader = threading.Thread(target=self._read_output, name="tensorboard-output", daemon=True)
        self._reader.start()

    def _read_output(self):
        assert self.stdout is not None
        skip_import = False
        with self.stdout:
            for line in self.stdout:
                message = line.strip()
                if skip_import and message == "import pkg_resources":
                    skip_import = False
                    continue
                skip_import = not self._debug and bool(_PKG_RESOURCES_WARNING.fullmatch(message))
                if skip_import:
                    continue
                if self._debug or message not in _QUIET_LINES:
                    if message:
                        self._recent_output.append(message)
                    tqdm.write(line, end="", file=sys.stderr)
        returncode = self.wait()
        if returncode and not self._stopping:
            tqdm.write(f"TensorBoard exited with code {returncode}", file=sys.stderr)
            if self._on_exit is not None:
                try:
                    self._on_exit(self, returncode, "\n".join(self._recent_output))
                except Exception:
                    traceback.print_exc()

    def terminate(self):
        if self.poll() is None:
            self._stopping = True
        super().terminate()

    def kill(self):
        if self.poll() is None:
            self._stopping = True
        super().kill()

    def stop(self, timeout: float = 5.0):
        if self.poll() is not None:
            return
        self._stopping = True
        try:
            self.terminate()
            self.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            self.kill()
            with contextlib.suppress(Exception):
                self.wait(timeout=timeout)
        except Exception:
            pass


class TensorboardManager:
    """Single owner for the TensorBoard subprocess across UI idle and training runs."""

    _UI_WATCH_FIELDS = ("tensorboard_mode", "workspace_dir", "tensorboard_expose", "tensorboard_port")

    def __init__(
        self,
        *,
        persistent: bool = False,
        error_restart_delay: float = 5.0,
        on_error: Callable[[str], None] | None = None,
    ):
        self.persistent = persistent
        self.error_restart_delay = error_restart_delay
        self._on_error = on_error
        self._lock = threading.RLock()
        self._process: TensorboardProcess | None = None
        self._settings: tuple[str, int, bool] | None = None
        self._training = False
        self._tunnel_active = False
        self._restart_timer: threading.Timer | None = None
        self._is_shutdown = False
        self._last_error_key: tuple | None = None

    @property
    def process(self) -> TensorboardProcess | None:
        return self._process

    def _should_run(self, config: "TrainConfig") -> bool:
        if config.tensorboard_mode == TensorboardMode.OFF or self._tunnel_active:
            return False
        if self._training:
            return True
        return self.persistent and config.tensorboard_mode == TensorboardMode.ALWAYS_ON

    def report_error(self, message: str, *, key: tuple | None = None):
        with self._lock:
            if key is not None:
                if key == self._last_error_key:
                    return
                self._last_error_key = key
            callback = self._on_error
        if callback is not None:
            try:
                callback(message)
            except Exception:
                traceback.print_exc()

    def _on_process_exit(
        self,
        proc: TensorboardProcess,
        settings: tuple[str, int, bool],
        returncode: int,
        detail: str,
    ):
        with self._lock:
            if self._is_shutdown or self._process is not proc:
                return
            self._process = None
            self._settings = None
        workspace_dir, port, _ = settings
        msg = f"TensorBoard for '{workspace_dir}' on port {port} exited with code {returncode}."
        self.report_error(f"{msg}\n{detail}" if detail else msg, key=("exit", settings, returncode, detail))

    def _stop_process(self):
        proc = self._process
        self._process = None
        self._settings = None
        if proc is not None:
            proc.stop()

    def _ensure_running(self, config: "TrainConfig") -> tuple[str, tuple] | None:
        try:
            port = validate_tensorboard_port(config.tensorboard_port)
        except ValueError as exc:
            self._stop_process()
            return (str(exc), ("port", config.tensorboard_port))

        desired = (os.path.abspath(config.workspace_dir), port, bool(config.tensorboard_expose))
        if self._process is not None and self._process.poll() is None and self._settings == desired:
            self._last_error_key = None
            return None

        self._stop_process()
        workspace_dir, port, expose = desired
        try:
            os.makedirs(Path(os.path.join(workspace_dir, "tensorboard")).absolute(), exist_ok=True)
            args = build_tensorboard_args(workspace_dir, port, expose)
            self._process = TensorboardProcess(
                args,
                on_exit=lambda p, rc, detail, s=desired: self._on_process_exit(p, s, rc, detail),
            )
            self._settings = desired
            return None
        except Exception as exc:
            traceback.print_exc()
            self._process = None
            self._settings = None
            return (
                f"Failed to start TensorBoard for '{workspace_dir}' on port {port}: {exc}",
                ("start", desired, type(exc).__name__, str(exc)),
            )

    def _cancel_restart_timer(self):
        timer = self._restart_timer
        self._restart_timer = None
        if timer is not None:
            timer.cancel()

    def _schedule_restart(self, config: "TrainConfig"):
        self._cancel_restart_timer()
        delay = max(0.0, self.error_restart_delay)

        def _restart():
            error = None
            with self._lock:
                if self._is_shutdown or self._restart_timer is not timer:
                    return
                self._restart_timer = None
                error = self._reconcile(config)
            if error is not None:
                self.report_error(error[0], key=error[1])

        timer = threading.Timer(delay, _restart)
        timer.daemon = True
        self._restart_timer = timer
        timer.start()

    def _reconcile(self, config: "TrainConfig") -> tuple[str, tuple] | None:
        if self._should_run(config):
            return self._ensure_running(config)
        else:
            self._stop_process()
            self._last_error_key = None
            return None

    def sync(self, config: "TrainConfig"):
        error = None
        with self._lock:
            if self._is_shutdown:
                return
            self._cancel_restart_timer()
            error = self._reconcile(config)
        if error is not None:
            self.report_error(error[0], key=error[1])

    def begin_training(self, config: "TrainConfig", *, use_tunnel: bool = False):
        error = None
        with self._lock:
            self._is_shutdown = False
            self._cancel_restart_timer()
            self._training = True
            self._tunnel_active = use_tunnel and config.tensorboard_mode != TensorboardMode.OFF
            error = self._reconcile(config)
        if error is not None:
            self.report_error(error[0], key=error[1])

    def end_training(self, config: "TrainConfig", *, failed: bool = False):
        error = None
        with self._lock:
            self._training = False
            self._tunnel_active = False
            self._cancel_restart_timer()
            if failed:
                self._stop_process()
                if not self._is_shutdown and self._should_run(config):
                    self._schedule_restart(config)
            else:
                error = self._reconcile(config)
        if error is not None:
            self.report_error(error[0], key=error[1])

    @contextlib.contextmanager
    def training_session(self, config: "TrainConfig", *, use_tunnel: bool = False):
        try:
            self.begin_training(config, use_tunnel=use_tunnel)
            yield
        except BaseException:
            self.end_training(config, failed=True)
            raise
        else:
            self.end_training(config, failed=False)

    def shutdown(self):
        with self._lock:
            self._is_shutdown = True
            self._training = False
            self._tunnel_active = False
            self._last_error_key = None
            self._cancel_restart_timer()
            self._stop_process()

    def open_in_browser(self, config: "TrainConfig"):
        webbrowser.open(f"http://localhost:{config.tensorboard_port}", new=0, autoraise=False)

    def bind_ui_state(self, ui_state: "BaseUIState", config: "TrainConfig") -> Callable[[], None]:
        def on_change(*_args):
            if getattr(ui_state, "updating", False):
                return
            self.sync(config)

        traces = [
            (name, ui_state.add_var_trace(name, on_change))
            for name in self._UI_WATCH_FIELDS
        ]
        self.sync(config)

        def unbind():
            for name, trace_id in traces:
                ui_state.remove_var_trace(name, trace_id)
            traces.clear()

        return unbind
