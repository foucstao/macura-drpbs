"""Concise, persistent terminal progress for model-based RL training."""

from __future__ import annotations

import contextlib
import math
import time
from typing import Any, Callable, Iterator, Optional

import tqdm


def format_duration(seconds: float) -> str:
    """Formats a duration as HH:MM:SS without wrapping after 24 hours."""
    if not math.isfinite(seconds) or seconds < 0:
        return "--:--:--"
    total_seconds = int(seconds)
    hours, remainder = divmod(total_seconds, 3600)
    minutes, secs = divmod(remainder, 60)
    return f"{hours:02d}:{minutes:02d}:{secs:02d}"


class TrainingProgress:
    """Shows one persistent Overall line per epoch and per model update.

    This class is deliberately display-only. The callbacks observe existing
    training loops and never control how many environment, model, or SAC
    updates are executed.
    """

    def __init__(
        self,
        algorithm: str,
        total_steps: int,
        epoch_length: int,
        enabled: bool = True,
        refresh_interval: float = 1.0,
        clock: Callable[[], float] = time.perf_counter,
        run_start: Optional[float] = None,
        output_file: Optional[Any] = None,
    ) -> None:
        self.algorithm = algorithm
        self.total_steps = int(total_steps)
        self.epoch_length = max(int(epoch_length), 1)
        self.enabled = bool(enabled)
        self.refresh_interval = max(float(refresh_interval), 0.1)
        self._clock = clock
        self._run_start = self._clock() if run_start is None else float(run_start)
        self._output_file = output_file

        self._completed_steps = 0
        self._epoch = 0
        self._overall_bar: Optional[tqdm.tqdm] = None
        self._model_bar: Optional[tqdm.tqdm] = None
        self._model_epochs = 0
        self._last_overall_refresh = -math.inf

    def start_training(self) -> None:
        """Opens the Overall line for the first training epoch."""
        self.start_epoch(self._completed_steps, self._epoch)

    def start_epoch(self, completed_steps: int, epoch: Optional[int] = None) -> None:
        """Opens a new Overall line after the previous epoch line was retained."""
        completed_steps = min(int(completed_steps), self.total_steps)
        self._completed_steps = completed_steps
        if epoch is not None:
            self._epoch = int(epoch)
        if (
            not self.enabled
            or self._overall_bar is not None
            or completed_steps >= self.total_steps
        ):
            return
        self._overall_bar = tqdm.tqdm(
            total=self.total_steps,
            initial=completed_steps,
            desc=f"{self.algorithm} Overall (epoch {self._epoch + 1})",
            dynamic_ncols=True,
            leave=True,
            mininterval=self.refresh_interval,
            smoothing=0.1,
            position=0,
            file=self._output_file,
            bar_format=(
                "{desc}: {n_fmt}/{total_fmt} |{bar}| "
                "{percentage:6.2f}% {postfix}"
            ),
        )
        self._set_overall_postfix(0, 0, refresh=True)
        self._last_overall_refresh = self._clock()

    @contextlib.contextmanager
    def phase(self, _name: str, refresh: bool = False) -> Iterator[None]:
        """Compatibility no-op for the previous timing wrappers."""
        del refresh
        yield

    def set_context(self, **_values: Any) -> None:
        """Compatibility no-op; detailed phase metadata is intentionally hidden."""

    def record_sac_updates(self, _count: int, _real_batches: int = 0) -> None:
        """Compatibility no-op; per-step SAC counts are shown by ``update_step``."""

    def update_ac(self, ac_updates: int, ac_updates_target: int) -> None:
        """Refreshes the SAC round counter on Overall without advancing a step."""
        if self._overall_bar is None:
            return
        self._set_overall_postfix(ac_updates, ac_updates_target, refresh=False)
        now = self._clock()
        if now - self._last_overall_refresh >= self.refresh_interval:
            self._overall_bar.refresh()
            self._last_overall_refresh = now

    def start_model_train(self, env_step: int) -> None:
        """Starts a retained, open-ended progress line for one model update."""
        if not self.enabled:
            return
        if self._model_bar is not None:
            self.finish_model_train()
        self._model_epochs = 0
        self._model_bar = tqdm.tqdm(
            total=None,
            desc=f"Model train @ env step {int(env_step):,}",
            unit="batch",
            dynamic_ncols=True,
            leave=True,
            mininterval=0.5,
            smoothing=0.1,
            position=1,
            file=self._output_file,
            bar_format="{desc}: {n_fmt} batches [elapsed={elapsed}] {postfix}",
        )

    def model_batch_callback(
        self, _epoch: int, _loss: Any, _meta: Any, mode: str
    ) -> None:
        """Counts only optimizer-training batches, excluding validation batches."""
        if self._model_bar is not None and mode == "train":
            self._model_bar.update(1)

    def model_epoch_callback(
        self,
        _model: Any,
        _train_iteration: int,
        epoch: int,
        _training_loss: float,
        _eval_score: Any,
        _best_val_score: Any,
    ) -> None:
        """Records how many model epochs actually ran before stopping."""
        self._model_epochs = int(epoch) + 1
        if self._model_bar is not None:
            self._model_bar.set_postfix_str(
                f"epochs={self._model_epochs}", refresh=False
            )

    def finish_model_train(self) -> None:
        """Finalizes the model line without removing it from terminal history."""
        if self._model_bar is None:
            return
        self._model_bar.set_postfix_str(
            f"epochs={self._model_epochs}", refresh=False
        )
        self._model_bar.refresh()
        self._model_bar.close()
        self._model_bar = None

    def rollout_step(
        self,
        _depth: int,
        _horizon: int,
        _alive: int,
        _transitions_added: int,
    ) -> None:
        """Compatibility no-op; rollout details are not printed to the terminal."""

    def update_step(
        self,
        completed_steps: int,
        ac_updates: int = 0,
        ac_updates_target: int = 0,
        **_context: Any,
    ) -> None:
        """Advances Overall and shows actual/target SAC updates for this step."""
        completed_steps = min(int(completed_steps), self.total_steps)
        if completed_steps < self._completed_steps:
            raise ValueError("Training progress cannot move backwards.")
        if self._overall_bar is None:
            self.start_epoch(self._completed_steps, self._epoch)

        delta = completed_steps - self._completed_steps
        self._completed_steps = completed_steps
        if self._overall_bar is not None:
            self._set_overall_postfix(ac_updates, ac_updates_target, refresh=False)
            if delta:
                self._overall_bar.update(delta)

        epoch_finished = completed_steps % self.epoch_length == 0
        training_finished = completed_steps >= self.total_steps
        if epoch_finished or training_finished:
            self._close_overall(ac_updates, ac_updates_target)
            if epoch_finished:
                self._epoch += 1

    def refresh(self, force: bool = False) -> None:
        if self._overall_bar is not None and force:
            self._overall_bar.refresh()

    def write(self, message: str) -> None:
        if self.enabled:
            target = self._overall_bar or self._model_bar
            tqdm.tqdm.write(
                message,
                file=target.fp if target is not None else self._output_file,
            )

    def close(self) -> None:
        self.finish_model_train()
        self._close_overall(0, 0)

    def _set_overall_postfix(
        self, ac_updates: int, ac_updates_target: int, refresh: bool
    ) -> None:
        if self._overall_bar is None:
            return
        elapsed = format_duration(self._clock() - self._run_start)
        self._overall_bar.set_postfix_str(
            f"elapsed_total={elapsed} | AC={int(ac_updates)}/{int(ac_updates_target)}",
            refresh=refresh,
        )

    def _close_overall(self, ac_updates: int, ac_updates_target: int) -> None:
        if self._overall_bar is None:
            return
        self._set_overall_postfix(ac_updates, ac_updates_target, refresh=False)
        self._overall_bar.refresh()
        self._overall_bar.close()
        self._overall_bar = None
