"""Reusable plotting utilities for reinforcement-learning training curves.

The aggregation order deliberately follows the convention used by OpenAI
Spinning Up: smooth every run independently, then aggregate runs that belong to
the same algorithm.  This avoids a rolling window crossing seed boundaries.

For each algorithm the plotted line is the cross-seed mean.  When at least two
seeds are available, the shaded region is ``mean +/- std_multiplier * sample
standard deviation`` (``ddof=1``).  A one-seed experiment has no defined sample
standard deviation, so no uncertainty band is drawn for it.

References
----------
* https://github.com/openai/spinningup/blob/master/spinup/utils/plot.py
* https://pandas.pydata.org/docs/reference/api/pandas.Series.rolling.html
* https://pandas.pydata.org/docs/reference/api/pandas.DataFrame.ewm.html
* https://matplotlib.org/stable/api/_as_gen/matplotlib.pyplot.fill_between.html
"""

from __future__ import annotations

import os
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Mapping, Optional, Sequence, Tuple, Union

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.figure import Figure


PathLike = Union[str, os.PathLike]
RunSource = Union[PathLike, pd.DataFrame]


@dataclass(frozen=True)
class SmoothingConfig:
    """Configuration for smoothing each seed before cross-seed aggregation.

    Parameters
    ----------
    method:
        ``"ema"`` for an exponential moving average, ``"rolling"`` for a
        fixed-size moving average, or ``"none"`` to disable smoothing.
    rolling_window:
        Number of evaluation points in a rolling window.
    ema_alpha:
        EMA update weight in ``(0, 1]``.  Smaller values produce a smoother
        curve.  It corresponds to ``span = 2 / alpha - 1`` in pandas.
    min_periods:
        Minimum observations needed before returning a smoothed value.
    center:
        Whether a rolling window is centered.  ``False`` is causal and does not
        use future evaluation points.
    """

    method: str = "ema"
    rolling_window: int = 10
    ema_alpha: float = 0.15
    min_periods: int = 1
    center: bool = False

    def __post_init__(self) -> None:
        method = self.method.lower()
        if method not in {"ema", "rolling", "none"}:
            raise ValueError("method must be one of: 'ema', 'rolling', 'none'.")
        if self.rolling_window < 1:
            raise ValueError("rolling_window must be at least 1.")
        if not 0.0 < self.ema_alpha <= 1.0:
            raise ValueError("ema_alpha must be in (0, 1].")
        if self.min_periods < 1:
            raise ValueError("min_periods must be at least 1.")


@dataclass
class CurveSummary:
    """Aggregated data for one algorithm.

    ``statistics`` contains ``x``, ``mean``, ``std`` and ``count`` columns.
    ``aligned_runs`` contains one smoothed column per seed on the common x grid.
    Values outside a seed's observed range remain NaN; they are never
    extrapolated.
    """

    statistics: pd.DataFrame
    aligned_runs: pd.DataFrame
    sources: Tuple[str, ...]


def discover_result_files(
    exp_root: PathLike,
    algorithm: Optional[str] = None,
    environment: Optional[str] = None,
    experiment: Optional[str] = None,
    filename: str = "results.csv",
) -> List[Path]:
    """Find result CSVs for one algorithm/environment/experiment group.

    ``experiment`` is the directory directly below ``algorithm``.  In this
    project it is also used to identify the environment-action exploration
    mode, for example ``"exploration_det"``, ``"exploration_pink"`` or
    ``"exploration_white"``.  Selecting it explicitly prevents runs that use
    different exploration modes from being merged into the same curve.

    Directories below the selected experiment are searched recursively.  In
    particular, server/run-id and seed directory names are intentionally not
    used as filters, so runs from every server and seed are returned together.

    Each returned CSV is treated as one independent run/seed.  When a directory
    contains retries of the same seed, pass an explicit file list instead of
    aggregating all discovered files.
    """

    root = Path(exp_root).expanduser().resolve()
    if algorithm is not None:
        root = root / algorithm
    if experiment is not None:
        root = root / experiment
    if not root.is_dir():
        raise FileNotFoundError("Experiment directory does not exist: {}".format(root))

    files = sorted(root.rglob(filename))
    if environment is not None:
        files = [
            path
            for path in files
            if environment in path.relative_to(root).parts
        ]
    return files


def load_results(
    source: RunSource,
    x_col: str = "env_step",
    y_col: str = "episode_reward",
) -> pd.DataFrame:
    """Load and validate the x/y columns for one run.

    ``source`` can be a ``results.csv`` path or an in-memory DataFrame.  Rows
    with non-numeric or missing x/y values are discarded.  Duplicate x values
    are averaged, then the curve is sorted by x.
    """

    if isinstance(source, pd.DataFrame):
        data = source.copy()
        source_name = "DataFrame"
    else:
        path = Path(source).expanduser().resolve()
        if not path.is_file():
            raise FileNotFoundError("Results file does not exist: {}".format(path))
        data = pd.read_csv(path)
        source_name = str(path)

    missing = [column for column in (x_col, y_col) if column not in data.columns]
    if missing:
        raise ValueError(
            "{} is missing required columns: {}".format(source_name, ", ".join(missing))
        )

    curve = data.loc[:, [x_col, y_col]].copy()
    curve[x_col] = pd.to_numeric(curve[x_col], errors="coerce")
    curve[y_col] = pd.to_numeric(curve[y_col], errors="coerce")
    curve = curve.replace([np.inf, -np.inf], np.nan).dropna()
    if curve.empty:
        raise ValueError("{} has no finite x/y observations.".format(source_name))

    curve = curve.groupby(x_col, as_index=False, sort=True)[y_col].mean()
    return curve.sort_values(x_col).reset_index(drop=True)


def smooth_series(series: pd.Series, config: SmoothingConfig) -> pd.Series:
    """Smooth a single seed without changing its index."""

    method = config.method.lower()
    if method == "none":
        return series.astype(float).copy()
    if method == "rolling":
        return series.rolling(
            window=config.rolling_window,
            min_periods=config.min_periods,
            center=config.center,
        ).mean()
    return series.ewm(
        alpha=config.ema_alpha,
        adjust=False,
        min_periods=config.min_periods,
    ).mean()


class TrainingCurvePlotter:
    """Load, align, aggregate and plot training curves from multiple seeds."""

    def __init__(
        self,
        x_col: str = "env_step",
        y_col: str = "episode_reward",
        smoothing: Optional[SmoothingConfig] = None,
        interpolate: bool = True,
        std_multiplier: float = 1.0,
        min_seed_count: int = 1,
    ) -> None:
        if std_multiplier < 0.0:
            raise ValueError("std_multiplier must be non-negative.")
        if min_seed_count < 1:
            raise ValueError("min_seed_count must be at least 1.")
        self.x_col = x_col
        self.y_col = y_col
        self.smoothing = smoothing or SmoothingConfig()
        self.interpolate = interpolate
        self.std_multiplier = float(std_multiplier)
        self.min_seed_count = int(min_seed_count)

    @staticmethod
    def _source_name(source: RunSource, index: int) -> str:
        if isinstance(source, pd.DataFrame):
            return str(source.attrs.get("name", "dataframe_{}".format(index)))
        return str(Path(source).expanduser().resolve())

    @staticmethod
    def _normalise_sources(sources: Union[RunSource, Sequence[RunSource]]) -> List[RunSource]:
        if isinstance(sources, (pd.DataFrame, str, os.PathLike)):
            return [sources]
        normalised = list(sources)
        if not normalised:
            raise ValueError("Each algorithm must contain at least one run.")
        return normalised

    @staticmethod
    def _align_one_curve(
        curve: pd.DataFrame,
        x_col: str,
        y_col: str,
        x_grid: np.ndarray,
        interpolate: bool,
    ) -> np.ndarray:
        x = curve[x_col].to_numpy(dtype=float)
        y = curve[y_col].to_numpy(dtype=float)
        aligned = np.full(x_grid.shape, np.nan, dtype=float)

        if interpolate and len(x) >= 2:
            inside = (x_grid >= x[0]) & (x_grid <= x[-1])
            aligned[inside] = np.interp(x_grid[inside], x, y)
            return aligned

        if interpolate and len(x) == 1:
            aligned[np.isclose(x_grid, x[0], rtol=0.0, atol=1.0e-12)] = y[0]
            return aligned

        positions = pd.Series(y, index=x).reindex(x_grid)
        return positions.to_numpy(dtype=float)

    def aggregate_group(
        self,
        sources: Union[RunSource, Sequence[RunSource]],
        x_grid: Optional[Sequence[float]] = None,
    ) -> CurveSummary:
        """Smooth and aggregate all seeds for one algorithm.

        If seeds log at different environment steps, they are linearly
        interpolated onto the union grid *inside* their observed ranges.  No
        value is extrapolated before a run starts or after it ends.
        """

        run_sources = self._normalise_sources(sources)
        curves: List[pd.DataFrame] = []
        source_names: List[str] = []
        for index, source in enumerate(run_sources):
            curve = load_results(source, self.x_col, self.y_col)
            curve[self.y_col] = smooth_series(curve[self.y_col], self.smoothing)
            curve = curve.dropna(subset=[self.y_col]).reset_index(drop=True)
            if curve.empty:
                raise ValueError(
                    "Smoothing removed every point from run {}.".format(index)
                )
            curves.append(curve)
            source_names.append(self._source_name(source, index))

        if x_grid is None:
            grid = np.unique(
                np.concatenate(
                    [curve[self.x_col].to_numpy(dtype=float) for curve in curves]
                )
            )
        else:
            grid = np.asarray(list(x_grid), dtype=float)
            grid = np.unique(grid[np.isfinite(grid)])
        if grid.size == 0:
            raise ValueError("x_grid must contain at least one finite value.")

        columns: Dict[str, np.ndarray] = {}
        for index, curve in enumerate(curves):
            columns["run_{:02d}".format(index)] = self._align_one_curve(
                curve,
                self.x_col,
                self.y_col,
                grid,
                self.interpolate,
            )
        aligned = pd.DataFrame(columns, index=pd.Index(grid, name=self.x_col))

        count = aligned.notna().sum(axis=1)
        statistics = pd.DataFrame(
            {
                self.x_col: grid,
                "mean": aligned.mean(axis=1, skipna=True).to_numpy(dtype=float),
                # pandas uses sample standard deviation for ddof=1.
                "std": aligned.std(axis=1, skipna=True, ddof=1).to_numpy(dtype=float),
                "count": count.to_numpy(dtype=int),
            }
        )
        return CurveSummary(
            statistics=statistics,
            aligned_runs=aligned,
            sources=tuple(source_names),
        )

    def plot(
        self,
        groups: Mapping[str, Union[RunSource, Sequence[RunSource]]],
        ax: Optional[Axes] = None,
        figsize: Tuple[float, float] = (9.0, 5.5),
        colors: Optional[Mapping[str, str]] = None,
        title: Optional[str] = None,
        xlabel: str = "Environment steps",
        ylabel: str = "Episode reward",
        x_scale: float = 1.0,
        common_horizon: bool = False,
        show_individual_runs: bool = False,
        individual_alpha: float = 0.12,
        band_alpha: float = 0.20,
        linewidth: float = 2.3,
        legend_seed_count: bool = True,
        warn_single_seed: bool = True,
        output_path: Optional[PathLike] = None,
        dpi: int = 160,
    ) -> Tuple[Figure, Axes, Dict[str, CurveSummary]]:
        """Plot algorithm means and cross-seed standard-deviation bands.

        By default, each algorithm is plotted through its own latest observed
        environment step, so completed runs remain fully visible while other
        jobs are still running.  Set ``common_horizon=True`` only when a
        comparison deliberately needs to be truncated to the x range shared by
        every algorithm.
        """

        if not groups:
            raise ValueError("groups must contain at least one algorithm.")
        if x_scale <= 0.0:
            raise ValueError("x_scale must be positive.")

        summaries: Dict[str, CurveSummary] = {
            label: self.aggregate_group(sources) for label, sources in groups.items()
        }

        common_min: Optional[float] = None
        common_max: Optional[float] = None
        if common_horizon:
            minima: List[float] = []
            maxima: List[float] = []
            for summary in summaries.values():
                stats = summary.statistics
                valid = (stats["count"] >= self.min_seed_count) & np.isfinite(
                    stats["mean"]
                )
                if not bool(valid.any()):
                    raise ValueError("No points satisfy min_seed_count.")
                minima.append(float(stats.loc[valid, self.x_col].min()))
                maxima.append(float(stats.loc[valid, self.x_col].max()))
            common_min = max(minima)
            common_max = min(maxima)
            if common_min > common_max:
                raise ValueError("Algorithms have no overlapping x range.")

        if ax is None:
            figure, axis = plt.subplots(figsize=figsize)
        else:
            axis = ax
            figure = axis.figure

        for label, summary in summaries.items():
            stats = summary.statistics
            valid = (stats["count"] >= self.min_seed_count) & np.isfinite(stats["mean"])
            if common_horizon:
                valid &= stats[self.x_col].between(common_min, common_max)
            if not bool(valid.any()):
                raise ValueError("No plottable points for algorithm {!r}.".format(label))

            x = stats[self.x_col].to_numpy(dtype=float) / x_scale
            mean = stats["mean"].to_numpy(dtype=float)
            color = None if colors is None else colors.get(label)
            legend_label = label
            if legend_seed_count:
                legend_label = "{} (n={})".format(label, len(summary.sources))

            line = axis.plot(
                x[valid.to_numpy()],
                mean[valid.to_numpy()],
                label=legend_label,
                color=color,
                linewidth=linewidth,
                zorder=3,
            )[0]
            line_color = line.get_color()

            if show_individual_runs:
                grid = summary.aligned_runs.index.to_numpy(dtype=float) / x_scale
                raw_range = np.ones(grid.shape, dtype=bool)
                if common_horizon:
                    raw_range &= grid >= float(common_min) / x_scale
                    raw_range &= grid <= float(common_max) / x_scale
                for column in summary.aligned_runs.columns:
                    values = summary.aligned_runs[column].to_numpy(dtype=float)
                    seed_valid = raw_range & np.isfinite(values)
                    axis.plot(
                        grid[seed_valid],
                        values[seed_valid],
                        color=line_color,
                        alpha=individual_alpha,
                        linewidth=0.9,
                        zorder=1,
                    )

            std = stats["std"].to_numpy(dtype=float)
            band_valid = (
                valid.to_numpy()
                & (stats["count"].to_numpy(dtype=int) >= 2)
                & np.isfinite(std)
            )
            if bool(band_valid.any()) and self.std_multiplier > 0.0:
                delta = self.std_multiplier * std
                axis.fill_between(
                    x,
                    mean - delta,
                    mean + delta,
                    where=band_valid,
                    color=line_color,
                    alpha=band_alpha,
                    linewidth=0.0,
                    interpolate=True,
                    zorder=2,
                )
            elif warn_single_seed and len(summary.sources) < 2:
                warnings.warn(
                    "{} has one seed; sample std is undefined, so no band was drawn.".format(
                        label
                    ),
                    RuntimeWarning,
                    stacklevel=2,
                )

        axis.set_xlabel(xlabel)
        axis.set_ylabel(ylabel)
        if title:
            axis.set_title(title)
        axis.grid(True, alpha=0.25, linewidth=0.8)
        axis.spines["top"].set_visible(False)
        axis.spines["right"].set_visible(False)
        axis.margins(x=0.0)
        axis.legend(frameon=False)
        figure.tight_layout()

        if output_path is not None:
            destination = Path(output_path).expanduser().resolve()
            destination.parent.mkdir(parents=True, exist_ok=True)
            figure.savefig(destination, dpi=dpi, bbox_inches="tight")

        return figure, axis, summaries


def plot_training_curves(
    groups: Mapping[str, Union[RunSource, Sequence[RunSource]]],
    x_col: str = "env_step",
    y_col: str = "episode_reward",
    smoothing: Optional[SmoothingConfig] = None,
    interpolate: bool = True,
    std_multiplier: float = 1.0,
    min_seed_count: int = 1,
    **plot_kwargs: object
) -> Tuple[Figure, Axes, Dict[str, CurveSummary]]:
    """Convenience wrapper around :class:`TrainingCurvePlotter`."""

    plotter = TrainingCurvePlotter(
        x_col=x_col,
        y_col=y_col,
        smoothing=smoothing,
        interpolate=interpolate,
        std_multiplier=std_multiplier,
        min_seed_count=min_seed_count,
    )
    return plotter.plot(groups, **plot_kwargs)


__all__ = [
    "CurveSummary",
    "SmoothingConfig",
    "TrainingCurvePlotter",
    "discover_result_files",
    "load_results",
    "plot_training_curves",
    "smooth_series",
]
