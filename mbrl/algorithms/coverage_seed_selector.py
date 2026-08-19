"""Coverage-adaptive rollout seed selection for MBPO-CARI.

The selector mixes uniformly sampled states from the complete real replay
buffer with non-terminal next states from a rolling recent buffer.  The recent
mixture coefficient is controlled by the retained effective state coverage.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any, Dict, Optional

import numpy as np


COVERAGE_LOG_GROUP = "coverage"
COVERAGE_LOG_FORMAT = [
    ("env_step", "S", "int"),
    ("model_update", "U", "int"),
    ("recent_rank", "RR", "float"),
    ("full_rank", "FR", "float"),
    ("full_rank_ema", "FEMA", "float"),
    ("reference_rank", "REF", "float"),
    ("coverage_ratio", "COV", "float"),
    ("rho_target", "RT", "float"),
    ("rho", "RHO", "float"),
    ("num_valid_recent", "VALID", "int"),
    ("coverage_sample_size", "CS", "int"),
    ("num_recent_seeds", "REC", "int"),
    ("num_full_seeds", "FULL", "int"),
    ("fallback_to_uniform", "FB", "int"),
    ("computation_time", "TIME", "time"),
]


@dataclass(frozen=True)
class CARIConfig:
    """Configuration for coverage-adaptive recent initialization."""

    recent_buffer_capacity: int = 1000
    coverage_sample_size: int = 1000
    rho_max: float = 0.5
    rho_init: float = 0.0
    rho_ema_decay: float = 0.9
    full_rank_ema_decay: float = 0.9
    rank_eps: float = 1.0e-8
    std_floor: float = 1.0e-6
    update_interval: int = 1
    warmup_until_recent_full: bool = True
    use_next_obs_as_seed: bool = True

    @classmethod
    def from_mapping(cls, cfg: Any) -> "CARIConfig":
        def get(name: str, default: Any) -> Any:
            if hasattr(cfg, "get"):
                return cfg.get(name, default)
            return getattr(cfg, name, default)

        result = cls(
            recent_buffer_capacity=int(get("recent_buffer_capacity", 1000)),
            coverage_sample_size=int(get("coverage_sample_size", 1000)),
            rho_max=float(get("rho_max", 0.5)),
            rho_init=float(get("rho_init", 0.0)),
            rho_ema_decay=float(get("rho_ema_decay", 0.9)),
            full_rank_ema_decay=float(get("full_rank_ema_decay", 0.9)),
            rank_eps=float(get("rank_eps", 1.0e-8)),
            std_floor=float(get("std_floor", 1.0e-6)),
            update_interval=int(get("update_interval", 1)),
            warmup_until_recent_full=bool(
                get("warmup_until_recent_full", True)
            ),
            use_next_obs_as_seed=bool(get("use_next_obs_as_seed", True)),
        )
        if result.recent_buffer_capacity < 1:
            raise ValueError("cari.recent_buffer_capacity must be at least 1.")
        if result.coverage_sample_size < 2:
            raise ValueError("cari.coverage_sample_size must be at least 2.")
        if not 0.0 <= result.rho_init <= result.rho_max:
            raise ValueError("cari.rho_init must be in [0, rho_max].")
        if not 0.0 < result.rho_max <= 0.5:
            raise ValueError("cari.rho_max must be in (0, 0.5].")
        if not 0.0 <= result.rho_ema_decay < 1.0:
            raise ValueError("cari.rho_ema_decay must be in [0, 1).")
        if not 0.0 <= result.full_rank_ema_decay < 1.0:
            raise ValueError("cari.full_rank_ema_decay must be in [0, 1).")
        if result.rank_eps <= 0.0:
            raise ValueError("cari.rank_eps must be positive.")
        if result.std_floor <= 0.0:
            raise ValueError("cari.std_floor must be positive.")
        if result.update_interval < 1:
            raise ValueError("cari.update_interval must be at least 1.")
        return result


class RunningStateStats:
    """Numerically stable online mean and variance for real observations."""

    def __init__(self, std_floor: float):
        self.std_floor = float(std_floor)
        self.count = 0
        self.mean: Optional[np.ndarray] = None
        self.m2: Optional[np.ndarray] = None

    def update(self, state: np.ndarray) -> None:
        value = np.asarray(state, dtype=np.float64)
        if value.ndim != 1:
            raise ValueError(f"Expected one state vector, got shape {value.shape}.")
        self.count += 1
        if self.mean is None:
            self.mean = value.copy()
            self.m2 = np.zeros_like(value)
            return
        delta = value - self.mean
        self.mean += delta / self.count
        self.m2 += delta * (value - self.mean)

    def update_batch(self, states: np.ndarray) -> None:
        values = np.asarray(states, dtype=np.float64)
        if values.ndim != 2:
            raise ValueError(f"Expected a state matrix, got shape {values.shape}.")
        for value in values:
            self.update(value)

    def normalize(self, states: np.ndarray) -> np.ndarray:
        values = np.asarray(states, dtype=np.float64)
        if self.mean is None or self.m2 is None or self.count < 2:
            return values
        variance = self.m2 / max(self.count - 1, 1)
        std = np.sqrt(np.maximum(variance, self.std_floor**2))
        return (values - self.mean) / std


def effective_rank(states: np.ndarray, eps: float = 1.0e-8) -> float:
    """Return the covariance participation ratio of a state matrix."""

    values = np.asarray(states, dtype=np.float64)
    if values.ndim != 2 or len(values) < 2:
        return 0.0
    covariance = np.atleast_2d(np.cov(values, rowvar=False))
    eigenvalues = np.linalg.eigvalsh(covariance)
    eigenvalues = np.maximum(eigenvalues, 0.0)
    total = float(eigenvalues.sum())
    if total <= eps:
        return 0.0
    return float(total * total / (np.square(eigenvalues).sum() + eps))


def _combine_and_shuffle(
    full_obs: np.ndarray,
    recent_obs: np.ndarray,
    rng: np.random.Generator,
) -> np.ndarray:
    if len(full_obs) == 0:
        combined = np.asarray(recent_obs).copy()
    elif len(recent_obs) == 0:
        combined = np.asarray(full_obs).copy()
    else:
        combined = np.concatenate([full_obs, recent_obs], axis=0)
    if len(combined) > 1:
        combined = combined[rng.permutation(len(combined))]
    return combined


class CoverageAdaptiveSeedSelector:
    """Adapt the recent rollout-seed ratio using anchored state coverage."""

    def __init__(
        self,
        cfg: Any,
        rng: Optional[np.random.Generator] = None,
    ):
        self.cfg = CARIConfig.from_mapping(cfg)
        self.rng = rng if rng is not None else np.random.default_rng()
        self.state_stats = RunningStateStats(self.cfg.std_floor)
        self.full_rank_ema: Optional[float] = None
        self.reference_rank = 0.0
        self.recent_rank = 0.0
        self.full_rank = 0.0
        self.coverage_ratio = 0.0
        self.rho_target = 0.0
        self.rho = self.cfg.rho_init
        self.last_metrics = self._default_metrics()

    @staticmethod
    def _default_metrics() -> Dict[str, float]:
        return {
            "env_step": 0,
            "model_update": 0,
            "recent_rank": 0.0,
            "full_rank": 0.0,
            "full_rank_ema": 0.0,
            "reference_rank": 0.0,
            "coverage_ratio": 0.0,
            "rho_target": 0.0,
            "rho": 0.0,
            "num_valid_recent": 0,
            "coverage_sample_size": 0,
            "num_recent_seeds": 0,
            "num_full_seeds": 0,
            "fallback_to_uniform": 1,
            "computation_time": 0.0,
        }

    def observe_transition(self, transition: Any) -> None:
        """Update normalization statistics from one real transition."""

        obs = transition[0]
        self.state_stats.update(obs)

    def initialize_state_stats(self, replay_buffer: Any) -> None:
        """Initialize statistics from a pre-populated real replay buffer."""

        if self.state_stats.count > 0:
            return
        num_stored = int(getattr(replay_buffer, "num_stored", len(replay_buffer)))
        if num_stored > 0:
            self.state_stats.update_batch(replay_buffer.obs[:num_stored])

    def update_coverage(
        self,
        replay_buffer: Any,
        recent_buffer: Any,
        model_update: int,
        env_step: int,
    ) -> None:
        """Update anchored coverage and the smoothed recent ratio."""

        started_at = time.perf_counter()
        metrics = self._default_metrics()
        metrics.update({"env_step": env_step, "model_update": model_update})

        recent_count = int(
            getattr(recent_buffer, "num_stored", len(recent_buffer))
        )
        recent_terminated = np.asarray(
            recent_buffer.terminated[:recent_count], dtype=bool
        )
        valid_indices = np.flatnonzero(~recent_terminated)
        metrics["num_valid_recent"] = int(len(valid_indices))

        warmup = (
            self.cfg.warmup_until_recent_full
            and recent_count < self.cfg.recent_buffer_capacity
        )
        should_update = model_update % self.cfg.update_interval == 0
        full_count = int(
            getattr(replay_buffer, "num_stored", len(replay_buffer))
        )
        sample_size = min(
            self.cfg.coverage_sample_size,
            full_count,
            len(valid_indices),
        )

        if not warmup and should_update and sample_size >= 2:
            full_indices = self.rng.choice(
                full_count, size=sample_size, replace=False
            )
            recent_indices = self.rng.choice(
                valid_indices, size=sample_size, replace=False
            )
            recent_source = (
                recent_buffer.next_obs
                if self.cfg.use_next_obs_as_seed
                else recent_buffer.obs
            )
            full_states = self.state_stats.normalize(
                replay_buffer.obs[full_indices]
            )
            recent_states = self.state_stats.normalize(
                recent_source[recent_indices]
            )
            full_rank = effective_rank(full_states, self.cfg.rank_eps)
            recent_rank = effective_rank(recent_states, self.cfg.rank_eps)
            self.full_rank = full_rank
            self.recent_rank = recent_rank

            if self.full_rank_ema is None:
                self.full_rank_ema = full_rank
            else:
                decay = self.cfg.full_rank_ema_decay
                self.full_rank_ema = (
                    decay * self.full_rank_ema + (1.0 - decay) * full_rank
                )
            self.reference_rank = max(
                self.reference_rank, float(self.full_rank_ema)
            )
            coverage = float(
                np.clip(
                    recent_rank / (self.reference_rank + self.cfg.rank_eps),
                    0.0,
                    1.0,
                )
            )
            rho_target = self.cfg.rho_max * coverage
            self.coverage_ratio = coverage
            self.rho_target = rho_target
            self.rho = (
                self.cfg.rho_ema_decay * self.rho
                + (1.0 - self.cfg.rho_ema_decay) * rho_target
            )
            self.rho = float(np.clip(self.rho, 0.0, self.cfg.rho_max))
            metrics.update(
                {
                    "recent_rank": recent_rank,
                    "full_rank": full_rank,
                    "full_rank_ema": float(self.full_rank_ema),
                    "reference_rank": self.reference_rank,
                    "coverage_ratio": coverage,
                    "rho_target": rho_target,
                    "rho": self.rho,
                    "coverage_sample_size": sample_size,
                    "fallback_to_uniform": 0,
                }
            )
        else:
            metrics.update(
                {
                    "full_rank_ema": float(self.full_rank_ema or 0.0),
                    "reference_rank": self.reference_rank,
                    "recent_rank": self.recent_rank,
                    "full_rank": self.full_rank,
                    "coverage_ratio": self.coverage_ratio,
                    "rho_target": self.rho_target,
                    "rho": self.rho,
                    "coverage_sample_size": sample_size,
                    "fallback_to_uniform": 1,
                }
            )

        metrics["computation_time"] = time.perf_counter() - started_at
        self.last_metrics = metrics

    def select_initial_obs(
        self,
        replay_buffer: Any,
        recent_buffer: Any,
        rollout_batch_size: int,
    ) -> np.ndarray:
        """Sample and shuffle full/recent rollout seeds using current rho."""

        started_at = time.perf_counter()
        recent_count = int(
            getattr(recent_buffer, "num_stored", len(recent_buffer))
        )
        valid_indices = np.flatnonzero(
            ~np.asarray(recent_buffer.terminated[:recent_count], dtype=bool)
        )
        num_recent = int(self.rho * rollout_batch_size)
        if len(valid_indices) == 0 or num_recent == 0:
            result = np.asarray(replay_buffer.sample(rollout_batch_size).obs)
            self.last_metrics["num_recent_seeds"] = 0
            self.last_metrics["num_full_seeds"] = rollout_batch_size
            self.last_metrics["fallback_to_uniform"] = 1
        else:
            num_full = rollout_batch_size - num_recent
            chosen = self.rng.choice(
                valid_indices, size=num_recent, replace=True
            )
            recent_source = (
                recent_buffer.next_obs
                if self.cfg.use_next_obs_as_seed
                else recent_buffer.obs
            )
            recent_seeds = np.asarray(recent_source[chosen])
            full_seeds = np.asarray(replay_buffer.sample(num_full).obs)
            result = _combine_and_shuffle(full_seeds, recent_seeds, self.rng)
            self.last_metrics["num_recent_seeds"] = num_recent
            self.last_metrics["num_full_seeds"] = num_full
            self.last_metrics["fallback_to_uniform"] = 0
        self.last_metrics["computation_time"] += (
            time.perf_counter() - started_at
        )
        return result
