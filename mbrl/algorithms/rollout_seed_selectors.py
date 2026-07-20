"""Rollout seed selectors for model-based policy optimization.

This module implements Decision-Relevant Predictive Belief Shift (DR-PBS).
DR-PBS changes only the states used to start model rollouts; it does not alter
the dynamics-model loss, SAC updates, rollout horizon, or synthetic-data count.
"""

from __future__ import annotations

import pathlib
import time
from dataclasses import dataclass
from typing import Any, Dict, Optional, Sequence

import numpy as np
import torch


DRPBS_LOG_GROUP = "drpbs"
DRPBS_LOG_FORMAT = [
    ("env_step", "S", "int"),
    ("model_update", "U", "int"),
    ("score_mean", "MEAN", "float"),
    ("score_std", "STD", "float"),
    ("score_max", "MAX", "float"),
    ("score_median", "MED", "float"),
    ("score_q90", "Q90", "float"),
    ("num_valid_recent", "VALID", "int"),
    ("num_priority_seeds", "PRI", "int"),
    ("num_uniform_seeds", "UNI", "int"),
    ("fallback_to_uniform", "FB", "int"),
    ("mu_shift_mean", "DMU", "float"),
    ("variance_shift_mean", "DVAR", "float"),
    ("computation_time", "TIME", "time"),
]


@dataclass(frozen=True)
class DRPBSConfig:
    """Configuration shared by the recent and DR-PBS selectors."""

    enabled: bool = True
    priority_ratio: float = 0.5
    score_warmup_model_updates: int = 5
    variance_floor: float = 1.0e-6
    priority_eps: float = 1.0e-3
    score_clip_quantile: float = 0.99
    use_next_obs_as_seed: bool = True
    save_debug_npz: bool = False

    @classmethod
    def from_mapping(cls, cfg: Any) -> "DRPBSConfig":
        def get(name: str, default: Any) -> Any:
            if hasattr(cfg, "get"):
                return cfg.get(name, default)
            return getattr(cfg, name, default)

        result = cls(
            enabled=bool(get("enabled", True)),
            priority_ratio=float(get("priority_ratio", 0.5)),
            score_warmup_model_updates=int(
                get("score_warmup_model_updates", 5)
            ),
            variance_floor=float(get("variance_floor", 1.0e-6)),
            priority_eps=float(get("priority_eps", 1.0e-3)),
            score_clip_quantile=float(get("score_clip_quantile", 0.99)),
            use_next_obs_as_seed=bool(get("use_next_obs_as_seed", True)),
            save_debug_npz=bool(get("save_debug_npz", False)),
        )
        if not 0.0 <= result.priority_ratio <= 1.0:
            raise ValueError("drpbs.priority_ratio must be in [0, 1].")
        if result.variance_floor <= 0.0:
            raise ValueError("drpbs.variance_floor must be positive.")
        if result.priority_eps <= 0.0:
            raise ValueError("drpbs.priority_eps must be positive.")
        if not 0.0 < result.score_clip_quantile <= 1.0:
            raise ValueError("drpbs.score_clip_quantile must be in (0, 1].")
        return result


@dataclass
class _PreUpdateCache:
    """Small cache retained while the dynamics model is being updated."""

    obs: np.ndarray
    act: np.ndarray
    next_obs: np.ndarray
    rewards: np.ndarray
    valid_indices: np.ndarray
    y_pre_all: torch.Tensor
    policy_noise: torch.Tensor
    alpha: torch.Tensor


def symmetric_kl_1d(
    mu_pre: torch.Tensor,
    var_pre: torch.Tensor,
    mu_post: torch.Tensor,
    var_post: torch.Tensor,
    variance_floor: float = 1.0e-6,
) -> torch.Tensor:
    """Returns the symmetric KL between pairs of one-dimensional Gaussians."""

    var_pre = torch.clamp(var_pre, min=variance_floor)
    var_post = torch.clamp(var_post, min=variance_floor)
    score = 0.25 * (
        var_pre / var_post
        + var_post / var_pre
        - 2.0
        + (mu_post - mu_pre).pow(2)
        * (var_pre.reciprocal() + var_post.reciprocal())
    )
    score = torch.nan_to_num(score, nan=0.0, posinf=0.0, neginf=0.0)
    return torch.clamp(score, min=0.0)


def rank_normalize_scores(
    scores: torch.Tensor,
    priority_eps: float = 1.0e-3,
    clip_quantile: float = 0.99,
) -> torch.Tensor:
    """Sanitizes scores and converts their ordinary ranks to probabilities."""

    flat_scores = scores.detach().flatten()
    if flat_scores.numel() == 0:
        return flat_scores
    sanitized = torch.nan_to_num(
        flat_scores, nan=0.0, posinf=0.0, neginf=0.0
    ).clamp_min(0.0)
    clip_value = torch.quantile(sanitized, clip_quantile)
    sanitized = torch.clamp(sanitized, max=clip_value)

    if sanitized.numel() == 1:
        return torch.ones_like(sanitized)
    if torch.allclose(sanitized, sanitized[0].expand_as(sanitized)):
        return torch.full_like(sanitized, 1.0 / sanitized.numel())

    order = torch.argsort(sanitized)
    ranks = torch.empty_like(sanitized)
    ranks[order] = torch.arange(
        sanitized.numel(), device=sanitized.device, dtype=sanitized.dtype
    )
    ranks = ranks / float(max(sanitized.numel() - 1, 1))
    weights = ranks + priority_eps
    return weights / weights.sum()


def _default_metrics() -> Dict[str, float]:
    return {
        "env_step": 0,
        "model_update": 0,
        "score_mean": 0.0,
        "score_std": 0.0,
        "score_max": 0.0,
        "score_median": 0.0,
        "score_q90": 0.0,
        "num_valid_recent": 0,
        "num_priority_seeds": 0,
        "num_uniform_seeds": 0,
        "fallback_to_uniform": 0,
        "mu_shift_mean": 0.0,
        "variance_shift_mean": 0.0,
        "computation_time": 0.0,
    }


def _combine_and_shuffle(
    uniform_obs: np.ndarray,
    selected_obs: np.ndarray,
    rng: np.random.Generator,
) -> np.ndarray:
    if len(uniform_obs) == 0:
        combined = np.asarray(selected_obs).copy()
    elif len(selected_obs) == 0:
        combined = np.asarray(uniform_obs).copy()
    else:
        combined = np.concatenate([uniform_obs, selected_obs], axis=0)
    if len(combined) > 1:
        combined = combined[rng.permutation(len(combined))]
    return combined


class RolloutSeedSelector:
    """Base interface for rollout seed selectors."""

    def __init__(
        self,
        cfg: DRPBSConfig,
        rng: Optional[np.random.Generator] = None,
        work_dir: Optional[str] = None,
    ):
        self.cfg = cfg
        self.rng = rng if rng is not None else np.random.default_rng()
        self.work_dir = pathlib.Path(work_dir) if work_dir is not None else None
        self.last_metrics = _default_metrics()

    def before_model_update(
        self, recent_buffer: Any, model_update: int
    ) -> None:
        del recent_buffer, model_update

    def after_model_update(
        self, recent_buffer: Any, model_update: int, env_step: int
    ) -> None:
        del recent_buffer, model_update, env_step

    def select_initial_obs(
        self,
        replay_buffer: Any,
        recent_buffer: Any,
        rollout_batch_size: int,
    ) -> np.ndarray:
        del recent_buffer
        self.last_metrics["num_uniform_seeds"] = rollout_batch_size
        return np.asarray(replay_buffer.sample(rollout_batch_size).obs)


class UniformSeedSelector(RolloutSeedSelector):
    """Original MBPO behavior: uniformly sample observations from full replay."""

    def after_model_update(
        self, recent_buffer: Any, model_update: int, env_step: int
    ) -> None:
        recent = recent_buffer.get_all()
        valid = ~np.asarray(recent.terminateds, dtype=bool)
        self.last_metrics = _default_metrics()
        self.last_metrics.update(
            {
                "env_step": env_step,
                "model_update": model_update,
                "num_valid_recent": int(valid.sum()),
            }
        )


class RecentSeedSelector(RolloutSeedSelector):
    """Mixes full-replay observations with recent non-terminal next observations."""

    def after_model_update(
        self, recent_buffer: Any, model_update: int, env_step: int
    ) -> None:
        recent = recent_buffer.get_all()
        valid = ~np.asarray(recent.terminateds, dtype=bool)
        self.last_metrics = _default_metrics()
        self.last_metrics.update(
            {
                "env_step": env_step,
                "model_update": model_update,
                "num_valid_recent": int(valid.sum()),
            }
        )

    def select_initial_obs(
        self,
        replay_buffer: Any,
        recent_buffer: Any,
        rollout_batch_size: int,
    ) -> np.ndarray:
        start = time.perf_counter()
        recent = recent_buffer.get_all()
        valid_indices = np.flatnonzero(~np.asarray(recent.terminateds, dtype=bool))
        num_recent = int(self.cfg.priority_ratio * rollout_batch_size)
        num_uniform = rollout_batch_size - num_recent
        if len(valid_indices) == 0 or num_recent == 0:
            self.last_metrics["fallback_to_uniform"] = int(num_recent > 0)
            self.last_metrics["num_priority_seeds"] = 0
            self.last_metrics["num_uniform_seeds"] = rollout_batch_size
            result = np.asarray(replay_buffer.sample(rollout_batch_size).obs)
        else:
            chosen = self.rng.choice(valid_indices, size=num_recent, replace=True)
            recent_seeds = np.asarray(recent.next_obs)[chosen]
            uniform = np.asarray(replay_buffer.sample(num_uniform).obs)
            result = _combine_and_shuffle(uniform, recent_seeds, self.rng)
            self.last_metrics["num_priority_seeds"] = num_recent
            self.last_metrics["num_uniform_seeds"] = num_uniform
        self.last_metrics["computation_time"] += time.perf_counter() - start
        return result


class DRPBSSeedSelector(RolloutSeedSelector):
    """Decision-Relevant Predictive Belief Shift rollout seed selector."""

    def __init__(
        self,
        cfg: DRPBSConfig,
        dynamics_model: Any,
        sac_agent: Any,
        rng: Optional[np.random.Generator] = None,
        torch_generator: Optional[torch.Generator] = None,
        work_dir: Optional[str] = None,
    ):
        super().__init__(cfg, rng=rng, work_dir=work_dir)
        if not cfg.use_next_obs_as_seed:
            raise ValueError(
                "DR-PBS requires drpbs.use_next_obs_as_seed=true."
            )
        if not hasattr(sac_agent.policy, "sample_using_eps"):
            raise TypeError("DR-PBS requires a Gaussian policy with sample_using_eps().")
        self.dynamics_model = dynamics_model
        self.sac_agent = sac_agent
        self.torch_generator = torch_generator
        self._cache: Optional[_PreUpdateCache] = None
        self._probabilities: Optional[np.ndarray] = None
        self._scores: Optional[np.ndarray] = None
        self._mu_pre: Optional[np.ndarray] = None
        self._mu_post: Optional[np.ndarray] = None
        self._var_pre: Optional[np.ndarray] = None
        self._var_post: Optional[np.ndarray] = None
        self._pending_env_step = 0
        self._fallback = False

    @property
    def device(self) -> torch.device:
        return torch.device(self.dynamics_model.device)

    def _predict_ensemble_next_obs_mean(
        self, obs: np.ndarray, act: np.ndarray
    ) -> torch.Tensor:
        """Adapts OneDTransitionRewardModel to return E x B next-state means."""

        model_in = self.dynamics_model._get_model_input(obs, act).float()
        pred_mean, _ = self.dynamics_model.model.forward(
            model_in, use_propagation=False
        )
        if pred_mean.ndim == 2:
            pred_mean = pred_mean.unsqueeze(0)
        next_obs_mean = (
            pred_mean[..., :-1]
            if self.dynamics_model.learned_rewards
            else pred_mean
        )
        if self.dynamics_model.target_is_delta:
            obs_tensor = torch.as_tensor(
                obs, dtype=next_obs_mean.dtype, device=next_obs_mean.device
            )
            next_obs_mean = next_obs_mean + obs_tensor.unsqueeze(0)
            for dim in self.dynamics_model.no_delta_list:
                next_obs_mean[..., dim] = pred_mean[..., dim]
        return next_obs_mean

    def _soft_bellman_targets(
        self,
        next_obs_mean: torch.Tensor,
        rewards: np.ndarray,
        policy_noise: torch.Tensor,
        alpha: torch.Tensor,
    ) -> torch.Tensor:
        ensemble_size, batch_size, obs_dim = next_obs_mean.shape
        flat_obs = next_obs_mean.reshape(ensemble_size * batch_size, obs_dim)
        flat_noise = policy_noise.reshape(
            ensemble_size * batch_size, policy_noise.shape[-1]
        )
        action, log_prob, _ = self.sac_agent.policy.sample_using_eps(
            flat_obs, flat_noise
        )
        q1, q2 = self.sac_agent.critic_target(flat_obs, action)
        soft_value = torch.min(q1, q2) - alpha * log_prob
        reward_tensor = torch.as_tensor(
            rewards, dtype=soft_value.dtype, device=soft_value.device
        ).view(1, batch_size)
        return reward_tensor + self.sac_agent.gamma * soft_value.view(
            ensemble_size, batch_size
        )

    def _new_policy_noise(self, ensemble_size: int, batch_size: int) -> torch.Tensor:
        action_dim = int(self.sac_agent.policy.action_scale.numel())
        return torch.randn(
            (ensemble_size, batch_size, action_dim),
            generator=self.torch_generator,
            device=self.device,
        )

    def _elite_indices(self, ensemble_size: int) -> torch.Tensor:
        elite_models: Optional[Sequence[int]] = getattr(
            self.dynamics_model.model, "elite_models", None
        )
        if elite_models is None or len(elite_models) == 0:
            elite_models = list(range(ensemble_size))
        return torch.as_tensor(elite_models, dtype=torch.long, device=self.device)

    def before_model_update(
        self, recent_buffer: Any, model_update: int
    ) -> None:
        self.last_metrics = _default_metrics()
        self.last_metrics["model_update"] = model_update
        self._cache = None
        self._probabilities = None
        self._scores = None
        self._fallback = False
        if model_update < self.cfg.score_warmup_model_updates:
            self._fallback = True
            return

        recent = recent_buffer.get_all()
        valid_indices = np.flatnonzero(~np.asarray(recent.terminateds, dtype=bool))
        self.last_metrics["num_valid_recent"] = int(len(valid_indices))
        if len(valid_indices) == 0:
            self._fallback = True
            return

        start = time.perf_counter()
        obs = np.asarray(recent.obs)[valid_indices].copy()
        act = np.asarray(recent.act)[valid_indices].copy()
        next_obs = np.asarray(recent.next_obs)[valid_indices].copy()
        rewards = np.asarray(recent.rewards)[valid_indices].copy()
        with torch.no_grad():
            next_obs_mean = self._predict_ensemble_next_obs_mean(obs, act)
            policy_noise = self._new_policy_noise(
                next_obs_mean.shape[0], next_obs_mean.shape[1]
            )
            alpha = torch.as_tensor(
                self.sac_agent.alpha, dtype=next_obs_mean.dtype, device=self.device
            ).detach().clone()
            y_pre_all = self._soft_bellman_targets(
                next_obs_mean, rewards, policy_noise, alpha
            ).detach()
        self._cache = _PreUpdateCache(
            obs=obs,
            act=act,
            next_obs=next_obs,
            rewards=rewards,
            valid_indices=valid_indices,
            y_pre_all=y_pre_all,
            policy_noise=policy_noise,
            alpha=alpha,
        )
        self.last_metrics["computation_time"] += time.perf_counter() - start

    def after_model_update(
        self, recent_buffer: Any, model_update: int, env_step: int
    ) -> None:
        self._pending_env_step = env_step
        self.last_metrics["env_step"] = env_step
        self.last_metrics["model_update"] = model_update
        if self._cache is None:
            recent = recent_buffer.get_all()
            valid = ~np.asarray(recent.terminateds, dtype=bool)
            self.last_metrics["num_valid_recent"] = int(valid.sum())
            self.last_metrics["fallback_to_uniform"] = 1
            return

        start = time.perf_counter()
        with torch.no_grad():
            next_obs_mean = self._predict_ensemble_next_obs_mean(
                self._cache.obs, self._cache.act
            )
            y_post_all = self._soft_bellman_targets(
                next_obs_mean,
                self._cache.rewards,
                self._cache.policy_noise,
                self._cache.alpha,
            )
            elite_indices = self._elite_indices(y_post_all.shape[0])
            y_pre = self._cache.y_pre_all.index_select(0, elite_indices)
            y_post = y_post_all.index_select(0, elite_indices)
            mu_pre = y_pre.mean(dim=0)
            mu_post = y_post.mean(dim=0)
            var_pre = y_pre.var(dim=0, unbiased=False).clamp_min(
                self.cfg.variance_floor
            )
            var_post = y_post.var(dim=0, unbiased=False).clamp_min(
                self.cfg.variance_floor
            )
            finite_components = (
                torch.isfinite(mu_pre)
                & torch.isfinite(mu_post)
                & torch.isfinite(var_pre)
                & torch.isfinite(var_post)
            )
            if not bool(finite_components.any()):
                self._fallback = True
                self.last_metrics["fallback_to_uniform"] = 1
                self.last_metrics["computation_time"] += time.perf_counter() - start
                return
            raw_scores = symmetric_kl_1d(
                mu_pre,
                var_pre,
                mu_post,
                var_post,
                variance_floor=self.cfg.variance_floor,
            )
            probabilities = rank_normalize_scores(
                raw_scores,
                priority_eps=self.cfg.priority_eps,
                clip_quantile=self.cfg.score_clip_quantile,
            )

        sanitized_scores = torch.nan_to_num(
            raw_scores, nan=0.0, posinf=0.0, neginf=0.0
        ).clamp_min(0.0)
        score_clip = torch.quantile(
            sanitized_scores, self.cfg.score_clip_quantile
        )
        sanitized_scores = torch.clamp(sanitized_scores, max=score_clip)
        self._scores = sanitized_scores.cpu().numpy()
        self._probabilities = probabilities.cpu().numpy()
        self._mu_pre = mu_pre.cpu().numpy()
        self._mu_post = mu_post.cpu().numpy()
        self._var_pre = var_pre.cpu().numpy()
        self._var_post = var_post.cpu().numpy()
        self.last_metrics.update(
            {
                "score_mean": float(sanitized_scores.mean().item()),
                "score_std": float(
                    sanitized_scores.std(unbiased=False).item()
                ),
                "score_max": float(sanitized_scores.max().item()),
                "score_median": float(sanitized_scores.median().item()),
                "score_q90": float(torch.quantile(sanitized_scores, 0.9).item()),
                "mu_shift_mean": float(torch.abs(mu_post - mu_pre).mean().item()),
                "variance_shift_mean": float(
                    torch.abs(var_post - var_pre).mean().item()
                ),
            }
        )
        self.last_metrics["computation_time"] += time.perf_counter() - start

    def _save_debug_arrays(
        self, recent_buffer: Any, selected_count_valid: np.ndarray
    ) -> None:
        if not self.cfg.save_debug_npz or self.work_dir is None:
            return
        recent = recent_buffer.get_all()
        size = len(recent)
        score = np.zeros(size, dtype=np.float64)
        mu_pre = np.zeros(size, dtype=np.float64)
        mu_post = np.zeros(size, dtype=np.float64)
        var_pre = np.zeros(size, dtype=np.float64)
        var_post = np.zeros(size, dtype=np.float64)
        probability = np.zeros(size, dtype=np.float64)
        selected_count = np.zeros(size, dtype=np.int64)
        if self._cache is not None and self._scores is not None:
            idx = self._cache.valid_indices
            score[idx] = self._scores
            mu_pre[idx] = self._mu_pre
            mu_post[idx] = self._mu_post
            var_pre[idx] = self._var_pre
            var_post[idx] = self._var_post
            probability[idx] = self._probabilities
            selected_count[idx] = selected_count_valid
        output_dir = self.work_dir / "npz"
        output_dir.mkdir(parents=True, exist_ok=True)
        np.savez(
            output_dir / f"drpbs_step_{self._pending_env_step}.npz",
            obs=np.asarray(recent.obs),
            next_obs=np.asarray(recent.next_obs),
            score=score,
            mu_pre=mu_pre,
            mu_post=mu_post,
            var_pre=var_pre,
            var_post=var_post,
            sample_probability=probability,
            selected_count=selected_count,
        )

    def select_initial_obs(
        self,
        replay_buffer: Any,
        recent_buffer: Any,
        rollout_batch_size: int,
    ) -> np.ndarray:
        start = time.perf_counter()
        num_priority = int(self.cfg.priority_ratio * rollout_batch_size)
        if (
            self._fallback
            or self._cache is None
            or self._probabilities is None
            or num_priority == 0
        ):
            self.last_metrics["fallback_to_uniform"] = int(num_priority > 0)
            self.last_metrics["num_priority_seeds"] = 0
            self.last_metrics["num_uniform_seeds"] = rollout_batch_size
            result = np.asarray(replay_buffer.sample(rollout_batch_size).obs)
            selected_count = np.zeros(
                0 if self._cache is None else len(self._cache.valid_indices),
                dtype=np.int64,
            )
            self._save_debug_arrays(recent_buffer, selected_count)
        else:
            num_uniform = rollout_batch_size - num_priority
            local_indices = self.rng.choice(
                len(self._cache.valid_indices),
                size=num_priority,
                replace=True,
                p=self._probabilities,
            )
            priority_obs = self._cache.next_obs[local_indices]
            uniform_obs = np.asarray(replay_buffer.sample(num_uniform).obs)
            result = _combine_and_shuffle(uniform_obs, priority_obs, self.rng)
            selected_count = np.bincount(
                local_indices, minlength=len(self._cache.valid_indices)
            )
            self.last_metrics["num_priority_seeds"] = num_priority
            self.last_metrics["num_uniform_seeds"] = num_uniform
            self._save_debug_arrays(recent_buffer, selected_count)
        self.last_metrics["computation_time"] += time.perf_counter() - start
        return result


def make_rollout_seed_selector(
    selector_name: str,
    cfg: Any,
    dynamics_model: Any,
    sac_agent: Any,
    rng: np.random.Generator,
    torch_generator: torch.Generator,
    work_dir: str,
) -> RolloutSeedSelector:
    """Builds a selector while preserving uniform MBPO when DR-PBS is disabled."""

    drpbs_cfg = DRPBSConfig.from_mapping(cfg)
    normalized_name = selector_name.lower().strip()
    if not drpbs_cfg.enabled or normalized_name == "uniform":
        return UniformSeedSelector(drpbs_cfg, rng=rng, work_dir=work_dir)
    if normalized_name == "recent":
        return RecentSeedSelector(drpbs_cfg, rng=rng, work_dir=work_dir)
    if normalized_name == "drpbs":
        return DRPBSSeedSelector(
            drpbs_cfg,
            dynamics_model=dynamics_model,
            sac_agent=sac_agent,
            rng=rng,
            torch_generator=torch_generator,
            work_dir=work_dir,
        )
    raise ValueError(
        f"Unknown rollout_seed_selector '{selector_name}'. "
        "Expected one of: uniform, recent, drpbs."
    )
