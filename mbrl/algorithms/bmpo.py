# Copyright (c) Facebook, Inc. and its affiliates. All Rights Reserved.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
import math
import os
import pathlib
import time
from typing import Dict, Optional, Sequence, Tuple, cast

import gymnasium as gym
import hydra.utils
import numpy as np
import omegaconf
import torch
from torch import nn, optim

import mbrl.constants
import mbrl.models
import mbrl.planning
import mbrl.third_party.pytorch_sac_pranz24 as pytorch_sac_pranz24
import mbrl.types
import mbrl.util
import mbrl.util.common
import mbrl.util.math
from mbrl.planning.sac_wrapper import SACAgent
from mbrl.third_party.pytorch_sac import VideoRecorder
from mbrl.util.training_progress import TrainingProgress
import colorednoise as cn

BMPO_LOG_FORMAT = [
    ("env_step", "S", "int"),
    ("epoch", "E", "int"),
    ("forward_rollout_length", "FRL", "int"),
    ("backward_rollout_length", "BRL", "int"),
    ("beta", "BETA", "float"),
    ("rollout_batch_size", "RBS", "int"),
    ("forward_transitions", "FT", "int"),
    ("backward_transitions", "BT", "int"),
    ("backward_model_loss", "BML", "float"),
    ("backward_model_val_score", "BMV", "float"),
    ("backward_policy_loss", "BPL", "float"),
    ("backward_policy_action_mse", "BPM", "float"),
    ("planning_horizon", "PH", "int"),
]


class BackwardTransitionRewardModel(mbrl.models.OneDTransitionRewardModel):
    """A one-dimensional model for p(s_t, r_t | s_{t+1}, a_t).

    The wrapped ensemble predicts the same forward delta used by BMPO,
    ``s_{t+1} - s_t``. During simulation the previous state is reconstructed as
    ``s_t = s_{t+1} - delta``.
    """

    def _process_batch(
        self, batch: mbrl.types.TransitionBatch, _as_float: bool = False
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        del _as_float
        obs, action, next_obs, reward, _, _ = batch.astuple()
        if self.target_is_delta:
            target_obs = next_obs - obs
            for dim in self.no_delta_list:
                target_obs[..., dim] = obs[..., dim]
        else:
            target_obs = obs

        model_in = self._get_model_input(next_obs, action)
        target_obs_tensor = torch.as_tensor(
            target_obs, dtype=torch.float32, device=self.device
        )
        if self.learned_rewards:
            reward_tensor = torch.as_tensor(
                reward, dtype=torch.float32, device=self.device
            ).unsqueeze(reward.ndim)
            target = torch.cat(
                [target_obs_tensor, reward_tensor], dim=target_obs_tensor.ndim - 1
            )
        else:
            target = target_obs_tensor
        return model_in.float(), target.float()

    def update_normalizer(self, batch: mbrl.types.TransitionBatch):
        if self.input_normalizer is None:
            return
        next_obs, action = batch.next_obs, batch.act
        if next_obs.ndim == 1:
            next_obs = next_obs[None, :]
            action = action[None, :]
        if self.obs_process_fn:
            next_obs = self.obs_process_fn(next_obs)
        model_in = np.concatenate([next_obs, action], axis=next_obs.ndim - 1)
        self.input_normalizer.update_stats(model_in)

    def sample(
        self,
        act: torch.Tensor,
        model_state: Dict[str, torch.Tensor],
        deterministic: bool = False,
        rng: Optional[torch.Generator] = None,
    ):
        successor_obs = torch.as_tensor(
            model_state["obs"], dtype=torch.float32, device=self.device
        )
        model_in = self._get_model_input(successor_obs, act)
        preds, next_model_state = self.model.sample_1d(
            model_in, model_state, rng=rng, deterministic=deterministic
        )
        predicted_obs = preds[:, :-1] if self.learned_rewards else preds
        if self.target_is_delta:
            previous_obs = successor_obs - predicted_obs
            for dim in self.no_delta_list:
                previous_obs[:, dim] = predicted_obs[:, dim]
        else:
            previous_obs = predicted_obs
        rewards = preds[:, -1:] if self.learned_rewards else None
        next_model_state["obs"] = previous_obs
        return previous_obs, rewards, None, next_model_state


class BackwardModelEnv:
    """Model environment whose transition direction is s_{t+1} -> s_t."""

    def __init__(
        self,
        model: BackwardTransitionRewardModel,
        termination_fn: mbrl.types.TermFnType,
        generator: torch.Generator,
    ):
        self.dynamics_model = model
        self.termination_fn = termination_fn
        self.device = model.device
        self._rng = generator
        self._return_as_np = True

    def reset(self, initial_obs_batch: np.ndarray, return_as_np: bool = True):
        with torch.no_grad():
            state = self.dynamics_model.reset(
                initial_obs_batch.astype(np.float32), rng=self._rng
            )
        self._return_as_np = return_as_np
        return state

    def step(self, actions, model_state, sample: bool = False):
        assert len(actions.shape) == 2
        with torch.no_grad():
            if isinstance(actions, np.ndarray):
                actions = torch.from_numpy(actions).float().to(self.device)
            successor_obs = torch.as_tensor(
                model_state["obs"], dtype=torch.float32, device=self.device
            )
            previous_obs, rewards, pred_terminals, next_state = (
                self.dynamics_model.sample(
                    actions,
                    model_state,
                    deterministic=not sample,
                    rng=self._rng,
                )
            )
            if pred_terminals is not None:
                raise NotImplementedError(
                    "BackwardModelEnv does not support learned terminal indicators."
                )
            # This synthetic tuple represents (previous_obs, action, successor_obs).
            # Termination therefore depends on the successor, just as in real data.
            terminated = self.termination_fn(actions, successor_obs)
            if self._return_as_np:
                previous_obs = previous_obs.cpu().numpy()
                rewards = rewards.cpu().numpy()
                terminated = terminated.cpu().numpy()
            return previous_obs, rewards, terminated, next_state


class BackwardPolicy(nn.Module):
    """Gaussian inverse-action policy q(a_t | s_{t+1}) from the BMPO code."""

    def __init__(self, obs_dim: int, action_space: gym.spaces.Box, hidden_size: int):
        super().__init__()
        action_dim = int(np.prod(action_space.shape))
        self.trunk = nn.Sequential(
            nn.Linear(obs_dim, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, hidden_size),
            nn.ReLU(),
        )
        self.mean_head = nn.Linear(hidden_size, action_dim)
        self.logvar_head = nn.Linear(hidden_size, action_dim)
        # These bounds are fixed in the authors' TensorFlow implementation.
        self.register_buffer("max_logvar", torch.ones(1, action_dim))
        self.register_buffer("min_logvar", -10.0 * torch.ones(1, action_dim))

        action_low = torch.as_tensor(action_space.low, dtype=torch.float32)
        action_high = torch.as_tensor(action_space.high, dtype=torch.float32)
        self.register_buffer("action_low", action_low)
        self.register_buffer("action_high", action_high)
        self.register_buffer("action_scale", (action_high - action_low) / 2.0)
        self.register_buffer("action_bias", (action_high + action_low) / 2.0)

    def forward(self, successor_obs: torch.Tensor):
        hidden = self.trunk(successor_obs)
        mean = torch.tanh(self.mean_head(hidden))
        mean = mean * self.action_scale + self.action_bias
        raw_logvar = self.logvar_head(hidden)
        logvar = self.max_logvar - torch.nn.functional.softplus(
            self.max_logvar - raw_logvar
        )
        logvar = self.min_logvar + torch.nn.functional.softplus(
            logvar - self.min_logvar
        )
        return mean, logvar

    def regression_loss(
        self, successor_obs: torch.Tensor, target_action: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        mean, logvar = self(successor_obs)
        variance = logvar.exp()
        loss = ((mean - target_action).square() / variance).mean() + logvar.mean()
        action_mse = (mean - target_action).square().mean()
        return loss, action_mse

    def act(
        self,
        successor_obs: np.ndarray,
        fixed_variance: float,
        rng: np.random.Generator,
    ) -> np.ndarray:
        device = next(self.parameters()).device
        with torch.no_grad():
            obs_tensor = torch.as_tensor(
                successor_obs, dtype=torch.float32, device=device
            )
            mean, logvar = self(obs_tensor)
            variance = (
                torch.full_like(mean, fixed_variance)
                if fixed_variance > 0.0
                else logvar.exp()
            )
            mean_np = mean.cpu().numpy()
            std_np = variance.sqrt().cpu().numpy()

        # Official BMPO samples a standard normal truncated to [-2, 2].
        noise = rng.normal(size=mean_np.shape).astype(np.float32)
        invalid = np.abs(noise) > 2.0
        while invalid.any():
            noise[invalid] = rng.normal(size=int(invalid.sum())).astype(np.float32)
            invalid = np.abs(noise) > 2.0
        action = mean_np + std_np * noise
        return np.clip(
            action,
            self.action_low.cpu().numpy(),
            self.action_high.cpu().numpy(),
        )


def create_backward_model(cfg, obs_shape, act_shape):
    template = mbrl.util.common.create_one_dim_tr_model(cfg, obs_shape, act_shape)
    return BackwardTransitionRewardModel(
        template.model,
        target_is_delta=cfg.algorithm.target_is_delta,
        normalize=cfg.algorithm.normalize,
        normalize_double_precision=cfg.algorithm.get(
            "normalize_double_precision", False
        ),
        learned_rewards=cfg.algorithm.learned_rewards,
        obs_process_fn=template.obs_process_fn,
        no_delta_list=cfg.overrides.get("no_delta_list", None),
        num_elites=cfg.overrides.get("num_elites", None),
    )


def train_backward_model(
    model,
    trainer,
    cfg,
    replay_buffer,
    work_dir,
    callback=None,
    batch_callback=None,
    silent: bool = False,
):
    train_iterator, val_iterator = mbrl.util.common.get_basic_buffer_iterators(
        replay_buffer,
        cfg.model_batch_size,
        cfg.validation_ratio,
        ensemble_size=len(model),
        shuffle_each_epoch=True,
        bootstrap_permutes=cfg.get("bootstrap_permutes", False),
    )
    model.update_normalizer(replay_buffer.get_all())
    losses, val_scores = trainer.train(
        train_iterator,
        dataset_val=val_iterator,
        num_epochs=cfg.get("num_epochs_train_model", None),
        patience=cfg.get("patience", 1),
        improvement_threshold=cfg.get("improvement_threshold", 0.01),
        callback=callback,
        batch_callback=batch_callback,
        silent=silent,
        train_period=cfg.freq_train_model,
    )
    model_dir = pathlib.Path(work_dir) / "backward_model"
    model_dir.mkdir(parents=True, exist_ok=True)
    model.save(model_dir)
    return (
        float(losses[-1]) if losses else float("nan"),
        float(val_scores[-1]) if val_scores else float("nan"),
    )


def train_backward_policy_step(
    policy: BackwardPolicy,
    optimizer: optim.Optimizer,
    replay_buffer: mbrl.util.ReplayBuffer,
    batch_size: int,
    recent_count: int,
    rng: np.random.Generator,
) -> Tuple[float, float]:
    available = min(len(replay_buffer), max(int(recent_count), 1))
    offsets = rng.integers(0, available, size=batch_size)
    indices = (replay_buffer.cur_idx - available + offsets) % replay_buffer.capacity
    device = next(policy.parameters()).device
    successor_obs = torch.as_tensor(
        replay_buffer.next_obs[indices], dtype=torch.float32, device=device
    )
    target_action = torch.as_tensor(
        replay_buffer.action[indices], dtype=torch.float32, device=device
    )
    optimizer.zero_grad()
    loss, action_mse = policy.regression_loss(successor_obs, target_action)
    loss.backward()
    optimizer.step()
    return float(loss.detach().cpu()), float(action_mse.detach().cpu())


def sample_rollout_starts(
    replay_buffer: mbrl.util.ReplayBuffer,
    batch_size: int,
    agent: SACAgent,
    beta: float,
    rng: np.random.Generator,
) -> np.ndarray:
    batch = replay_buffer.sample(batch_size)
    initial_obs, *_ = cast(mbrl.types.TransitionBatch, batch).astuple()
    if beta <= 0.0:
        return cast(np.ndarray, initial_obs)

    sac = agent.sac_agent
    with torch.no_grad():
        obs_tensor = torch.as_tensor(
            initial_obs, dtype=torch.float32, device=sac.device
        )
        actions, _, _ = sac.policy.sample(obs_tensor)
        q1, q2 = sac.critic(obs_tensor, actions)
        tq1, tq2 = sac.critic_target(obs_tensor, actions)
        values = (0.5 * (q1 + q2 + tq1 + tq2)).squeeze(-1)
        values_np = values.cpu().numpy().astype(np.float64)

    value_span = float(values_np.max() - values_np.min())
    effective_beta = beta
    if value_span > 1e-12:
        effective_beta = min(beta, 10.0 / value_span)
    logits = effective_beta * values_np
    logits -= logits.max()
    weights = np.exp(logits)
    probabilities = weights / weights.sum()
    if not np.isfinite(probabilities).all():
        probabilities = np.full(batch_size, 1.0 / batch_size)
    indices = rng.choice(batch_size, size=batch_size, replace=True, p=probabilities)
    return cast(np.ndarray, initial_obs[indices])


def resolve_rollout_batch_size(
    base_batch_size: int,
    forward_horizon: int,
    backward_horizon: int,
    budget_mode: str,
    ensemble_multiple: int,
) -> int:
    if budget_mode == "official":
        raw_batch_size = float(base_batch_size)
    elif budget_mode == "match_mbpo":
        total_horizon = forward_horizon + backward_horizon
        raw_batch_size = (
            base_batch_size
            if total_horizon == 0
            else base_batch_size * forward_horizon / total_horizon
        )
    else:
        raise ValueError(
            "synthetic_budget_mode must be 'match_mbpo' or 'official', "
            f"got {budget_mode!r}."
        )
    multiple = max(int(ensemble_multiple), 1)
    return max(multiple, int(raw_batch_size // multiple) * multiple)


def rollout_bidirectional_and_populate_sac_buffer(
    forward_model_env: mbrl.models.ModelEnv,
    backward_model_env: BackwardModelEnv,
    replay_buffer: mbrl.util.ReplayBuffer,
    agent: SACAgent,
    backward_policy: BackwardPolicy,
    sac_buffer: mbrl.util.ReplayBuffer,
    sac_samples_action: bool,
    forward_horizon: int,
    backward_horizon: int,
    batch_size: int,
    beta: float,
    backward_policy_variance: float,
    rng: np.random.Generator,
    progress_callback=None,
) -> Tuple[int, int]:
    initial_obs = sample_rollout_starts(
        replay_buffer, batch_size, agent, beta, rng
    )
    pred_truncated = np.zeros(batch_size, dtype=bool)

    backward_added = 0
    if backward_horizon > 0:
        model_state = backward_model_env.reset(initial_obs, return_as_np=True)
        successor_obs = initial_obs
        accum_terminated = np.zeros(batch_size, dtype=bool)
        for depth in range(backward_horizon):
            action = backward_policy.act(
                successor_obs, backward_policy_variance, rng
            )
            previous_obs, rewards, terminated, model_state = backward_model_env.step(
                action, model_state, sample=True
            )
            active = ~accum_terminated
            sac_buffer.add_batch(
                previous_obs[active],
                action[active],
                successor_obs[active],
                rewards[active, 0],
                terminated[active, 0],
                pred_truncated[active],
            )
            backward_added += int(active.sum())
            successor_obs = previous_obs
            accum_terminated |= terminated.squeeze(-1)
            if progress_callback is not None:
                progress_callback(
                    depth + 1,
                    backward_horizon,
                    int((~accum_terminated).sum()),
                    backward_added,
                )

    forward_added = 0
    if forward_horizon > 0:
        model_state = forward_model_env.reset(initial_obs, return_as_np=True)
        obs = initial_obs
        accum_terminated = np.zeros(batch_size, dtype=bool)
        for depth in range(forward_horizon):
            action = agent.act(obs, sample=sac_samples_action, batched=True)
            next_obs, rewards, terminated, model_state = forward_model_env.step(
                action, model_state, sample=True
            )
            active = ~accum_terminated
            sac_buffer.add_batch(
                obs[active],
                action[active],
                next_obs[active],
                rewards[active, 0],
                terminated[active, 0],
                pred_truncated[active],
            )
            forward_added += int(active.sum())
            obs = next_obs
            accum_terminated |= terminated.squeeze(-1)
            if progress_callback is not None:
                progress_callback(
                    depth + 1,
                    forward_horizon,
                    int((~accum_terminated).sum()),
                    forward_added,
                )
    return forward_added, backward_added


def maybe_replace_sac_buffer(
        sac_buffer: Optional[mbrl.util.ReplayBuffer],
        obs_shape: Sequence[int],
        act_shape: Sequence[int],
        new_capacity: int,
        seed: int,
) -> mbrl.util.ReplayBuffer:
    if sac_buffer is None or new_capacity != sac_buffer.capacity:
        if sac_buffer is None:
            rng = np.random.default_rng(seed=seed)
        else:
            rng = sac_buffer.rng
        new_buffer = mbrl.util.ReplayBuffer(new_capacity, obs_shape, act_shape, rng=rng)
        if sac_buffer is None:
            return new_buffer
        obs, action, next_obs, reward, terminated, truncated = sac_buffer.get_all().astuple()
        new_buffer.add_batch(obs, action, next_obs, reward, terminated, truncated)
        return new_buffer
    return sac_buffer


def train(
        env: gym.Env,
        test_env: gym.Env,
        termination_fn: mbrl.types.TermFnType,
        cfg: omegaconf.DictConfig,
        silent: bool = False,
        work_dir: Optional[str] = None,
) -> np.float32:
    run_started_at = time.perf_counter()
    # ------------------- Initialization -------------------
    debug_mode = cfg.get("debug_mode", False)

    obs_shape = env.observation_space.shape
    act_shape = env.action_space.shape

    exploration_type_env = cfg.overrides.exploration_type_env

    mbrl.planning.complete_agent_cfg(env, cfg.algorithm.agent)
    agent = SACAgent(
        pytorch_sac_pranz24.SAC(
            cfg.algorithm.agent.num_inputs,
            env.action_space,
            cfg.algorithm.agent.args,
        )
    )
    if work_dir is None:
        print("Running BMPO algorithm from a fresh start!")
        work_dir = os.getcwd()
    else:
        print("Running BMPO algorithm from a checkpoint!")
        print(f"Using checkpoints from folder {work_dir}")

    # ------------------- Create Logger -------------------
    logger = mbrl.util.Logger(work_dir, console_output=False)
    logger.register_group(
        mbrl.constants.RESULTS_LOG_NAME,
        mbrl.constants.MBPO_LOG_FORMAT,
        color="green",
        dump_frequency=1,
        console_output=True,
    )
    logger.register_group(
        "bmpo",
        BMPO_LOG_FORMAT,
        color="magenta",
        dump_frequency=1,
        console_output=False,
    )

    save_video = cfg.get("save_video", False)
    video_recorder = VideoRecorder(work_dir if save_video else None)
    progress = TrainingProgress(
        "BMPO",
        cfg.overrides.num_steps,
        cfg.overrides.epoch_length,
        enabled=not silent,
        run_start=run_started_at,
    )

    rng = np.random.default_rng(seed=cfg.seed)
    torch_generator = torch.Generator(device=cfg.device)
    if cfg.seed is not None:
        torch_generator.manual_seed(cfg.seed)

    # -------------- Create initial overrides. dataset --------------
    dynamics_model = mbrl.util.common.create_one_dim_tr_model(
        cfg, obs_shape, act_shape
    )
    backward_model = create_backward_model(cfg, obs_shape, act_shape)
    backward_policy_variance = float(cfg.algorithm.backward_policy_var)
    if backward_policy_variance < 0.0:
        raise ValueError("backward_policy_var must be non-negative.")
    backward_policy = BackwardPolicy(
        obs_shape[0],
        env.action_space,
        int(cfg.algorithm.backward_policy_hidden_size),
    ).to(cfg.device)
    backward_policy_optimizer = optim.Adam(
        backward_policy.parameters(), lr=float(cfg.algorithm.backward_policy_lr)
    )
    use_double_dtype = cfg.algorithm.get("normalize_double_precision", False)
    dtype = np.double if use_double_dtype else np.float32
    replay_buffer = mbrl.util.common.create_replay_buffer(
        cfg,
        obs_shape,
        act_shape,
        rng=rng,
        obs_type=dtype,
        action_type=dtype,
        reward_type=dtype,
    )
    progress.set_context(
        phase="initial exploration",
        real_buffer=len(replay_buffer),
        real_capacity=replay_buffer.capacity,
        model_buffer=0,
    )
    progress.refresh(force=True)
    random_explore = cfg.algorithm.random_initial_explore
    mbrl.util.common.rollout_agent_trajectories(
        env,
        cfg.algorithm.initial_exploration_steps,
        mbrl.planning.RandomAgent(env) if random_explore else agent,
        {} if random_explore else {"sample": True, "batched": False},
        replay_buffer=replay_buffer,
    )
    progress.set_context(
        real_buffer=len(replay_buffer), real_capacity=replay_buffer.capacity
    )
    # ---------------------------------------------------------
    # --------------------- Training Loop ---------------------
    base_rollout_batch_size = (
        cfg.overrides.effective_model_rollouts_per_step
        * cfg.algorithm.freq_train_model
    )
    trains_per_epoch = int(
        np.ceil(cfg.overrides.epoch_length / cfg.overrides.freq_train_model)
    )
    #Network reset
    critic_reset = cfg.algorithm.critic_reset
    critic_reset_every_step = cfg.algorithm.critic_reset_every_step
    critic_reset_factor = cfg.algorithm.critic_reset_factor

    updates_made = 0
    env_steps = 0
    forward_model_env = mbrl.models.ModelEnv(
        env, dynamics_model, termination_fn, None, generator=torch_generator
    )
    backward_model_env = BackwardModelEnv(
        backward_model, termination_fn, generator=torch_generator
    )
    model_trainer = mbrl.models.ModelTrainer(
        dynamics_model,
        optim_lr=cfg.overrides.model_lr,
        weight_decay=cfg.overrides.model_wd,
        logger=None if silent else logger,
    )
    backward_model_trainer = mbrl.models.ModelTrainer(
        backward_model,
        optim_lr=cfg.overrides.model_lr,
        weight_decay=cfg.overrides.model_wd,
        logger=None,
    )
    best_eval_reward = -np.inf
    epoch = 0
    sac_buffer = None
    backward_policy_loss_sum = 0.0
    backward_policy_mse_sum = 0.0
    backward_policy_updates = 0

    progress.start_training()
    while env_steps < cfg.overrides.num_steps:
        progress.start_epoch(env_steps, epoch)
        forward_rollout_length = int(
            mbrl.util.math.truncated_linear(
                *(cfg.overrides.rollout_schedule + [epoch + 1])
            )
        )
        backward_rollout_schedule = cfg.overrides.get(
            "backward_rollout_schedule",
            cfg.algorithm.backward_rollout_schedule,
        )
        backward_rollout_length = int(
            mbrl.util.math.truncated_linear(
                *(backward_rollout_schedule + [epoch + 1])
            )
        )
        beta_schedule = cfg.overrides.get(
            "beta_schedule", cfg.algorithm.beta_schedule
        )
        beta = float(
            mbrl.util.math.truncated_linear(*(beta_schedule + [epoch + 1]))
        )
        budget_mode = str(cfg.algorithm.synthetic_budget_mode)
        rollout_batch_size = resolve_rollout_batch_size(
            base_rollout_batch_size,
            forward_rollout_length,
            backward_rollout_length,
            budget_mode,
            abs(int(dynamics_model.num_elites) * int(backward_model.num_elites))
            // math.gcd(
                int(dynamics_model.num_elites),
                int(backward_model.num_elites),
            ),
        )
        if budget_mode == "match_mbpo":
            model_steps_per_train = (
                forward_rollout_length * base_rollout_batch_size
            )
        else:
            model_steps_per_train = (
                forward_rollout_length + backward_rollout_length
            ) * rollout_batch_size
        sac_buffer_capacity = model_steps_per_train * trains_per_epoch
        sac_buffer_capacity *= cfg.overrides.num_epochs_to_retain_sac_buffer
        with progress.phase("buffer_resize"):
            sac_buffer = maybe_replace_sac_buffer(
                sac_buffer, obs_shape, act_shape, sac_buffer_capacity, cfg.seed
            )
        progress.set_context(
            epoch=epoch,
            rollout_horizon=(forward_rollout_length, backward_rollout_length),
            real_buffer=len(replay_buffer),
            real_capacity=replay_buffer.capacity,
            model_buffer=len(sac_buffer),
            model_capacity=sac_buffer.capacity,
        )
        obs, terminated, truncated = None, False, False
        if exploration_type_env == "pink":
            action_noise = cn.powerlaw_psd_gaussian(1, (env.action_space.shape[0], cfg.overrides.epoch_length), random_state=rng)

        for steps_epoch in range(cfg.overrides.epoch_length):
            if steps_epoch == 0 or terminated or truncated:
                obs, _ = env.reset()
                terminated = False
                truncated = False
            # --- Doing env step and adding to model dataset ---
            with progress.phase("environment"):
                if exploration_type_env == "pink":
                    next_obs, reward, terminated, truncated, _ = mbrl.util.common.step_env_and_add_to_buffer_eps(
                        env, obs, agent, {}, replay_buffer, eps=action_noise[:, steps_epoch])
                elif exploration_type_env == "white":
                    next_obs, reward, terminated, truncated , _ = mbrl.util.common.step_env_and_add_to_buffer(
                        env, obs, agent, {"sample":True}, replay_buffer
                    )
                elif exploration_type_env == "det":
                    next_obs, reward, terminated, truncated, _ = mbrl.util.common.step_env_and_add_to_buffer(
                        env, obs, agent, {}, replay_buffer
                    )
                else:
                    progress.write("Pls choose pink, white or det as exploration_type_env!")
                    raise NotImplementedError
            progress.set_context(real_buffer=len(replay_buffer))

            # --------------- Model Training -----------------
            if (env_steps + 1) % cfg.overrides.freq_train_model == 0:
                with progress.phase("dynamics+save", refresh=True):
                    progress.start_model_train(env_steps + 1)
                    try:
                        mbrl.util.common.train_model_and_save_model_and_data(
                            dynamics_model,
                            model_trainer,
                            cfg.overrides,
                            replay_buffer,
                            work_dir=work_dir,
                            callback=progress.model_epoch_callback,
                            batch_callback=progress.model_batch_callback,
                        )
                        backward_model_loss, backward_model_val_score = (
                            train_backward_model(
                                backward_model,
                                backward_model_trainer,
                                cfg.overrides,
                                replay_buffer,
                                work_dir,
                                callback=progress.model_epoch_callback,
                                batch_callback=progress.model_batch_callback,
                                silent=silent,
                            )
                        )
                    finally:
                        progress.finish_model_train()

                # Batch all bidirectional rollouts for the next model-train period.
                with progress.phase("model_rollout", refresh=True):
                    forward_added, backward_added = (
                        rollout_bidirectional_and_populate_sac_buffer(
                            forward_model_env,
                            backward_model_env,
                            replay_buffer,
                            agent,
                            backward_policy,
                            sac_buffer,
                            cfg.algorithm.sac_samples_action,
                            forward_rollout_length,
                            backward_rollout_length,
                            rollout_batch_size,
                            beta,
                            backward_policy_variance,
                            rng,
                            progress_callback=progress.rollout_step,
                        )
                    )
                progress.set_context(model_buffer=len(sac_buffer))
                mean_policy_loss = (
                    backward_policy_loss_sum / backward_policy_updates
                    if backward_policy_updates
                    else 0.0
                )
                mean_policy_mse = (
                    backward_policy_mse_sum / backward_policy_updates
                    if backward_policy_updates
                    else 0.0
                )
                logger.log_data(
                    "bmpo",
                    {
                        "env_step": env_steps + 1,
                        "epoch": epoch,
                        "forward_rollout_length": forward_rollout_length,
                        "backward_rollout_length": backward_rollout_length,
                        "beta": beta,
                        "rollout_batch_size": rollout_batch_size,
                        "forward_transitions": forward_added,
                        "backward_transitions": backward_added,
                        "backward_model_loss": backward_model_loss,
                        "backward_model_val_score": backward_model_val_score,
                        "backward_policy_loss": mean_policy_loss,
                        "backward_policy_action_mse": mean_policy_mse,
                        # Kept for compatibility with the official repository;
                        # that code stores this option but never consumes it.
                        "planning_horizon": int(cfg.algorithm.planning_horizon),
                    },
                )
                backward_policy_loss_sum = 0.0
                backward_policy_mse_sum = 0.0
                backward_policy_updates = 0

                if debug_mode:
                    progress.write(
                        f"Epoch: {epoch}. "
                        f"SAC buffer size: {len(sac_buffer)}. "
                        f"Forward/backward rollout lengths: "
                        f"{forward_rollout_length}/{backward_rollout_length}. "
                        f"Steps: {env_steps}"
                    )

            # --------------- Agent Training ----------------
            # SAC critic network reset
            if critic_reset and env_steps % critic_reset_every_step == 0:
                agent.sac_agent.critic.reset_weights(critic_reset_factor)

            step_sac_updates = 0
            step_real_batches = 0
            progress.update_ac(0, cfg.overrides.num_sac_updates_per_step)
            with progress.phase("sac"):
                for _ in range(cfg.overrides.num_sac_updates_per_step):
                    use_real_data = rng.random() < cfg.algorithm.real_data_ratio
                    which_buffer = replay_buffer if use_real_data else sac_buffer
                    if (env_steps + 1) % cfg.overrides.sac_updates_every_steps != 0 or len(
                            which_buffer
                    ) < cfg.overrides.sac_batch_size:
                        break  # only update every once in a while

                    agent.sac_agent.update_parameters(
                        which_buffer,
                        cfg.overrides.sac_batch_size,
                        updates_made,
                        logger,
                        reverse_mask=True,
                    )
                    updates_made += 1
                    step_sac_updates += 1
                    step_real_batches += int(use_real_data)
                    progress.update_ac(
                        step_sac_updates, cfg.overrides.num_sac_updates_per_step
                    )
                    if not silent and updates_made % cfg.log_frequency_agent == 0:
                        logger.dump(updates_made, save=True)
            progress.record_sac_updates(step_sac_updates, step_real_batches)

            # Official BMPO performs one supervised inverse-policy update after
            # the SAC repeats, using real transitions from the most recent epochs.
            if (
                (env_steps + 1)
                % int(cfg.algorithm.backward_policy_updates_every_steps)
                == 0
            ):
                recent_count = (
                    int(cfg.algorithm.last_n_epoch)
                    * int(cfg.overrides.epoch_length)
                )
                for _ in range(
                    int(cfg.algorithm.backward_policy_updates_per_step)
                ):
                    policy_loss, policy_mse = train_backward_policy_step(
                        backward_policy,
                        backward_policy_optimizer,
                        replay_buffer,
                        int(cfg.algorithm.backward_policy_batch_size),
                        recent_count,
                        rng,
                    )
                    backward_policy_loss_sum += policy_loss
                    backward_policy_mse_sum += policy_mse
                    backward_policy_updates += 1

            # ------ Epoch ended (evaluate and save model) ------
            epoch_finished = (env_steps + 1) % cfg.overrides.epoch_length == 0
            if epoch_finished:
                with progress.phase("evaluation", refresh=True):
                    avg_reward = mbrl.util.common.evaluate(
                        test_env, agent, cfg.algorithm.num_eval_episodes, video_recorder
                    )

                if avg_reward > best_eval_reward:
                    with progress.phase("agent_checkpoint"):
                        video_recorder.save(f"{epoch}.mp4")
                        best_eval_reward = avg_reward
                        agent.sac_agent.save_checkpoint(
                            ckpt_path=os.path.join(work_dir, "sac.pth")
                        )
                        torch.save(
                            {
                                "state_dict": backward_policy.state_dict(),
                                "optimizer": backward_policy_optimizer.state_dict(),
                            },
                            os.path.join(work_dir, "backward_policy.pth"),
                        )
                progress.set_context(reward=float(avg_reward))

            progress.update_step(
                env_steps + 1,
                ac_updates=step_sac_updates,
                ac_updates_target=cfg.overrides.num_sac_updates_per_step,
            )
            if epoch_finished:
                logger.log_data(
                    mbrl.constants.RESULTS_LOG_NAME,
                    {
                        "epoch": epoch,
                        "env_step": env_steps,
                        "episode_reward": avg_reward,
                        "rollout_length": forward_rollout_length,
                    },
                )
                epoch += 1

            env_steps += 1
            obs = next_obs
    progress.close()
    return np.float32(best_eval_reward)
