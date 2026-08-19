# Copyright (c) Facebook, Inc. and its affiliates. All Rights Reserved.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
import os
import time
import functools
import itertools
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, cast

import gymnasium as gym
import hydra.utils
import numpy as np
import omegaconf
import torch
import tqdm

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
from mbrl.util.replay_buffer import TransitionIterator
from omegaconf import OmegaConf
import colorednoise as cn

PMER_LOG_FORMAT = mbrl.constants.EVAL_LOG_FORMAT + [
    ("epoch", "E", "int"),
    ("rollout_length", "RL", "int"),
]


class PrioritizedModelReplay:
    """Rank-based replay of high-error dynamics-model training samples.

    This is the PMER buffer from the submitted implementation, adapted to hold
    normalized model inputs and model targets used by mbrl-lib. The buffer stays
    alive across model-training rounds, has a fixed capacity, decays stored
    priorities when full, and samples without replacement using the original
    rank-based distribution.
    """

    def __init__(
        self,
        capacity: int,
        decay: float,
        rank_beta: float,
        device: torch.device,
        seed: int,
    ):
        if capacity <= 0:
            raise ValueError("PMER priority capacity must be positive.")
        if not 0.0 < decay <= 1.0:
            raise ValueError("PMER priority decay must be in (0, 1].")
        if rank_beta <= 1.0:
            raise ValueError("PMER rank_beta must be greater than 1.")

        self.capacity = int(capacity)
        self.decay = float(decay)
        self.rank_beta = float(rank_beta)
        self.device = torch.device(device)
        self.rng = np.random.default_rng(seed)
        self.size = 0
        self.model_inputs: Optional[torch.Tensor] = None
        self.targets: Optional[torch.Tensor] = None
        self.weights = torch.zeros(
            (self.capacity,), dtype=torch.float32, device=self.device
        )

    def __len__(self) -> int:
        return self.size

    @torch.no_grad()
    def add(
        self,
        model_inputs: torch.Tensor,
        targets: torch.Tensor,
        weights: torch.Tensor,
    ) -> None:
        model_inputs = model_inputs.detach().to(self.device)
        targets = targets.detach().to(self.device)
        weights = weights.detach().flatten().to(self.device, dtype=torch.float32)
        if len(model_inputs) == 0:
            return
        if model_inputs.ndim != 2 or targets.ndim != 2:
            raise ValueError("PMER stores two-dimensional model inputs and targets.")
        if len(model_inputs) != len(targets) or len(model_inputs) != len(weights):
            raise ValueError("PMER inputs, targets, and priorities must have equal size.")

        if self.model_inputs is None:
            self.model_inputs = torch.zeros(
                (self.capacity, model_inputs.shape[-1]),
                dtype=model_inputs.dtype,
                device=self.device,
            )
            self.targets = torch.zeros(
                (self.capacity, targets.shape[-1]),
                dtype=targets.dtype,
                device=self.device,
            )

        for idx in range(len(model_inputs)):
            if self.size < self.capacity:
                insert_idx = self.size
                self.size += 1
            else:
                self.weights[: self.size].mul_(self.decay)
                insert_idx = int(torch.argmin(self.weights[: self.size]).item())
                if weights[idx] <= self.weights[insert_idx]:
                    continue

            self.model_inputs[insert_idx].copy_(model_inputs[idx])
            self.targets[insert_idx].copy_(targets[idx])
            self.weights[insert_idx] = weights[idx]

    @torch.no_grad()
    def sample(self, batch_size: int) -> Tuple[torch.Tensor, torch.Tensor]:
        if batch_size <= 0 or self.size == 0:
            raise ValueError("Cannot sample an empty PMER priority batch.")

        sorted_indices = torch.argsort(
            self.weights[: self.size], descending=True
        )
        if self.size > batch_size:
            ranks = np.arange(1, self.size + 1, dtype=np.float64)
            probabilities = (
                (self.size - ranks + 1.0) / float(self.size)
            ) ** (self.rank_beta - 1.0)
            probabilities /= probabilities.sum()
            sampled_ranks = self.rng.choice(
                self.size,
                size=batch_size,
                replace=False,
                p=probabilities,
            )
            sampled_ranks_t = torch.as_tensor(
                sampled_ranks, dtype=torch.long, device=self.device
            )
            selected = sorted_indices[sampled_ranks_t]
        else:
            selected = sorted_indices

        return self.model_inputs[selected], self.targets[selected]


class PMERModelTrainer(mbrl.models.ModelTrainer):
    """Dynamics trainer implementing PMER's prioritized model replay."""

    def __init__(
        self,
        model,
        optim_lr: float,
        weight_decay: float,
        priority_ratio: float,
        priority_capacity: int,
        priority_decay: float,
        priority_rank_beta: float,
        model_decay_weights: Sequence[float],
        seed: int,
        logger=None,
    ):
        super().__init__(
            model,
            optim_lr=optim_lr,
            weight_decay=weight_decay,
            logger=logger,
        )
        if not 0.0 <= priority_ratio < 1.0:
            raise ValueError("PMER priority_ratio must be in [0, 1).")
        self.priority_ratio = float(priority_ratio)
        self.model_decay_weights = [float(value) for value in model_decay_weights]
        self.priority_replay = PrioritizedModelReplay(
            priority_capacity,
            priority_decay,
            priority_rank_beta,
            model.device,
            seed,
        )

    def _update_with_priority(self, batch) -> Tuple[float, Dict[str, Any]]:
        model_input, target = self.model._process_batch(batch)
        if model_input.ndim != 2 or target.ndim != 2:
            raise ValueError(
                "PMER expects one shared two-dimensional batch for the ensemble."
            )

        priority_batch_size = int(len(model_input) * self.priority_ratio)
        replayed = 0
        if priority_batch_size > 0 and len(self.priority_replay) > 0:
            replay_input, replay_target = self.priority_replay.sample(
                priority_batch_size
            )
            replayed = len(replay_input)
            model_input = torch.cat((model_input, replay_input), dim=0)
            target = torch.cat((target, replay_target), dim=0)

        base_model = getattr(self.model, "model", None)
        if base_model is None:
            raise TypeError("PMER requires OneDTransitionRewardModel.model.")

        # The submitted PMER implementation ranks samples by ensemble-mean
        # squared prediction error computed before the optimizer step.
        with torch.no_grad():
            scores, _ = base_model.eval_score(model_input, target=target)
            if scores.ndim == 2:
                priorities = scores.sum(dim=-1)
            else:
                priorities = scores.mean(dim=0).reshape(len(model_input), -1).sum(dim=-1)

        # Match the submitted optimizer loss, including its per-layer L2
        # coefficients (weights only, not biases).
        base_model.train()
        self.optimizer.zero_grad()
        loss_tensor, meta = base_model.loss(model_input, target=target)
        decay_layers = [layer[0] for layer in base_model.hidden_layers]
        decay_layers.append(base_model.mean_and_logvar)
        if len(decay_layers) != len(self.model_decay_weights):
            raise ValueError(
                "PMER model_decay_weights must contain one value per linear layer."
            )
        decay_loss = torch.zeros((), device=model_input.device)
        for coefficient, layer in zip(self.model_decay_weights, decay_layers):
            decay_loss = decay_loss + coefficient * layer.weight.square().sum()
        loss_tensor = loss_tensor + decay_loss
        loss_tensor.backward()
        self.optimizer.step()
        loss = float(loss_tensor.item())
        meta = {} if meta is None else meta
        meta["pmer_decay_loss"] = float(decay_loss.detach().item())

        num_to_store = int(len(model_input) * self.priority_ratio)
        if num_to_store > 0:
            num_to_store = min(num_to_store, len(model_input))
            top_indices = torch.topk(
                priorities, k=num_to_store, largest=True, sorted=True
            ).indices
            self.priority_replay.add(
                model_input[top_indices],
                target[top_indices],
                priorities[top_indices],
            )

        meta["pmer_priority_buffer_size"] = len(self.priority_replay)
        meta["pmer_replayed_samples"] = replayed
        return loss, meta

    def train(
        self,
        dataset_train,
        dataset_val=None,
        num_epochs: Optional[int] = None,
        patience: Optional[int] = None,
        improvement_threshold: float = 0.01,
        callback: Optional[Callable] = None,
        batch_callback: Optional[Callable] = None,
        evaluate: bool = True,
        silent: bool = False,
        train_period=250,
    ) -> Tuple[List[float], List[float]]:
        # The submitted implementation feeds the same shuffled batch to all
        # ensemble members. Convert mbrl-lib's bootstrap iterator accordingly.
        shared_train_dataset = TransitionIterator(
            dataset_train.transitions,
            dataset_train.batch_size,
            shuffle_each_epoch=True,
            rng=getattr(dataset_train, "_rng", None),
        )
        eval_dataset = shared_train_dataset if dataset_val is None else dataset_val

        training_losses: List[float] = []
        val_scores: List[float] = []
        best_weights: Optional[Dict] = None
        epoch_iter = range(num_epochs) if num_epochs else itertools.count()
        epochs_since_update = 0
        best_val_score = self.evaluate(eval_dataset) if evaluate else None
        disable_tqdm = silent or (num_epochs is None or num_epochs > 1)
        previous_epoch = self.epoch
        self.train_round += 1

        for epoch in epoch_iter:
            self.epoch += 1
            batch_callback_epoch = (
                functools.partial(batch_callback, epoch) if batch_callback else None
            )
            batch_losses: List[float] = []
            for batch in tqdm.tqdm(shared_train_dataset, disable=disable_tqdm):
                loss, meta = self._update_with_priority(batch)
                batch_losses.append(loss)
                if batch_callback_epoch:
                    batch_callback_epoch(loss, meta, "train")

            total_avg_loss = np.mean(batch_losses).mean().item()
            training_losses.append(total_avg_loss)
            eval_score = None
            model_val_score = 0
            if evaluate:
                eval_score = self.evaluate(
                    eval_dataset, batch_callback=batch_callback_epoch
                )
                val_scores.append(eval_score.mean().item())
                maybe_best_weights = self.maybe_get_best_weights(
                    best_val_score, eval_score, improvement_threshold
                )
                if maybe_best_weights:
                    best_val_score = torch.minimum(best_val_score, eval_score)
                    best_weights = maybe_best_weights
                    epochs_since_update = 0
                else:
                    epochs_since_update += 1
                model_val_score = eval_score.mean()

            if self.logger and not silent:
                self.logger.log_data(
                    self._LOG_GROUP_NAME,
                    {
                        "iteration": self._train_iteration,
                        "epoch": epoch,
                        "train_dataset_size": shared_train_dataset.num_stored,
                        "val_dataset_size": (
                            dataset_val.num_stored if dataset_val is not None else 0
                        ),
                        "model_loss": total_avg_loss,
                        "model_val_score": model_val_score,
                        "model_best_val_score": (
                            best_val_score.mean() if best_val_score is not None else 0
                        ),
                    },
                )

            if callback:
                callback(
                    self.model,
                    self._train_iteration,
                    epoch,
                    total_avg_loss,
                    eval_score,
                    best_val_score,
                )
            if patience and epochs_since_update >= patience:
                break

        if evaluate:
            self._maybe_set_best_weights_and_elite(best_weights, best_val_score)
        self._train_iteration += 1
        return training_losses, val_scores


def rollout_model_and_populate_sac_buffer(
        model_env: mbrl.models.ModelEnv,
        replay_buffer: mbrl.util.ReplayBuffer,
        agent: SACAgent,
        sac_buffer: mbrl.util.ReplayBuffer,
        sac_samples_action: bool,
        rollout_horizon: int,
        batch_size: int,
        env_steps,
        progress_callback=None):
    batch = replay_buffer.sample(batch_size)
    initial_obs, *_ = cast(mbrl.types.TransitionBatch, batch).astuple()
    model_state = model_env.reset(
        initial_obs_batch=cast(np.ndarray, initial_obs),
        return_as_np=True,
    )
    accum_terminated = np.zeros(initial_obs.shape[0], dtype=bool)
    pred_truncated= np.zeros(initial_obs.shape[0], dtype=bool) # Let it be false all the time because model predictions do no get truncated
    obs = initial_obs
    num_added = 0
    for i in range(rollout_horizon):
        action = agent.act(obs, sample=sac_samples_action, batched=True)
        pred_next_obs, pred_rewards, pred_terminated, model_state = model_env.step(
            action, model_state, sample=True
        )
        sac_buffer.add_batch(
            obs[~accum_terminated],
            action[~accum_terminated],
            pred_next_obs[~accum_terminated],
            pred_rewards[~accum_terminated, 0],
            pred_terminated[~accum_terminated, 0],
            pred_truncated[~accum_terminated]
        )
        num_added += (~accum_terminated).sum()
        obs = pred_next_obs
        accum_terminated |= pred_terminated.squeeze()
        if progress_callback is not None:
            progress_callback(
                i + 1,
                rollout_horizon,
                int((~accum_terminated).sum()),
                int(num_added),
            )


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
    agent = SACAgent(pytorch_sac_pranz24.SAC(cfg.algorithm.agent.num_inputs, env.action_space, cfg.algorithm.agent.args))
    if work_dir == None:
        print("Running PMER algorithm from a fresh start!")
        work_dir = os.getcwd()
        load_checkpoints = False
    else:
        print("Running PMER algorithm from a checkpoint!")
        print(f"Using checkpoints from folder {work_dir}")
        load_checkpoints = True

    # ------------------- Create Logger -------------------
    logger = mbrl.util.Logger(work_dir, console_output=False)
    logger.register_group(
        mbrl.constants.RESULTS_LOG_NAME,
        PMER_LOG_FORMAT,
        color="green",
        dump_frequency=1,
        console_output=True,
    )

    save_video = cfg.get("save_video", False)
    video_recorder = VideoRecorder(work_dir if save_video else None)
    progress = TrainingProgress(
        "PMER",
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
    cfg.dynamics_model.learn_logvar_bounds = cfg.algorithm.learn_logvar_bounds
    dynamics_model = mbrl.util.common.create_one_dim_tr_model(cfg, obs_shape, act_shape)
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
    rollout_batch_size = (
            cfg.overrides.effective_model_rollouts_per_step * cfg.algorithm.freq_train_model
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
    model_env = mbrl.models.ModelEnv(
        env, dynamics_model, termination_fn, None, generator=torch_generator
    )
    priority_cfg = cfg.algorithm.priority_replay
    model_trainer = PMERModelTrainer(
        dynamics_model,
        optim_lr=cfg.overrides.model_lr,
        weight_decay=cfg.overrides.model_wd,
        priority_ratio=(
            priority_cfg.ratio if priority_cfg.get("enabled", True) else 0.0
        ),
        priority_capacity=priority_cfg.capacity,
        priority_decay=priority_cfg.decay,
        priority_rank_beta=priority_cfg.rank_beta,
        model_decay_weights=cfg.algorithm.model_decay_weights,
        seed=cfg.seed,
        logger=None if silent else logger,
    )
    best_eval_reward = -np.inf
    epoch = 0
    sac_buffer = None

    progress.start_training()
    while env_steps < cfg.overrides.num_steps:
        progress.start_epoch(env_steps, epoch)
        rollout_length = int(
            mbrl.util.math.truncated_linear(
                *(cfg.overrides.rollout_schedule + [epoch + 1])
            )
        )
        sac_buffer_capacity = rollout_length * rollout_batch_size * trains_per_epoch
        sac_buffer_capacity *= cfg.overrides.num_epochs_to_retain_sac_buffer
        with progress.phase("buffer_resize"):
            sac_buffer = maybe_replace_sac_buffer(
                sac_buffer, obs_shape, act_shape, sac_buffer_capacity, cfg.seed
            )
        progress.set_context(
            epoch=epoch,
            rollout_horizon=rollout_length,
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
                    finally:
                        progress.finish_model_train()

                # --------- Rollout new model and store imagined trajectories --------
                # Batch all rollouts for the next freq_train_model steps together
                with progress.phase("model_rollout", refresh=True):
                    rollout_model_and_populate_sac_buffer(
                        model_env,
                        replay_buffer,
                        agent,
                        sac_buffer,
                        cfg.algorithm.sac_samples_action,
                        rollout_length,
                        rollout_batch_size,
                        env_steps,
                        progress_callback=progress.rollout_step,
                    )
                progress.set_context(model_buffer=len(sac_buffer))

                if debug_mode:
                    progress.write(
                        f"Epoch: {epoch}. "
                        f"SAC buffer size: {len(sac_buffer)}. "
                        f"Rollout length: {rollout_length}. "
                        f"Steps: {env_steps}"
                    )

            # --------------- Agent Training ----------------
            #SAC critic network reset
            if critic_reset and env_steps%critic_reset_every_step==0:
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
                        "rollout_length": rollout_length,
                    },
                )
                epoch += 1

            env_steps += 1
            obs = next_obs
    progress.close()
    return np.float32(best_eval_reward)
