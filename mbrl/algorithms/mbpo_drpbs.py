# Copyright (c) Facebook, Inc. and its affiliates. All Rights Reserved.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
import os
import time
from typing import Optional, Sequence, cast

import gymnasium as gym
import hydra.utils
import numpy as np
import omegaconf
import torch

import mbrl.constants
import mbrl.models
import mbrl.planning
import mbrl.third_party.pytorch_sac_pranz24 as pytorch_sac_pranz24
import mbrl.types
import mbrl.util
import mbrl.util.common
import mbrl.util.math
from mbrl.algorithms.rollout_seed_selectors import (
    DRPBS_LOG_FORMAT,
    DRPBS_LOG_GROUP,
    make_rollout_seed_selector,
)
from mbrl.planning.sac_wrapper import SACAgent
from mbrl.third_party.pytorch_sac import VideoRecorder
from mbrl.util.training_progress import TrainingProgress
from omegaconf import OmegaConf
import colorednoise as cn

MBPO_LOG_FORMAT = mbrl.constants.EVAL_LOG_FORMAT + [
    ("epoch", "E", "int"),
    ("rollout_length", "RL", "int"),
]


def resolve_recent_buffer_capacity(
    configured_capacity: Optional[int], freq_train_model: int
) -> int:
    """Resolve and validate the rolling recent-buffer capacity.

    Older configurations do not contain ``recent_buffer_capacity``.  Falling
    back to ``freq_train_model`` preserves their original one-model-update
    window semantics.
    """

    capacity = (
        int(freq_train_model)
        if configured_capacity is None
        else int(configured_capacity)
    )
    if capacity < 1:
        raise ValueError("drpbs.recent_buffer_capacity must be at least 1.")
    return capacity


def rollout_model_and_populate_sac_buffer(
        model_env: mbrl.models.ModelEnv,
        replay_buffer: mbrl.util.ReplayBuffer,
        agent: SACAgent,
        sac_buffer: mbrl.util.ReplayBuffer,
        sac_samples_action: bool,
        rollout_horizon: int,
        batch_size: int,
        env_steps,
        initial_obs: Optional[np.ndarray] = None,
        progress_callback=None):
    """Populates synthetic replay, optionally from explicitly selected seeds.

    ``initial_obs=None`` preserves the original MBPO uniform replay sampling.
    """
    del env_steps
    if initial_obs is None:
        batch = replay_buffer.sample(batch_size)
        initial_obs, *_ = cast(mbrl.types.TransitionBatch, batch).astuple()
    else:
        initial_obs = np.asarray(initial_obs)
        if len(initial_obs) != batch_size:
            raise ValueError(
                f"Expected {batch_size} rollout seeds, got {len(initial_obs)}."
            )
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
        print("Running MBPO-DRPBS algorithm from a fresh start!")
        work_dir = os.getcwd()
        load_checkpoints = False
    else:
        print("Running MBPO-DRPBS algorithm from a checkpoint!")
        print(f"Using checkpoints from folder {work_dir}")
        load_checkpoints = True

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
        DRPBS_LOG_GROUP,
        DRPBS_LOG_FORMAT,
        color="magenta",
        dump_frequency=1,
    )

    save_video = cfg.get("save_video", False)
    video_recorder = VideoRecorder(work_dir if save_video else None)
    progress = TrainingProgress(
        "DR-PBS",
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

    configured_recent_capacity = cfg.algorithm.drpbs.get(
        "recent_buffer_capacity", None
    )
    recent_buffer_capacity = resolve_recent_buffer_capacity(
        configured_recent_capacity, cfg.algorithm.freq_train_model
    )
    # ReplayBuffer overwrites its oldest entries once capacity is reached, so
    # keeping this instance for the whole run implements a rolling FIFO window.
    # Its RNG is separate so DR-PBS bookkeeping cannot perturb original MBPO RNG.
    recent_seed = int(cfg.seed if cfg.seed is not None else 0) + 100003
    recent_replay_buffer = mbrl.util.ReplayBuffer(
        recent_buffer_capacity,
        obs_shape,
        act_shape,
        obs_type=dtype,
        action_type=dtype,
        reward_type=dtype,
        rng=np.random.default_rng(recent_seed),
    )

    def add_to_recent_buffer(transition) -> None:
        recent_replay_buffer.add(*transition)
    random_explore = cfg.algorithm.random_initial_explore
    mbrl.util.common.rollout_agent_trajectories(
        env,
        cfg.algorithm.initial_exploration_steps,
        mbrl.planning.RandomAgent(env) if random_explore else agent,
        {} if random_explore else {"sample": True, "batched": False},
        replay_buffer=replay_buffer,
    )
    progress.set_context(
        real_buffer=len(replay_buffer),
        real_capacity=replay_buffer.capacity,
        recent_buffer=len(recent_replay_buffer),
        recent_capacity=recent_replay_buffer.capacity,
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
    model_trainer = mbrl.models.ModelTrainer(
        dynamics_model,
        optim_lr=cfg.overrides.model_lr,
        weight_decay=cfg.overrides.model_wd,
        logger=None if silent else logger,
    )
    selector_seed = int(cfg.seed if cfg.seed is not None else 0) + 200003
    selector_rng = np.random.default_rng(selector_seed)
    selector_torch_generator = torch.Generator(device=cfg.device)
    selector_torch_generator.manual_seed(selector_seed)
    seed_selector = make_rollout_seed_selector(
        cfg.algorithm.rollout_seed_selector,
        cfg.algorithm.drpbs,
        dynamics_model=dynamics_model,
        sac_agent=agent.sac_agent,
        rng=selector_rng,
        torch_generator=selector_torch_generator,
        work_dir=work_dir,
    )
    best_eval_reward = -np.inf
    epoch = 0
    model_updates = 0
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
                        env,
                        obs,
                        agent,
                        {},
                        replay_buffer,
                        eps=action_noise[:, steps_epoch],
                        callback=add_to_recent_buffer,
                    )
                elif exploration_type_env == "white":
                    next_obs, reward, terminated, truncated , _ = mbrl.util.common.step_env_and_add_to_buffer(
                        env,
                        obs,
                        agent,
                        {"sample":True},
                        replay_buffer,
                        callback=add_to_recent_buffer,
                    )
                elif exploration_type_env == "det":
                    next_obs, reward, terminated, truncated, _ = mbrl.util.common.step_env_and_add_to_buffer(
                        env,
                        obs,
                        agent,
                        {},
                        replay_buffer,
                        callback=add_to_recent_buffer,
                    )
                else:
                    progress.write("Pls choose pink, white or det as exploration_type_env!")
                    raise NotImplementedError
            progress.set_context(
                real_buffer=len(replay_buffer),
                recent_buffer=len(recent_replay_buffer),
                recent_capacity=recent_replay_buffer.capacity,
            )
            # --------------- Model Training -----------------
            if (env_steps + 1) % cfg.overrides.freq_train_model == 0:
                with progress.phase("drpbs", refresh=True):
                    seed_selector.before_model_update(
                        recent_replay_buffer, model_updates
                    )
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

                with progress.phase("drpbs", refresh=True):
                    seed_selector.after_model_update(
                        recent_replay_buffer,
                        model_updates,
                        env_steps + 1,
                    )
                    initial_obs = seed_selector.select_initial_obs(
                        replay_buffer,
                        recent_replay_buffer,
                        rollout_batch_size,
                    )
                progress.set_context(
                    drpbs_score_mean=seed_selector.last_metrics.get("score_mean"),
                    drpbs_fallback=seed_selector.last_metrics.get("fallback_to_uniform"),
                )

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
                        initial_obs=initial_obs,
                        progress_callback=progress.rollout_step,
                    )
                progress.set_context(model_buffer=len(sac_buffer))
                if not silent:
                    logger.log_data(DRPBS_LOG_GROUP, seed_selector.last_metrics)
                model_updates += 1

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
