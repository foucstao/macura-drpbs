import numpy as np
import pytest

from mbrl.algorithms.mbpo_drpbs import (
    resolve_recent_buffer_capacity,
    rollout_model_and_populate_sac_buffer,
)
from mbrl.util.replay_buffer import ReplayBuffer


class FakeModelEnv:
    def __init__(self):
        self.initial_obs = None

    def reset(self, initial_obs_batch, return_as_np=True):
        assert return_as_np
        self.initial_obs = np.asarray(initial_obs_batch).copy()
        return {"obs": self.initial_obs}

    def step(self, action, model_state, sample=True):
        assert sample
        obs = np.asarray(model_state["obs"])
        next_obs = obs + 1.0
        reward = np.ones((len(obs), 1), dtype=np.float32)
        terminated = np.zeros((len(obs), 1), dtype=bool)
        return next_obs, reward, terminated, {"obs": next_obs}


class FakeAgent:
    def act(self, obs, sample=False, batched=False):
        assert batched
        return np.zeros((len(obs), 1), dtype=np.float32)


def make_buffer(capacity=64):
    return ReplayBuffer(
        capacity,
        obs_shape=(2,),
        action_shape=(1,),
        rng=np.random.default_rng(11),
    )


@pytest.mark.parametrize(
    "configured_capacity, freq_train_model, expected",
    [(1000, 250, 1000), (None, 250, 250), ("1000", 250, 1000)],
)
def test_resolve_recent_buffer_capacity(
    configured_capacity, freq_train_model, expected
):
    assert (
        resolve_recent_buffer_capacity(configured_capacity, freq_train_model)
        == expected
    )


@pytest.mark.parametrize("invalid_capacity", [0, -1, "0"])
def test_resolve_recent_buffer_capacity_rejects_non_positive_values(
    invalid_capacity,
):
    with pytest.raises(ValueError, match="recent_buffer_capacity"):
        resolve_recent_buffer_capacity(invalid_capacity, 250)


def test_recent_buffer_uses_fifo_rolling_window_across_model_updates():
    recent = make_buffer(capacity=1000)

    for index in range(1250):
        obs = np.array([float(index), -float(index)], dtype=np.float32)
        recent.add(
            obs,
            np.array([0.0], dtype=np.float32),
            obs + 0.25,
            0.0,
            False,
            False,
        )
        if (index + 1) % 250 == 0:
            assert len(recent) == min(index + 1, 1000)

    # After five 250-step update intervals, only transitions 250..1249 remain.
    retained = np.sort(recent.get_all().obs[:, 0])
    assert np.array_equal(retained, np.arange(250, 1250, dtype=np.float32))


def test_rollout_accepts_explicit_initial_observations():
    explicit_obs = np.array([[50.0, 1.0], [60.0, 2.0]], dtype=np.float32)
    empty_full_replay = make_buffer()
    synthetic = make_buffer()
    model_env = FakeModelEnv()

    rollout_model_and_populate_sac_buffer(
        model_env,
        empty_full_replay,
        FakeAgent(),
        synthetic,
        sac_samples_action=True,
        rollout_horizon=1,
        batch_size=2,
        env_steps=250,
        initial_obs=explicit_obs,
    )

    assert np.array_equal(model_env.initial_obs, explicit_obs)
    assert np.array_equal(synthetic.get_all().obs, explicit_obs)


def test_rollout_none_keeps_original_uniform_replay_sampling():
    full_replay = make_buffer()
    for index in range(4):
        obs = np.array([10.0 + index, index], dtype=np.float32)
        full_replay.add(
            obs,
            np.array([0.0], dtype=np.float32),
            obs + 0.25,
            0.0,
            False,
            False,
        )
    synthetic = make_buffer()
    model_env = FakeModelEnv()

    rollout_model_and_populate_sac_buffer(
        model_env,
        full_replay,
        FakeAgent(),
        synthetic,
        sac_samples_action=True,
        rollout_horizon=1,
        batch_size=6,
        env_steps=250,
        initial_obs=None,
    )

    assert len(model_env.initial_obs) == 6
    assert np.all(
        (model_env.initial_obs[:, 0] >= 10.0)
        & (model_env.initial_obs[:, 0] < 14.0)
    )
