from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torch import nn

from mbrl.algorithms.rollout_seed_selectors import (
    DRPBSConfig,
    DRPBSSeedSelector,
    RecentSeedSelector,
    UniformSeedSelector,
    make_rollout_seed_selector,
    rank_normalize_scores,
    symmetric_kl_1d,
)
from mbrl.models.gaussian_mlp import GaussianMLP
from mbrl.models.one_dim_tr_model import OneDTransitionRewardModel
from mbrl.third_party.pytorch_sac_pranz24.sac import SAC
from mbrl.util.replay_buffer import ReplayBuffer


class FakeEnsemble(nn.Module):
    def __init__(self, ensemble_size=3):
        super().__init__()
        self.num_members = ensemble_size
        self.elite_models = [0, 2]
        self.shift = 0.0

    def forward(self, model_in, use_propagation=False):
        assert not use_propagation
        predictions = []
        for member in range(self.num_members):
            factor = 0.03 * (member + 1)
            delta = factor * model_in[:, :2]
            delta = delta + self.shift * (member + 1) * model_in[:, :1]
            reward = torch.zeros((len(model_in), 1), device=model_in.device)
            predictions.append(torch.cat([delta, reward], dim=-1))
        means = torch.stack(predictions, dim=0)
        return means, torch.zeros_like(means)


class FakeDynamicsModel:
    def __init__(self):
        self.device = torch.device("cpu")
        self.model = FakeEnsemble()
        self.learned_rewards = True
        self.target_is_delta = True
        self.no_delta_list = []

    def _get_model_input(self, obs, act):
        obs = torch.as_tensor(obs, dtype=torch.float32)
        act = torch.as_tensor(act, dtype=torch.float32)
        return torch.cat([obs, act], dim=-1)


class FakeGaussianPolicy(nn.Module):
    def __init__(self):
        super().__init__()
        self.mean_linear = nn.Linear(2, 1, bias=False)
        self.action_scale = torch.ones(1)

    def sample_using_eps(self, state, eps):
        mean = self.mean_linear(state)
        action = mean + 0.1 * eps
        log_prob = -0.5 * eps.pow(2).sum(dim=-1, keepdim=True)
        return action, log_prob, mean


class FakeTargetCritic(nn.Module):
    def __init__(self):
        super().__init__()
        self.q1 = nn.Linear(3, 1, bias=False)
        self.q2 = nn.Linear(3, 1, bias=False)

    def forward(self, state, action):
        value_input = torch.cat([state, action], dim=-1)
        return self.q1(value_input), self.q2(value_input)


class FakeSAC:
    def __init__(self):
        self.policy = FakeGaussianPolicy()
        self.critic_target = FakeTargetCritic()
        self.alpha = torch.tensor(0.2)
        self.gamma = 0.99


def make_buffer(capacity=32):
    return ReplayBuffer(
        capacity,
        obs_shape=(2,),
        action_shape=(1,),
        rng=np.random.default_rng(7),
    )


def populate_full_buffer(buffer):
    for index in range(8):
        obs = np.array([10.0 + index, -index], dtype=np.float32)
        buffer.add(
            obs,
            np.array([0.1 * index], dtype=np.float32),
            obs + 0.5,
            float(index),
            False,
            False,
        )


def populate_recent_buffer(buffer):
    for index in range(4):
        obs = np.array([index, index + 0.5], dtype=np.float32)
        next_obs = np.array(
            [999.0 if index == 3 else 100.0 + index, index],
            dtype=np.float32,
        )
        buffer.add(
            obs,
            np.array([0.2 * index], dtype=np.float32),
            next_obs,
            1.0 + index,
            index == 3,
            False,
        )


def test_symmetric_kl_properties_and_numerical_stability():
    mu_p = torch.tensor([0.0, 1.0])
    var_p = torch.tensor([1.0, 2.0])
    mu_q = torch.tensor([2.0, -1.0])
    var_q = torch.tensor([0.5, 4.0])

    identical = symmetric_kl_1d(mu_p, var_p, mu_p, var_p)
    pq = symmetric_kl_1d(mu_p, var_p, mu_q, var_q)
    qp = symmetric_kl_1d(mu_q, var_q, mu_p, var_p)
    tiny_variance = symmetric_kl_1d(
        torch.tensor([0.0]),
        torch.tensor([0.0]),
        torch.tensor([1.0]),
        torch.tensor([1.0e-30]),
    )

    assert torch.allclose(identical, torch.zeros_like(identical))
    assert torch.allclose(pq, qp)
    assert torch.all(pq >= 0.0)
    assert torch.isfinite(tiny_variance).all()


@pytest.mark.parametrize(
    "scores",
    [
        torch.tensor([3.0]),
        torch.tensor([2.0, 2.0, 2.0]),
        torch.tensor([float("nan"), float("inf"), -1.0]),
    ],
)
def test_rank_normalization_edge_cases(scores):
    probabilities = rank_normalize_scores(scores)
    assert torch.isfinite(probabilities).all()
    assert torch.all(probabilities >= 0.0)
    assert probabilities.sum().item() == pytest.approx(1.0)


def test_rank_normalization_is_monotonic():
    scores = torch.tensor([0.1, 5.0, 1.0, 2.0])
    probabilities = rank_normalize_scores(scores)
    order = torch.argsort(scores)
    assert torch.all(probabilities[order][1:] >= probabilities[order][:-1])


def test_uniform_and_recent_seed_sources_and_terminal_filtering():
    full = make_buffer()
    recent = make_buffer()
    populate_full_buffer(full)
    populate_recent_buffer(recent)
    cfg = DRPBSConfig(priority_ratio=0.5)

    uniform = UniformSeedSelector(cfg, rng=np.random.default_rng(1))
    uniform.after_model_update(recent, model_update=0, env_step=250)
    uniform_seeds = uniform.select_initial_obs(full, recent, 20)
    assert np.all((uniform_seeds[:, 0] >= 10.0) & (uniform_seeds[:, 0] < 20.0))

    recent_selector = RecentSeedSelector(cfg, rng=np.random.default_rng(2))
    recent_selector.after_model_update(recent, model_update=0, env_step=250)
    mixed_seeds = recent_selector.select_initial_obs(full, recent, 20)
    recent_values = mixed_seeds[mixed_seeds[:, 0] >= 100.0, 0]
    assert len(recent_values) == 10
    assert set(np.unique(recent_values)).issubset({100.0, 101.0, 102.0})
    assert 999.0 not in recent_values


def test_drpbs_priority_seeds_use_recent_next_obs_and_freeze_decision_modules():
    full = make_buffer()
    recent = make_buffer()
    populate_full_buffer(full)
    populate_recent_buffer(recent)
    dynamics = FakeDynamicsModel()
    sac = FakeSAC()
    cfg = DRPBSConfig(
        priority_ratio=0.5,
        score_warmup_model_updates=0,
        variance_floor=1.0e-6,
    )
    selector = DRPBSSeedSelector(
        cfg,
        dynamics_model=dynamics,
        sac_agent=sac,
        rng=np.random.default_rng(3),
        torch_generator=torch.Generator().manual_seed(4),
    )
    policy_before = [parameter.detach().clone() for parameter in sac.policy.parameters()]
    critic_before = [
        parameter.detach().clone() for parameter in sac.critic_target.parameters()
    ]
    alpha_before = sac.alpha.detach().clone()

    selector.before_model_update(recent, model_update=0)
    dynamics.model.shift = 0.02
    selector.after_model_update(recent, model_update=0, env_step=250)
    seeds = selector.select_initial_obs(full, recent, 20)

    priority_values = seeds[seeds[:, 0] >= 100.0, 0]
    assert len(priority_values) == 10
    assert set(np.unique(priority_values)).issubset({100.0, 101.0, 102.0})
    assert selector.last_metrics["num_priority_seeds"] == 10
    assert selector.last_metrics["num_uniform_seeds"] == 10
    assert selector.last_metrics["num_valid_recent"] == 3
    assert selector.last_metrics["fallback_to_uniform"] == 0

    for before, after in zip(policy_before, sac.policy.parameters()):
        assert torch.equal(before, after)
        assert after.grad is None
    for before, after in zip(critic_before, sac.critic_target.parameters()):
        assert torch.equal(before, after)
        assert after.grad is None
    assert torch.equal(alpha_before, sac.alpha)
    assert sac.alpha.grad is None


def test_empty_recent_buffer_falls_back_to_uniform():
    full = make_buffer()
    recent = make_buffer()
    populate_full_buffer(full)
    dynamics = FakeDynamicsModel()
    sac = FakeSAC()
    selector = DRPBSSeedSelector(
        DRPBSConfig(score_warmup_model_updates=0),
        dynamics_model=dynamics,
        sac_agent=sac,
        rng=np.random.default_rng(5),
        torch_generator=torch.Generator().manual_seed(6),
    )
    selector.before_model_update(recent, model_update=0)
    selector.after_model_update(recent, model_update=0, env_step=250)
    seeds = selector.select_initial_obs(full, recent, 16)
    assert np.all((seeds[:, 0] >= 10.0) & (seeds[:, 0] < 20.0))
    assert selector.last_metrics["fallback_to_uniform"] == 1
    assert selector.last_metrics["num_priority_seeds"] == 0


def test_warmup_and_disabled_mode_use_uniform_selector():
    full = make_buffer()
    recent = make_buffer()
    populate_full_buffer(full)
    populate_recent_buffer(recent)
    dynamics = FakeDynamicsModel()
    sac = FakeSAC()
    warmup = DRPBSSeedSelector(
        DRPBSConfig(score_warmup_model_updates=5),
        dynamics_model=dynamics,
        sac_agent=sac,
        rng=np.random.default_rng(7),
        torch_generator=torch.Generator().manual_seed(8),
    )
    warmup.before_model_update(recent, model_update=4)
    warmup.after_model_update(recent, model_update=4, env_step=1250)
    seeds = warmup.select_initial_obs(full, recent, 12)
    assert np.all((seeds[:, 0] >= 10.0) & (seeds[:, 0] < 20.0))
    assert warmup.last_metrics["fallback_to_uniform"] == 1

    disabled_cfg = SimpleNamespace(enabled=False)
    disabled = make_rollout_seed_selector(
        "drpbs",
        disabled_cfg,
        dynamics_model=dynamics,
        sac_agent=sac,
        rng=np.random.default_rng(9),
        torch_generator=torch.Generator().manual_seed(10),
        work_dir=".",
    )
    assert isinstance(disabled, UniformSeedSelector)


def test_drpbs_adapts_to_real_mbrl_model_and_sac_apis():
    full = make_buffer()
    recent = make_buffer()
    populate_full_buffer(full)
    populate_recent_buffer(recent)
    base_model = GaussianMLP(
        in_size=3,
        out_size=3,
        device="cpu",
        num_layers=2,
        ensemble_size=3,
        hid_size=8,
        deterministic=False,
        propagation_method="random_model",
        learn_logvar_bounds=False,
    )
    base_model.set_elite([0, 1])
    dynamics = OneDTransitionRewardModel(
        base_model,
        target_is_delta=True,
        normalize=False,
        learned_rewards=True,
        num_elites=2,
    )
    action_space = SimpleNamespace(
        low=-np.ones(1, dtype=np.float32),
        high=np.ones(1, dtype=np.float32),
        shape=(1,),
    )
    sac_args = SimpleNamespace(
        gamma=0.99,
        tau=0.005,
        alpha=0.2,
        layernorm=False,
        policy="Gaussian",
        target_update_interval=1,
        automatic_entropy_tuning=False,
        target_entropy=-1,
        hidden_size=8,
        device="cpu",
        lr=1.0e-3,
    )
    sac = SAC(2, action_space, sac_args)
    selector = DRPBSSeedSelector(
        DRPBSConfig(score_warmup_model_updates=0),
        dynamics_model=dynamics,
        sac_agent=sac,
        rng=np.random.default_rng(12),
        torch_generator=torch.Generator().manual_seed(13),
    )

    selector.before_model_update(recent, model_update=0)
    with torch.no_grad():
        next(base_model.parameters()).add_(0.01)
    selector.after_model_update(recent, model_update=0, env_step=250)
    seeds = selector.select_initial_obs(full, recent, 20)

    assert seeds.shape == (20, 2)
    assert selector.last_metrics["num_priority_seeds"] == 10
    assert selector.last_metrics["fallback_to_uniform"] == 0
