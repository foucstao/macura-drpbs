import csv
import importlib
import sys
import types

from omegaconf import OmegaConf


class FakeRun:
    def __init__(self, owner):
        self._owner = owner
        self.log_calls = []
        self.define_metric_calls = []
        self.finish_calls = 0

    def log(self, data, *args, **kwargs):
        self.log_calls.append((dict(data), args, kwargs))

    def define_metric(self, *args, **kwargs):
        self.define_metric_calls.append((args, kwargs))

    def finish(self):
        self.finish_calls += 1
        if self._owner.run is self:
            self._owner.run = None


class FakeWandb(types.ModuleType):
    """Small in-memory stand-in that cannot make network requests."""

    def __init__(self):
        super().__init__("wandb")
        self.init_calls = []
        self.define_metric_calls = []
        self.run = None

    def init(self, *args, **kwargs):
        self.init_calls.append((args, kwargs))
        self.run = FakeRun(self)
        return self.run

    def define_metric(self, *args, **kwargs):
        self.define_metric_calls.append((args, kwargs))

    def log(self, data, *args, **kwargs):
        assert self.run is not None
        self.run.log(data, *args, **kwargs)

    def finish(self):
        if self.run is not None:
            self.run.finish()


def _load_wandb_support(monkeypatch):
    fake_wandb = FakeWandb()
    monkeypatch.setitem(sys.modules, "wandb", fake_wandb)

    # Reloading resets module-level active-run state and makes every test use
    # the injected module, even when another test imported the package first.
    module = importlib.import_module("mbrl.util.wandb_support")
    module = importlib.reload(module)
    return module, fake_wandb


def _config(enabled):
    return OmegaConf.create(
        {
            "seed": 42,
            "run_id": "server-A6000",
            "experiment_name": "pink_ours_w1000",
            "algorithm": {"name": "mbpo_drpbs"},
            "overrides": {
                "env": "ant_truncated_obs",
                "exploration_type_env": "pink",
            },
            "wandb": {
                "enabled": enabled,
                "entity": "research-team",
                "project": "ant_truncated_obs",
                "group": "mbpo_drpbs_pink_ours_w1000",
                "name": (
                    "mbpo_drpbs_pink_ours_w1000_seed_42_server-A6000"
                ),
                "mode": "online",
                "tags": ["mbpo_drpbs", "pink", "server-A6000"],
            },
        }
    )


def test_wandb_session_is_disabled_by_default(monkeypatch, tmp_path):
    support, fake_wandb = _load_wandb_support(monkeypatch)
    cfg = OmegaConf.create(
        {
            "seed": 42,
            "algorithm": {"name": "mbpo"},
            "overrides": {"env": "ant_truncated_obs"},
        }
    )

    assert support.get_active_run() is None
    with support.wandb_session(cfg, tmp_path) as run:
        assert run is None
        assert support.get_active_run() is None

    assert fake_wandb.init_calls == []
    assert support.get_active_run() is None


def test_enabled_wandb_session_initializes_and_finishes_run(
    monkeypatch, tmp_path
):
    support, fake_wandb = _load_wandb_support(monkeypatch)
    cfg = _config(enabled=True)

    with support.wandb_session(cfg, tmp_path) as run:
        assert run is fake_wandb.run
        assert support.get_active_run() is run
        assert run.finish_calls == 0

        assert len(fake_wandb.init_calls) == 1
        args, kwargs = fake_wandb.init_calls[0]
        assert args == ()
        assert kwargs["entity"] == "research-team"
        assert kwargs["project"] == "ant_truncated_obs"
        assert kwargs["group"] == "mbpo_drpbs_pink_ours_w1000"
        assert kwargs["name"] == (
            "mbpo_drpbs_pink_ours_w1000_seed_42_server-A6000"
        )
        assert kwargs["mode"] == "online"
        assert kwargs["tags"] == ["mbpo_drpbs", "pink", "server-A6000"]
        assert kwargs["dir"] == str(tmp_path)
        assert kwargs["config"]["seed"] == 42
        assert kwargs["config"]["algorithm"]["name"] == "mbpo_drpbs"

    assert run.finish_calls == 1
    assert support.get_active_run() is None


def test_logger_mirrors_results_dump_to_active_run_and_keeps_csv(
    monkeypatch, tmp_path
):
    support, fake_wandb = _load_wandb_support(monkeypatch)

    # Import after installing the fake module so the logger cannot accidentally
    # bind to a real W&B client during this test.
    from mbrl import constants
    from mbrl.util.logger import Logger

    logger = Logger(tmp_path, console_output=False)
    logger.register_group(
        constants.RESULTS_LOG_NAME,
        constants.MBPO_LOG_FORMAT,
        dump_frequency=1,
        console_output=False,
    )

    with support.wandb_session(_config(enabled=True), tmp_path) as run:
        logger.log_data(
            constants.RESULTS_LOG_NAME,
            {
                "epoch": 0,
                "env_step": 999,
                "episode_reward": 123.5,
                "rollout_length": 1,
            },
        )

        assert len(run.log_calls) == 1
        payload, args, kwargs = run.log_calls[0]
        assert args == ()
        assert kwargs == {}
        assert payload["results/env_step"] == 999
        assert payload["results/episode_reward"] == 123.5
        assert payload["results/epoch"] == 0
        assert payload["results/rollout_length"] == 1
        assert all(key.startswith("results/") for key in payload)

        metric_calls = (
            fake_wandb.define_metric_calls + run.define_metric_calls
        )
        assert any(
            args and args[0] == "results/env_step"
            for args, _kwargs in metric_calls
        )
        assert any(
            args
            and args[0] == "results/*"
            and kwargs.get("step_metric") == "results/env_step"
            for args, kwargs in metric_calls
        )

    results_path = tmp_path / "results.csv"
    assert results_path.is_file()
    with results_path.open(newline="") as csv_file:
        rows = list(csv.DictReader(csv_file))

    assert len(rows) == 1
    assert float(rows[0]["env_step"]) == 999
    assert float(rows[0]["episode_reward"]) == 123.5
    assert float(rows[0]["epoch"]) == 0
    assert float(rows[0]["rollout_length"]) == 1
