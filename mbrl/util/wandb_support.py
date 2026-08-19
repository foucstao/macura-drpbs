"""Optional Weights & Biases integration for experiment logging.

The training entry point owns the W&B run lifecycle, while :class:`Logger`
mirrors each row written to CSV to the active run.  Keeping the active run in
this small module avoids passing a W&B object through every algorithm.
"""

import contextlib
import pathlib
from typing import Any, Dict, Iterator, Mapping, Optional

import omegaconf


_ACTIVE_RUN: Optional[Any] = None
_DEFINED_GROUPS = set()

_GROUP_STEP_KEYS = {
    "results": "env_step",
    "drpbs": "env_step",
    "train": "step",
    "model_train": "iteration",
    "eval": "step",
}


def get_active_run() -> Optional[Any]:
    """Return the W&B run for the current process, if one is active."""

    return _ACTIVE_RUN


def _optional_value(config: Mapping[str, Any], key: str) -> Optional[Any]:
    value = config.get(key, None)
    return None if value in (None, "") else value


@contextlib.contextmanager
def wandb_session(
    cfg: omegaconf.DictConfig, output_dir: pathlib.Path
) -> Iterator[Optional[Any]]:
    """Create and finish one optional W&B run around a training invocation.

    W&B is imported lazily, so existing runs do not require the package when
    ``wandb.enabled`` is false.  Authentication is intentionally left to
    ``wandb login`` or ``WANDB_API_KEY``; credentials must not live in config.
    """

    global _ACTIVE_RUN, _DEFINED_GROUPS

    wandb_cfg = cfg.get("wandb", None)
    if wandb_cfg is None or not bool(wandb_cfg.get("enabled", False)):
        yield None
        return

    try:
        import wandb
    except ImportError as exc:
        raise ImportError(
            "W&B logging is enabled, but the 'wandb' package is not installed. "
            "Install it with `pip install wandb`, or set wandb.enabled=false."
        ) from exc

    output_dir = pathlib.Path(output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    resolved_cfg = omegaconf.OmegaConf.to_container(
        cfg, resolve=True, enum_to_str=True
    )

    init_kwargs: Dict[str, Any] = {
        "project": str(wandb_cfg.project),
        "config": resolved_cfg,
        "dir": str(output_dir),
        "mode": str(wandb_cfg.get("mode", "online")),
    }
    for key in ("entity", "group", "name", "job_type", "notes"):
        value = _optional_value(wandb_cfg, key)
        if value is not None:
            init_kwargs[key] = str(value)
    tags = _optional_value(wandb_cfg, "tags")
    if tags is not None:
        init_kwargs["tags"] = [tags] if isinstance(tags, str) else list(tags)

    previous_run = _ACTIVE_RUN
    previous_groups = _DEFINED_GROUPS
    run = wandb.init(**init_kwargs)
    _ACTIVE_RUN = run
    _DEFINED_GROUPS = set()
    try:
        yield run
    finally:
        _ACTIVE_RUN = previous_run
        _DEFINED_GROUPS = previous_groups
        if run is not None:
            run.finish()


def log_metrics(group_name: str, data: Mapping[str, Any]) -> None:
    """Mirror one CSV row to W&B using a separate x-axis per log group."""

    run = get_active_run()
    if run is None:
        return

    payload = {f"{group_name}/{key}": value for key, value in data.items()}
    step_key = _GROUP_STEP_KEYS.get(group_name, "step")
    if step_key not in data:
        step_key = "step"
    step_metric = f"{group_name}/{step_key}"

    if group_name not in _DEFINED_GROUPS:
        run.define_metric(step_metric)
        run.define_metric(f"{group_name}/*", step_metric=step_metric)
        _DEFINED_GROUPS.add(group_name)
    run.log(payload)
