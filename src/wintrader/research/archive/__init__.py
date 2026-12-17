"""Closed research: single-asset direction experiments.

Everything in this package tried to improve, select or trade the direction forecast of
one asset at a time: feature selection and ablation, dead-zone labels, model families,
sequence models, regime models, hyper-parameter tuning, stable selection, execution
rules and order-flow features. After 789 trials none produced an edge that survives
costs and the Deflated Sharpe Ratio (see ``docs/RESEARCH_LOG.md``). The line of work
is closed: more variants mostly add trials, and every extra trial makes any later
result harder to believe.

The code stays so the documented results can be reproduced, but it does not run unless
``research.allow_single_asset_direction_tuning`` is set to true in the config. That is
a deliberate decision by the owner, and a run made with it must be appended to the
research log with its trial count.

Nothing here is imported by the served pipeline (ingest, features, training, registry,
serving, monitoring).
"""

from __future__ import annotations

import functools
from collections.abc import Callable
from typing import Any, TypeVar

from wintrader.config import AppConfig

F = TypeVar("F", bound=Callable[..., Any])
CLOSED_STEPS = ("selection", "ablation", "deadzone", "models", "sequence", "regime", "tuning",
                "stable", "execution", "orderflow")


class ClosedResearchError(RuntimeError):
    """Raised when a closed line of research is run without the explicit override."""


def require_open(cfg: AppConfig, what: str) -> None:
    if not cfg.research.allow_single_asset_direction_tuning:
        raise ClosedResearchError(
            f"{what} is single-asset direction tuning, which is closed (789 trials, no "
            "edge; see docs/RESEARCH_LOG.md). To run it anyway set "
            "research.allow_single_asset_direction_tuning: true in the config, and append "
            "the run and its trial count to the research log.")


def closed_study(fn: F) -> F:
    """Mark a study as closed: it raises unless the config carries the override."""

    @functools.wraps(fn)
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        cfg = next(a for a in (*args, *kwargs.values()) if isinstance(a, AppConfig))
        require_open(cfg, fn.__name__)
        return fn(*args, **kwargs)

    return wrapper  # type: ignore[return-value]
