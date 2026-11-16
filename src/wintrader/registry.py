"""Model registry on MLflow.

One registered model per asset and horizon. Versions are immutable; three aliases say
which version plays which role:

    champion   the approved model that is served
    previous   the champion before the last promotion (kept predicting in shadow, and
               the target of a rollback)
    candidate  the newest version that FAILED the forecast gates (served only if
               serving.serve_unapproved is on, and then marked approved=false)

"Approved" means the forecast-quality gates passed. Whether trading the forecast beat
the baselines after costs is recorded separately (``trading_edge``) and never decides
which version is served.

A version stores the fitted models, the exact feature list, the drift reference and the
walk-forward validation it was judged on.
"""

from __future__ import annotations

import json
import logging
import tempfile
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from wintrader.config import AppConfig
from wintrader.models.gbm import HorizonModel
from wintrader.monitor.drift import DriftReference
from wintrader.tracking import run_params, tracking_uri

log = logging.getLogger(__name__)
CHAMPION, PREVIOUS, CANDIDATE = "champion", "previous", "candidate"
_ARTIFACT = "bundle.joblib"


@dataclass
class ModelBundle:
    symbol: str
    horizon: str
    h: int
    model: HorizonModel
    features: list[str]
    feature_set_hash: str
    data_version: str
    trained_at: str
    train_end: str  # decision time of the newest training row
    base_p_up: float  # share of up bars in the training rows (the base-rate forecast)
    reference: DriftReference
    validation: dict[str, Any]  # walk-forward metrics the gates were applied to
    gate_failures: list[str] = field(default_factory=list)  # forecast-quality gates
    version: int | None = None  # filled in when loaded from the registry
    alias: str | None = None
    trading_failures: list[str] | None = None  # None: stored before the gates were split

    @property
    def approved(self) -> bool:
        """Passed every forecast-quality gate: may be promoted and served."""
        return not self.gate_failures

    @property
    def trading_edge(self) -> bool:
        """Approved AND passed every trading gate. Unknown counts as no edge."""
        failures = self.__dict__.get("trading_failures")
        return self.approved and failures is not None and not failures

    def predict(self, x: pd.DataFrame) -> pd.DataFrame:
        missing = [c for c in self.features if c not in x.columns]
        if missing:
            raise ValueError(f"features missing at serving time: {missing[:5]} (+{len(missing)})")
        return self.model.predict(x[self.features])

    def contributions(self, x: pd.DataFrame, top: int) -> list[dict[str, float | str]]:
        """Largest TreeSHAP contributions to the direction model's log-odds for the
        LAST row of ``x`` (positive pushes P(up) up). Exact for tree models."""
        row = x[self.features].iloc[[-1]]
        clf = self.model.direction.clf
        assert clf is not None, "bundle holds an unfitted model"
        contrib = np.asarray(clf.predict(row, pred_contrib=True))[0][:-1]
        order = np.argsort(-np.abs(contrib))[:top]
        return [{"feature": self.features[i], "contribution": float(contrib[i]),
                 "value": float(row.iloc[0, i])} for i in order]


def model_name(cfg: AppConfig, symbol: str, horizon: str) -> str:
    return cfg.production.model_name.format(symbol=symbol.replace("/", "-"), horizon=horizon)


def _client(cfg: AppConfig):
    import mlflow  # lazy: only production commands need it

    mlflow.set_tracking_uri(tracking_uri(cfg))
    mlflow.set_registry_uri(tracking_uri(cfg))
    return mlflow, mlflow.MlflowClient()


def _numeric(d: dict[str, Any]) -> dict[str, float]:
    return {k: float(v) for k, v in d.items()
            if isinstance(v, (int, float, np.floating, np.integer)) and not isinstance(v, bool)
            and np.isfinite(float(v))}


def register(cfg: AppConfig, bundle: ModelBundle) -> int:
    """Store a fitted bundle as a new model version and return its number. No alias is
    set here: promotion is a separate, explicit step."""
    mlflow, client = _client(cfg)
    name = model_name(cfg, bundle.symbol, bundle.horizon)
    experiment = f"{cfg.tracking.experiment}-production"
    if client.get_experiment_by_name(experiment) is None and not tracking_uri(cfg).startswith(
            "http"):
        # a local store would otherwise drop model files into ./mlruns of the working dir
        client.create_experiment(
            experiment, artifact_location=Path(cfg.tracking.artifacts).resolve().as_uri())
    mlflow.set_experiment(experiment)
    with mlflow.start_run(run_name=f"{name}/{bundle.trained_at}") as run:
        mlflow.log_params({**run_params(cfg), "symbol": bundle.symbol,
                           "horizon": bundle.horizon, "train_end": bundle.train_end,
                           "gates": json.dumps(cfg.production.gates.model_dump())})
        mlflow.log_metrics(_numeric(bundle.validation))
        mlflow.set_tags({"feature_set_hash": bundle.feature_set_hash,
                         "data_version": bundle.data_version,
                         "gates_passed": str(bundle.approved),
                         "trading_gates_passed": str(bundle.trading_edge)})
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / _ARTIFACT
            joblib.dump(bundle, path, compress=3)
            mlflow.log_artifact(str(path), "model")
        source = f"{run.info.artifact_uri}/model"
    try:
        client.create_registered_model(name)
    except mlflow.exceptions.MlflowException:
        pass  # already registered
    version = client.create_model_version(name, source, run.info.run_id, tags={
        "gates_passed": str(bundle.approved),
        "gate_failures": json.dumps(bundle.gate_failures),
        "trading_gates_passed": str(bundle.trading_edge),
        "trading_failures": json.dumps(bundle.trading_failures or []),
        "feature_set_hash": bundle.feature_set_hash,
        "data_version": bundle.data_version,
        "trained_at": bundle.trained_at,
        "train_end": bundle.train_end,
    })
    load.cache_clear()
    return int(version.version)


def _alias_version(client, name: str, alias: str) -> int | None:
    import mlflow

    try:
        return int(client.get_model_version_by_alias(name, alias).version)
    except mlflow.exceptions.MlflowException:
        return None


def alias_versions(cfg: AppConfig, symbol: str, horizon: str) -> dict[str, int | None]:
    _, client = _client(cfg)
    name = model_name(cfg, symbol, horizon)
    return {a: _alias_version(client, name, a) for a in (CHAMPION, PREVIOUS, CANDIDATE)}


def set_role(cfg: AppConfig, symbol: str, horizon: str, version: int, approved: bool) -> str:
    """Give a freshly registered version its role. An approved version becomes the
    champion and the old champion becomes ``previous``; a rejected one becomes the
    ``candidate`` and the champion is left alone."""
    _, client = _client(cfg)
    name = model_name(cfg, symbol, horizon)
    if not approved:
        client.set_registered_model_alias(name, CANDIDATE, str(version))
        return CANDIDATE
    old = _alias_version(client, name, CHAMPION)
    if old is not None and old != version:
        client.set_registered_model_alias(name, PREVIOUS, str(old))
    client.set_registered_model_alias(name, CHAMPION, str(version))
    client.set_model_version_tag(name, str(version), "promoted_at",
                                 pd.Timestamp.now(tz="UTC").isoformat())
    load.cache_clear()
    return CHAMPION


def rollback(cfg: AppConfig, symbol: str, horizon: str, reason: str) -> int | None:
    """Take the champion out of service. The previous version takes over if there is
    one; otherwise nothing is approved any more. Returns the version now serving."""
    _, client = _client(cfg)
    name = model_name(cfg, symbol, horizon)
    bad, prev = _alias_version(client, name, CHAMPION), _alias_version(client, name, PREVIOUS)
    if bad is None:
        return None
    client.set_model_version_tag(name, str(bad), "rolled_back", reason)
    client.delete_registered_model_alias(name, CHAMPION)
    if prev is not None:
        client.set_registered_model_alias(name, CHAMPION, str(prev))
        client.delete_registered_model_alias(name, PREVIOUS)
        client.set_model_version_tag(name, str(prev), "promoted_at",
                                     pd.Timestamp.now(tz="UTC").isoformat())
    load.cache_clear()
    log.warning("%s: version %s rolled back (%s); now serving %s", name, bad, reason, prev)
    return prev


@lru_cache(maxsize=64)
def _load_version(uri: str, name: str, version: int) -> ModelBundle:
    import mlflow

    mlflow.set_tracking_uri(uri)
    source = mlflow.MlflowClient().get_model_version(name, str(version)).source
    with tempfile.TemporaryDirectory() as tmp:
        path = mlflow.artifacts.download_artifacts(
            artifact_uri=f"{source}/{_ARTIFACT}", dst_path=tmp)
        bundle: ModelBundle = joblib.load(path)
    bundle.version = version
    return bundle


def _load(cfg: AppConfig, symbol: str, horizon: str, alias: str) -> ModelBundle | None:
    _, client = _client(cfg)
    name = model_name(cfg, symbol, horizon)
    version = _alias_version(client, name, alias)
    if version is None:
        return None
    bundle = _load_version(tracking_uri(cfg), name, version)
    bundle.alias = alias
    return bundle


class _Loader:
    """``load(cfg, symbol, horizon, alias)`` with a cache that promotion clears."""

    def __call__(self, cfg: AppConfig, symbol: str, horizon: str,
                 alias: str = CHAMPION) -> ModelBundle | None:
        return _load(cfg, symbol, horizon, alias)

    @staticmethod
    def cache_clear() -> None:
        _load_version.cache_clear()


load = _Loader()


def version_tags(cfg: AppConfig, symbol: str, horizon: str, version: int) -> dict[str, str]:
    _, client = _client(cfg)
    return dict(client.get_model_version(model_name(cfg, symbol, horizon), str(version)).tags)


def list_models(cfg: AppConfig) -> list[dict[str, Any]]:
    """Every registered version with its role, gate result and key validation numbers."""
    _, client = _client(cfg)
    out = []
    for symbol in cfg.data.symbols:
        for horizon in cfg.production.horizons:
            name = model_name(cfg, symbol, horizon)
            roles = {v: a for a, v in alias_versions(cfg, symbol, horizon).items()
                     if v is not None}
            for mv in client.search_model_versions(f"name='{name}'"):
                tags = dict(mv.tags)
                out.append({
                    "name": name, "symbol": symbol, "horizon": horizon,
                    "version": int(mv.version), "role": roles.get(int(mv.version)),
                    "approved": tags.get("gates_passed") == "True",
                    "gate_failures": json.loads(tags.get("gate_failures", "[]")),
                    "trading_edge": tags.get("trading_gates_passed") == "True",
                    "trading_failures": json.loads(tags.get("trading_failures", "[]")),
                    "trained_at": tags.get("trained_at"), "train_end": tags.get("train_end"),
                    "feature_set_hash": tags.get("feature_set_hash"),
                    "data_version": tags.get("data_version"),
                    "promoted_at": tags.get("promoted_at"),
                    "rolled_back": tags.get("rolled_back"),
                })
    return sorted(out, key=lambda r: (r["name"], -r["version"]))
