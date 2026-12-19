"""Reject live model inputs whose candle provenance is missing or outdated."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from wintrader.data.ohlcv import OHLCV_COLUMNS, timeframe_to_timedelta
from wintrader.features.inputs import FeatureInputs
from wintrader.features.registry import FeatureRegistry
from wintrader.registry import ModelBundle
from wintrader.store.base import Store, dataset_id, stamp

WEEK_ANCHOR = pd.Timestamp("1970-01-05", tz="UTC")
UNAVAILABLE = "Forecast unavailable"


def floor_close(time: pd.Timestamp, step: pd.Timedelta) -> pd.Timestamp:
    """The most recent nominal candle close, including exact boundaries."""
    return time - (time - WEEK_ANCHOR) % step


def observed_bars(frame: pd.DataFrame) -> pd.Series:
    values = frame.reindex(columns=OHLCV_COLUMNS).to_numpy(dtype=float, na_value=np.nan)
    ok = np.isfinite(values).all(axis=1) & (values[:, :4] > 0).all(axis=1) & (values[:, 4] >= 0)
    if "is_gap" in frame:
        ok &= frame["is_gap"].eq(False).fillna(False).to_numpy(dtype=bool)
    return pd.Series(ok, index=frame.index)


@dataclass(frozen=True)
class BundleInputs:
    latest: pd.DataFrame
    specs: FeatureRegistry
    complete_higher: dict[str, bool]

    @classmethod
    def at_close(
        cls, x: pd.DataFrame, specs: FeatureRegistry, inputs: FeatureInputs, as_of: pd.Timestamp,
    ) -> BundleInputs:
        base = timeframe_to_timedelta(inputs.base_tf)
        complete = {}
        higher = {s.timeframe for s in specs if s.source == "ohlcv"} - {inputs.base_tf}
        for tf in higher:
            step = timeframe_to_timedelta(tf)
            end = floor_close(as_of, step)
            found = inputs.ohlcv.loc[end - step : end - base]
            expected = pd.date_range(end - step, end - base, freq=base)
            exact = found.index.as_unit("ns").equals(expected.as_unit("ns"))
            complete[tf] = exact and bool(observed_bars(found).all())
        return cls(x.iloc[[-1]], specs, complete)

    def refusal(self, bundle: ModelBundle) -> str | None:
        absent = [name for name in bundle.features if name not in self.latest.columns]
        if absent:
            return f"{UNAVAILABLE}: missing model inputs ({', '.join(absent[:4])})"

        values = self.latest[bundle.features].iloc[0].to_numpy(dtype=float, na_value=np.nan)
        bad = []
        stale = set()
        used_inputs = bundle.model.used_input_mask()
        if len(values) != len(bundle.features) or len(used_inputs) != len(bundle.features):
            return f"{UNAVAILABLE}: invalid model input schema"
        for name, value, used in zip(bundle.features, values, used_inputs, strict=True):
            if not used:
                continue
            try:
                spec = self.specs[name]
            except KeyError:
                return f"{UNAVAILABLE}: unregistered model input ({name})"
            if spec.source == "ohlcv" and not self.complete_higher.get(spec.timeframe, True):
                stale.add(spec.timeframe)
            # Calendar and candle-derived inputs require a current value. Present
            # optional publication feeds can have intentional NaNs (sessions, no
            # trades or an expired publication); their PIT builders own max_age.
            # Perpetual basis and peer-price features use the exact same bar clock.
            core = spec.source in {"ohlcv", "calendar"} or name.startswith(
                ("basis", "ref_", "rel_ret_", "pair_"),
            )
            if np.isinf(value) or (core and not np.isfinite(value)):
                bad.append(name)
        if stale:
            return f"{UNAVAILABLE}: latest closed {', '.join(sorted(stale))} candle is incomplete"
        if bad:
            return f"{UNAVAILABLE}: invalid required inputs ({', '.join(bad[:4])})"
        return None


def _refusals(symbol: str, horizon: str, role: str) -> str:
    return dataset_id("forecast_unavailable", role, horizon, symbol)


def record_refusal(
    store: Store, symbol: str, horizon: str, role: str, as_of: pd.Timestamp, reason: str,
) -> None:
    """Record a known refusal separately from immutable issued predictions."""
    idx = pd.DatetimeIndex([as_of])
    store.upsert(_refusals(symbol, horizon, role), stamp(
        pd.DataFrame({"reason": [reason]}, index=idx), idx, role,
    ))


def current_refusal(
    store: Store, symbol: str, horizon: str, role: str, last: pd.Series | None,
    now: pd.Timestamp | None = None,
) -> str | None:
    """A known newer refusal supersedes a forecast; historical rows remain intact."""
    dataset = _refusals(symbol, horizon, role)
    latest = store.last_event_time(dataset)
    if latest is None or (now is not None and latest > now):
        return None
    if last is not None and latest < last["available_time"]:
        return None
    refusal = store.read(dataset, start=latest, end=latest).iloc[-1]
    if last is not None and latest == last["available_time"]:
        if last["ingested_at"] > refusal["ingested_at"]:
            return None
    return str(refusal["reason"])
