"""Feature registry: every feature is recorded with its group, timeframe and lookback."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd

from wintrader.data.ohlcv import timeframe_to_timedelta


@dataclass(frozen=True)
class FeatureSpec:
    name: str
    group: str
    timeframe: str  # bar size the feature is computed on
    lookback: int  # bars of ``timeframe`` needed before the value is fully formed
    source: str  # ohlcv | derivatives | external | cross_asset | calendar


class FeatureRegistry:
    def __init__(self) -> None:
        self._specs: dict[str, FeatureSpec] = {}

    def register(self, spec: FeatureSpec) -> None:
        if spec.name in self._specs:
            raise ValueError(f"duplicate feature name: {spec.name}")
        self._specs[spec.name] = spec

    def __getitem__(self, name: str) -> FeatureSpec:
        return self._specs[name]

    def __len__(self) -> int:
        return len(self._specs)

    def __iter__(self) -> Iterator[FeatureSpec]:
        return iter(self._specs.values())

    def names(self, group: str | None = None, timeframe: str | None = None) -> list[str]:
        return [
            s.name for s in self
            if (group is None or s.group == group) and (timeframe is None or s.timeframe == timeframe)
        ]

    def to_frame(self) -> pd.DataFrame:
        return pd.DataFrame([asdict(s) for s in self]).set_index("name")

    def lookback_bars(self, base_tf: str) -> pd.Series:
        """Each feature's lookback expressed in base-timeframe bars (for warm-up sizing)."""
        base = timeframe_to_timedelta(base_tf)
        return pd.Series(
            {s.name: int(np.ceil(s.lookback * timeframe_to_timedelta(s.timeframe) / base))
             for s in self}, dtype=int,
        )


class FeatureSet:
    """Collector a feature group writes into; registers metadata as features are added."""

    def __init__(
        self,
        group: str,
        index: pd.Index,
        timeframe: str,
        source: str = "ohlcv",
        prefix: str = "",
        max_window: int | None = None,
    ) -> None:
        self.group, self.index, self.timeframe = group, index, timeframe
        self.source, self.prefix, self.max_window = source, prefix, max_window
        self._columns: dict[str, pd.Series] = {}
        self.specs: list[FeatureSpec] = []

    def add(self, name: str, values: pd.Series, lookback: int) -> None:
        """Record one feature. Silently skipped when its lookback exceeds ``max_window``
        (used to drop e.g. a 200-bar average on weekly bars)."""
        if self.max_window is not None and lookback > self.max_window:
            return
        full = f"{self.prefix}{name}"
        if full in self._columns:
            raise ValueError(f"feature {full} added twice")
        self._columns[full] = values
        self.specs.append(FeatureSpec(full, self.group, self.timeframe, int(lookback), self.source))

    def frame(self) -> pd.DataFrame:
        out = pd.DataFrame(self._columns, index=self.index)
        return out.replace([np.inf, -np.inf], np.nan)
