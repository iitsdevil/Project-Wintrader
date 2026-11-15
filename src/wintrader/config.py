"""Typed configuration. Every parameter is loaded from YAML; nothing is hard-coded."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class DataConfig(_Strict):
    exchange: str
    symbols: list[str]
    reference_symbol: str | None = None
    cross_symbols: list[str] = []  # extra price series ingested for cross-asset features
    base_timeframe: str
    start: str
    data_dir: Path
    reports_dir: Path


class TrendConfig(_Strict):
    ma_windows: list[int]
    macd_fast: int
    macd_slow: int
    macd_signal: int
    adx_window: int
    ichimoku_tenkan: int
    ichimoku_kijun: int
    ichimoku_senkou: int
    supertrend_window: int
    supertrend_mult: float


class MomentumConfig(_Strict):
    rsi_windows: list[int]
    stoch_rsi_window: int
    stoch_rsi_smooth: int
    roc_windows: list[int]
    willr_window: int
    cci_window: int


class VolatilityConfig(_Strict):
    atr_windows: list[int]
    bb_window: int
    bb_std: float
    keltner_window: int
    keltner_mult: float
    rv_windows: list[int]
    range_vol_windows: list[int]


class VolumeConfig(_Strict):
    obv_z_window: int
    vwap_windows: list[int]
    mfi_window: int
    cmf_window: int
    z_windows: list[int]


class StructureConfig(_Strict):
    range_windows: list[int]
    pivot_span: int = Field(ge=1)
    efficiency_windows: list[int]
    katz_window: int
    hurst_window: int
    hurst_lags: list[int]


class ReturnsConfig(_Strict):
    lags: list[int]
    moment_windows: list[int]
    autocorr_window: int
    autocorr_lags: list[int]


class CalendarConfig(_Strict):
    funding_interval_hours: int = Field(gt=0)


class FracDiffConfig(_Strict):
    enabled: bool
    d: float = Field(gt=0, lt=1)
    threshold: float = Field(gt=0)
    max_window: int = Field(gt=1)


class MultiTimeframeConfig(_Strict):
    timeframes: list[str]
    groups: list[str]
    max_window: dict[str, int]  # per timeframe: drop features needing more bars than this


class DerivativesFeatureConfig(_Strict):
    exchange: str
    funding_z_windows: list[str]
    funding_sum_window: str
    basis_z_windows: list[int]
    use_open_interest: bool
    oi_windows: list[int]
    max_age: str


class ExternalSeriesConfig(_Strict):
    name: str  # also the value column in the stored dataset
    source: str
    entity: str = "GLOBAL"
    log: bool  # take logs first (positive, trending series)
    level_scale: float | None = None  # if set, also expose level / scale (bounded series)
    changes: list[int]
    z_windows: list[int]


class ExternalConfig(_Strict):
    max_age: str
    series: list[ExternalSeriesConfig]


class CrossAssetConfig(_Strict):
    reference_return_windows: list[int]
    beta_windows: list[int]
    pair: list[str]  # two symbols whose rolling correlation describes market cohesion
    pair_corr_windows: list[int]
    macro: list[str]  # macro series names (source yfinance) to correlate with
    macro_corr_windows: list[int]
    macro_max_age: str


class FeatureConfig(_Strict):
    groups: list[str]
    atr_window: int  # common normaliser: distances are expressed in ATRs
    trend: TrendConfig
    momentum: MomentumConfig
    volatility: VolatilityConfig
    volume: VolumeConfig
    structure: StructureConfig
    returns: ReturnsConfig
    calendar: CalendarConfig
    fracdiff: FracDiffConfig
    multi_timeframe: MultiTimeframeConfig
    derivatives: DerivativesFeatureConfig
    external: ExternalConfig
    cross_asset: CrossAssetConfig


class DeadZoneConfig(_Strict):
    k: float = Field(ge=0)  # neutral if |ret| < k * ATR% * sqrt(horizon)


class TripleBarrierConfig(_Strict):
    enabled: bool
    upper: float = Field(gt=0)  # profit-taking barrier, in ATR% * sqrt(horizon)
    lower: float = Field(gt=0)  # stop-loss barrier


class TargetConfig(_Strict):
    horizons: dict[str, int]
    quantiles: list[float]
    atr_window: int
    dead_zone: DeadZoneConfig
    triple_barrier: TripleBarrierConfig

    @model_validator(mode="after")
    def _check(self) -> TargetConfig:
        if any(h < 1 for h in self.horizons.values()):
            raise ValueError("horizons must be >= 1 bar ahead")
        if sorted(self.quantiles) != self.quantiles or len(self.quantiles) < 2:
            raise ValueError("quantiles must be sorted and contain at least two levels")
        if not all(0 < q < 1 for q in self.quantiles):
            raise ValueError("quantiles must lie in (0, 1)")
        return self


class CVConfig(_Strict):
    warmup_bars: int = Field(ge=0)
    min_train_bars: int = Field(gt=0)
    test_bars: int = Field(gt=0)
    max_train_bars: int | None = None
    embargo_bars: int = Field(ge=0)
    calibration_fraction: float = Field(gt=0, lt=0.5)


class ModelConfig(_Strict):
    seed: int
    calibration_method: Literal["sigmoid", "isotonic"]
    lgbm: dict[str, Any]


class StrategyConfig(_Strict):
    entry_band: float = Field(ge=0, lt=0.5)
    allow_short: bool
    execution_lag_bars: int = Field(ge=0)
    ma_fast: int
    ma_slow: int


class CostConfig(_Strict):
    taker_fee_bps: float = Field(ge=0)
    slippage_bps: float = Field(ge=0)
    funding_bps_per_8h: float = Field(ge=0)


class RegimeConfig(_Strict):
    vol_window: int
    vol_rank_window: int
    trend_fast: int
    trend_slow: int
    trend_threshold: float
    confidence_medium: float
    confidence_high: float


class SelectionConfig(_Strict):
    constant_share: float = Field(gt=0.5, le=1)  # drop if one value fills more than this
    correlation_threshold: float = Field(gt=0, le=1)
    correlation_max_rows: int = Field(gt=100)
    method: Literal["shap", "permutation"]
    permutation_repeats: int = Field(gt=0)
    inner_validation_fraction: float = Field(gt=0, lt=0.5)
    top_n: list[int]


class ResearchConfig(_Strict):
    results_dir: Path
    horizons: list[str]
    snr_symbol: str
    snr_horizon: str
    snr_levels: list[float]
    ablation_base: list[str]  # groups in the "price/returns only" baseline
    dead_zone_k: list[float]
    trade_thresholds: list[float]  # candidate minimum calibrated P(up) / P(down) to trade
    garch_scale: float  # returns are multiplied by this before fitting (numerical stability)


class SequenceConfig(_Strict):
    feature_groups: list[str]  # base-timeframe features of these groups feed the GRU
    length: int = Field(gt=1)  # bars of history per sample
    hidden: int = Field(gt=0)
    layers: int = Field(gt=0)
    dropout: float = Field(ge=0, lt=1)
    learning_rate: float = Field(gt=0)
    batch_size: int = Field(gt=0)
    max_epochs: int = Field(gt=0)
    patience: int = Field(ge=0)
    direction_loss_weight: float = Field(ge=0)
    torch_threads: int = Field(gt=0)


class TuningConfig(_Strict):
    n_trials: int = Field(gt=0)
    tune_every: int = Field(gt=0)  # re-tune on every k-th fold, reuse in between
    inner_validation_fraction: float = Field(gt=0, lt=0.5)


class StableSelectionConfig(_Strict):
    top_n: int = Field(gt=0)
    permutation_top_k: int = Field(gt=0)  # permutation importance on the SHAP shortlist
    min_share: float = Field(gt=0, le=1)  # keep if in the top N in this share of folds so far
    min_features: int = Field(gt=0)


class ModelingConfig(_Strict):
    logistic_c: float = Field(gt=0)
    ensemble_min_rows: int = Field(gt=0)
    reliability_bins: int = Field(gt=1)
    regime_feature: str
    regime_min_fit_rows: int = Field(gt=0)
    regime_min_calib_rows: int = Field(gt=0)
    sequence: SequenceConfig
    tuning: TuningConfig
    stable_selection: StableSelectionConfig


class TrackingConfig(_Strict):
    enabled: bool
    uri: str
    experiment: str


class EvaluationConfig(_Strict):
    holdout_start: str  # everything from this UTC date on is the locked final test set
    holdout_log: Path
    bars_per_year: int
    naive_vol_min_window: int = Field(gt=0)
    leakage_accuracy_threshold: dict[str, float]


class SizingConfig(_Strict):
    target_vol: float = Field(gt=0)  # annualised volatility a full-conviction position aims at
    max_leverage: float = Field(gt=0)  # cap on |position|; 1.0 = never levered


class MarketRegimeConfig(_Strict):
    window: int = Field(gt=1)  # bars of trailing return that define the regime
    threshold: float = Field(gt=0)  # |trailing return| above this is bull / bear


class MonteCarloConfig(_Strict):
    n_paths: int = Field(gt=0)
    min_trades: int = Field(gt=1)  # fewer trades than this: no resampling, reported as NaN
    seed: int


class PrimaryConfig(_Strict):
    """The ONE configuration the verdict is based on. Fixed before looking at results;
    everything else in the grids is sensitivity analysis and counts as extra trials."""

    window: Literal["rolling", "expanding"]
    sizing: Literal["unit", "vol_target"]
    entry_band: float = Field(ge=0, lt=0.5)


class BacktestConfig(_Strict):
    horizons: list[str]
    windows: list[Literal["rolling", "expanding"]]
    sizings: list[Literal["unit", "vol_target"]]
    primary: PrimaryConfig
    latency_bars: int = Field(ge=0)  # bars between the signal and its execution
    funding: Literal["actual", "assumed"]  # actual = stored funding rates, signed
    sizing: SizingConfig
    entry_bands: list[float]
    fee_bps: list[float]  # taker fee per side, for the fee sensitivity
    market_regime: MarketRegimeConfig
    monte_carlo: MonteCarloConfig
    top_features: int = Field(gt=0)
    chart_points: int = Field(gt=10)
    predictions_dir: Path
    report: Path

    @model_validator(mode="after")
    def _check(self) -> BacktestConfig:
        p = self.primary
        if p.window not in self.windows or p.sizing not in self.sizings:
            raise ValueError("backtest.primary must be one of the evaluated windows/sizings")
        if p.entry_band not in self.entry_bands:
            raise ValueError("backtest.primary.entry_band must be in backtest.entry_bands")
        return self


class HttpConfig(_Strict):
    timeout_s: float = Field(gt=0)
    max_retries: int = Field(ge=0)
    backoff_base_s: float = Field(gt=0)
    backoff_max_s: float = Field(gt=0)
    min_interval_s: float = Field(ge=0)


class OhlcvIngestConfig(_Strict):
    exchanges: list[str]
    timeframes: list[str]
    stale_after_bars: int = Field(gt=0)


class DerivativesIngestConfig(_Strict):
    enabled: bool
    exchange: str
    symbol_template: str  # spot symbol -> perpetual symbol, e.g. "{symbol}:USDT"
    funding_interval: str
    perp_ohlcv_timeframes: list[str]  # perpetual price bars (for spot/perp basis)
    period: str
    stale_after: str


class OnchainIngestConfig(_Strict):
    blockchain_info_charts: dict[str, str]  # our series name -> provider chart id
    blockchain_info_lag: str
    stablecoin_supply: bool
    stablecoin_lag: str
    stale_after: str


class SentimentIngestConfig(_Strict):
    fear_greed: bool
    fear_greed_lag: str
    stale_after: str


class MacroIngestConfig(_Strict):
    tickers: dict[str, str]  # our series name -> Yahoo Finance ticker
    start: str
    availability_lag: str
    stale_after: str


class QualityConfig(_Strict):
    outlier_mad_threshold: float = Field(gt=0)
    max_listed: int = Field(gt=0)


class IngestConfig(_Strict):
    http: HttpConfig
    ohlcv: OhlcvIngestConfig
    derivatives: DerivativesIngestConfig
    onchain: OnchainIngestConfig
    sentiment: SentimentIngestConfig
    macro: MacroIngestConfig
    quality: QualityConfig


class AppConfig(_Strict):
    data: DataConfig
    ingest: IngestConfig
    features: FeatureConfig
    targets: TargetConfig
    cv: CVConfig
    model: ModelConfig
    strategy: StrategyConfig
    costs: CostConfig
    regime: RegimeConfig
    selection: SelectionConfig
    research: ResearchConfig
    modeling: ModelingConfig
    tracking: TrackingConfig
    evaluation: EvaluationConfig
    backtest: BacktestConfig


def load_config(path: str | Path) -> AppConfig:
    with open(path, encoding="utf-8") as fh:
        return AppConfig.model_validate(yaml.safe_load(fh))
