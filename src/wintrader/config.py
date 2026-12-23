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


class NewsFeatureConfig(_Strict):
    """Crypto-news attention from the daily GDELT sample (volatility study)."""

    smooth_days: int = Field(gt=0)  # average of the noisy daily readings
    z_days: int = Field(gt=1)
    max_age: str  # a reading older than this is treated as missing


class OrderFlowFeatureConfig(_Strict):
    """Taker (aggressor) buy/sell volume per bar, spot and perpetual."""

    exchange: str  # spot venue
    perp_exchange: str
    windows: list[int]  # bars: volume-weighted buy/sell imbalance over each
    z_window: int = Field(gt=1)
    gap_window: int = Field(gt=0)  # spot-minus-perp imbalance over this many bars
    max_age: str

    @model_validator(mode="after")
    def _gap_is_a_window(self) -> OrderFlowFeatureConfig:
        if self.gap_window not in self.windows:
            raise ValueError("features.orderflow.gap_window must be one of its windows")
        return self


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
    orderflow: OrderFlowFeatureConfig
    news: NewsFeatureConfig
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
    # spot: positions are coins held outright (long only, no funding); perp: futures
    market: Literal["spot", "perp"] = "spot"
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


class ExecutionStudyConfig(_Strict):
    """Grid of trade-less rules applied to the cached out-of-sample forecasts."""

    bands: list[tuple[float, float]]  # (enter, exit) distance of P(up) from 0.5; exit <= enter
    min_hold_bars: list[int]  # bars a position is kept before it may change
    cost_multiples: list[float]  # trade only if |median forecast| >= this x round-trip cost
    min_prior_folds: int = Field(ge=1)  # earlier folds needed before a rule is chosen

    @model_validator(mode="after")
    def _exit_inside_enter(self) -> ExecutionStudyConfig:
        if any(not 0 <= exit_ <= enter for enter, exit_ in self.bands):
            raise ValueError("research.execution.bands: need 0 <= exit <= enter")
        return self


class SizingStudyConfig(_Strict):
    """Volatility-targeted long-only sizing against buy-and-hold (open research)."""

    symbols: list[str]
    horizons: list[str]  # whose volatility forecast sizes the position
    targets: list[float]  # annualised volatility aimed at
    rebalance_bands: list[float]  # relative change in size needed before trading
    primary_band: float  # the band the verdict is read from
    max_leverage: float = Field(gt=0)

    @model_validator(mode="after")
    def _primary_in_grid(self) -> SizingStudyConfig:
        if self.primary_band not in self.rebalance_bands:
            raise ValueError("research.sizing.primary_band must be in rebalance_bands")
        return self


class ResearchConfig(_Strict):
    execution: ExecutionStudyConfig
    sizing: SizingStudyConfig
    orderflow_horizons: list[str]  # horizons of the with/without order-flow comparison
    # Single-asset direction tuning is closed (docs/RESEARCH_LOG.md). The studies in
    # research/archive refuse to run unless this is set to true on purpose.
    allow_single_asset_direction_tuning: bool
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
    artifacts: Path  # model files, when the tracking store is local (not an MLflow server)


class EvaluationConfig(_Strict):
    holdout_start: str  # everything from this UTC date on is the locked final test set
    holdout_end: str  # first instant AFTER the holdout window; later data is live data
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


class ForecastGateConfig(_Strict):
    """Is this a trustworthy probabilistic forecast? Decides promotion and serving."""

    min_effective_samples: float = Field(gt=0)  # out-of-sample rows / horizon
    max_brier_excess: float  # Brier minus base-rate Brier must be <= this
    max_pinball_excess: float  # pinball minus unconditional-quantile pinball, relative
    coverage_tolerance: float = Field(gt=0)  # |q10-q90 coverage - nominal|
    max_ece: float = Field(gt=0)
    forbid_leakage_flag: bool
    require_vol_beats_naive: bool


class TradingGateConfig(_Strict):
    """Does trading the forecast beat the baselines after costs? Never decides
    promotion: it only decides whether the model may claim a trading edge."""

    require_beats_buy_hold: bool
    require_beats_all_baselines: bool
    min_dsr: float = Field(ge=0, le=1)


class GateConfig(_Strict):
    forecast: ForecastGateConfig
    trading: TradingGateConfig


class RollbackConfig(_Strict):
    min_effective_samples: float = Field(gt=0)  # resolved live predictions / horizon
    brier_margin: float = Field(ge=0)  # champion worse than its comparison by more than this


class ProductionConfig(_Strict):
    horizons: list[str]
    model_name: str  # template with {symbol} and {horizon}
    validation_data: Literal["development", "all"]  # "all" opens the holdout (logged)
    reference_rows: int = Field(gt=100)  # newest training rows describing "normal" inputs
    reference_sample: int = Field(gt=10)  # rows kept for the KS test
    top_features: int = Field(gt=0)  # SHAP contributors returned with each prediction
    gates: GateConfig
    rollback: RollbackConfig


class ServingConfig(_Strict):
    host: str
    port: int
    serve_unapproved: bool  # also serve models that failed the gates (marked as such)
    compute_on_request: bool  # compute a prediction if the scheduler has not logged one
    stale_after_bars: float = Field(gt=0)


class SchedulerConfig(_Strict):
    bar_close_delay_s: int = Field(ge=0, lt=60)  # wait for the exchange to finalise the bar
    monitor_cron: str
    retrain_cron: str
    heartbeat_cron: str  # daily status message
    live_report_cron: str  # weekly live-performance report
    backup_cron: str  # nightly backup of the file-based state
    watchdog_minutes: int = Field(gt=0)  # how often the self-checks run
    misfire_grace_s: int = Field(gt=0)


class AlertConfig(_Strict):
    cooldown_hours: float = Field(ge=0)  # the same alert is not repeated within this time
    timeout_s: float = Field(gt=0)
    state: Path
    quiet: list[str] = []  # alert keys starting with these are logged, not sent


class LiveReportConfig(_Strict):
    dir: Path  # dated HTML reports, latest.html and latest.json
    min_effective_samples: float = Field(gt=0)  # independent forecasts before judging
    band: tuple[float, float]  # quantiles of the backtest window distribution
    min_windows: int = Field(gt=1)  # backtest windows needed for a band
    bins: int = Field(gt=1)  # calibration curve


class MonitoringConfig(_Strict):
    window_bars: int = Field(gt=10)  # recent bars compared with the training reference
    psi_bins: int = Field(gt=2)
    psi_alert: float = Field(gt=0)
    psi_baseline_factor: float = Field(gt=0)  # x the PSI seen between training windows
    ks_alert: float = Field(gt=0, lt=1)
    max_out_of_range: float = Field(gt=0, le=1)  # share of recent values outside training range
    max_drifted_share: float = Field(gt=0, le=1)  # alert if more features than this drift
    prediction_psi_alert: float = Field(gt=0)
    min_effective_samples: float = Field(gt=0)  # resolved live predictions before judging
    brier_tolerance: float = Field(ge=0)  # live Brier may exceed the backtest by this
    ece_tolerance: float = Field(ge=0)
    accuracy_tolerance: float = Field(ge=0)
    report: Path
    live_report: LiveReportConfig
    alerts: AlertConfig


class BackupConfig(_Strict):
    dir: Path  # where archives go: put this on a different disk or machine
    keep: int = Field(gt=0)  # newest archives kept
    include: list[Path]  # files and folders that make up the state


class OpsConfig(_Strict):
    """Keeping the system running: run status, self-checks, backups.

    WINTRADER_HEALTHCHECK_URL (environment) is pinged after every successful cycle; an
    external dead-man's switch such as healthchecks.io alerts when the pings stop."""

    status: Path  # last success / failure of every scheduled job
    max_cycle_age_min: float = Field(gt=0)  # alert if no cycle succeeded for this long
    disk_alert_pct: float = Field(gt=0, le=100)
    ping_timeout_s: float = Field(gt=0)
    backup: BackupConfig


class NewsConfig(_Strict):
    """Live headlines for the website (not used by the forecasts)."""

    feeds: dict[str, str]  # source name -> RSS address
    store: Path  # every headline ever seen, with the time it was first seen
    refresh_minutes: float = Field(gt=0)  # the site re-reads the feeds when older
    collect_minutes: int = Field(gt=0)  # the scheduler reads them this often
    timeout_s: float = Field(gt=0)
    coins: dict[str, list[str]]  # coin -> words that tag a headline (TICKER exact case)


class RiskConfig(_Strict):
    """Defaults and limits of the risk-sizing aid (never a trade signal)."""

    default_risk_pct: float = Field(gt=0)  # share of the account lost if the stop is hit
    max_risk_pct: float = Field(gt=0)  # larger requests are refused
    default_stop_mult: float = Field(gt=0)  # stop distance in forecast volatilities
    default_target_vol: float = Field(gt=0)  # annualised, for the vol-target size
    max_leverage: float = Field(gt=0)  # both sizes are capped at this x the account


class DashboardConfig(_Strict):
    port: int
    timeframes: list[str]  # chart and indicator-panel timeframes (base or coarser)
    chart_bars: int = Field(gt=10)  # candles shown per chart
    rsi_window: int = Field(gt=1)
    cache_seconds: int = Field(ge=0)  # how long loaded data is reused between reruns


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


class TakerFlowIngestConfig(_Strict):
    enabled: bool
    timeframe: str
    # exchange id -> ccxt name of its raw kline endpoint (ccxt's unified OHLCV call
    # drops the taker-buy columns)
    endpoints: dict[str, str]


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
    taker_flow: TakerFlowIngestConfig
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
    production: ProductionConfig
    serving: ServingConfig
    scheduler: SchedulerConfig
    monitoring: MonitoringConfig
    ops: OpsConfig
    risk: RiskConfig
    news: NewsConfig
    dashboard: DashboardConfig


def load_config(path: str | Path) -> AppConfig:
    with open(path, encoding="utf-8") as fh:
        return AppConfig.model_validate(yaml.safe_load(fh))
