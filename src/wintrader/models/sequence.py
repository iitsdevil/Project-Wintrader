"""GRU sequence model with multi-horizon quantile outputs (plus a direction head).

One network per asset predicts, for every horizon at once, the return quantiles and
P(up). Each sample is the last ``length`` bars of features ending at the decision bar,
so the input at bar t contains rows <= t only.

Fold discipline mirrors the tree models: feature scaling and return scaling come from
the fit rows; early stopping, the conformal quantile offset and the Platt calibration
use the purged calibration rows; nothing sees the test block.
"""

from __future__ import annotations

from typing import Self

import numpy as np
import torch
from torch import nn

from wintrader.config import SequenceConfig
from wintrader.models.gbm import calibrate

_CLIP = 5.0


class _Net(nn.Module):
    def __init__(self, n_features: int, cfg: SequenceConfig, n_horizons: int, n_quantiles: int):
        super().__init__()
        self.gru = nn.GRU(n_features, cfg.hidden, cfg.layers, batch_first=True,
                          dropout=cfg.dropout if cfg.layers > 1 else 0.0)
        self.drop = nn.Dropout(cfg.dropout)
        self.quantile_head = nn.Linear(cfg.hidden, n_horizons * n_quantiles)
        self.direction_head = nn.Linear(cfg.hidden, n_horizons)
        self.shape = (n_horizons, n_quantiles)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        _, hidden = self.gru(x)
        last = self.drop(hidden[-1])
        return self.quantile_head(last).view(-1, *self.shape), self.direction_head(last)


class SequenceModel:
    def __init__(self, cfg: SequenceConfig, quantiles: list[float], n_horizons: int,
                 seed: int) -> None:
        self.cfg, self.quantiles, self.n_horizons, self.seed = cfg, quantiles, n_horizons, seed
        self.net: _Net | None = None
        self._mean = self._std = self._ret_scale = None
        self._offsets = np.zeros(n_horizons)
        self._cal: tuple[np.ndarray, np.ndarray] | None = None
        self.epochs_trained = 0

    # --- data -------------------------------------------------------------------------
    def _scaled(self, x: np.ndarray) -> np.ndarray:
        z = np.clip((x - self._mean) / self._std, -_CLIP, _CLIP)
        return np.nan_to_num(z, nan=0.0).astype(np.float32)

    def _windows(self, z: np.ndarray, positions: np.ndarray) -> torch.Tensor:
        """(batch, length, features) windows ending AT each position (inclusive)."""
        offsets = np.arange(-self.cfg.length + 1, 1)
        rows = np.clip(positions[:, None] + offsets[None, :], 0, None)  # never beyond t
        return torch.from_numpy(z[rows])

    def _loss(self, q: torch.Tensor, logit: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        taus = torch.tensor(self.quantiles, dtype=torch.float32).view(1, 1, -1)
        diff = y.unsqueeze(-1) - q
        pinball = torch.maximum(taus * diff, (taus - 1) * diff).mean()
        bce = nn.functional.binary_cross_entropy_with_logits(logit, (y > 0).float())
        return pinball + self.cfg.direction_loss_weight * bce

    # --- fitting ----------------------------------------------------------------------
    def fit(self, x: np.ndarray, y_ret: np.ndarray, fit_pos: np.ndarray,
            cal_pos: np.ndarray) -> Self:
        """``x``: (n, features) raw features for ALL rows (only rows <= each position are
        ever read). ``y_ret``: (n, horizons) forward returns; must be finite on
        ``fit_pos`` and ``cal_pos``."""
        cfg = self.cfg
        torch.manual_seed(self.seed)
        torch.set_num_threads(cfg.torch_threads)
        rng = np.random.default_rng(self.seed)
        self._mean = np.nanmean(x[fit_pos], axis=0)
        std = np.nanstd(x[fit_pos], axis=0)
        self._mean = np.nan_to_num(self._mean, nan=0.0)
        self._std = np.where(np.isfinite(std) & (std > 0), std, 1.0)
        self._ret_scale = y_ret[fit_pos].std(axis=0)
        z = self._scaled(x)
        target = torch.from_numpy((y_ret / self._ret_scale).astype(np.float32))

        self.net = _Net(x.shape[1], cfg, self.n_horizons, len(self.quantiles))
        optimiser = torch.optim.Adam(self.net.parameters(), lr=cfg.learning_rate)
        best_loss, best_state, bad = float("inf"), None, 0
        for epoch in range(cfg.max_epochs):
            self.net.train()
            order = rng.permutation(fit_pos)
            for start in range(0, len(order), cfg.batch_size):
                batch = order[start:start + cfg.batch_size]
                optimiser.zero_grad()
                q, logit = self.net(self._windows(z, batch))
                self._loss(q, logit, target[batch]).backward()
                nn.utils.clip_grad_norm_(self.net.parameters(), 1.0)
                optimiser.step()
            val = self._eval_loss(z, target, cal_pos)
            self.epochs_trained = epoch + 1
            if val < best_loss - 1e-5:
                best_loss, bad = val, 0
                best_state = {k: v.clone() for k, v in self.net.state_dict().items()}
            else:
                bad += 1
                if bad > cfg.patience:
                    break
        if best_state is not None:
            self.net.load_state_dict(best_state)

        # Calibration on the (purged) calibration rows: conformal offset per horizon for
        # the outer quantile pair, and the raw P(up) kept for Platt scaling.
        q_cal, p_cal = self._raw(z, cal_pos)
        y_cal = y_ret[cal_pos]
        alpha = 1 - (self.quantiles[-1] - self.quantiles[0])
        level = min(1.0, (1 - alpha) * (1 + 1 / len(cal_pos)))
        scores = np.maximum(q_cal[:, :, 0] - y_cal, y_cal - q_cal[:, :, -1])
        self._offsets = np.quantile(scores, level, axis=0)
        self._cal = (p_cal, (y_cal > 0).astype(float))
        return self

    def _eval_loss(self, z: np.ndarray, target: torch.Tensor, positions: np.ndarray) -> float:
        assert self.net is not None
        self.net.eval()
        total = 0.0
        with torch.no_grad():
            for start in range(0, len(positions), 2048):
                batch = positions[start:start + 2048]
                q, logit = self.net(self._windows(z, batch))
                total += float(self._loss(q, logit, target[batch])) * len(batch)
        return total / len(positions)

    def _raw(self, z: np.ndarray, positions: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        assert self.net is not None
        self.net.eval()
        qs, ps = [], []
        with torch.no_grad():
            for start in range(0, len(positions), 2048):
                q, logit = self.net(self._windows(z, positions[start:start + 2048]))
                qs.append(q.numpy())
                ps.append(torch.sigmoid(logit).numpy())
        return np.concatenate(qs) * self._ret_scale[None, :, None], np.concatenate(ps)

    # --- prediction -------------------------------------------------------------------
    def predict(self, x: np.ndarray, positions: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return (quantiles (m, horizons, n_quantiles), P(up) (m, horizons))."""
        assert self._cal is not None
        q, p = self._raw(self._scaled(x), positions)
        q[:, :, 0] -= self._offsets
        q[:, :, -1] += self._offsets
        q = np.sort(q, axis=2)
        p_cal, y_cal = self._cal
        p_up = np.column_stack([
            calibrate(p_cal[:, j], y_cal[:, j], p[:, j], "sigmoid") for j in range(p.shape[1])
        ])
        return q, p_up
