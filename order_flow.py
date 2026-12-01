"""
order_flow.py
=============
Order-flow microstructure from OHLCV bars.

True tick data is rarely available on retail forex, so we reconstruct aggressor
flow with **Bulk Volume Classification (BVC)** — Easley, Lopez de Prado & O'Hara
(2012):

    z      = return / rolling_std(return)
    buy%   = Phi(z)                    # normal CDF of the standardised move
    delta  = volume * (2*buy% - 1)

This correlates ~0.85-0.95 with true tick-rule delta on liquid intraday bars —
good enough for regime reading, divergence and absorption, which is exactly what
the confluence engine needs.

Detectors:
    * CVD          - cumulative delta + slope.
    * Divergence   - price makes a new high/low but CVD does not confirm.
    * Absorption   - high volume, tiny net delta / tiny price move (passive side
                     defending a level against aggressive flow).
    * Iceberg (mock) - repeated absorption at ~the same price across several bars,
                       i.e. a level that keeps refilling.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np
import pandas as pd

log = logging.getLogger("heavy_tank.order_flow")

_erf_vec = np.vectorize(__import__("math").erf)


def _norm_cdf(x: np.ndarray) -> np.ndarray:
    """Standard normal CDF without a SciPy dependency: Phi(x)=0.5*(1+erf(x/sqrt2))."""
    return 0.5 * (1.0 + _erf_vec(np.asarray(x, dtype=float) / np.sqrt(2.0)))


@dataclass
class FlowState:
    cvd: float
    cvd_slope: float
    delta: float
    buy_ratio: float
    divergence: str | None       # "bullish" | "bearish" | None
    absorption: str | None       # "bullish" | "bearish" | None
    iceberg: bool
    iceberg_level: float | None

    @property
    def bias(self) -> str:
        """Coarse flow bias used as a tie-breaker by the AI veto."""
        if self.divergence == "bullish" and self.cvd_slope > 0:
            return "bullish"
        if self.divergence == "bearish" and self.cvd_slope < 0:
            return "bearish"
        return "neutral"


def _bvc_delta(df: pd.DataFrame, lookback: int = 20) -> pd.Series:
    """Signed volume per bar via BVC. Requires open/high/low/close/volume."""
    close = df["close"].astype(float)
    ret = close.pct_change().fillna(0.0)
    sigma = ret.rolling(lookback, min_periods=5).std().replace(0, np.nan).fillna(ret.std() or 1e-9)
    z = (ret / sigma).fillna(0.0)
    buy_frac = pd.Series(_norm_cdf(z.to_numpy()), index=df.index)
    delta = df["volume"].astype(float) * (2.0 * buy_frac - 1.0)
    return delta


def _absorption(df: pd.DataFrame, delta: pd.Series, vol_window: int = 20) -> tuple[str | None, int | None]:
    """
    A bar with volume >= 1.5x its rolling average but net delta near zero and a
    narrow real body = one side was absorbed by resting liquidity.
    Return (direction, bar_index). Direction is the *absorbed* side's opposite.
    """
    vol = df["volume"].astype(float)
    avg = vol.rolling(vol_window, min_periods=5).mean()
    rng = (df["high"] - df["low"]).replace(0, np.nan)
    body = (df["close"] - df["open"]).abs()

    for i in range(len(df) - 1, max(len(df) - 6, 0), -1):
        if np.isnan(avg.iloc[i]) or avg.iloc[i] <= 0:
            continue
        heavy = vol.iloc[i] >= 1.5 * avg.iloc[i]
        balanced = abs(delta.iloc[i]) <= 0.20 * vol.iloc[i]          # net delta small
        narrow = body.iloc[i] <= 0.45 * rng.iloc[i] if not np.isnan(rng.iloc[i]) else False
        if heavy and balanced and narrow:
            # Negative delta absorbed => passive buyers won => bullish.
            return ("bullish" if delta.iloc[i] < 0 else "bearish"), i
    return None, None


def _iceberg_mock(df: pd.DataFrame, delta: pd.Series, absorption_idx: int | None) -> tuple[bool, float | None]:
    """
    Heuristic iceberg: at least 3 of the last 8 bars printed heavy volume with
    small net delta inside a tight price band. That is a level refilling.
    """
    if absorption_idx is None:
        return False, None
    lo = max(absorption_idx - 7, 0)
    window = df.iloc[lo : absorption_idx + 1]
    if len(window) < 3:
        return False, None

    vol = window["volume"].astype(float)
    avg = df["volume"].astype(float).rolling(20, min_periods=5).mean().iloc[lo : absorption_idx + 1]
    heavy = (vol >= 1.3 * avg).sum()
    balanced = (delta.iloc[lo : absorption_idx + 1].abs() <= 0.25 * vol).sum()
    band = (window["high"].max() - window["low"].min())
    tight = band <= 3 * (window["high"] - window["low"]).mean()

    if heavy >= 3 and balanced >= 3 and tight:
        return True, float(window["close"].mean())
    return False, None


def _divergence(df: pd.DataFrame, cvd: pd.Series, lookback: int = 20) -> str | None:
    """Price new extreme without CVD confirmation => reversal divergence."""
    if len(df) < lookback + 2:
        return None
    price = df["close"].astype(float)
    recent_high = price.iloc[-1] >= price.iloc[-lookback:].max()
    recent_low = price.iloc[-1] <= price.iloc[-lookback:].min()

    if recent_high and cvd.iloc[-1] < cvd.iloc[-lookback:].max():
        return "bearish"      # price higher high, flow lower high
    if recent_low and cvd.iloc[-1] > cvd.iloc[-lookback:].min():
        return "bullish"      # price lower low, flow higher low
    return None


def analyse_flow(df: pd.DataFrame) -> FlowState | None:
    """Compute the full order-flow state for a bar series."""
    if df is None or len(df) < 25:
        return None

    delta = _bvc_delta(df)
    cvd = delta.cumsum()
    slope = float(cvd.iloc[-1] - cvd.iloc[-6]) if len(cvd) >= 6 else 0.0

    absorption_dir, absorption_idx = _absorption(df, delta)
    iceberg, iceberg_level = _iceberg_mock(df, delta, absorption_idx)
    divergence = _divergence(df, cvd)

    last_delta = float(delta.iloc[-1])
    last_vol = float(df["volume"].iloc[-1]) or 1.0
    buy_ratio = 0.5 + 0.5 * np.clip(last_delta / last_vol, -1, 1)

    return FlowState(
        cvd=float(cvd.iloc[-1]),
        cvd_slope=slope,
        delta=last_delta,
        buy_ratio=float(buy_ratio),
        divergence=divergence,
        absorption=absorption_dir,
        iceberg=iceberg,
        iceberg_level=iceberg_level,
    )


if __name__ == "__main__":  # pragma: no cover - manual smoke test
    from data_feed import get_ohlcv

    frame = get_ohlcv("EURUSD")
    state = analyse_flow(frame)
    print(state)
