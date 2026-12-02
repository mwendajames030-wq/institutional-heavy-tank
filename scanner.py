"""
scanner.py
==========
Smart-Money-Concepts (SMC) detection + volume profile + a confluence engine.

This is pure detection / structure analysis. It produces *candidate setups*, not
orders. Execution, sizing and the AI veto live downstream so each concern stays
testable in isolation.

Concepts implemented (all point-in-time, wick-vs-close aware to avoid the classic
"swing looked back into the future" bug):

    * Fractal swing highs / lows.
    * Break of Structure (BOS) and Change of Character / Market Structure Shift
      (CHoCH/MSS) confirmed on *close*, so a stop-run wick is never mistaken for
      a real break.
    * Fair Value Gaps (3-candle imbalance) with ATR-scaled significance.
    * Order blocks (last opposite candle before a displacement leg).
    * Liquidity sweeps (wick through a pool, close back inside).
    * Volume Profile: POC / VAH / VAL and premium-discount positioning.
    * A confluence engine: Sweep + MSS + value-area extreme => a Setup.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from config import ScannerConfig, settings

log = logging.getLogger("heavy_tank.scanner")


# --------------------------------------------------------------------------- #
#  Data containers
# --------------------------------------------------------------------------- #
@dataclass
class Swing:
    index: int
    price: float
    kind: str  # "high" | "low"


@dataclass
class Zone:
    kind: str        # "fvg" | "ob"
    direction: str   # "bullish" | "bearish"
    top: float
    bottom: float
    formed_at: int
    mitigated: bool = False


@dataclass
class StructureBreak:
    index: int
    direction: str   # "bullish" | "bearish"
    level: float
    is_choch: bool   # True = change of character (MSS), False = continuation BOS


@dataclass
class Sweep:
    index: int
    direction: str   # "bullish" = sell-side swept, "bearish" = buy-side swept
    level: float
    extreme: float   # the wick extreme that ran the pool


@dataclass
class VolumeProfile:
    poc: float
    vah: float
    val: float
    price: float

    @property
    def position(self) -> str:
        """Where current price sits relative to the value area."""
        if self.price > self.vah:
            return "premium"      # above value: expensive
        if self.price < self.val:
            return "discount"     # below value: cheap
        return "value"


@dataclass
class Setup:
    symbol: str
    direction: str            # "long" | "short"
    bias: str                 # "bullish" | "bearish"
    entry: float
    sweep: Sweep
    structure: StructureBreak
    vp: VolumeProfile
    zones: list[Zone] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    pattern: str = "Standard Sweep"   # or "JUDAS SWING"
    confidence: float = 0.0   # filled by the adaptive engine

    @property
    def confluence_count(self) -> int:
        """How many independent confluence factors agree (sweep + MSS = 2)."""
        count = 2  # a Setup always carries a sweep and a structure shift
        count += 1 if any(z.kind == "fvg" for z in self.zones) else 0
        count += 1 if any(z.kind == "ob" for z in self.zones) else 0
        count += 1 if self.vp.position in ("discount", "premium") else 0
        return count

    @property
    def prior_confidence(self) -> float:
        """Deterministic prior from the confluence count before ML adjustment."""
        return max(0.0, min(1.0, 0.45 + 0.15 * self.confluence_count))

    @property
    def score(self) -> int:
        """0-100 confluence score, explainable via `notes`."""
        s = 40                                  # base: sweep + MSS already agree
        s += 20 if self.vp.position in ("discount", "premium") else 5
        s += 10 if any(z.kind == "fvg" for z in self.zones) else 0
        s += 10 if any(z.kind == "ob" for z in self.zones) else 0
        s += 10 if self.structure.is_choch else 0
        return min(s, 100)


def setup_features(
    setup: Setup,
    flow=None,
    macro: dict[str, float] | None = None,
) -> dict:
    """Feature dict shared by the scanner gate and `update_outcome.py` training."""
    macro = macro or {}
    return {
        "score": setup.score / 100.0,
        "confluence": float(setup.confluence_count),
        "is_choch": float(setup.structure.is_choch),
        "vp_extreme": 1.0 if setup.vp.position in ("discount", "premium") else 0.0,
        "n_zones": float(len(setup.zones)),
        "has_fvg": float(any(z.kind == "fvg" for z in setup.zones)),
        "has_ob": float(any(z.kind == "ob" for z in setup.zones)),
        "cvd_slope": float(getattr(flow, "cvd_slope", 0.0) or 0.0),
        "flow_agrees": float(flow is not None and getattr(flow, "bias", "neutral") == setup.bias),
        "dxy_pct": float(macro.get("DXY_pct", 0.0)),
        "us10y_pct": float(macro.get("US10Y_pct", 0.0)),
        "direction_long": 1.0 if setup.direction == "long" else 0.0,
    }


# --------------------------------------------------------------------------- #
#  Primitive indicators
# --------------------------------------------------------------------------- #
def atr(df: pd.DataFrame, period: int = 14) -> pd.Series:
    """Average True Range (Wilder-style via rolling mean of true range)."""
    high, low, close = df["high"], df["low"], df["close"]
    prev_close = close.shift(1)
    tr = pd.concat(
        [(high - low), (high - prev_close).abs(), (low - prev_close).abs()],
        axis=1,
    ).max(axis=1)
    return tr.rolling(period, min_periods=1).mean()


# --------------------------------------------------------------------------- #
#  Swings
# --------------------------------------------------------------------------- #
def find_swings(df: pd.DataFrame, lookback: int = 5) -> list[Swing]:
    """Fractal swings: an extreme of `lookback` bars on each side."""
    highs = df["high"].to_numpy()
    lows = df["low"].to_numpy()
    n = len(df)
    swings: list[Swing] = []

    for i in range(lookback, n - lookback):
        window_h = highs[i - lookback : i + lookback + 1]
        window_l = lows[i - lookback : i + lookback + 1]
        if highs[i] == window_h.max() and np.count_nonzero(window_h == highs[i]) == 1:
            swings.append(Swing(i, float(highs[i]), "high"))
        if lows[i] == window_l.min() and np.count_nonzero(window_l == lows[i]) == 1:
            swings.append(Swing(i, float(lows[i]), "low"))
    return swings


# --------------------------------------------------------------------------- #
#  Market structure: BOS / CHoCH
# --------------------------------------------------------------------------- #
def detect_structure(df: pd.DataFrame, swings: list[Swing]) -> list[StructureBreak]:
    """
    Walk forward, track the most recent confirmed swing high/low and the prevailing
    trend. A *close* beyond the protected swing flips or continues the trend.
    """
    if not swings:
        return []

    closes = df["close"].to_numpy()
    breaks: list[StructureBreak] = []
    trend = "neutral"
    last_high: Swing | None = None
    last_low: Swing | None = None
    swing_iter = iter(swings)
    pending = next(swing_iter, None)

    for i in range(len(df)):
        # Register any swings confirmed at or before bar i.
        while pending is not None and pending.index <= i:
            if pending.kind == "high":
                last_high = pending
            else:
                last_low = pending
            pending = next(swing_iter, None)

        if last_high is not None and closes[i] > last_high.price:
            is_choch = trend in ("bearish",)
            breaks.append(StructureBreak(i, "bullish", last_high.price, is_choch))
            trend = "bullish"
            last_high = None  # consume the level; wait for the next swing

        if last_low is not None and closes[i] < last_low.price:
            is_choch = trend in ("bullish",)
            breaks.append(StructureBreak(i, "bearish", last_low.price, is_choch))
            trend = "bearish"
            last_low = None

    return breaks


# --------------------------------------------------------------------------- #
#  Fair Value Gaps / Order Blocks
# --------------------------------------------------------------------------- #
def detect_fvgs(df: pd.DataFrame, atr_series: pd.Series) -> list[Zone]:
    """3-candle imbalances larger than `fvg_min_atr` * ATR."""
    highs = df["high"].to_numpy()
    lows = df["low"].to_numpy()
    zones: list[Zone] = []
    min_gap = atr_series.to_numpy() * settings.scanner.fvg_min_atr

    for i in range(2, len(df)):
        # Bullish FVG: gap between candle i-2 high and candle i low.
        if lows[i] > highs[i - 2] and (lows[i] - highs[i - 2]) >= min_gap[i]:
            zones.append(Zone("fvg", "bullish", float(lows[i]), float(highs[i - 2]), i - 1))
        # Bearish FVG: gap between candle i-2 low and candle i high.
        if highs[i] < lows[i - 2] and (lows[i - 2] - highs[i]) >= min_gap[i]:
            zones.append(Zone("fvg", "bearish", float(lows[i - 2]), float(highs[i]), i - 1))

    # Mark mitigation: price traded back through the zone after formation.
    for z in zones:
        future = slice(z.formed_at + 1, len(df))
        if z.direction == "bullish":
            if np.any(lows[future] <= z.bottom):
                z.mitigated = True
        else:
            if np.any(highs[future] >= z.top):
                z.mitigated = True
    return zones


def detect_order_blocks(
    df: pd.DataFrame, breaks: list[StructureBreak], atr_series: pd.Series
) -> list[Zone]:
    """Last opposite candle before a displacement leg that produced a break."""
    opens = df["open"].to_numpy()
    closes = df["close"].to_numpy()
    highs = df["high"].to_numpy()
    lows = df["low"].to_numpy()
    atr_arr = atr_series.to_numpy()
    zones: list[Zone] = []

    for brk in breaks:
        i = brk.index
        if i < 3:
            continue
        displacement = abs(closes[i] - opens[i])
        if displacement < settings.scanner.ob_displacement_atr * atr_arr[i]:
            continue

        # Bearish break => find last bullish candle (the demand block that failed)
        # and vice versa. Search a bounded window back.
        for j in range(i - 1, max(i - 15, 0), -1):
            if brk.direction == "bullish" and closes[j] < opens[j]:
                zones.append(Zone("ob", "bullish", float(highs[j]), float(lows[j]), j))
                break
            if brk.direction == "bearish" and closes[j] > opens[j]:
                zones.append(Zone("ob", "bearish", float(highs[j]), float(lows[j]), j))
                break
    return zones


# --------------------------------------------------------------------------- #
#  Liquidity sweeps
# --------------------------------------------------------------------------- #
def detect_sweeps(df: pd.DataFrame, swings: list[Swing]) -> list[Sweep]:
    """
    A sweep is a wick through a prior swing that closes back on the original side.
    Sell-side sweep (bullish bias): low pierces a swing low, close reclaims it.
    Buy-side sweep (bearish bias): high pierces a swing high, close rejects it.
    """
    highs = df["high"].to_numpy()
    lows = df["low"].to_numpy()
    closes = df["close"].to_numpy()
    n = len(df)
    lookback = settings.scanner.sweep_lookback
    sweeps: list[Sweep] = []

    swing_lows = [s for s in swings if s.kind == "low"]
    swing_highs = [s for s in swings if s.kind == "high"]

    for i in range(n):
        for s in swing_lows:
            if not (0 < i - s.index <= lookback):
                continue
            if lows[i] < s.price and closes[i] > s.price:
                sweeps.append(Sweep(i, "bullish", s.price, float(lows[i])))
                break
        for s in swing_highs:
            if not (0 < i - s.index <= lookback):
                continue
            if highs[i] > s.price and closes[i] < s.price:
                sweeps.append(Sweep(i, "bearish", s.price, float(highs[i])))
                break
    return sweeps


# --------------------------------------------------------------------------- #
#  Volume Profile
# --------------------------------------------------------------------------- #
def volume_profile(df: pd.DataFrame, bins: int | None = None) -> VolumeProfile | None:
    """POC / VAH / VAL with a 70% value area around the point of control."""
    if df.empty:
        return None
    bins = bins or settings.scanner.vp_bins
    price = float(df["close"].iloc[-1])
    lo, hi = float(df["low"].min()), float(df["high"].max())
    if hi <= lo:
        return None

    edges = np.linspace(lo, hi, bins + 1)
    centers = (edges[:-1] + edges[1:]) / 2
    hist = np.zeros(bins)

    highs = df["high"].to_numpy()
    lows = df["low"].to_numpy()
    vols = df["volume"].to_numpy()
    for h, l, v in zip(highs, lows, vols):
        if v <= 0:
            continue
        a = np.searchsorted(edges, l, side="right") - 1
        b = np.searchsorted(edges, h, side="left")
        a, b = max(a, 0), min(b, bins - 1)
        if b >= a:
            hist[a : b + 1] += v / max(b - a + 1, 1)

    poc_idx = int(np.argmax(hist))
    total = hist.sum()
    if total <= 0:
        return VolumeProfile(price, price, price, price)

    # Grow the value area outward from POC until it holds ~70% of volume.
    lo_i = hi_i = poc_idx
    acc = hist[poc_idx]
    while acc < 0.70 * total and (lo_i > 0 or hi_i < bins - 1):
        left = hist[lo_i - 1] if lo_i > 0 else -1.0
        right = hist[hi_i + 1] if hi_i < bins - 1 else -1.0
        if left >= right and lo_i > 0:
            lo_i -= 1
            acc += hist[lo_i]
        elif hi_i < bins - 1:
            hi_i += 1
            acc += hist[hi_i]
        else:
            break

    return VolumeProfile(
        poc=float(centers[poc_idx]),
        vah=float(centers[hi_i]),
        val=float(centers[lo_i]),
        price=price,
    )


# --------------------------------------------------------------------------- #
#  Confluence engine
# --------------------------------------------------------------------------- #
def _synthetic_sweep(df: pd.DataFrame, brk: StructureBreak) -> Sweep:
    """Represent a structure-only setup when no clean sweep preceded the break."""
    lo = max(brk.index - 10, 0)
    if brk.direction == "bullish":
        extreme = float(df["low"].iloc[lo : brk.index + 1].min())
    else:
        extreme = float(df["high"].iloc[lo : brk.index + 1].max())
    return Sweep(brk.index, brk.direction, brk.level, extreme)


def _candidates(
    df: pd.DataFrame,
    breaks: list[StructureBreak],
    sweeps: list[Sweep],
) -> list[tuple[Sweep, StructureBreak, bool]]:
    """
    Build recent (sweep, structure) candidates. Returns tuples of
    (sweep, break, synthetic_sweep). Prefers sweep-confirmed setups; falls back
    to structure-only candidates so the relaxed test pipeline can fire.
    """
    n = len(df)
    cutoff = n - 40
    out: list[tuple[Sweep, StructureBreak, bool]] = []

    # Preferred: a sweep with a confirming MSS within 20 bars.
    for sweep in reversed(sweeps):
        if sweep.index < cutoff:
            break
        confs = [
            b for b in breaks
            if b.direction == sweep.direction
            and 0 <= b.index - sweep.index <= 20
            and b.index >= cutoff
        ]
        if confs:
            out.append((sweep, confs[-1], False))

    # Fallback: a recent break with no matching sweep -> synthetic sweep.
    recent_breaks = [b for b in breaks if b.index >= n - 25]
    if recent_breaks:
        b = recent_breaks[-1]
        has_sweep = any(
            s.direction == b.direction and b.index - 40 <= s.index <= b.index
            for s in sweeps
        )
        if not has_sweep:
            out.append((_synthetic_sweep(df, b), b, True))

    return out


def _utc_naive_index(df: pd.DataFrame) -> pd.DatetimeIndex:
    """Return a timezone-naive UTC DatetimeIndex regardless of feed tz."""
    idx = df.index
    if isinstance(idx, pd.DatetimeIndex):
        return idx.tz_convert("UTC").tz_localize(None) if idx.tz is not None else idx
    return pd.to_datetime(idx, utc=True).tz_convert(None)


def detect_judas(df: pd.DataFrame, sweep: Sweep, bias: str) -> bool:
    """
    Judas Swing: London sweeps the Asian session high/low and reverses.

    The setup's sweep bar must print inside 07:00-10:00 UTC, pierce the
    00:00-04:00 UTC Asian extreme, and close back inside it. Bearish sweeps
    need the Asian high; bullish sweeps need the Asian low.
    """
    try:
        idx = _utc_naive_index(df)
        ts = idx[sweep.index]
    except (IndexError, TypeError, ValueError):
        return False

    if not (7 <= ts.hour < 10):
        return False

    same_day = idx.date == ts.date()
    asian = same_day & (idx.hour >= 0) & (idx.hour < 4)
    if not asian.any():
        return False

    asian_high = float(df.loc[asian, "high"].max())
    asian_low = float(df.loc[asian, "low"].min())
    bar = df.iloc[sweep.index]
    high = float(bar["high"])
    low = float(bar["low"])
    close = float(bar["close"])

    if bias == "bearish":
        return high > asian_high and close < asian_high
    return low < asian_low and close > asian_low


def scan_symbol(symbol: str, df: pd.DataFrame, engine=None) -> Setup | None:
    """
    Full detection pass for one instrument.

    Relaxed for the initial pipeline test: a setup needs at least
    `min_confluence` factors and must clear the adaptive confidence gate
    (`min_confidence`, default 0.55) when an `AdaptiveEngine` is supplied.
    """
    if df is None or len(df) < 50:
        return None

    cfg: ScannerConfig = settings.scanner
    atr_series = atr(df, settings.risk.atr_period)
    swings = find_swings(df, cfg.swing_lookback)
    if not swings:
        return None

    breaks = detect_structure(df, swings)
    if not breaks:
        return None
    fvgs = detect_fvgs(df, atr_series)
    obs = detect_order_blocks(df, breaks, atr_series)
    sweeps = detect_sweeps(df, swings)
    vp = volume_profile(df)
    if vp is None:
        return None

    candidates = _candidates(df, breaks, sweeps)
    if not candidates:
        return None

    # Freshest candidate wins.
    last_sweep, last_break, synthetic = max(candidates, key=lambda c: c[1].index)

    bias = last_sweep.direction  # "bullish" | "bearish"
    direction = "long" if bias == "bullish" else "short"

    # Value-area positioning is now a scoring factor, not a hard reject.
    region_lo, region_hi = sorted((vp.val, vp.vah))
    relevant_zones = [
        z for z in (*fvgs, *obs)
        if not z.mitigated
        and z.direction == bias
        and z.top >= region_lo
        and z.bottom <= region_hi
    ]

    notes = [
        ("Structure-only break at " if synthetic else
         f"{'Sell' if bias == 'bullish' else 'Buy'}-side liquidity swept at ")
        + f"{last_sweep.level:.5f}",
        f"{'CHoCH' if last_break.is_choch else 'BOS'} {bias} at {last_break.level:.5f}",
        f"Price in {vp.position} zone (POC {vp.poc:.5f})",
    ]
    if relevant_zones:
        notes.append(f"{sum(z.kind == 'fvg' for z in relevant_zones)} FVG / "
                     f"{sum(z.kind == 'ob' for z in relevant_zones)} OB in confluence")

    setup = Setup(
        symbol=symbol,
        direction=direction,
        bias=bias,
        entry=float(df["close"].iloc[-1]),
        sweep=last_sweep,
        structure=last_break,
        vp=vp,
        zones=relevant_zones,
        notes=notes,
    )

    # Judas Swing tag: London raid on the Asian range that reverses.
    if detect_judas(df, last_sweep, bias):
        setup.pattern = "JUDAS SWING"
        setup.notes[0] = (
            f"JUDAS SWING - London swept Asian "
            f"{'high' if bias == 'bearish' else 'low'} at {last_sweep.level:.5f}"
        )

    # Relaxed confluence threshold (default 2).
    if setup.confluence_count < cfg.min_confluence:
        return None

    # Adaptive confidence gate.
    if engine is not None:
        setup.confidence = engine.confidence(setup_features(setup), setup.prior_confidence)
        if setup.confidence < cfg.min_confidence:
            log.info("%s: confidence %.2f below %.2f - aborting",
                     symbol, setup.confidence, cfg.min_confidence)
            return None
    else:
        setup.confidence = setup.prior_confidence

    return setup


if __name__ == "__main__":  # pragma: no cover - manual smoke test
    from data_feed import get_ohlcv

    for sym in settings.symbols:
        frame = get_ohlcv(sym)
        setup = scan_symbol(sym, frame)
        print(f"{sym}: {'no setup' if setup is None else f'{setup.direction} score={setup.score} {setup.notes}'}")
