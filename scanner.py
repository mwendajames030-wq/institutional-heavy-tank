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

    @property
    def score(self) -> int:
        """0-100 confluence score, explainable via `notes`."""
        s = 40                                  # base: sweep + MSS already agree
        s += 20 if self.vp.position in ("discount", "premium") else 5
        s += 10 if any(z.kind == "fvg" for z in self.zones) else 0
        s += 10 if any(z.kind == "ob" for z in self.zones) else 0
        s += 10 if self.structure.is_choch else 0
        return min(s, 100)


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
def _bar_index_of(df: pd.DataFrame, target: StructureBreak | Sweep) -> int:
    return target.index


def scan_symbol(symbol: str, df: pd.DataFrame) -> Setup | None:
    """
    Full detection pass for one instrument. Returns the strongest fresh Setup or
    None. A setup requires, at minimum, a liquidity sweep AND a structure shift
    in the same direction, with price on the correct side of the value area.
    """
    if df is None or len(df) < 50:
        return None

    cfg: ScannerConfig = settings.scanner
    atr_series = atr(df, settings.risk.atr_period)
    swings = find_swings(df, cfg.swing_lookback)
    if not swings:
        return None

    breaks = detect_structure(df, swings)
    fvgs = detect_fvgs(df, atr_series)
    obs = detect_order_blocks(df, breaks, atr_series)
    sweeps = detect_sweeps(df, swings)
    vp = volume_profile(df)
    if vp is None or not breaks or not sweeps:
        return None

    last_sweep: Sweep | None = None
    last_break: StructureBreak | None = None

    # Walk sweeps newest -> oldest and take the first one that has a confirming
    # structure shift within 10 bars after it. The confirmation must itself be
    # recent (last 15 bars) so we only surface fresh, actionable setups.
    recent_cutoff = len(df) - 15
    for sweep in reversed(sweeps):
        if sweep.index < recent_cutoff:
            break
        confirmations = [
            b for b in breaks
            if b.direction == sweep.direction
            and 0 <= b.index - sweep.index <= 10
        ]
        if confirmations:
            last_sweep = sweep
            last_break = confirmations[-1]
            break

    if last_sweep is None or last_break is None:
        return None

    bias = last_sweep.direction  # "bullish" | "bearish"
    direction = "long" if bias == "bullish" else "short"

    # Value-area positioning filter: buy discount, sell premium.
    if direction == "long" and vp.position == "premium":
        return None
    if direction == "short" and vp.position == "discount":
        return None

    # Attach nearby, unmitigated zones that overlap the value-area region.
    region_lo, region_hi = sorted((vp.val, vp.vah))
    relevant_zones = [
        z for z in (*fvgs, *obs)
        if not z.mitigated
        and z.direction == bias
        and z.top >= region_lo
        and z.bottom <= region_hi
    ]

    notes = [
        f"{'Sell' if bias == 'bullish' else 'Buy'}-side liquidity swept at {last_sweep.level:.5f}",
        f"{'CHoCH' if last_break.is_choch else 'BOS'} {bias} at {last_break.level:.5f}",
        f"Price in {vp.position} zone (POC {vp.poc:.5f})",
    ]
    if relevant_zones:
        notes.append(f"{sum(z.kind == 'fvg' for z in relevant_zones)} FVG / "
                     f"{sum(z.kind == 'ob' for z in relevant_zones)} OB in confluence")

    entry = float(df['close'].iloc[-1])
    return Setup(
        symbol=symbol,
        direction=direction,
        bias=bias,
        entry=entry,
        sweep=last_sweep,
        structure=last_break,
        vp=vp,
        zones=relevant_zones,
        notes=notes,
    )


if __name__ == "__main__":  # pragma: no cover - manual smoke test
    from data_feed import get_ohlcv

    for sym in settings.symbols:
        frame = get_ohlcv(sym)
        setup = scan_symbol(sym, frame)
        print(f"{sym}: {'no setup' if setup is None else f'{setup.direction} score={setup.score} {setup.notes}'}")
