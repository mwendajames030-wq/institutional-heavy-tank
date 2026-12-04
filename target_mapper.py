"""
target_mapper.py
================
Liquidity-pool target mapping.

No forced R ladder. Every take-profit is a real level where resting liquidity
is likely to sit:

    ERL  previous day high/low, previous week high/low, session highs/lows
    IRL  recent unmitigated swing highs/lows, order blocks, fair value gaps

Targets are sorted by distance from entry in the trade direction. TP1 is the
nearest pool that pays more than the stop distance. If a large run is ahead,
the mapper returns a single final pool so the trade can be trailed instead of
being sliced into a forced four-step ladder.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass

import numpy as np
import pandas as pd

from config import settings
from scanner import (
    detect_fvgs,
    detect_order_blocks,
    detect_structure,
    find_swings,
)

log = logging.getLogger("heavy_tank.targets")

MAX_LIQUIDITY_TPS = 3
MASSIVE_RUN_MULTIPLE = 3.0


@dataclass(frozen=True)
class LiquidityTarget:
    price: float
    label: str
    kind: str
    distance: float
    rr: float


def _valid(price: float) -> bool:
    return math.isfinite(price) and price > 0


def _target_price(entry: float, price: float, long: bool) -> float | None:
    """Return the target price only if it sits beyond entry in trade direction."""
    if not _valid(price):
        return None
    if long and price > entry:
        return float(price)
    if not long and price < entry:
        return float(price)
    return None


def _last_swing(swings, kind: str):
    picked = [s for s in swings if s.kind == kind]
    return picked[-1] if picked else None


def map_liquidity_targets(
    setup,
    df: pd.DataFrame,
    *,
    daily_df: pd.DataFrame | None = None,
    entry: float | None = None,
    stop_distance: float = 0.0,
    atr_series: pd.Series | None = None,
) -> list[LiquidityTarget]:
    """Map external and internal liquidity pools sorted by distance."""
    entry = float(entry if entry is not None else setup.entry)
    long = setup.direction == "long"
    ctx = getattr(setup, "daily", None)

    if atr_series is None:
        from scanner import atr

        atr_series = atr(df, settings.risk.atr_period)
    atr_val = float(atr_series.iloc[-1]) if len(atr_series) else 0.0

    raw: list[tuple[float, str, str]] = []

    # ---- External Range Liquidity ------------------------------------- #
    if ctx is not None:
        for price, label in (
            (ctx.pdh, "Previous Day High"),
            (ctx.pdl, "Previous Day Low"),
            (ctx.pwh, "Previous Week High"),
            (ctx.pwl, "Previous Week Low"),
            (ctx.asia_high, "Asian Session High"),
            (ctx.asia_low, "Asian Session Low"),
            (ctx.london_high, "London Session High"),
            (ctx.london_low, "London Session Low"),
            (ctx.ny_high, "NY Session High"),
            (ctx.ny_low, "NY Session Low"),
        ):
            if _valid(float(price or 0.0)):
                raw.append((float(price), label, "external"))

    if daily_df is not None and not daily_df.empty:
        daily = daily_df.copy()
        if len(daily) >= 2:
            prev = daily.iloc[-2]
            raw.append((float(prev["high"]), "Previous Day High", "external"))
            raw.append((float(prev["low"]), "Previous Day Low", "external"))
        if ctx is None:
            raw.append((float(daily["high"].max()), "Daily Range High", "external"))
            raw.append((float(daily["low"].min()), "Daily Range Low", "external"))
        daily_swings = find_swings(daily, settings.risk.structure_lookback)
        swing = _last_swing(daily_swings, "high" if long else "low")
        if swing is not None:
            daily_highs = daily["high"].to_numpy()
            daily_lows = daily["low"].to_numpy()
            future_high = daily_highs[swing.index + 1 :]
            future_low = daily_lows[swing.index + 1 :]
            mitigated = (
                len(future_high)
                and float(future_high.max()) > float(swing.price)
                if long
                else len(future_low)
                and float(future_low.min()) < float(swing.price)
            )
            if not mitigated:
                raw.append(
                    (
                        float(swing.price),
                        "Daily Swing High" if long else "Daily Swing Low",
                        "external",
                    )
                )

    # ---- Internal Range Liquidity ------------------------------------- #
    highs = df["high"].to_numpy()
    lows = df["low"].to_numpy()
    swings = find_swings(df, settings.scanner.swing_lookback)
    for swing in swings:
        future_high = highs[swing.index + 1 :]
        future_low = lows[swing.index + 1 :]
        if long and swing.kind == "high":
            if len(future_high) and float(future_high.max()) > float(swing.price):
                continue
            raw.append((float(swing.price), "Swing High", "internal"))
        elif not long and swing.kind == "low":
            if len(future_low) and float(future_low.min()) < float(swing.price):
                continue
            raw.append((float(swing.price), "Swing Low", "internal"))

    breaks = detect_structure(df, swings) if swings else []
    for zone in detect_fvgs(df, atr_series):
        if zone.mitigated:
            continue
        if long:
            price = zone.bottom if zone.bottom > entry else zone.top
        else:
            price = zone.top if zone.top < entry else zone.bottom
        raw.append((float(price), "Fair Value Gap", "internal"))

    for zone in detect_order_blocks(df, breaks, atr_series):
        if zone.mitigated:
            continue
        if long and zone.direction != "bearish":
            continue
        if not long and zone.direction != "bullish":
            continue
        if long:
            price = zone.bottom if zone.bottom > entry else zone.top
        else:
            price = zone.top if zone.top < entry else zone.bottom
        raw.append((float(price), "Order Block", "internal"))

    # ---- Filter, de-duplicate, sort ----------------------------------- #
    tolerance = max(entry * 0.00002, atr_val * 0.02, 1e-9)
    seen: list[float] = []
    targets: list[LiquidityTarget] = []
    for price, label, kind in raw:
        target = _target_price(entry, price, long)
        if target is None:
            continue
        distance = (target - entry) if long else (entry - target)
        if distance <= stop_distance + 1e-12:
            continue
        if any(abs(target - prior) <= tolerance for prior in seen):
            continue
        seen.append(target)
        rr = distance / stop_distance if stop_distance > 0 else 0.0
        targets.append(LiquidityTarget(target, label, kind, distance, rr))

    targets.sort(key=lambda item: item.distance)
    log.info(
        "%s: LIQUIDITY SCAN | ERL+IRL pools beyond %.5f | kept=%d",
        setup.symbol,
        stop_distance,
        len(targets),
    )
    if targets:
        log.info(
            "%s: LIQUIDITY POOLS | %s",
            setup.symbol,
            " | ".join(
                f"{item.label} {item.price:.5f} ({item.rr:.2f}R)"
                for item in targets[:8]
            ),
        )
    return targets


def select_liquidity_targets(
    targets: list[LiquidityTarget],
    max_targets: int = MAX_LIQUIDITY_TPS,
    massive_multiple: float = MASSIVE_RUN_MULTIPLE,
) -> list[LiquidityTarget]:
    """Choose 1-3 pools. A large run gets one final pool for swing trailing."""
    if not targets:
        return []
    if (
        len(targets) >= 4
        and targets[0].distance > 0
        and targets[-1].distance >= targets[0].distance * massive_multiple
    ):
        return [targets[-1]]
    return targets[:max_targets]
