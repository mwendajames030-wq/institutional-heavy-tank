"""
risk_manager.py
===============
Deterministic position sizing and trade construction.

Given a `scanner.Setup` and the current ATR, this module produces a complete
`TradePlan`: ATR-based stop beyond the sweep wick, runway to the next liquidity
pool, and a multi-tier take-profit ladder (1:2 / 1:5 / 1:10 / 1:20) with partial
sizes. No order is ever larger than `max_risk_per_trade` of equity.

Contract sizes are broker conventions, not opinions:
    * FX majors      : 100,000 base units  => $10 per pip per standard lot.
    * JPY pairs      : pip = 0.01.
    * XAUUSD (gold)  : 100 oz              => $1 move = $100 per lot.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field

import pandas as pd

from config import RiskConfig, settings
from scanner import Setup, atr, find_swings

log = logging.getLogger("heavy_tank.risk")

# Hard marketing/execution locks: TP3 must be at least 1:10 and TP4 at least
# 1:15 (1:20 on the default ladder). The ladder is fixed, so every published
# signal advertises the same heavy-hitter structure.
TP3_MIN_RR = 10.0
TP4_MIN_RR = 15.0


@dataclass
class TakeProfit:
    rr: float
    price: float
    weight: float          # fraction of the position closed here


@dataclass
class TradePlan:
    symbol: str
    direction: str
    entry: float
    stop_loss: float
    stop_distance: float          # in price units
    take_profits: list[TakeProfit]
    lots: float
    risk_amount: float
    risk_pct: float
    runway_rr: float              # nearest liquidity pool in R multiples
    comment: str = ""

    @property
    def rr_to_first(self) -> float:
        return self.take_profits[0].rr if self.take_profits else 0.0


def _base(symbol: str) -> str:
    """Normalise broker/yfinance tickers: EURUSD=X -> EURUSD, GC=F -> GC, BTC-USD -> BTC."""
    s = symbol.upper()
    for suffix in ("=X", "=F", "-USD"):
        if s.endswith(suffix):
            s = s[: -len(suffix)]
    return s


def _contract_size(symbol: str) -> float:
    s = _base(symbol)
    if s.startswith("XAU") or s == "GC":
        return 100.0
    if s.startswith("XAG") or s == "SI":
        return 5_000.0
    if s in {"BTC", "ETH"}:
        return 1.0
    if s in {"US500", "US30", "NAS100", "GER40", "UK100"}:
        return 1.0
    return 100_000.0  # standard FX lot


def _value_per_price_unit(symbol: str, price: float) -> float:
    """USD P&L for a 1.0 price-unit move on one lot."""
    s = _base(symbol)
    contract = _contract_size(symbol)
    if s.endswith("JPY") and not s.startswith("X"):
        # Quote is JPY; convert back to USD using the current rate.
        return contract / max(price, 1e-9)
    return contract


def _pip(symbol: str) -> float:
    s = _base(symbol)
    if s.startswith("XAU") or s == "GC":
        return 0.1
    if s.endswith("JPY"):
        return 0.01
    return 0.0001


def build_trade_plan(
    setup: Setup,
    df: pd.DataFrame,
    cfg: RiskConfig | None = None,
    balance: float | None = None,
) -> TradePlan | None:
    """
    Translate a confluence Setup into an executable, risk-bounded plan.

    Returns None if the geometry is invalid (SL on the wrong side, R:R too small,
    or sizing rounds to zero lots).
    """
    cfg = cfg or settings.risk
    balance = balance or settings.account_balance

    atr_val = float(atr(df, cfg.atr_period).iloc[-1])
    if atr_val <= 0:
        return None

    long = setup.direction == "long"
    buffer = cfg.atr_sl_buffer * atr_val

    # Stop sits *beyond* the sweep wick, so a routine re-test of the pool does
    # not stop us out. This is the whole point of trading the sweep.
    if long:
        stop = min(setup.sweep.extreme, setup.entry) - buffer
        stop_distance = setup.entry - stop
    else:
        stop = max(setup.sweep.extreme, setup.entry) + buffer
        stop_distance = stop - setup.entry

    if stop_distance <= 0:
        return None

    # Multi-tier ladder.
    tps: list[TakeProfit] = []
    for rr, weight in zip(cfg.tp_ratios, cfg.tp_weights):
        price = setup.entry + rr * stop_distance if long else setup.entry - rr * stop_distance
        tps.append(TakeProfit(rr=rr, price=price, weight=weight))

    if len(tps) < 4 or tps[2].rr < TP3_MIN_RR or tps[3].rr < TP4_MIN_RR:
        log.info(
            "%s: TP ladder does not lock 1:%.0f / 1:%.0f - aborting",
            setup.symbol, TP3_MIN_RR, TP4_MIN_RR,
        )
        return None

    # Structural room: distance to the *major* opposing liquidity pool in R
    # multiples. TP3 is locked at 1:10, so the market must actually contain a
    # pool at least 10R away or the trade is aborted.
    swings = find_swings(df, settings.scanner.swing_lookback)
    if long:
        pools = [s.price for s in swings if s.kind == "high" and s.price > setup.entry]
        fallback = float(df["high"].iloc[-50:].max())
    else:
        pools = [s.price for s in swings if s.kind == "low" and s.price < setup.entry]
        fallback = float(df["low"].iloc[-50:].min())

    distances = [abs(p - setup.entry) / stop_distance for p in pools]
    distances.append(abs(fallback - setup.entry) / stop_distance)
    runway_rr = max(distances) if distances else 0.0

    if runway_rr < TP3_MIN_RR:
        log.info(
            "%s: structural room %.2fR below TP3 lock %.0fR - aborting",
            setup.symbol, runway_rr, TP3_MIN_RR,
        )
        return None
    if runway_rr < cfg.min_rr:
        log.info("%s: runway %.2fR below minimum %.2fR - rejecting", setup.symbol, runway_rr, cfg.min_rr)
        return None

    # Position sizing.
    risk_amount = balance * cfg.max_risk_per_trade
    value_per_unit = _value_per_price_unit(setup.symbol, setup.entry)
    raw_lots = risk_amount / (stop_distance * value_per_unit) if stop_distance else 0.0
    # FX/stocks trade in 0.01 steps; metals/indices in 0.01 too at most brokers.
    lots = max(round(raw_lots, 2), 0.0)

    if lots <= 0:
        log.info("%s: sized to %.4f lots - below broker minimum, skipping", setup.symbol, raw_lots)
        return None

    risk_pct = (lots * stop_distance * value_per_unit) / balance * 100.0

    comment = (
        f"pip_size={_pip(setup.symbol):g}; "
        f"risk ${risk_amount:,.2f} ({cfg.max_risk_per_trade * 100:.2f}% cap)"
    )

    return TradePlan(
        symbol=setup.symbol,
        direction=setup.direction,
        entry=setup.entry,
        stop_loss=round(stop, 5),
        stop_distance=stop_distance,
        take_profits=tps,
        lots=lots,
        risk_amount=risk_amount,
        risk_pct=risk_pct,
        runway_rr=runway_rr,
        comment=comment,
    )


def validate_plan(plan: TradePlan, cfg: RiskConfig | None = None) -> bool:
    """Final gate before a signal is emitted."""
    cfg = cfg or settings.risk
    if plan.risk_pct > cfg.max_risk_per_trade * 100 * 1.01:
        log.warning("%s rejected: risk %.2f%% exceeds cap", plan.symbol, plan.risk_pct)
        return False
    if plan.rr_to_first < cfg.min_rr:
        log.warning("%s rejected: first TP %.2fR < %.2fR", plan.symbol, plan.rr_to_first, cfg.min_rr)
        return False
    if len(plan.take_profits) < 4:
        log.warning("%s rejected: incomplete TP ladder", plan.symbol)
        return False
    if plan.take_profits[2].rr < TP3_MIN_RR or plan.take_profits[3].rr < TP4_MIN_RR:
        log.warning("%s rejected: TP3/TP4 below 1:10 / 1:15 lock", plan.symbol)
        return False
    if plan.lots <= 0:
        return False
    return True
