"""
risk_manager.py
===============
Institutional risk armor.

Stops sit beyond the absorption candle extreme plus an ATR buffer. Take profits
are not a fantasy ladder any more: they are capped by the daily volume-profile
value area. If the next VAH (long) or VAL (short) is not at least 1:5 away in R
terms, the trade is aborted before it can be published.

Contract sizes are broker conventions, not opinions:
    * FX majors      : 100,000 base units  => $10 per pip per standard lot.
    * JPY pairs      : pip = 0.01.
    * XAUUSD (gold)  : 100 oz              => $1 move = $100 per lot.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import pandas as pd

from config import RiskConfig, settings
from scanner import Setup, atr, volume_profile

log = logging.getLogger("heavy_tank.risk")

MIN_TARGET_RR = 5.0


@dataclass
class TakeProfit:
    rr: float
    price: float
    weight: float


@dataclass
class TradePlan:
    symbol: str
    direction: str
    entry: float
    stop_loss: float
    stop_distance: float
    take_profits: list[TakeProfit]
    lots: float
    risk_amount: float
    risk_pct: float
    runway_rr: float
    target_price: float = 0.0
    target_label: str = ""
    poc: float = 0.0
    vah: float = 0.0
    val: float = 0.0
    comment: str = ""

    @property
    def rr_to_first(self) -> float:
        return self.take_profits[0].rr if self.take_profits else 0.0


def _base(symbol: str) -> str:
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
    return 100_000.0


def _value_per_price_unit(symbol: str, price: float) -> float:
    s = _base(symbol)
    contract = _contract_size(symbol)
    if s.endswith("JPY") and not s.startswith("X"):
        return contract / max(price, 1e-9)
    return contract


def _pip(symbol: str) -> float:
    s = _base(symbol)
    if s.startswith("XAU") or s == "GC":
        return 0.1
    if s.endswith("JPY"):
        return 0.01
    return 0.0001


def _daily_frame(symbol: str) -> pd.DataFrame:
    from data_feed import get_ohlcv

    return get_ohlcv(symbol, "1d", 180)


def build_trade_plan(
    setup: Setup,
    df: pd.DataFrame,
    cfg: RiskConfig | None = None,
    balance: float | None = None,
    daily_df: pd.DataFrame | None = None,
) -> TradePlan | None:
    """
    Build an institutional plan:

        stop   = absorption extreme +/- ATR buffer
        target = daily VAH (long) or VAL (short)
        TPs    = 2R / 3R / 4R / 5R, each capped at the target
        abort  = target closer than 5R
    """
    cfg = cfg or settings.risk
    balance = balance or settings.account_balance

    atr_val = float(atr(df, cfg.atr_period).iloc[-1])
    if atr_val <= 0:
        return None

    long = setup.direction == "long"
    buffer = cfg.atr_sl_buffer * atr_val
    if long:
        stop = setup.absorption.extreme - buffer
        stop_distance = setup.entry - stop
    else:
        stop = setup.absorption.extreme + buffer
        stop_distance = stop - setup.entry
    if stop_distance <= 0:
        return None

    daily = daily_df if daily_df is not None else _daily_frame(setup.symbol)
    vp = volume_profile(daily) if daily is not None and not daily.empty else None
    if vp is None:
        log.info("%s: no daily volume profile - aborting", setup.symbol)
        return None

    target = vp.vah if long else vp.val
    target_label = "VAH" if long else "VAL"
    target_rr = (target - setup.entry) / stop_distance if long \
        else (setup.entry - target) / stop_distance
    if target_rr < MIN_TARGET_RR:
        log.info(
            "%s: daily %s only %.2fR away (minimum %.0fR) - aborting",
            setup.symbol, target_label, target_rr, MIN_TARGET_RR,
        )
        return None

    floor = float(cfg.min_target_rr)
    if target_rr < floor:
        log.info("%s: target %.2fR below %.1fR - aborting", setup.symbol, target_rr, floor)
        return None

    tps: list[TakeProfit] = []
    for rr, weight in zip(cfg.tp_ratios, cfg.tp_weights):
        raw = setup.entry + rr * stop_distance if long else setup.entry - rr * stop_distance
        price = min(raw, target) if long else max(raw, target)
        capped_rr = abs(price - setup.entry) / stop_distance
        tps.append(TakeProfit(rr=round(capped_rr, 2), price=price, weight=weight))

    if len(tps) < 4 or tps[-1].rr < MIN_TARGET_RR - 1e-6:
        log.info("%s: TP ladder does not reach 1:%.0f - aborting", setup.symbol, MIN_TARGET_RR)
        return None

    risk_amount = balance * cfg.max_risk_per_trade
    value_per_unit = _value_per_price_unit(setup.symbol, setup.entry)
    raw_lots = risk_amount / (stop_distance * value_per_unit) if stop_distance else 0.0
    lots = max(round(raw_lots, 2), 0.0)
    if lots <= 0:
        log.info("%s: sized to %.4f lots - below broker minimum, skipping", setup.symbol, raw_lots)
        return None

    risk_pct = (lots * stop_distance * value_per_unit) / balance * 100.0
    comment = (
        f"pip_size={_pip(setup.symbol):g}; daily POC={vp.poc:.5f} "
        f"VAH={vp.vah:.5f} VAL={vp.val:.5f}; "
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
        runway_rr=target_rr,
        target_price=target,
        target_label=target_label,
        poc=vp.poc,
        vah=vp.vah,
        val=vp.val,
        comment=comment,
    )


def validate_plan(plan: TradePlan, cfg: RiskConfig | None = None) -> bool:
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
    if plan.runway_rr < MIN_TARGET_RR:
        log.warning("%s rejected: VP target %.2fR below 1:%.0f", plan.symbol, plan.runway_rr, MIN_TARGET_RR)
        return False
    if plan.lots <= 0:
        return False
    return True
