"""
risk_manager.py
===============
Institutional risk armor.

Stops are structural, not fixed-pip. The engine anchors the stop beyond the
recent M15 order block or the liquidity sweep extreme, then adds a 1.5x ATR(14)
buffer. A close back through the structural anchor invalidates the pending trade
before the buffered stop is reached.

Sizing is a bootstrap-then-Kelly model:

    resolved_trades_count < 20   -> risk = 1% baseline
    resolved_trades_count >= 20  -> f* = (b * p - q) / b
                                    quarter = 0.25 * f*
                                    risk = min(1%, quarter)
    20..49 and quarter <= 0.1%   -> risk = 0.25% floor
    resolved_trades_count >= 50  -> no floor; a non-positive edge sizes to zero

ATR volatility targeting resumes only once Kelly is fully in control. The
bootstrap and edge-window floor are fixed policy risk.

Targets are liquidity-mapped, not fixed-R. The engine scans external range
liquidity (PDH/PDL, PWH/PWL, session highs/lows) and internal range liquidity
(recent swing points, order blocks, fair value gaps), then assigns TP1..TP3 to
the nearest pools in trade direction. TP1 must clear the structural stop by at
least 1:1; if the nearest pool is inside 1:1, the next pool is considered.

The only hard reward rule is TP1 distance >= stop distance. If no pool qualifies,
the trade aborts with an insufficient-liquidity rejection.

Contract sizes are broker conventions, not opinions:
    * FX majors      : 100,000 base units  => $10 per pip per standard lot.
    * JPY pairs      : pip = 0.01.
    * XAUUSD (gold)  : 100 oz              => $1 move = $100 per lot.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass

import pandas as pd

from config import RiskConfig, settings
from scanner import Setup, atr, volume_profile
from target_mapper import select_liquidity_targets, map_liquidity_targets

log = logging.getLogger("heavy_tank.risk")

# Partial-exit weights, not earned-R multiples. The R values themselves come
# from the liquidity map. One target keeps the full position open for trailing.
LIQUIDITY_TP_WEIGHTS = {
    1: (1.0,),
    2: (0.50, 0.50),
    3: (0.50, 0.30, 0.20),
    4: (0.50, 0.25, 0.15, 0.10),
}


@dataclass
class TakeProfit:
    rr: float
    price: float
    weight: float
    pips: float = 0.0
    label: str = ""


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
    target_pips: float = 0.0
    target_source: str = ""
    adr: float = 0.0
    adr_pips: float = 0.0
    pip_size: float = 0.0
    poc: float = 0.0
    vah: float = 0.0
    val: float = 0.0
    daily_bias: str = "neutral"
    daily_line: str = ""
    comment: str = ""

    # --- structural stop metadata --- #
    stop_anchor: float = 0.0
    stop_anchor_kind: str = "absorption"
    invalidation_level: float = 0.0

    # --- Quarter Kelly / volatility targeting metadata --- #
    kelly_p: float = 0.0
    kelly_f: float = 0.0
    kelly_quarter: float = 0.0
    risk_fraction: float = 0.0
    risk_mode: str = ""
    resolved_trades_count: int = 0
    atr_now: float = 0.0
    atr_avg: float = 0.0
    vol_ratio: float = 1.0
    vol_mult: float = 1.0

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
    """Broker pip convention for the instrument.

    FX majors use 0.0001; JPY crosses 0.01; gold 0.1; silver 0.01. Crypto and
    index CFDs do not have a universal pip, so one price point is treated as a
    pip. That keeps price distances meaningful without pretending BTC has a
    fractional-pip convention.
    """
    s = _base(symbol)
    if s.startswith("XAU") or s == "GC":
        return 0.1
    if s.startswith("XAG") or s == "SI":
        return 0.01
    if s in {"BTC", "ETH"}:
        return 1.0
    if s in {"US500", "US30", "NAS100", "GER40", "UK100"}:
        return 1.0
    if s.endswith("JPY"):
        return 0.01
    return 0.0001


def pip_size(symbol: str) -> float:
    """Public pip-size helper used by the notifier and status views."""
    return _pip(symbol)


def pips_between(symbol: str, start: float, end: float) -> float:
    """Absolute distance between two prices, expressed in broker pips."""
    return abs(float(end) - float(start)) / max(_pip(symbol), 1e-12)


def _daily_frame(symbol: str) -> pd.DataFrame:
    from data_feed import get_ohlcv

    return get_ohlcv(symbol, "1d", 180)


def _daily_adr(daily: pd.DataFrame, period: int) -> float:
    """Average daily true range, with a high-low fallback for thin feeds."""
    if daily is None or daily.empty:
        return 0.0
    value = float(atr(daily, period).iloc[-1])
    if not math.isfinite(value) or value <= 0:
        value = float((daily["high"] - daily["low"]).tail(period).mean())
    return value if math.isfinite(value) and value > 0 else 0.0


def tp_weights_for_count(count: int) -> list[float]:
    """Return normalized partial-exit weights for 1-4 mapped liquidity targets."""
    if count <= 0:
        return []
    raw = list(LIQUIDITY_TP_WEIGHTS.get(count, LIQUIDITY_TP_WEIGHTS[4]))
    if len(raw) < count:
        raw += [1.0] * (count - len(raw))
    raw = raw[:count]
    total = sum(raw)
    return [w / total for w in raw] if total > 0 else [1.0 / count] * count


def trailing_stop(current_stop: float, swing_price: float, long: bool) -> float:
    """Move the stop only in the trade's favour, never loosening it."""
    if not math.isfinite(swing_price) or swing_price <= 0:
        return current_stop
    return max(current_stop, swing_price) if long else min(current_stop, swing_price)


def quarter_kelly(
    win_rate: float,
    reward_risk: float,
    fraction: float = 0.25,
    min_win_rate: float = 0.40,
) -> tuple[float, float, float]:
    """Return (p, f*, quarter_f*). Zero size when p < floor or edge is negative."""
    p = max(0.0, min(1.0, float(win_rate)))
    q = 1.0 - p
    b = max(float(reward_risk), 1e-9)
    f_star = (b * p - q) / b
    if p < min_win_rate or f_star <= 0:
        return p, f_star, 0.0
    return p, f_star, max(0.0, fraction * f_star)


def select_risk_fraction(
    resolved_trades_count: int,
    kelly_quarter: float,
    cfg: RiskConfig | None = None,
) -> tuple[float, str]:
    """Bootstrap risk -> Quarter Kelly -> edge-window floor.

    The counter is the persisted number of resolved live trades, not raw model
    updates. Fakeouts train the model but do not advance this counter.
    """
    cfg = cfg or settings.risk
    count = max(0, int(resolved_trades_count))
    kelly = max(0.0, float(kelly_quarter))

    if count < cfg.bootstrap_trades:
        return min(cfg.max_risk_per_trade, cfg.bootstrap_risk), "BASELINE"

    if count < cfg.edge_window_trades and kelly <= cfg.kelly_floor_trigger:
        return min(cfg.max_risk_per_trade, cfg.kelly_floor), "KELLY_FLOOR"

    return min(cfg.max_risk_per_trade, kelly), "KELLY"


def volatility_multiplier(
    atr_now: float,
    atr_avg: float,
    expansion_ratio: float = 1.50,
    expansion_cut: float = 0.50,
    mid_ratio: float = 1.25,
    mid_cut: float = 0.75,
) -> tuple[float, float]:
    """Return (current/average ATR ratio, position-size multiplier)."""
    if atr_now <= 0 or atr_avg <= 0 or not math.isfinite(atr_now):
        return 1.0, 1.0
    ratio = float(atr_now) / float(atr_avg)
    if ratio >= expansion_ratio:
        return ratio, expansion_cut
    if ratio >= mid_ratio:
        return ratio, mid_cut
    return ratio, 1.0


def floor_lots(raw_lots: float, step: float = 0.01) -> float:
    """Round down to the broker lot step so sizing never breaches the risk cap."""
    if raw_lots <= 0 or step <= 0:
        return 0.0
    return math.floor(float(raw_lots) / step) * step


def _structural_stop(
    setup: Setup,
    entry: float,
    long: bool,
    atr_val: float,
    cfg: RiskConfig,
) -> tuple[float, float, str, float]:
    """Anchor the stop beyond the recent M15 OB, sweep extreme, or absorption.

    Returns (stop_price, stop_anchor, anchor_kind, invalidation_level).

    The stop is placed beyond the *lowest* supporting structure for longs and
    the *highest* for shorts, then buffered by ATR. The invalidation level is
    the order-block boundary itself when one exists, so a close back through
    that block kills the pending idea before the buffered stop is tagged.
    """
    obs = [
        z
        for z in setup.order_blocks
        if z.kind == "ob"
        and not getattr(z, "mitigated", False)
        and z.direction == setup.bias
    ]

    ob_anchor: float | None = None
    if long:
        candidates = [z for z in obs if float(z.bottom) < entry]
        if candidates:
            recent = max(candidates, key=lambda z: (z.formed_at, float(z.bottom)))
            ob_anchor = float(recent.bottom)
    else:
        candidates = [z for z in obs if float(z.top) > entry]
        if candidates:
            recent = max(candidates, key=lambda z: (z.formed_at, float(z.top)))
            ob_anchor = float(recent.top)

    levels = [float(setup.absorption.extreme)]
    if setup.sweep is not None:
        levels.append(float(setup.sweep.extreme))

    if ob_anchor is not None:
        levels.append(ob_anchor)
        kind = "order_block"
        invalidation = ob_anchor
    elif setup.sweep is not None:
        kind = "liquidity_sweep"
        invalidation = float(setup.sweep.extreme)
    else:
        kind = "absorption" if getattr(setup, "trigger_kind", "absorption") == "absorption" else "structure"
        invalidation = float(setup.absorption.extreme)

    anchor = min(levels) if long else max(levels)
    buffer = cfg.atr_stop_buffer * atr_val
    stop = anchor - buffer if long else anchor + buffer
    return stop, anchor, kind, invalidation


def build_trade_plan(
    setup: Setup,
    df: pd.DataFrame,
    cfg: RiskConfig | None = None,
    balance: float | None = None,
    daily_df: pd.DataFrame | None = None,
    win_rate: float | None = None,
    resolved_trades_count: int | None = None,
    rejection: list[str] | None = None,
) -> TradePlan | None:
    """
    Build an institutional plan:

        stop   = recent M15 order block / sweep extreme +/- 1.5*ATR
        size   = 1% baseline until 20 closes, then Quarter Kelly with a
                 0.25% edge-window floor until 50 closes
        target = nearest external/internal liquidity pools in trade direction
        TPs    = 1-3 real pools, no forced R ladder
        abort  = no pool pays at least 1:1 against the stop distance
    """
    cfg = cfg or settings.risk
    balance = balance or settings.account_balance
    resolved_count = max(0, int(resolved_trades_count or 0))

    def _reject(reason: str) -> None:
        if rejection is not None:
            rejection.append(reason)

    atr_series = atr(df, cfg.atr_period)
    atr_val = float(atr_series.iloc[-1])
    if atr_val <= 0:
        _reject("ATR unavailable")
        return None
    atr_avg = float(atr_series.tail(cfg.vol_lookback).mean())

    long = setup.direction == "long"
    stop, stop_anchor, stop_anchor_kind, invalidation_level = _structural_stop(
        setup, setup.entry, long, atr_val, cfg
    )
    stop_distance = (setup.entry - stop) if long else (stop - setup.entry)
    if stop_distance <= 0:
        _reject("invalid structural stop")
        return None
    log.info(
        "%s: STOP | anchor=%s %.5f | stop=%.5f | buffer=%.1fxATR | invalidate=%.5f",
        setup.symbol, stop_anchor_kind, stop_anchor, stop,
        cfg.atr_stop_buffer, invalidation_level,
    )

    daily = daily_df if daily_df is not None else _daily_frame(setup.symbol)
    daily_vp = volume_profile(daily) if daily is not None and not daily.empty else None
    vp = daily_vp or setup.vp
    if vp is None:
        _reject("volume profile unavailable")
        log.info("%s: no volume profile - aborting", setup.symbol)
        return None

    adr_val = _daily_adr(daily, cfg.adr_period)
    if adr_val <= 0:
        _reject("daily ADR unavailable")
        log.info("%s: daily ADR unavailable - aborting", setup.symbol)
        return None

    pip = _pip(setup.symbol)
    try:
        day_open = float(daily["open"].iloc[-1])
    except (KeyError, IndexError, TypeError, ValueError):
        day_open = setup.entry
    moved_today = abs(setup.entry - day_open)
    remaining_adr = max(adr_val - moved_today, 0.0)
    if remaining_adr < cfg.min_adr_room * adr_val:
        log.info(
            "%s: %.0f%% of daily ADR already spent - late-entry warning, not blocking",
            setup.symbol, (1.0 - remaining_adr / adr_val) * 100.0,
        )

    ctx = setup.daily
    if ctx is not None:
        opp_price, opp_label, opp_dist = ctx.opposing_level(setup.entry, setup.direction)
        if opp_price > 0 and opp_dist < cfg.daily_level_buffer * adr_val:
            log.info(
                "%s: %s %.5f is only %.0f pips ahead - daily-level warning, not blocking",
                setup.symbol, opp_label, opp_price, opp_dist / pip,
            )

    # ---- Liquidity map -------------------------------------------------- #
    candidates = map_liquidity_targets(
        setup,
        df,
        daily_df=daily,
        entry=setup.entry,
        stop_distance=stop_distance,
        atr_series=atr_series,
    )
    selected = select_liquidity_targets(candidates)
    if not selected:
        _reject("insufficient liquidity target")
        log.info(
            "%s: REJECT: insufficient liquidity target | no ERL/IRL pool at or "
            "beyond 1.0R (%.0f pips)",
            setup.symbol, stop_distance / pip,
        )
        return None
    if selected[0].rr < 1.0 - 1e-9:
        _reject("insufficient liquidity target")
        log.info(
            "%s: REJECT: insufficient liquidity target | TP1 %.2fR is below 1:1",
            setup.symbol, selected[0].rr,
        )
        return None

    weights = tp_weights_for_count(len(selected))
    tps: list[TakeProfit] = []
    for target, weight in zip(selected, weights):
        tps.append(
            TakeProfit(
                rr=round(target.rr, 3),
                price=round(target.price, 5),
                weight=weight,
                pips=round(target.distance / pip, 1),
                label=target.label,
            )
        )

    final = selected[-1]
    target = final.price
    target_dist = final.distance
    target_pips = target_dist / pip
    target_rr = final.rr
    target_label = final.label
    target_source = "Liquidity Map"
    log.info(
        "%s: LIQUIDITY MAP | pools=%d | TP1 %s %.5f (%.2fR / %.0f pips) | "
        "final %s %.5f (%.2fR / %.0f pips)%s",
        setup.symbol, len(candidates), tps[0].label, tps[0].price, tps[0].rr,
        tps[0].pips, tps[-1].label, tps[-1].price, tps[-1].rr, tps[-1].pips,
        " | single-pool trail" if len(tps) == 1 else "",
    )

    p_input = float(win_rate) if win_rate is not None else float(setup.confidence or 0.55)
    kelly_p, kelly_f, kelly_quarter = quarter_kelly(
        p_input,
        target_rr,
        cfg.kelly_fraction,
        cfg.kelly_min_win_rate,
    )
    if kelly_quarter <= 0:
        log.info(
            "%s: KELLY ZERO | p=%.3f f*=%.3f quarter=%.3f | p below %.0f%% or no edge",
            setup.symbol, kelly_p, kelly_f, kelly_quarter,
            cfg.kelly_min_win_rate * 100.0,
        )

    risk_fraction, risk_mode = select_risk_fraction(
        resolved_count, kelly_quarter, cfg
    )
    if risk_fraction <= 0:
        _reject("Kelly edge exhausted")
        log.info(
            "%s: KELLY EXHAUSTED | resolved=%d | no edge, size zero",
            setup.symbol, resolved_count,
        )
        return None

    vol_ratio, vol_target_mult = volatility_multiplier(
        atr_val,
        atr_avg,
        cfg.vol_expansion_ratio,
        cfg.vol_expansion_cut,
        cfg.vol_mid_ratio,
        cfg.vol_mid_cut,
    )
    # Bootstrap and edge-window floor risk are fixed by policy. ATR volatility
    # targeting resumes once Kelly is fully in control at 50 resolved trades.
    vol_mult = (
        1.0 if risk_mode in {"BASELINE", "KELLY_FLOOR"} else vol_target_mult
    )
    risk_amount = balance * risk_fraction * vol_mult
    value_per_unit = _value_per_price_unit(setup.symbol, setup.entry)
    raw_lots = risk_amount / (stop_distance * value_per_unit) if stop_distance else 0.0
    # Broker lot step is 0.01. Floor instead of round so the final risk can
    # never cross the Kelly / hard cap because of position rounding.
    lots = floor_lots(raw_lots)
    if lots <= 0:
        _reject("position below broker minimum")
        log.info("%s: sized to %.4f lots - below broker minimum, skipping", setup.symbol, raw_lots)
        return None

    risk_pct = (lots * stop_distance * value_per_unit) / balance * 100.0
    log.info(
        "%s: SIZE | mode=%s resolved=%d | p=%.3f f*=%.3f quarter=%.4f "
        "risk_frac=%.4f cap=%.4f vol=%.2fx mult=%.2f budget=$%.2f "
        "lots=%.2f risk=%.3f%%",
        setup.symbol, risk_mode, resolved_count, kelly_p, kelly_f,
        kelly_quarter, risk_fraction, cfg.max_risk_per_trade, vol_ratio,
        vol_mult, risk_amount, lots, risk_pct,
    )
    daily_bias = ctx.bias if ctx is not None else "neutral"
    daily_line = ctx.telegram_line() if ctx is not None else ""
    comment = (
        f"pip_size={pip:g}; target={target_source}; ADR={adr_val / pip:.0f} pips; "
        f"target={target_pips:.0f} pips; daily_bias={daily_bias}; "
        f"daily POC={vp.poc:.5f} VAH={vp.vah:.5f} VAL={vp.val:.5f}; "
        f"kelly_p={kelly_p:.3f} kelly_f={kelly_f:.3f} quarter={kelly_quarter:.4f}; "
        f"risk_mode={risk_mode} resolved={resolved_count}; "
        f"atr_ratio={vol_ratio:.2f} vol_mult={vol_mult:.2f}; "
        f"stop_anchor={stop_anchor_kind} {stop_anchor:.5f}; "
        f"risk ${risk_amount:,.2f} ({risk_fraction * 100:.2f}% policy risk)"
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
        target_pips=target_pips,
        target_source=target_source,
        adr=adr_val,
        adr_pips=adr_val / pip,
        pip_size=pip,
        poc=vp.poc,
        vah=vp.vah,
        val=vp.val,
        daily_bias=daily_bias,
        daily_line=daily_line,
        comment=comment,
        stop_anchor=stop_anchor,
        stop_anchor_kind=stop_anchor_kind,
        invalidation_level=invalidation_level,
        kelly_p=kelly_p,
        kelly_f=kelly_f,
        kelly_quarter=kelly_quarter,
        risk_fraction=risk_fraction,
        risk_mode=risk_mode,
        resolved_trades_count=resolved_count,
        atr_now=atr_val,
        atr_avg=atr_avg,
        vol_ratio=vol_ratio,
        vol_mult=vol_mult,
    )


def validate_plan(plan: TradePlan, cfg: RiskConfig | None = None) -> bool:
    cfg = cfg or settings.risk
    if plan.risk_pct > cfg.max_risk_per_trade * 100 * 1.01:
        log.warning("%s rejected: risk %.2f%% exceeds cap", plan.symbol, plan.risk_pct)
        return False
    if not plan.take_profits:
        log.warning("%s rejected: no liquidity take-profit mapped", plan.symbol)
        return False
    if plan.rr_to_first < 1.0 - 1e-9:
        log.warning(
            "%s rejected: TP1 %.2fR is below the 1:1 minimum", plan.symbol,
            plan.rr_to_first,
        )
        return False
    if plan.lots <= 0:
        return False

    long = plan.direction == "long"
    prices = [tp.price for tp in plan.take_profits]
    if long and any(b <= a for a, b in zip(prices, prices[1:])):
        log.warning("%s rejected: long TP ladder is not ascending", plan.symbol)
        return False
    if not long and any(b >= a for a, b in zip(prices, prices[1:])):
        log.warning("%s rejected: short TP ladder is not descending", plan.symbol)
        return False
    return True
