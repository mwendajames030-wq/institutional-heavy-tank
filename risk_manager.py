"""
risk_manager.py
===============
Institutional risk armor.

Stops are structural, not fixed-pip. The engine anchors the stop beyond the
recent M15 order block or the liquidity sweep extreme, then adds a 1.5x ATR(14)
buffer. A close back through the structural anchor invalidates the pending trade
before the buffered stop is reached.

Sizing is Quarter Kelly with ATR volatility targeting:

    f* = (b * p - q) / b                  b = target R:R, p = win probability
    quarter = 0.25 * f*
    risk = min(max_risk_per_trade, quarter) * volatility_multiplier

If p < 40% or f* <= 0, size goes to zero. If current ATR is 1.5x its 20-period
average, size is halved; at 1.25x it is cut to 75%.

Targets remain volatility-first and at least 100 pips away (asset-adjusted).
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
from scanner import Setup, atr, find_swings, volume_profile

log = logging.getLogger("heavy_tank.risk")

# Viability floor. This is not a TP ladder; it simply rejects plans where the
# dynamic target cannot pay for the stop distance.
MIN_TARGET_RR = 1.8
DEFAULT_TP_WEIGHTS = (0.35, 0.30, 0.20, 0.15)


@dataclass
class TakeProfit:
    rr: float
    price: float
    weight: float
    pips: float = 0.0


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
    pip. That keeps the 100-pip floor meaningful without pretending BTC has a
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


def _structure_target(
    daily: pd.DataFrame,
    entry: float,
    long: bool,
    min_dist: float,
    max_dist: float,
    lookback: int,
) -> tuple[float | None, str]:
    """Nearest confirmed daily swing that clears the 100-pip floor."""
    if daily is None or daily.empty or len(daily) < lookback * 2 + 2:
        return None, ""
    swings = find_swings(daily, lookback)
    kind = "high" if long else "low"
    levels = sorted(
        {float(s.price) for s in swings if s.kind == kind},
        key=lambda level: abs(level - entry),
    )
    for level in levels:
        dist = (level - entry) if long else (entry - level)
        if min_dist <= dist <= max_dist:
            return level, "Daily Swing High" if long else "Daily Swing Low"
    return None, ""


def _value_area_target(
    entry: float,
    vp,
    long: bool,
    min_dist: float,
    max_dist: float,
) -> tuple[float | None, str]:
    """VAH/VAL, extended by one value-area width after acceptance outside it."""
    width = max(float(vp.vah) - float(vp.val), 0.0)
    if width <= 0:
        return None, ""
    if long:
        level = float(vp.vah) if entry < float(vp.vah) else float(vp.vah) + width
    else:
        level = float(vp.val) if entry > float(vp.val) else float(vp.val) - width
    dist = (level - entry) if long else (entry - level)
    if min_dist <= dist <= max_dist:
        return level, "Value Area Extension"
    return None, ""


def _context_target(
    ctx,
    entry: float,
    direction: str,
    min_dist: float,
    max_dist: float,
) -> tuple[float | None, str]:
    """Nearest prior-day / prior-session level that clears the pip floor."""
    if ctx is None:
        return None, ""
    picked = ctx.context_target(entry, direction, min_dist, max_dist)
    if picked is None:
        return None, ""
    price, label = picked
    return price, label


def _normalise_weights(weights: tuple[float, ...], count: int) -> list[float]:
    raw = list(weights[:count])
    if len(raw) < count:
        raw += [1.0] * (count - len(raw))
    total = sum(raw)
    if total <= 0:
        return [1.0 / count] * count
    return [w / total for w in raw]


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
        kind = "absorption"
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
) -> TradePlan | None:
    """
    Build an institutional plan:

        stop   = recent M15 order block / sweep extreme +/- 1.5*ATR
        size   = Quarter Kelly, capped, then ATR volatility-targeted
        target = max(100 pips, structure / value-area / ADR projection)
        TPs    = fractions of the dynamic target, not fixed R multiples
        abort  = target below 100 pips, below 1.8R, or beyond 1.5x ADR
    """
    cfg = cfg or settings.risk
    balance = balance or settings.account_balance

    atr_series = atr(df, cfg.atr_period)
    atr_val = float(atr_series.iloc[-1])
    if atr_val <= 0:
        return None
    atr_avg = float(atr_series.tail(cfg.vol_lookback).mean())

    long = setup.direction == "long"
    stop, stop_anchor, stop_anchor_kind, invalidation_level = _structural_stop(
        setup, setup.entry, long, atr_val, cfg
    )
    stop_distance = (setup.entry - stop) if long else (stop - setup.entry)
    if stop_distance <= 0:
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
        log.info("%s: no volume profile - aborting", setup.symbol)
        return None

    adr_val = _daily_adr(daily, cfg.adr_period)
    if adr_val <= 0:
        log.info("%s: daily ADR unavailable - aborting", setup.symbol)
        return None

    pip = _pip(setup.symbol)
    min_dist = cfg.min_target_pips * pip
    max_dist = cfg.max_target_adr * adr_val
    if max_dist < min_dist:
        log.info(
            "%s: %.0f-pip floor exceeds %.0f-pip ADR cap - aborting",
            setup.symbol, cfg.min_target_pips, max_dist / pip,
        )
        return None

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

    context_level, context_label = _context_target(
        ctx, setup.entry, setup.direction, min_dist, max_dist
    )
    structure_level, structure_label = _structure_target(
        daily, setup.entry, long, min_dist, max_dist, cfg.structure_lookback
    )
    vp_level, vp_label = _value_area_target(
        setup.entry, vp, long, min_dist, max_dist
    )

    if context_level is not None:
        target = context_level
        target_label = context_label
    elif structure_level is not None:
        target = structure_level
        target_label = structure_label
    elif vp_level is not None:
        target = vp_level
        target_label = vp_label
    else:
        preferred = max(min_dist, min(cfg.target_adr_fraction * remaining_adr, max_dist))
        target = setup.entry + preferred if long else setup.entry - preferred
        target_label = "ADR Projection"

    target_dist = (target - setup.entry) if long else (setup.entry - target)
    target_source = target_label

    if target_dist < min_dist:
        target_dist = min_dist
        target = setup.entry + target_dist if long else setup.entry - target_dist
        target_source = f"{cfg.min_target_pips:.0f}-Pip Floor"
    elif target_dist > max_dist:
        target_dist = max_dist
        target = setup.entry + target_dist if long else setup.entry - target_dist
        target_source = "ADR Cap"
    # A 100-pip TP1 needs room above it for TP2-TP4. If the selected target
    # lands too close to the floor, extend it to 1.3x the floor when ADR allows.
    min_ladder_dist = cfg.min_target_pips * pip * 1.30
    if target_dist < min_ladder_dist:
        if max_dist + 1e-12 < min_ladder_dist:
            log.info(
                "%s: ADR cap %.0f pips cannot fit a 100+ pip ladder - aborting",
                setup.symbol, max_dist / pip,
            )
            return None
        target_dist = min_ladder_dist
        target = setup.entry + target_dist if long else setup.entry - target_dist
        target_source = "100+ Pip Ladder"
    target_label = target_source

    # A structural stop can be wider than the old absorption stop. Keep the
    # 1.8R viability floor by extending the target in the same direction when
    # the ADR cap allows it; otherwise the setup is genuinely too compressed.
    min_rr_dist = cfg.min_target_rr * stop_distance
    if target_dist < min_rr_dist:
        if min_rr_dist > max_dist + 1e-12:
            log.info(
                "%s: structural stop needs %.1fR but ADR cap is only %.0f pips - aborting",
                setup.symbol, cfg.min_target_rr, max_dist / pip,
            )
            return None
        target_dist = min_rr_dist
        target = setup.entry + target_dist if long else setup.entry - target_dist
        target_source = f"{cfg.min_target_rr:.1f}R Viability"
        target_label = target_source

    target_pips = target_dist / pip
    if target_pips + 1e-6 < cfg.min_target_pips:
        log.info(
            "%s: target %.0f pips below %.0f-pip floor - aborting",
            setup.symbol, target_pips, cfg.min_target_pips,
        )
        return None

    target_rr = target_dist / stop_distance
    if target_rr < cfg.min_target_rr:
        log.info(
            "%s: dynamic target %.2fR below %.1fR viability floor - aborting",
            setup.symbol, target_rr, cfg.min_target_rr,
        )
        return None

    # Build a 100+ pip ladder in price space. TP1 is the first 100-pip shelf
    # (or 1R, if risk is wider than the pip floor); TP2-TP4 divide the rest of
    # the dynamic target evenly. No fixed 1:2 / 1:3 multiples are used.
    tp1_dist = max(cfg.min_target_pips * pip, stop_distance)
    min_gap = max(5.0 * pip, 0.05 * target_dist)
    if target_dist < tp1_dist + 3 * min_gap:
        log.info(
            "%s: target %.0f pips too compressed for a 100+ pip ladder - aborting",
            setup.symbol, target_dist / pip,
        )
        return None

    gap = (target_dist - tp1_dist) / 3.0
    distances = [tp1_dist, tp1_dist + gap, tp1_dist + 2 * gap, target_dist]

    weights = _normalise_weights(cfg.tp_weights, 4)
    tps: list[TakeProfit] = []
    for dist, weight in zip(distances, weights):
        price = setup.entry + dist if long else setup.entry - dist
        tps.append(
            TakeProfit(
                rr=round(dist / stop_distance, 2),
                price=price,
                weight=weight,
                pips=round(dist / pip, 1),
            )
        )

    if tps[-1].pips + 1e-6 < cfg.min_target_pips:
        log.info("%s: TP ladder does not reach %.0f pips - aborting", setup.symbol, cfg.min_target_pips)
        return None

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
        return None

    risk_fraction = min(cfg.max_risk_per_trade, kelly_quarter)
    vol_ratio, vol_mult = volatility_multiplier(
        atr_val,
        atr_avg,
        cfg.vol_expansion_ratio,
        cfg.vol_expansion_cut,
        cfg.vol_mid_ratio,
        cfg.vol_mid_cut,
    )
    risk_amount = balance * risk_fraction * vol_mult
    value_per_unit = _value_per_price_unit(setup.symbol, setup.entry)
    raw_lots = risk_amount / (stop_distance * value_per_unit) if stop_distance else 0.0
    # Broker lot step is 0.01. Floor instead of round so the final risk can
    # never cross the Kelly / hard cap because of position rounding.
    lots = floor_lots(raw_lots)
    if lots <= 0:
        log.info("%s: sized to %.4f lots - below broker minimum, skipping", setup.symbol, raw_lots)
        return None

    risk_pct = (lots * stop_distance * value_per_unit) / balance * 100.0
    log.info(
        "%s: SIZE | p=%.3f f*=%.3f quarter=%.4f cap=%.4f vol=%.2fx mult=%.2f "
        "budget=$%.2f lots=%.2f risk=%.3f%%",
        setup.symbol, kelly_p, kelly_f, kelly_quarter, risk_fraction,
        vol_ratio, vol_mult, risk_amount, lots, risk_pct,
    )
    daily_bias = ctx.bias if ctx is not None else "neutral"
    daily_line = ctx.telegram_line() if ctx is not None else ""
    comment = (
        f"pip_size={pip:g}; target={target_source}; ADR={adr_val / pip:.0f} pips; "
        f"target={target_pips:.0f} pips; daily_bias={daily_bias}; "
        f"daily POC={vp.poc:.5f} VAH={vp.vah:.5f} VAL={vp.val:.5f}; "
        f"kelly_p={kelly_p:.3f} kelly_f={kelly_f:.3f} quarter={kelly_quarter:.4f}; "
        f"atr_ratio={vol_ratio:.2f} vol_mult={vol_mult:.2f}; "
        f"stop_anchor={stop_anchor_kind} {stop_anchor:.5f}; "
        f"risk ${risk_amount:,.2f} ({risk_fraction * 100:.2f}% Kelly cap)"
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
    if plan.rr_to_first < cfg.min_rr:
        log.warning(
            "%s rejected: first TP %.2fR < %.2fR", plan.symbol, plan.rr_to_first, cfg.min_rr
        )
        return False
    if len(plan.take_profits) < 4:
        log.warning("%s rejected: incomplete TP ladder", plan.symbol)
        return False
    if plan.runway_rr < cfg.min_target_rr:
        log.warning(
            "%s rejected: dynamic target %.2fR below %.1fR",
            plan.symbol, plan.runway_rr, cfg.min_target_rr,
        )
        return False
    if plan.target_pips + 1e-6 < cfg.min_target_pips:
        log.warning(
            "%s rejected: target %.0f pips below %.0f-pip floor",
            plan.symbol, plan.target_pips, cfg.min_target_pips,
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
