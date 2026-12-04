# Dynamic Target Engine — 100+ Pip TP Ladder

## Why fixed 1:2 / 1:3 ladders were replaced

A fixed R ladder assumes every instrument has the same volatility and that the
next 2R is always reachable. It is not. EUR/CHF can average ~50 pips a day while
GBP/JPY averages ~160 and gold averages hundreds of pips. A 2R target on a
50-pip stop is 100 pips, which may be a full day's range on one pair and noise
on another.

The target engine therefore starts in **price space**, not R space:

1. Project a realistic target from structure, value, and daily range.
2. Require at least 100 pips of distance.
3. Lift the target to the 1.8R viability floor when a structural stop is wider
   than the old absorption stop, as long as the ADR cap allows it.
4. Derive the R multiples from that target and stop.
5. Build the TP ladder inside the target.

## Four target references

### 1. Daily context level

The nearest prior-day / prior-session level from `DailyContext`: PDH, PDL,
prior POC/VAH/VAL, prior VWAP, prior week/month extreme, or Asia/London/NY
session extreme. This is closest to how a desk actually marks the next draw on
liquidity, so it outranks the generic projections. A level directly ahead of the
trade inside `daily_level_buffer × ADR` (default 20%) is logged as a warning
instead of being used as a target or blocking the plan.

### 2. Daily structure

Confirmed daily fractal swings (`find_swings`, 3-bar wings). For a long, the
nearest swing high beyond the 100-pip floor; for a short, the nearest swing low.
A target is only valid if it sits between the pip floor and the ADR cap.

### 3. Value-area extension

Daily POC / VAH / VAL from the 70% volume profile.

- Long inside value: target VAH.
- Long already above VAH: target `VAH + (VAH - VAL)`.
- Short inside value: target VAL.
- Short already below VAL: target `VAL - (VAH - VAL)`.

The extension matters because price that has accepted outside value is no longer
mean-reverting to the edge it just left.

### 4. ADR projection

Daily ATR(20) is the average daily true range. The engine measures how much of
that range is already spent from the current daily open and projects a fraction
of the **remaining** range. If more than 65% of ADR is already gone, the setup is
flagged as a late entry but is not blocked.

Formula:

```
remaining_adr = max(adr - abs(entry - day_open), 0)
adr_target    = entry ± (0.80 * remaining_adr)
```

## Hard constraints

| Constraint | Value | Purpose |
|---|---:|---|
| Minimum target | 100 pips | User requirement |
| Maximum target | 1.5x daily ADR | Do not project fantasy distance |
| Minimum target R | 1.8R | The target must pay for the structural stop |
| Minimum TP1 | 100 pips or 1R | First partial cannot be sub-100 pips |
| Minimum ADR room | 35% | No late chasing after the daily move |
| Ladder span | 1.3x pip floor | TP1 needs room above it for TP2-TP4 |

If the selected context target is closer than `1.8 × stop_distance`, the engine
extends it to exactly the 1.8R floor when the ADR cap has room. If the cap cannot
fit 1.8R, the plan is aborted. The stop itself is structural: the recent M15
order block, sweep extreme, or absorption extreme plus a `1.5 × ATR(14)` buffer.

If the ADR cap cannot fit a 100+ pip ladder, the symbol is skipped. That is why
quiet pairs (EUR/CHF, EUR/GBP) will produce fewer signals than GBP/JPY, gold,
silver, or BTC.

## TP construction

```
tp1 = max(100 pips, stop_distance)
gap = (target - tp1) / 3
TP1 = tp1
TP2 = tp1 + gap
TP3 = tp1 + 2 * gap
TP4 = target
```

Weights: 35% / 30% / 20% / 15%.

Example on EUR/USD with a 14.6-pip stop and a 192-pip value-area extension:

| TP | Pips | R |
|---|---:|---:|
| TP1 | 100.0 | 6.84R |
| TP2 | 130.7 | 8.93R |
| TP3 | 161.3 | 11.03R |
| TP4 | 192.0 | 13.13R |

The R values are outputs, not inputs. Change the volatility and the ladder
changes with it.

## Outcome grading

The resolver now grades partials honestly:

1. Stop before TP1: `-1.0R`.
2. TP1 hit: 35% is booked, stop moves to breakeven.
3. TP2 / TP3: their weights are added.
4. TP4 hit: all weights booked.
5. Runner stopped at breakeven after TP1: realised partial R is recorded.

This prevents a 100+ pip ladder from being scored as a flat `+1R` at TP1 and
feeds the adaptive engine the real expectancy of the partial-fill plan.

## Research references

- Offbeat Forex, *Forex Average Daily Range* — 2014–2025 ADR table for 28 pairs,
  gold, and silver. Confirms the volatility spread across the basket.
  https://offbeatforex.com/forex-average-daily-range-table/
- Investopedia, *Average True Range (ATR)* — Wilder's true range, ATR, and the
  Chandelier Exit trailing-stop concept.
  https://www.investopedia.com/terms/a/atr.asp
- Alpha Algo Trading, *ATR Stop-Loss and Multiple Take-Profit Targets* — ATR
  stops, partial exits, and letting the remainder run.
  https://alphaalgotrading.com/guides/atr-stop-loss-and-multiple-take-profit-targets
- FXNX, *ATR Calculator: Sizing Stops and Targets From Volatility* — why fixed
  pip stops/targets fail across volatility regimes.
  https://fxnx.com/en/blog/atr-calculator-sizing-stops-targets-volatility
- FuturesHive, *VAH, VAL & POC in Volume Profile Trading* — 70% value area,
  value-area breakout/extension, HVN/LVN behavior.
  https://www.futureshive.com/blog/volume-profile-trading-strategy-2025
- TradingView, *Volume profile indicators: basic concepts* — official POC,
  VAH, VAL and value-area calculation.
  https://www.tradingview.com/support/solutions/43000502040-volume-profile-indicators-basic-concepts/
