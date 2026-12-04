# Liquidity Target Engine

## Why fixed-R ladders were removed

A fixed `1R / 1.5R / 2R / 3R` ladder assumes the next round R level is where
liquidity sits. It is not. Price turns at previous highs and lows, session
extremes, unfilled gaps, supply/demand blocks, and unmitigated swing points.
Those are the places where resting orders actually live.

The engine now maps the chart for real liquidity and assigns take-profits to
those pools. R multiples are outputs, not inputs.

## Two liquidity layers

### External Range Liquidity (ERL)

From `DailyContext` and the completed daily frame:

- previous day high / low (`PDH` / `PDL`)
- previous week high / low (`PWH` / `PWL`)
- prior Asia / London / New York session highs and lows
- daily swing high / low
- daily range high / low when a daily context is unavailable

### Internal Range Liquidity (IRL)

From the live 15m frame:

- recent confirmed swing highs and swing lows
- unmitigated order blocks in the opposing direction
- unmitigated fair value gaps

For a long, only pools above entry are valid. For a short, only pools below
entry are valid.

## Mapping rules

1. Collect every ERL and IRL pool in the trade direction.
2. Drop any pool at or inside the structural stop distance.
3. De-duplicate pools that sit within `max(0.002% of price, 2% of ATR)`.
4. Sort the remaining pools by distance from entry.
5. Assign TP1 to the nearest pool, TP2 to the next, TP3 to the next.
6. If the final pool is at least `3.0x` farther than the nearest pool and at
   least four pools exist, collapse to a single TP at the final pool and trail
   the position instead of forcing a multi-step partial ladder.

## Hard validation

There is one hard reward rule:

```
TP1 distance > stop distance
```

If the nearest liquidity pool does not pay more than the risk, the plan aborts.
No minimum pip count, no 1.8R viability floor, and no ADR target cap is forced.
ADR is context only and is still shown in the signal.

## Take-profit construction

```
TP1 = nearest pool
TP2 = next pool
TP3 = next pool
```

Partial-exit weights are assigned by target count:

| TPs | Weights |
|---:|---|
| 1 | 100% |
| 2 | 60% / 40% |
| 3 | 50% / 30% / 20% |

A four-target signal is only possible for legacy rows; new plans use one to
three pools.

## Trailing-stop contract

The signal is not auto-executed by the tank. The published trailing contract is:

1. After TP1 fills, move the stop to break-even.
2. After TP2 fills, trail the stop behind the most recent confirmed M15 swing
   low (long) or swing high (short).
3. Never move the stop backwards. `trailing_stop()` only tightens.
4. When the mapper collapses to a single final pool, trail the M15 swing from
   the first bar so the full position can ride to that pool.

The resolver applies the same contract when grading outcomes, so the adaptive
engine learns from the trailed exit rather than assuming every runner ends at
break-even.

## Outcome grading

1. Stop before TP1: record the actual stop R. A structural stop is normally
   `-1.0R`; a trailed single-pool trade can stop above or below entry.
2. TP1 hit: its weight is booked, stop moves to break-even.
3. TP2 hit: its weight is booked, stop begins trailing the M15 swing.
4. Final TP hit: all weights booked.
5. Runner stopped after TP2: partial R plus the trailed runner R is recorded.

This keeps the adaptive engine honest about partial fills and trailing exits.

## Example

```
EURUSD long
entry 1.08420
structural stop 1.08100          risk = 32 pips

pools:
  Asian Session High 1.08950     107 pips   3.34R   TP1
  Previous Day High 1.09680      228 pips   7.13R   TP2
  Previous Week High 1.10420     332 pips  10.38R   TP3
```

The message publishes the exact pool beside each price, for example:

```
TP1  1.08950  •  +107 pips  •  1:3.34  •  Asian Session High
```

## Research references

- ICT / SMC liquidity concepts: external range liquidity and internal range
  liquidity as draw-on-liquidity targets.
- Investopedia, *Average True Range (ATR)* — volatility context and trailing
  stop construction.
- TradingView, *Volume profile indicators* — POC, VAH, VAL context (not a hard
  target gate in this engine).
