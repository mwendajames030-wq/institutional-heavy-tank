# Institutional Risk Math

No circuit breakers. The bot keeps scanning and keeps trading as long as the
mathematical edge exists. If the edge disappears, the sizing math takes the
position to zero instead of an arbitrary daily halt.

## 1. Bootstrap risk + Quarter Kelly

The live-trade counter is persisted with the adaptive state:

```
resolved_trades_count = number of closed signals
```

Fakeouts train the model but do not advance this counter.

### Bootstrap window: 0–19 resolved trades

```
risk_fraction = 0.01
```

The first 20 trades are pinned to the 1% baseline. No Kelly estimate, no
volatility cut, no zero-size deadlock on an unproven edge.

### Kelly window: 20+ resolved trades

```
p = model-implied win probability (adaptive confidence)
q = 1 - p
b = final target R:R
f* = (b * p - q) / b
quarter_kelly = 0.25 * f*
```

Between 20 and 49 resolved trades:

```
if quarter_kelly <= 0.001:
    risk_fraction = 0.0025
else:
    risk_fraction = quarter_kelly
```

After 50 resolved trades the floor is removed. A non-positive Kelly edge sizes
to zero instead of forcing a trade.

```
risk_fraction = min(max_risk_per_trade, risk_fraction)
max_risk_per_trade = 0.01
```

The risk manager logs the mode:

```
SIZE | mode=BASELINE resolved=6 | p=0.610 f*=0.415 quarter=0.1038
       risk_frac=0.0100 cap=0.0100 vol=1.62x mult=1.00 budget=$100.00 ...
```

## 2. ATR volatility targeting

Current ATR(14) is compared with its trailing 20-period average:

```
vol_ratio = ATR_now / ATR_avg_20
```

| Condition | Size multiplier |
|---|---:|
| `vol_ratio >= 1.50` | `0.50` |
| `vol_ratio >= 1.25` | `0.75` |
| otherwise | `1.00` |

Volatility expansion means smaller size, not a skipped setup. The multiplier
resumes only once Kelly is fully in control after 50 resolved trades; the 1%
bootstrap and 0.25% edge-window floor are fixed policy risk.

```
budget = balance * risk_fraction * vol_mult
lots   = budget / (stop_distance * value_per_price_unit)
```

## 3. Structural order-block stop

The stop is never a fixed pip distance.

1. Pick the most recent unmitigated M15 order block in the setup direction.
   - Long: bullish OB with `bottom < entry`.
   - Short: bearish OB with `top > entry`.
2. Take the protective extreme of the order block, liquidity sweep, and the
   trigger extreme (absorption candle or structural zone boundary).
   - Long: lowest level.
   - Short: highest level.
3. Add `1.5 * ATR(14)` beyond the structure.

```
stop_long  = min(OB_bottom, sweep_low, trigger_low)  - 1.5 * ATR
stop_short = max(OB_top,    sweep_high, trigger_high) + 1.5 * ATR
```

The order-block boundary is stored as the invalidation level. A 15m close back
through that boundary discards the pending trade before the buffered stop is
tagged.

```
STOP | anchor=order_block 1.08320 | stop=1.08045 | buffer=1.5xATR | invalidate=1.08320
```

## 4. Target interaction

Targets come from the liquidity map, not from a forced R ladder. The structural
stop still feeds Kelly through `b = final liquidity target R:R`. The only reward
gate is `TP1 distance >= stop distance` (1:1 minimum); if the nearest pool is
inside 1:1, the next pool is checked. If no pool qualifies, the plan aborts with
`REJECT: insufficient liquidity target`. ADR is context only and does not cap
the target anymore.

TP1 takes a 50% partial and moves the stop to break-even. After TP2 the stop
trails the most recent M15 swing. A single-pool plan trails from the first bar.
This is not a circuit breaker; it is position management after the risk is
already defined.
