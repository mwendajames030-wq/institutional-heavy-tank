# Institutional Risk Math

No circuit breakers. The bot keeps scanning and keeps trading as long as the
mathematical edge exists. If the edge disappears, the sizing math takes the
position to zero instead of an arbitrary daily halt.

## 1. Quarter Kelly

```
p = model-implied win probability (adaptive confidence)
q = 1 - p
b = target R:R
f* = (b * p - q) / b
quarter_kelly = 0.25 * f*
```

Position risk:

```
risk_fraction = min(max_risk_per_trade, quarter_kelly)
```

- If `p < 40%`, size is `0`.
- If `f* <= 0`, size is `0`.
- `max_risk_per_trade` remains the hard cap (`0.5%` default).

The risk manager logs the inputs:

```
SIZE | p=0.610 f*=0.415 quarter=0.1038 cap=0.0050 vol=1.62x mult=0.50 ...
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

Volatility expansion means smaller size, not a skipped setup.

```
budget = balance * risk_fraction * vol_mult
lots   = budget / (stop_distance * value_per_price_unit)
```

## 3. Structural order-block stop

The stop is never a fixed pip distance.

1. Pick the most recent unmitigated M15 order block in the setup direction.
   - Long: bullish OB with `bottom < entry`.
   - Short: bearish OB with `top > entry`.
2. Take the protective extreme of the order block, liquidity sweep, and
   absorption candle.
   - Long: lowest level.
   - Short: highest level.
3. Add `1.5 * ATR(14)` beyond the structure.

```
stop_long  = min(OB_bottom, sweep_low, absorption_low)  - 1.5 * ATR
stop_short = max(OB_top,    sweep_high, absorption_high) + 1.5 * ATR
```

The order-block boundary is stored as the invalidation level. A 15m close back
through that boundary discards the pending trade before the buffered stop is
tagged.

```
STOP | anchor=order_block 1.08320 | stop=1.08045 | buffer=1.5xATR | invalidate=1.08320
```

## 4. Target interaction

The structural stop can be wider than the old absorption stop. The target engine
therefore extends the selected target to `1.8 * stop_distance` when the daily
ADR cap allows it. If the ADR cap cannot fit 1.8R, the setup is rejected because
the reward no longer pays for the risk.

This is not a circuit breaker. It is the same viability condition expressed
after the stop has been placed.
