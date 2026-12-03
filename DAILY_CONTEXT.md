# Daily Context Engine

The scanner trigger is the live 15m absorption with a soft VWAP bias. The daily
layer is the **map**, not the trigger. It answers four questions before the
session starts:

1. Where did yesterday close inside its own range?
2. Which prior levels are still unmitigated?
3. Is the completed daily candle bullish, bearish, or a failed sweep?
4. Where is the next 100+ pip shelf worth targeting?

Only the last **closed** daily candle is used. The current incomplete daily bar
is dropped, so the same code works in live and replay.

---

## Inputs

| Input | Source | Use |
|---|---|---|
| 15m OHLCV | `data_feed.get_ohlcv(symbol, "15m", 300)` | Prior day profile, session extremes, opening range, live sweep state. |
| Daily OHLCV | `data_feed.get_ohlcv(symbol, "1d", 180)` | PDH/PDL/PDC/PDO, prior week/month extremes, ADR20, daily trend. |

`build_daily_context()` groups the intraday frame by UTC date. `today` is the
date of the newest bar. Everything before that date is the completed prior day.
The daily frame is filtered with the same rule.

---

## Output

`DailyContext` carries:

- **Prior day:** `pdh`, `pdl`, `pdc`, `pdo`.
- **Prior week / month:** `pwh`, `pwl`, `pmh`, `pml`.
- **Prior day profile:** `prior_poc`, `prior_vah`, `prior_val`.
- **Prior day VWAP:** `prior_vwap`.
- **Prior sessions:** Asia `00–04`, London `07–10`, New York `12–15` UTC.
- **Opening range:** first 30 minutes of the prior UTC day.
- **Volatility:** `adr`, `prior_range`, `range_pct`.
- **Candle anatomy:** body %, upper wick %, lower wick %, close position.
- **Bias:** `bullish`, `bearish`, `neutral` plus a `bias_score` in `[-1, 1]`.
- **Structure:** `daily_trend` from EMA20 / EMA50 on completed daily bars.
- **Sweep state:** prior-week sweep or today's PDH/PDL sweep / breakout.
- **Gap state:** today's first open relative to PDH / PDL.
- **Level map:** de-duplicated `DailyLevel(price, label)` list.
- **Next target:** `context_target()` returns the nearest level that clears the
  100-pip floor and the ADR cap.

---

## Bias construction

The score starts at zero:

| Condition | Score |
|---|---|
| Prior close above the day-before high | `+0.60` |
| Prior close below the day-before low | `-0.60` |
| Prior high swept the day-before high, close back inside | `-0.35` |
| Prior low swept the day-before low, close back inside | `+0.35` |
| Daily trend bullish / bearish | `±0.30` |
| Close position inside the prior range | `(close_pos - 0.5) × 0.20` |

Clamp to `[-1, 1]`. Above `+0.25` is bullish, below `-0.25` is bearish,
otherwise neutral.

The scanner does **not** hard-veto a counter-bias intraday setup. It penalises
the score and confidence, because a PDL sweep can be a valid long even while the
completed daily candle is bearish. The risk engine also treats a level directly
ahead inside `20%` of ADR as a warning, not a veto.

---

## Sweep state

Completed-day sweeps:

- Prior high > prior-week high and prior close < prior-week high → bearish sweep.
- Prior low < prior-week low and prior close > prior-week low → bullish sweep.

Live-day sweeps:

- Today high > PDH and last close < PDH → `PDH swept, closed back inside`.
- Today low < PDL and last close > PDL → `PDL swept, closed back inside`.
- Today close > PDH → `PDH breakout held`.
- Today close < PDL → `PDL breakdown held`.

A touch alone is not a signal. The close back inside or the held breakout is the
confirmation.

---

## Integration

### Scanner

`scan_symbol(..., daily=ctx)` attaches the context to `Setup` and adds:

- `+1` confluence if the setup aligns with the daily bias.
- `+1` confluence if entry sits on a prior daily/session level.
- `+6 / -6` score for aligned / opposed bias.
- `+5` score when entry is on a mapped level.

`setup_features()` writes the daily values into the adaptive feature vector:
`daily_bias`, `daily_bias_strength`, `daily_aligned`, `daily_trend`,
`daily_range_pct`, `daily_close_pos`, `daily_body_pct`, `daily_upper_wick`,
`daily_lower_wick`, `daily_sweep`, `daily_gap`, `daily_level_confluence` and
`daily_level_distance`.

### Risk manager

Target priority is now:

1. Nearest eligible `DailyContext` level.
2. Nearest confirmed daily swing.
3. Value-area extension.
4. Remaining-ADR projection.

Every candidate still has to clear `min_target_pips = 100`, fit under
`max_target_adr = 1.5 × ADR`, and pay at least `1.8R`. The plan stores
`daily_bias` and `daily_line`.

A target is rejected when the nearest level **ahead** of the trade is inside
`daily_level_buffer × ADR` — default `20%`. This prevents publishing a 100-pip
target that first has to fight through the prior POC or PDH.

### Telegram

The confirmed message carries one compact line:

```
📊 DAILY: BULLISH BIAS | PDH 1.02000 | PDL 0.98000 | POC 1.00000 | ADR USED 72%
```

No debug counters, model names, or confidence internals.

### Persistence

`daily_line` is stored on both `pending_signals` and `signals`. The pending row
keeps the exact daily map that existed at detection time. When the 5-minute
retest confirms, the same line is published and archived.

---

## Point-in-time rules

- Use only bars whose timestamp is strictly before the newest intraday date.
- Use only daily bars strictly before the newest intraday date.
- No future swing, no current-day high/low in the prior-day profile.
- The live sweep state may use today's completed bars, but confirmation still
  comes from the 5-minute absorption retest.

---

## Validation

`verify_daily_context.py` checks:

- The prior day, not today, supplies PDH/PDL.
- POC/VAH/VAL and prior VWAP are present.
- Bias, sweep, gap, level confluence and target selection work.
- The scanner attaches and scores the context.
- The risk engine selects `Daily PDH` when it is the first eligible shelf.
- A level directly ahead is a warning, not a veto.
- Telegram renders the daily line and the macro warning.
- Pending confirmation carries `daily_line` into the published signal and DB.

---

## Sources

- Day Trading Toolkit — prior-day high/low breakout mechanics.
- Trading Edges — ICT daily bias and prior-day liquidity.
- NinjaTrader — daily bias construction.
- Quantum Algo — multi-timeframe alignment.
- Investopedia — pivot-point construction.
- Marshall, Young & Rose (2006), *Journal of Banking & Finance* — candle
  patterns alone have no value after costs; location and confirmation matter.
