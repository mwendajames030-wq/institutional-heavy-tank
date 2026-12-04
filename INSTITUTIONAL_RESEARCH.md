# Institutional Build — Research Notes

## 1. Institutional order-flow absorption

Absorption is heavy aggressive volume that fails to move price. Delta (market
buying minus market selling) prints large, but the candle closes with a small
range because passive limit orders are filling the other side. Detection stack
used here:

- Volume Z-score against the prior 20 bars (current bar excluded from its own
  baseline), trigger at `Z >= 1.5`.
- Range compression: candle range `< 0.5x` its rolling average.
- Close location inside the bar decides who won: upper half = demand absorbed
  selling (bullish), lower half = supply absorbed buying (bearish).
- Optional context from a prior liquidity sweep. Absorption at a swept level is
  stronger, but a missing sweep no longer blocks the signal.

FX feeds often report zero volume. The scanner then uses an inverse-range
compression proxy and marks the setup as proxy-backed rather than pretending the
volume is real.

## 2. VWAP as intraday bias

VWAP is the institutional execution benchmark: it is the average price paid by
volume, so desks treat it as fair value for the session. Price above session
VWAP means buyers are in control of the auction; below means sellers are. The
scanner resets VWAP at the UTC day boundary and treats it as a soft bias: aligned
absorption earns full confidence, opposed absorption is accepted with a
confidence penalty and a warning. The structural fallback uses H1 VWAP as a
direction filter, so counter-trend entries still need a clean SMC reaction.

## 3. Volume Profile: POC / VAH / VAL

- Build a histogram of volume by price across the lookback.
- **POC** = bin with the highest volume (the fairest price).
- **Value Area** = expand outward from POC, adding the larger neighbouring bin
  until ~70% of total volume is enclosed.
- **VAH / VAL** = upper and lower edges of that value area.

For FX, tick volume or the compression proxy replaces contract volume. Daily
VAH/VAL are one of three profit references, not the whole target model:

- **Daily structure** — nearest confirmed swing high/low beyond entry.
- **Value-area extension** — VAH/VAL, projected one value-area width when price
  has already accepted outside value.
- **ADR projection** — a fraction of the remaining daily average true range.

The chosen target is the nearest real liquidity pool beyond the structural stop,
not a forced round-R level. `target_mapper.py` ranks PDH/PDL, PWH/PWL, session
highs/lows, swing points, order blocks and fair value gaps by distance, then
assigns TP1–TP3 to the nearest pools. TP1 must pay more than the stop distance or
the trade aborts. A large run ahead can collapse to one final pool and trail.

## 4. Options flow as an FX leading indicator

FX options desks read 25-delta risk reversals, implied-vol skew and gamma
exposure. A put-heavy skew (bids for downside protection) usually precedes
spot weakness; call-heavy skew precedes strength. Retail data feeds rarely
expose FX option surfaces, so this build uses the standard liquid proxy:

- **DXY % change** — dollar demand / supply.
- **US10Y % change** — rate differential pressure on the dollar.

If the dollar or yields are moving against the setup's required currency leg,
the candidate is discarded. This is explicitly a proxy, not true option-surface
data.

## 5. River ADWIN + Hedge ensemble

- **ADWIN** keeps a variable-length window and detects distribution change
  (concept drift) with theoretical false-positive guarantees. One detector per
  engine and per symbol.
- **Hedge** (multiplicative weights) runs several online regressors and
  multiplies each expert's weight by `exp(-eta * loss)` after every resolved
  trade. Better experts dominate; bad experts fade to zero.
- Outcomes are R-multiples, so the model learns expectancy rather than win rate.
- State is pickled to `adaptive_engine.pkl` after every update and restored on
  startup, which is what makes GitHub Actions stateless runs remember history.

## 6. Prior-day context as location, not trigger

The completed daily candle is a map, not an entry. Tested candle patterns have
no standalone edge after costs (Marshall, Young & Rose, 2006, 26 patterns on the
Dow 1992–2002), and a PDH/PDL touch happens by chance often enough that the touch
alone is noise. What survives is **location + reaction**:

- The last completed daily candle defines PDH, PDL, PDC, PDO and body/wick
  anatomy.
- The prior week and prior month define the larger liquidity pools.
- The prior day POC/VAH/VAL and prior VWAP define the accepted value area.
- A close back inside a swept prior high/low is a failed auction; a close
  outside and a held first pullback is acceptance.
- ADR20 is context for how much range is left; it no longer caps the target or
  forces a 100-pip ladder.

The live 15m absorption plus soft VWAP bias remains the primary trigger; the
structural SMC fallback covers clean entries when no absorption prints. The
daily layer changes location, confidence, target selection, and the Telegram
message. It never creates a signal on its own and no longer blocks one.

## Sources

- Quantum Algo — reading institutional order flow (volume, delta, footprint).
- Quantum Algo — VWAP intraday setups used by institutions.
- OneTradeJournal / New Hope — POC, value area, VAH/VAL calculation.
- Offbeat Forex — average daily range table for 28 FX pairs, gold, silver.
- Investopedia — ATR formula and Chandelier Exit trailing stops.
- Alpha Algo Trading — ATR stop-loss with multiple take-profit targets.
- FuturesHive / TradingView — POC, VAH, VAL, value-area extension, HVN/LVN.
- Edge Forex — risk reversals and FX option sentiment.
- River documentation — ADWIN API and online regression ensembles.
- Day Trading Toolkit — prior-day high/low breakout mechanics.
- Trading Edges — ICT daily bias and prior-day liquidity.
- NinjaTrader — daily bias construction.
- Marshall, Young & Rose (2006), *Journal of Banking & Finance* — candle-pattern
  profitability after transaction costs.
- `DAILY_CONTEXT.md` — formulas and integration contract for the daily map.
