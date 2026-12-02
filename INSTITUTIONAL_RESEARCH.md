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
- Confirmation from a prior liquidity sweep, because absorption at a swept
  level is where institutional inventory actually changes hands.

FX feeds often report zero volume. The scanner then uses an inverse-range
compression proxy and marks the setup as proxy-backed rather than pretending the
volume is real.

## 2. VWAP as intraday bias

VWAP is the institutional execution benchmark: it is the average price paid by
volume, so desks treat it as fair value for the session. Price above session
VWAP means buyers are in control of the auction; below means sellers are. The
scanner resets VWAP at the UTC day boundary and refuses longs below VWAP and
shorts above it. This removes counter-trend absorption entries that look clever
on a candle but fight the session's cost basis.

## 3. Volume Profile: POC / VAH / VAL

- Build a histogram of volume by price across the lookback.
- **POC** = bin with the highest volume (the fairest price).
- **Value Area** = expand outward from POC, adding the larger neighbouring bin
  until ~70% of total volume is enclosed.
- **VAH / VAL** = upper and lower edges of that value area.

For FX, tick volume or the compression proxy replaces contract volume. Daily
VAH/VAL are used as the profit target: long targets VAH, short targets VAL.
If the next value-area edge is under 5R away, the trade is aborted instead of
inventing a target.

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

## Sources

- Quantum Algo — reading institutional order flow (volume, delta, footprint).
- Quantum Algo — VWAP intraday setups used by institutions.
- OneTradeJournal / New Hope — POC, value area, VAH/VAL calculation.
- Edge Forex — risk reversals and FX option sentiment.
- River documentation — ADWIN API and online regression ensembles.
