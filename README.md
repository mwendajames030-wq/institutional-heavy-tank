# Institutional Heavy Tank

> AI-driven institutional forex trading system — absorption, SMC confluence,
> soft VWAP bias, pending 5-minute confirmation, dynamic risk, and Telegram delivery.

Heavy Tank is a **signal generation and risk engine**, not a blind bot. Its primary
trigger is institutional absorption with a soft VWAP bias. When no absorption is
present, a structural SMC trigger takes over: H1 bias, a fresh BOS/CHoCH, an
OB/FVG reaction, and at least one of a liquidity sweep, CVD divergence or ATR
expansion. Liquidity sweeps, market structure, fair value gaps, order blocks,
daily context and macro divergence are logged as supporting or opposing context
instead of hard vetoes. Every idea starts at a 1% bootstrap risk budget, then
moves to Quarter Kelly after 20 resolved trades. Signals publish only after the
trigger extreme holds for five minutes. Live order placement is gated behind
`DRY_RUN=false` and an MT5 broker connection.

---

## Architecture

```
                 ┌────────────┐
   OHLCV  ──────▶│ data_feed  │◀── MT5 → biquote.io → yfinance (fallback chain)
                 └─────┬──────┘
                       ▼
                 ┌────────────┐   swings · BOS/CHoCH · FVG · OB · sweeps · VP
                 │  scanner   │──────────────────────────────────────────────┐
                 └─────┬──────┘                                              │
                       ▼                                                     │
                 ┌────────────┐   BVC delta · CVD · absorption · iceberg     │
                 │ order_flow │──────────────────────────────────────────────┤
                 └─────┬──────┘                                              │
                       ▼                                                     ▼
                 ┌────────────┐   ATR structural stop · liquidity TP map    │
                 │risk_manager│   1-3 liquidity TPs · 1% bootstrap / Kelly    │
                 └─────┬──────┘                                              │
                       ▼                                                     ▼
                 ┌──────────────┐  5m retest  ┌─────────────────┐   ┌──────────┐
                 │ pending_signals│──────────▶│ telegram_notifier│──▶│ Telegram │
                 └──────────────┘             └─────────────────┘   └──────────┘
                       │                                                      
                       ▼                                                      
                 ┌──────────────┐
                 │ SQLite audit │
                 └──────────────┘
```

### Module map

| File | Responsibility |
|---|---|
| `config.py` | Immutable settings from env; kill zones, risk envelope, symbols. |
| `data_feed.py` | OHLCV with graceful degradation: MT5 → biquote.io → yfinance. |
| `daily_context.py` | Prior day/week/month levels, POC/VAH/VAL, VWAP, sessions, bias, sweep state, target map. |
| `scanner.py` | Absorption or SMC confluence trigger + soft VWAP bias + context notes → `Setup`. |
| `order_flow.py` | BVC delta, CVD, divergence, absorption, iceberg heuristic. |
| `ai_brain.py` | Optional news/macro/LLM research layer; no longer on the signal path. |
| `risk_manager.py` | ATR structural stop, liquidity target map, 1% bootstrap → Quarter Kelly sizing → `TradePlan`. |
| `target_mapper.py` | ERL/IRL pool discovery and nearest-pool TP assignment (PDH/PDL, sessions, swings, OB, FVG). |
| `telegram_notifier.py` | Formatted signal dispatch and 6-hour ops heartbeat via Bot API. |
| `main.py` | Kill-zone gate → scan → risk → pending 5m retest → Telegram → SQLite log. |

---

## Research notes (what informed the design)

**Smart-Money-Concepts detection.** The SMC ecosystem in Python is fragmented
(`smartmoneyconcepts`, `pyvsmc`, `smc-engine`, `ict-smc-detector`). The recurring
correctness lessons drove this implementation:

- *Confirm structure on close, not wick* — otherwise a stop-run is misread as a
  break. Heavy Tank's `detect_structure` only breaks on a close beyond the
  protected swing.
- *Point-in-time swings only* — a fractal swing that needs future bars must not be
  used before it is confirmed. `find_swings` returns confirmed indices.
- *Mitigation matters* — an unmitigated FVG from 3 weeks ago is a different signal
  from a fresh one. `Zone.mitigated` tracks first re-entry.

**Order flow without tick data.** Retail forex rarely exposes aggressor-side
ticks, so Heavy Tank uses **Bulk Volume Classification** (Easley, López de Prado
& O'Hara, 2012): standardise each bar's return, map it through the normal CDF to
estimate the buy fraction, and derive signed delta. This correlates ~0.85–0.95
with true tick-rule delta on liquid intraday bars — sufficient for regime and
divergence reading. Absorption = heavy volume + near-zero net delta + narrow
body (passive side defending). An iceberg is modelled as repeated absorption in a
tight band (a level refilling).

The absorption search window is twelve closed M15 bars, not five. A valid
absorption does not expire just because five candles printed; the scanner only
rejects it when price has already moved more than `1.5 * ATR(14)` away from the
absorbing close. VWAP is a soft bias: an opposed VWAP lowers confidence instead
of vetoing the setup. When no absorption is present, the structural path takes
over with H1 bias, a fresh BOS/CHoCH, an OB/FVG reaction, and at least one of a
liquidity sweep, CVD divergence or ATR expansion.

**Daily map + volume profile.** The last completed daily candle supplies
PDH/PDL/PDC/PDO, prior-week and prior-month extremes, prior-day POC/VAH/VAL,
prior VWAP, Asia/London/New York extremes, the opening range, ADR20, candle
anatomy, bias, and sweep/gap state. See `DAILY_CONTEXT.md`. The 15m absorption
and soft VWAP bias are the primary trigger; the structural SMC path (H1 bias +
fresh BOS/CHoCH + OB/FVG reaction + confirmation) is the fallback when no
absorption prints. The daily layer is location and target context only. If it
opposes the trade, Telegram carries a macro warning instead of blocking the
signal.

**Liquidity targets.** `target_mapper.py` scans external range liquidity
(PDH/PDL, PWH/PWL, session highs/lows) and internal range liquidity (swing
points, order blocks, fair value gaps), sorts pools by distance, and assigns
TP1–TP3 to the nearest pools. TP1 must clear the structural stop by at least
1:1; if the nearest pool is inside 1:1, the next pool is considered, and if
none qualify the plan is rejected as an insufficient liquidity target. A level
directly ahead inside 20% of ADR is logged as a warning, not treated as a veto.

**Online learning.** [River](https://github.com/online-ml/river) provides
incremental models (`learn_one` / `predict_proba_one`). The `OnlineEdgeModel`
wraps a standardised logistic regression, predicts P(win) per setup, and updates
on resolution — no retraining jobs.

**Prop-desk execution rhythm.** Kill zones in UTC (London open 07–10, NY AM
12–15, overlap 12–16) reflect when liquidity is deepest and liquidity sweeps are
most reliable. Outside those windows the tank idles instead of paying spread for
noise.

**Macro feed.** DXY and US10Y are fetched best-effort (yfinance `DX-Y.NYB`,
`^TNX`; biquote also serves `DXY`). Their short-window % change is carried as
context in the signal narrative; it no longer vetoes a trade.

---

## Quick start

```bash
git clone https://github.com/mwendajames030-wq/institutional-heavy-tank.git
cd institutional-heavy-tank
python -m venv .venv && source .venv/bin/activate

# MetaTrader5 is Windows-only; on Linux/macOS install the rest:
pip install pandas numpy scikit-learn river ta requests python-dotenv
# optional: pip install langchain langchain-community openai yfinance

cp .env.example .env        # fill TELEGRAM_*, OPENAI_*, MT5_*
```

### Run

```bash
# one pass, ignore kill zones (dev)
python main.py --once --ignore-session --symbols EURUSD,XAUUSD --verbose

# production loop, 5-minute cadence, kill-zone gated
python main.py --loop --interval 300
```

### Configuration

All knobs live in `config.py` and are overridable via `.env`:

| Variable | Meaning |
|---|---|
| `DRY_RUN=true` | Emit signals only, never place live orders (default). |
| `ACCOUNT_BALANCE` | Equity used for lot sizing when MT5 is absent. |
| `MAX_RISK_PER_TRADE` | Hard cap on equity risked per idea (default `0.01`). |
| `HEARTBEAT_HOURS` | Telegram ops heartbeat interval (default `6`). |
| `DAILY_LEVEL_BUFFER` | Warn when a level sits inside this fraction of ADR (default `0.20`). |
| `TELEGRAM_BOT_TOKEN` / `TELEGRAM_CHAT_ID` | Signal routing. |
| `OPENAI_API_KEY` / `OLLAMA_BASE_URL` | LLM reviewer (optional). |

---

## Signal format

```
⚡ JTECH INSTITUTIONAL CONFIRMED ⚡
EURUSD  •  BUY  •  15m
🔥 ABSORPTION CONFIRMED AFTER 5M RETEST.
⏱ CONFIRMED AFTER: 5.0 min of 5m retest
📊 DAILY: BULLISH BIAS | PDH 1.09200 | PDL 1.07800 | POC 1.08350 | ADR USED 68%

🎯 ENTRY: 1.08420
🛑 STOP LOSS: 1.08100
🏁 TARGET: 1.10420  •  200 PIPS  •  Previous Week High

💰 TAKE PROFITS
🥇 TP1  1.08950  •  +107 pips  •  1:3.34  •  Asian Session High
🥈 TP2  1.09680  •  +228 pips  •  1:7.13  •  Previous Day High
🥉 TP3  1.10420  •  +332 pips  •  1:10.38  •  Previous Week High
🔄 TRAIL: SL to breakeven after TP1; trail M15 swing after TP2
```

---

## Safety model

- **Bootstrap risk.** The first 20 resolved trades use a fixed 1% baseline
  risk. This avoids letting a thin, unproven Kelly estimate size the book.
- **Quarter Kelly.** After 20 resolved trades, risk is `0.25 * f*`, where
  `f* = (b*p - q) / b`. Through 50 trades, a Kelly result at or below 0.1%
  floors at 0.25%. After 50 trades, a non-positive edge sizes to zero.
- **ATR volatility targeting.** Once Kelly is in control, position size is cut
  to 75% at `1.25x` the 20-period average ATR and to 50% at `1.5x`.
- **Six-hour heartbeat.** Telegram receives active scan count, open signals,
  pending confirmations, and the top rejection reasons every six hours.
- **Structural stops.** The stop sits beyond the recent M15 order block, sweep
  extreme, or trigger extreme, plus a `1.5 * ATR(14)` buffer. A close back
  through the structural anchor invalidates the pending trade.
- **Hard risk cap.** `validate_plan` rejects anything above
  `max_risk_per_trade` after sizing.
- **Deduplication.** Identical `(symbol, direction)` signals are suppressed for
  60 minutes.
- **Dry-run default.** `DRY_RUN=true` until explicitly disabled.
- **Fault isolation.** A failure on one symbol is logged and the loop continues;
  missing network/data yields an empty frame, never a crash.

---

## Disclaimer

Trading carries substantial risk of loss. Heavy Tank is research and tooling; you
are responsible for every order you place. Test on demo before anything else.
