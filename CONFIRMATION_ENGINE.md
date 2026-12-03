# Confirmation Engine

## Signal lifecycle

1. **Detect** — absorption plus the soft VWAP bias passes. Sweep, daily bias,
   daily levels and macro divergence are logged as context, never blockers.
2. **Stage** — the setup is written to `pending_signals`, not Telegram.
   - `ts_utc`, entry, stop, dynamic 100+ pip TP ladder, derived R multiples,
     features, absorption extreme, and the `daily_line` captured at detection.
3. **Retest** — every live block checks pending rows after 5 minutes.
   - Long: any 15m low at or below the absorption low before confirmation = fakeout.
   - Short: any 15m high at or above the absorption high before confirmation = fakeout.
4. **Confirm** — retest held for 5+ minutes: publish the JTECH confirmed message,
   insert an `OPEN` row in `signals`, mark the pending row `CONFIRMED`.
5. **Fakeout** — extreme breached: mark `DISCARDED`, record a `fakeout` outcome at
   `-0.5R`, and feed the features to the adaptive engine.
6. **Grade** — confirmed signals are scored with partial fills: TP1 books its
   weight and moves the runner to breakeven, TP2-TP4 add their weights, and a
   pre-TP1 stop is `-1.0R`. This keeps a 100+ pip ladder from being graded as a
   flat first-target win.

## Why the workflow self-dispatches

GitHub's `*/5` scheduler was observed throttling this repository to roughly one
scheduled run every two hours. The workflow therefore runs a four-minute live
block (`--live --interval 5 --group-size 8`) and dispatches the next block with
the repository `GITHUB_TOKEN` before exiting. The `*/5` cron remains as a
watchdog if the chain ever breaks.

Each block:
- scans the basket in rotating groups of eight every five seconds,
- checks pending absorptions on every group,
- commits `heavy_tank.db` and `adaptive_engine.pkl` to `main` before the next
  block starts.

## Manual controls

- `test_signal=true` — broadcast a format preview and stop; no chain.
- `manual_scan=true` — one forced scan pass, no persistence, no chain.
- `forced_live=true` — one forced live block that cancels the current live block,
  persists any pending signal, then resumes the normal chain so the 5-minute
  retest can confirm it.
- `force=true` — bypass kill zones for that block.
- `chain=false` — run one block and stop; used for maintenance.
