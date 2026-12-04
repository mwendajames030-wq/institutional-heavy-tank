# Confirmation Engine

## Signal lifecycle

Every pass runs two independent stages, in this order:

1. **Scan** — fresh OHLCV is fetched for the active basket and
   `scanner.scan_for_absorption()` runs on every pass, even when
   `pending_signals` is empty. The scanner is never gated by the queue.
2. **Confirm** — `process_pending_signals()` checks every pending row after the
   scan. Both stages always run; there is no `if pending: ... else: ...` branch.

Inside the scan:

1. **Detect** — the primary path is absorption plus the soft VWAP bias. When no
   absorption is present, the structural path uses H1 bias + a fresh BOS/CHoCH +
   an OB/FVG reaction + at least one of a liquidity sweep, CVD divergence or ATR
   expansion. Sweep, daily bias, daily levels and macro divergence are logged as
   context, never blockers.
2. **Stage** — an eligible setup is written to `pending_signals`, not Telegram.
   New hits append to the queue and stack alongside older pending rows.
   - `ts_utc`, entry, stop, the 1–3 liquidity-mapped TPs with pool labels and
     derived R multiples, features, trigger extreme, and the `daily_line`
     captured at detection.
3. **Retest** — every live block checks pending rows after 5 minutes.
   - Long: any 15m low at or below the trigger low before confirmation = fakeout.
   - Short: any 15m high at or above the trigger high before confirmation = fakeout.
   - Structural invalidation: a 15m close back through the stored order-block /
     sweep anchor discards the row even if the wick never tagged the buffered stop.
4. **Confirm** — retest held for 5+ minutes: publish the JTECH confirmed message,
   insert an `OPEN` row in `signals`, mark the pending row `CONFIRMED`.
5. **Fakeout** — trigger extreme or structural anchor breached: mark `DISCARDED`,
   record a `fakeout` outcome at `-0.5R`, and feed the features to the adaptive
   engine.
6. **Grade** — confirmed signals are scored with partial fills: TP1 books 50%
   and moves the runner to breakeven; after TP2 the runner trails the most recent
   M15 swing; a single-pool plan trails from the start. A stop before TP1 records
   the actual stop R, not a blanket `-1.0R`.

## Why the workflow self-dispatches

GitHub's `*/5` scheduler was observed throttling this repository to roughly one
scheduled run every two hours. The workflow therefore runs a four-minute live
block (`--live --interval 5 --group-size 8`) and dispatches the next block with
the repository `GITHUB_TOKEN` before exiting. The `*/5` cron remains as a
watchdog if the chain ever breaks.

Each block:
- scans the basket in rotating groups of eight every five seconds,
- checks pending setups on every group,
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
