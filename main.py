"""
main.py
=======
The execution loop for the Institutional Heavy Tank.

Pipeline per pass (one pass = one "tick" of the tank):

    Fetch OHLCV  ->  Absorption/VWAP Scan  ->  Session Gate  ->  Risk Plan
                ->  Pending Queue  ->  Pending 5m Retest  ->  Telegram  ->  SQLite

The scan and the pending confirmation are independent stages. Both run on every
pass. A non-empty confirmation queue never stops the scanner from looking for
new absorption.

Everything is side-effect-guarded:
    * `DRY_RUN=true` (default) emits signals but never places live orders.
    * No daily-loss circuit breaker: position size is scaled by the math
      (Quarter Kelly x ATR volatility targeting) rather than switched off.
    * Signals are de-duplicated per (symbol, direction) for a cool-down window so
      a single stale setup cannot spam the channel.

Run modes:
    python main.py --once                 # single pass, then exit
    python main.py --loop --interval 300  # continuous, 5-minute cadence
    python main.py --once --symbols EURUSD,XAUUSD
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import logging
import signal as os_signal
import sqlite3
import sys

import pandas as pd
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

from adaptive import AdaptiveEngine
from config import (
    CRYPTO_PRIORITY_ZONE,
    GOLD_KILL_ZONES,
    KILL_ZONES,
    MACRO_WINDOW_END_MIN,
    MACRO_WINDOW_START_MIN,
    Settings,
    load_settings,
)
from daily_context import build_daily_context
from data_feed import get_macro_snapshot, get_ohlcv
from order_flow import analyse_flow
from risk_manager import (
    build_trade_plan,
    pips_between,
    pip_size,
    tp_weights_for_count,
    trailing_stop,
    validate_plan,
)
from scanner import atr, find_swings, scan_for_absorption, setup_features
from telegram_notifier import send_heartbeat, send_trade_signal

log = logging.getLogger("heavy_tank")

# --------------------------------------------------------------------------- #
#  Persistence
# --------------------------------------------------------------------------- #
SCHEMA = """
CREATE TABLE IF NOT EXISTS signals (
    id           INTEGER PRIMARY KEY AUTOINCREMENT,
    ts_utc       TEXT NOT NULL,
    symbol       TEXT NOT NULL,
    direction    TEXT NOT NULL,
    timeframe    TEXT NOT NULL,
    entry        REAL NOT NULL,
    stop_loss    REAL NOT NULL,
    take_profits TEXT NOT NULL,     -- JSON array
    tp_labels    TEXT,              -- JSON array of liquidity-pool names
    tp1          REAL,
    tp2          REAL,
    tp3          REAL,
    tp4          REAL,
    setup_type   TEXT,              -- e.g. JUDAS SWING / Standard Sweep
    status       TEXT DEFAULT 'OPEN',
    lots         REAL NOT NULL,
    risk_pct     REAL NOT NULL,
    score        INTEGER NOT NULL,
    confidence   REAL NOT NULL,
    reasoning    TEXT NOT NULL,
    daily_line   TEXT,
    dry_run      INTEGER NOT NULL,
    features     TEXT,              -- JSON of the adaptive feature vector
    outcome      TEXT,              -- NULL until resolved (win/loss/breakeven)
    resolved_ts  TEXT
);
CREATE TABLE IF NOT EXISTS trade_outcomes (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    ts_utc      TEXT NOT NULL,
    signal_id   INTEGER,
    symbol      TEXT NOT NULL,
    direction   TEXT NOT NULL,
    outcome     TEXT NOT NULL,      -- win / loss / breakeven
    r_multiple  REAL NOT NULL,
    features    TEXT,
    notes       TEXT,
    FOREIGN KEY (signal_id) REFERENCES signals(id)
);
CREATE TABLE IF NOT EXISTS pending_signals (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    ts_utc        TEXT NOT NULL,
    symbol        TEXT NOT NULL,
    direction     TEXT NOT NULL,
    timeframe     TEXT NOT NULL,
    entry         REAL NOT NULL,
    stop_loss     REAL NOT NULL,
    take_profits  TEXT NOT NULL,
    tp_labels     TEXT,
    tp_rrs        TEXT NOT NULL,
    lots          REAL NOT NULL,
    risk_pct      REAL NOT NULL,
    score         INTEGER NOT NULL,
    confidence    REAL NOT NULL,
    reasoning     TEXT NOT NULL,
    daily_line    TEXT,
    setup_type    TEXT,
    features      TEXT,
    extreme       REAL NOT NULL,
    trigger_price REAL NOT NULL,
    session_label TEXT,
    insight       TEXT,
    status        TEXT DEFAULT 'PENDING',
    confirmed_ts  TEXT,
    notes         TEXT
);
CREATE TABLE IF NOT EXISTS events (
    id      INTEGER PRIMARY KEY AUTOINCREMENT,
    ts_utc  TEXT NOT NULL,
    level   TEXT NOT NULL,
    message TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS rejections (
    id      INTEGER PRIMARY KEY AUTOINCREMENT,
    ts_utc  TEXT NOT NULL,
    symbol  TEXT NOT NULL,
    reason  TEXT NOT NULL
);
"""

_SIGNAL_COOLDOWN_MIN = 60


class Store:
    def __init__(self, path: str):
        self.path = path
        self.conn = sqlite3.connect(path)
        self.conn.row_factory = sqlite3.Row
        self.conn.executescript(SCHEMA)
        self._migrate()
        self.conn.commit()

    def _migrate(self) -> None:
        """Add columns introduced after an older DB was created."""
        cols = {row["name"] for row in self.conn.execute("PRAGMA table_info(signals)")}
        additions = {
            "features": "TEXT",
            "tp_labels": "TEXT",
            "tp1": "REAL",
            "tp2": "REAL",
            "tp3": "REAL",
            "tp4": "REAL",
            "setup_type": "TEXT",
            "status": "TEXT DEFAULT 'OPEN'",
            "daily_line": "TEXT",
        }
        for name, ddl in additions.items():
            if name not in cols:
                self.conn.execute(f"ALTER TABLE signals ADD COLUMN {name} {ddl}")

        pending_cols = {
            row["name"] for row in self.conn.execute("PRAGMA table_info(pending_signals)")
        }
        if "daily_line" not in pending_cols:
            self.conn.execute("ALTER TABLE pending_signals ADD COLUMN daily_line TEXT")
        if "tp_labels" not in pending_cols:
            self.conn.execute("ALTER TABLE pending_signals ADD COLUMN tp_labels TEXT")

        # Backfill TP columns and status for rows written before this schema.
        rows = self.conn.execute(
            "SELECT id, take_profits, outcome, status, tp1, tp2, tp3, tp4 FROM signals"
        ).fetchall()
        for row in rows:
            tps: list[float] = []
            try:
                tps = [float(x) for x in json.loads(row["take_profits"] or "[]")]
            except (TypeError, ValueError):
                pass
            updates = {}
            for i in range(4):
                key = f"tp{i + 1}"
                if row[key] is None and i < len(tps):
                    updates[key] = tps[i]
            if row["status"] is None:
                updates["status"] = "OPEN" if row["outcome"] is None else row["outcome"].upper()
            if updates:
                assignments = ", ".join(f"{k}=?" for k in updates)
                self.conn.execute(
                    f"UPDATE signals SET {assignments} WHERE id=?",
                    (*updates.values(), row["id"]),
                )
        self.conn.commit()

    def log_event(self, level: str, message: str) -> None:
        self.conn.execute(
            "INSERT INTO events (ts_utc, level, message) VALUES (?, ?, ?)",
            (datetime.now(timezone.utc).isoformat(), level, message),
        )
        self.conn.commit()

    def last_event_ts(self, level: str) -> datetime | None:
        row = self.conn.execute(
            "SELECT ts_utc FROM events WHERE level=? ORDER BY id DESC LIMIT 1",
            (level,),
        ).fetchone()
        if row is None:
            return None
        try:
            stamp = datetime.fromisoformat(row["ts_utc"])
        except (TypeError, ValueError):
            return None
        return stamp if stamp.tzinfo is not None else stamp.replace(tzinfo=timezone.utc)

    def log_rejection(self, symbol: str, reason: str) -> None:
        self.conn.execute(
            "INSERT INTO rejections (ts_utc, symbol, reason) VALUES (?, ?, ?)",
            (datetime.now(timezone.utc).isoformat(), symbol, reason),
        )
        self.conn.commit()

    def top_rejections(self, since_iso: str, limit: int = 5) -> list[tuple[str, int]]:
        rows = self.conn.execute(
            """SELECT reason, COUNT(*) AS hits FROM rejections
               WHERE ts_utc >= ? GROUP BY reason
               ORDER BY hits DESC, reason ASC LIMIT ?""",
            (since_iso, limit),
        ).fetchall()
        return [(row["reason"], int(row["hits"])) for row in rows]

    def count_open(self) -> int:
        row = self.conn.execute(
            "SELECT COUNT(*) AS n FROM signals WHERE status='OPEN'"
        ).fetchone()
        return int(row["n"]) if row else 0

    def count_resolved_trades(self) -> int:
        row = self.conn.execute(
            "SELECT COUNT(*) AS n FROM signals WHERE outcome IS NOT NULL"
        ).fetchone()
        return int(row["n"]) if row else 0

    def log_signal(self, **kw) -> int:
        tps = [float(x) for x in kw["take_profits"]]
        padded = (tps + [None, None, None, None])[:4]
        cur = self.conn.execute(
            """INSERT INTO signals
               (ts_utc, symbol, direction, timeframe, entry, stop_loss, take_profits,
                tp_labels, tp1, tp2, tp3, tp4, setup_type, status,
                lots, risk_pct, score, confidence, reasoning, daily_line,
                dry_run, features)
               VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
            (
                datetime.now(timezone.utc).isoformat(),
                kw["symbol"], kw["direction"], kw["timeframe"], kw["entry"],
                kw["stop_loss"], json.dumps(tps),
                json.dumps(kw.get("tp_labels") or []),
                *padded,
                kw.get("setup_type") or "SMC", "OPEN",
                kw["lots"], kw["risk_pct"], kw["score"], kw["confidence"],
                kw["reasoning"], kw.get("daily_line") or "",
                int(kw["dry_run"]),
                json.dumps(kw.get("features") or {}),
            ),
        )
        self.conn.commit()
        return int(cur.lastrowid)

    # ---- pending absorption signals -------------------------------------- #
    def log_pending(self, **kw) -> int:
        cur = self.conn.execute(
            """INSERT INTO pending_signals
               (ts_utc, symbol, direction, timeframe, entry, stop_loss,
                take_profits, tp_labels, tp_rrs, lots, risk_pct, score, confidence,
                reasoning, daily_line, setup_type, features, extreme,
                trigger_price, session_label, insight, status)
               VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?, 'PENDING')""",
            (
                datetime.now(timezone.utc).isoformat(),
                kw["symbol"], kw["direction"], kw["timeframe"], kw["entry"],
                kw["stop_loss"], json.dumps(kw["take_profits"]),
                json.dumps(kw.get("tp_labels") or []),
                json.dumps(kw["tp_rrs"]), kw["lots"], kw["risk_pct"],
                kw["score"], kw["confidence"], kw["reasoning"],
                kw.get("daily_line") or "",
                kw.get("setup_type") or "Institutional Absorption",
                json.dumps(kw.get("features") or {}), kw["extreme"],
                kw["trigger_price"], kw.get("session_label"),
                kw.get("insight") or "",
            ),
        )
        self.conn.commit()
        return int(cur.lastrowid)

    def pending_all(self) -> list[sqlite3.Row]:
        return self.conn.execute(
            "SELECT * FROM pending_signals WHERE status='PENDING' ORDER BY id"
        ).fetchall()

    def pending_for_symbol(self, symbol: str) -> list[sqlite3.Row]:
        return self.conn.execute(
            "SELECT * FROM pending_signals WHERE symbol=? AND status='PENDING' ORDER BY id",
            (symbol,),
        ).fetchall()

    def resolve_pending(self, pending_id: int, status: str, notes: str = "") -> None:
        stamp = datetime.now(timezone.utc).isoformat()
        self.conn.execute(
            """UPDATE pending_signals
               SET status=?, confirmed_ts=?, notes=? WHERE id=?""",
            (status, stamp, notes, pending_id),
        )
        self.conn.commit()

    def was_recent_pending(self, symbol: str, direction: str, minutes: int = _SIGNAL_COOLDOWN_MIN) -> bool:
        row = self.conn.execute(
            """SELECT ts_utc FROM pending_signals
               WHERE symbol=? AND direction=? AND status IN ('PENDING','CONFIRMED')
               ORDER BY id DESC LIMIT 1""",
            (symbol, direction),
        ).fetchone()
        if not row:
            return False
        try:
            ts = datetime.fromisoformat(row["ts_utc"])
        except ValueError:
            return True
        age = (datetime.now(timezone.utc) - ts).total_seconds() / 60.0
        return age < minutes

    def log_outcome(
        self,
        symbol: str,
        direction: str,
        outcome: str,
        r_multiple: float,
        features: dict | None = None,
        signal_id: int | None = None,
        notes: str = "",
    ) -> int:
        cur = self.conn.execute(
            """INSERT INTO trade_outcomes
               (ts_utc, signal_id, symbol, direction, outcome, r_multiple, features, notes)
               VALUES (?,?,?,?,?,?,?,?)""",
            (
                datetime.now(timezone.utc).isoformat(), signal_id, symbol, direction,
                outcome, r_multiple, json.dumps(features or {}), notes,
            ),
        )
        if signal_id is not None:
            self.conn.execute(
                "UPDATE signals SET outcome=?, resolved_ts=?, status=? WHERE id=?",
                (outcome, datetime.now(timezone.utc).isoformat(), outcome.upper(), signal_id),
            )
        self.conn.commit()
        return int(cur.lastrowid)

    def get_signal(self, signal_id: int) -> sqlite3.Row | None:
        return self.conn.execute(
            "SELECT * FROM signals WHERE id=?", (signal_id,)
        ).fetchone()

    def all_outcomes(self) -> list[sqlite3.Row]:
        return self.conn.execute("SELECT * FROM trade_outcomes ORDER BY id").fetchall()

    def was_recent(self, symbol: str, direction: str, minutes: int = _SIGNAL_COOLDOWN_MIN) -> bool:
        row = self.conn.execute(
            """SELECT ts_utc FROM signals
               WHERE symbol=? AND direction=?
               ORDER BY id DESC LIMIT 1""",
            (symbol, direction),
        ).fetchone()
        if not row:
            return False
        try:
            ts = datetime.fromisoformat(row["ts_utc"])
        except ValueError:
            return False
        age = (datetime.now(timezone.utc) - ts).total_seconds() / 60.0
        return age < minutes

    def close(self) -> None:
        self.conn.close()


# --------------------------------------------------------------------------- #
#  Outcome resolution -> adaptive learning
# --------------------------------------------------------------------------- #
def resolve_open_signals(
    store: Store,
    engine: AdaptiveEngine,
    symbol: str,
    df,
    timeframe: str = "15m",
) -> int:
    """
    Grade every OPEN signal against the bars printed since entry.

    The first barrier touched wins. A stop touch is -1R. A take-profit touch is
    the exact R multiple of that TP level. If the live frame does not reach back
    to the signal timestamp, fresh 15m history is fetched first so old signals
    cannot sit unresolved forever.

    Each resolution is written to `trade_outcomes` and fed straight into the
    adaptive engine, which persists its state after every update.
    """
    if df is None or df.empty:
        return 0

    rows = store.conn.execute(
        "SELECT * FROM signals WHERE symbol=? AND status='OPEN' ORDER BY id",
        (symbol,),
    ).fetchall()
    if not rows:
        return 0

    index = df.index
    fetched = df
    if getattr(index, "tz", None) is not None:
        index_cmp = index.tz_convert("UTC").tz_localize(None)
    else:
        index_cmp = pd.to_datetime(index, utc=True).tz_localize(None)

    resolved = 0
    for row in rows:
        try:
            sig_ts = pd.Timestamp(row["ts_utc"])
            if sig_ts.tzinfo is not None:
                sig_ts = sig_ts.tz_convert("UTC").tz_localize(None)
        except (TypeError, ValueError):
            continue

        # Ensure history actually covers the signal timestamp. A frame that
        # starts within a day of the signal is already the right window.
        if len(index_cmp) == 0 or sig_ts < index_cmp[0] - pd.Timedelta(days=1):
            try:
                from data_feed import get_ohlcv

                fetched = get_ohlcv(symbol, timeframe, 500)
            except Exception as exc:  # noqa: BLE001
                log.warning("%s: history fetch for resolver failed - %s", symbol, exc)
                continue
            if fetched is None or fetched.empty:
                continue
            idx = fetched.index
            index_cmp = (
                idx.tz_convert("UTC").tz_localize(None)
                if getattr(idx, "tz", None) is not None
                else pd.to_datetime(idx, utc=True).tz_localize(None)
            )

        bars = fetched[index_cmp > sig_ts]
        if bars.empty:
            continue

        entry = float(row["entry"])
        sl = float(row["stop_loss"])
        direction = row["direction"].lower()
        is_long = direction == "long"
        stop_dist = abs(entry - sl)
        if stop_dist <= 0:
            continue

        try:
            tp_prices = [float(x) for x in json.loads(row["take_profits"] or "[]")]
        except (TypeError, ValueError):
            continue
        if not tp_prices:
            continue
        tp_rrs = [abs(tp - entry) / stop_dist for tp in tp_prices]

        # Partial-fill grading: each mapped pool pays its weight. After TP1 the
        # runner is risk-free. After TP2 it trails behind the most recent M15
        # swing. A single-pool plan is trailed from the start.
        weights = tp_weights_for_count(len(tp_prices))
        if not weights:
            continue

        outcome: str | None = None
        r_multiple = 0.0
        tp_hit = 0
        realised = 0.0
        active_stop = sl
        runner_at_breakeven = False
        single_target_trail = len(tp_prices) == 1
        note = ""

        for bar_index, bar in enumerate(bars.itertuples()):
            high = float(bar.high)
            low = float(bar.low)

            # Stop is checked before targets on each bar: conservative when a
            # candle spans both sides.
            if is_long:
                stopped = low <= active_stop
                hit_levels = [i for i in range(tp_hit, len(tp_prices)) if high >= tp_prices[i]]
            else:
                stopped = high >= active_stop
                hit_levels = [i for i in range(tp_hit, len(tp_prices)) if low <= tp_prices[i]]

            if stopped:
                runner_r = (
                    (active_stop - entry) / stop_dist
                    if is_long
                    else (entry - active_stop) / stop_dist
                )
                if tp_hit == 0:
                    r_multiple = runner_r
                    if r_multiple > 0.05:
                        outcome = "win"
                    elif r_multiple < -0.05:
                        outcome = "loss"
                    else:
                        outcome = "breakeven"
                    note = (
                        "trailing stop hit before final pool"
                        if single_target_trail
                        else "stopped before TP1"
                    )
                else:
                    remaining = max(0.0, 1.0 - sum(weights[:tp_hit]))
                    r_multiple = realised + remaining * runner_r
                    outcome = (
                        "win" if r_multiple > 0.05
                        else "breakeven" if abs(r_multiple) <= 0.05
                        else "loss"
                    )
                    note = (
                        "runner stopped at trailed M15 swing"
                        if tp_hit >= 2
                        else "runner stopped at breakeven"
                    )
                break

            if hit_levels:
                for i in hit_levels:
                    realised += weights[i] * tp_rrs[i]
                    tp_hit = i + 1
                if tp_hit == 1 and not runner_at_breakeven:
                    active_stop = entry
                    runner_at_breakeven = True
                if tp_hit >= len(tp_prices):
                    outcome, r_multiple = "win", realised
                    note = "all liquidity pools filled"
                    break

            # Trail only after TP2 for a normal ladder, or from the first bar
            # for a single final liquidity pool. Never use future bars.
            if (single_target_trail or tp_hit >= 2) and bar_index < len(bars) - 1:
                prefix = bars.iloc[: bar_index + 1]
                swings = find_swings(prefix, 2)
                wanted = "low" if is_long else "high"
                picked = [s for s in swings if s.kind == wanted]
                if picked:
                    active_stop = trailing_stop(
                        active_stop, float(picked[-1].price), is_long
                    )

        if outcome is None:
            continue

        try:
            features = json.loads(row["features"] or "{}")
        except (TypeError, ValueError):
            features = {}

        drifted = False
        try:
            drifted = engine.update(features, r_multiple, symbol=symbol)
        except Exception as exc:  # noqa: BLE001
            log.exception("%s: adaptive update failed - %s", symbol, exc)
            store.log_event("error", f"{symbol}: adaptive update failed: {exc}")

        store.log_outcome(
            symbol=symbol,
            direction=direction,
            outcome=outcome,
            r_multiple=r_multiple,
            features=features,
            signal_id=int(row["id"]),
            notes=(
                f"auto-resolved from {len(bars)} bars after signal; "
                f"partials={tp_hit}/{len(tp_prices)}; {note}"
            ),
        )
        resolved += 1

        log.info(
            "ENGINE LEARNED | signal=%s %s %s %.2fR | updates=%d drift_events=%d "
            "dominant=%s weights=%s%s",
            row["id"], symbol, outcome.upper(), r_multiple,
            engine.updates, engine.drift_events, engine.dominant_expert,
            {k: round(float(v), 4) for k, v in engine.hedge.weights.items()},
            " | DRIFT" if drifted else "",
        )

    if resolved:
        try:
            engine.save()
        except Exception as exc:  # noqa: BLE001
            log.warning("engine state save failed - %s", exc)

    return resolved


# --------------------------------------------------------------------------- #
#  Pending absorption -> 5-minute confirmation
# --------------------------------------------------------------------------- #
PENDING_CONFIRM_MIN = 5.0
PENDING_MAX_MIN = 30.0
PENDING_FAKEOUT_R = -0.5


def _parse_ts(value: str):
    try:
        ts = pd.Timestamp(value)
    except (TypeError, ValueError):
        return None
    return ts.tz_convert("UTC").tz_localize(None) if ts.tzinfo is not None else ts


def _confirm_pending_row(store: Store, engine: AdaptiveEngine, row, df, dry_run: bool) -> str:
    """Confirm, discard, or wait on one pending absorption. Returns the action."""
    created = _parse_ts(row["ts_utc"])
    if created is None:
        store.resolve_pending(int(row["id"]), "DISCARDED", "invalid timestamp")
        return "discarded"

    now = pd.Timestamp.now(tz="UTC").tz_localize(None)
    elapsed_min = (now - created).total_seconds() / 60.0
    if elapsed_min < PENDING_CONFIRM_MIN:
        return "waiting"
    if elapsed_min > PENDING_MAX_MIN:
        store.resolve_pending(
            int(row["id"]), "DISCARDED",
            f"stale: {elapsed_min:.1f} min without confirmation",
        )
        log.info(
            "PENDING STALE | %s %s | %.1f min without confirmation",
            row["symbol"], row["direction"], elapsed_min,
        )
        return "discarded"

    index = df.index
    index_cmp = (
        index.tz_convert("UTC").tz_localize(None)
        if getattr(index, "tz", None) is not None
        else pd.to_datetime(index, utc=True).tz_localize(None)
    )
    bars = df[index_cmp > created]
    if bars.empty:
        bars = df.tail(1)

    long = row["direction"].lower() == "long"
    extreme = float(row["extreme"])
    if long:
        breached = bool((bars["low"].astype(float) <= extreme).any())
    else:
        breached = bool((bars["high"].astype(float) >= extreme).any())

    try:
        features = json.loads(row["features"] or "{}")
    except (TypeError, ValueError):
        features = {}

    invalidation = float(features.get("invalidation_level", 0.0) or 0.0)
    structure_breached = False
    if invalidation > 0:
        closes = bars["close"].astype(float)
        if long:
            structure_breached = bool((closes < invalidation - 1e-12).any())
        else:
            structure_breached = bool((closes > invalidation + 1e-12).any())

    if breached or structure_breached:
        trigger_label = "absorption" if "Absorption" in (row["setup_type"] or "") else "structure"
        if structure_breached and not breached:
            reason = f"close beyond structural anchor {invalidation:.5f}"
        else:
            reason = f"{trigger_label} extreme {extreme:.5f} breached"
        try:
            engine.update(
                features,
                PENDING_FAKEOUT_R,
                symbol=row["symbol"],
                count_trade=False,
            )
        except Exception as exc:  # noqa: BLE001
            log.exception("%s: fakeout learning failed - %s", row["symbol"], exc)
        store.log_outcome(
            symbol=row["symbol"],
            direction=row["direction"],
            outcome="fakeout",
            r_multiple=PENDING_FAKEOUT_R,
            features=features,
            signal_id=None,
            notes=f"{reason} before 5m confirmation",
        )
        store.resolve_pending(
            int(row["id"]), "DISCARDED",
            f"fakeout: {reason} after {elapsed_min:.1f} min",
        )
        log.info(
            "PENDING DISCARDED | %s %s | %s after %.1f min | engine_updates=%d",
            row["symbol"], row["direction"], reason, elapsed_min, engine.updates,
        )
        return "discarded"

    try:
        tps = [float(x) for x in json.loads(row["take_profits"] or "[]")]
        rrs = [float(x) for x in json.loads(row["tp_rrs"] or "[]")]
        labels = [str(x) for x in json.loads(row["tp_labels"] or "[]")]
    except (TypeError, ValueError):
        store.resolve_pending(int(row["id"]), "DISCARDED", "invalid TP payload")
        return "discarded"

    entry = float(row["entry"])
    setup_type = row["setup_type"] or ""
    hook = (
        None
        if "Absorption" in setup_type
        else "\U0001F525 INSTITUTIONAL CONFLUENCE CONFIRMED AFTER 5M RETEST."
    )
    send_trade_signal(
        symbol=row["symbol"],
        direction=row["direction"],
        entry=entry,
        sl=float(row["stop_loss"]),
        tps=tps,
        reasoning=row["reasoning"],
        tp_rrs=rrs,
        tp_pips=[pips_between(row["symbol"], entry, tp) for tp in tps],
        tp_labels=labels,
        lots=float(row["lots"]),
        risk_pct=float(row["risk_pct"]),
        score=int(row["score"]),
        timeframe=row["timeframe"],
        macro_insight=row["insight"],
        hook=hook,
        pattern=row["setup_type"],
        session_label=row["session_label"],
        daily_line=row["daily_line"],
        confirmed_after_min=elapsed_min,
    )

    sig_id = store.log_signal(
        symbol=row["symbol"],
        direction=row["direction"],
        timeframe=row["timeframe"],
        entry=float(row["entry"]),
        stop_loss=float(row["stop_loss"]),
        take_profits=tps,
        tp_labels=labels,
        lots=float(row["lots"]),
        risk_pct=float(row["risk_pct"]),
        score=int(row["score"]),
        confidence=float(row["confidence"]),
        reasoning=row["reasoning"],
        setup_type=row["setup_type"],
        daily_line=row["daily_line"],
        dry_run=dry_run,
        features=features,
    )
    store.resolve_pending(
        int(row["id"]), "CONFIRMED",
        f"confirmed after {elapsed_min:.1f} min; signal_id={sig_id}",
    )
    log.info(
        "PENDING CONFIRMED | %s %s | %.1f min retest held | signal_id=%s",
        row["symbol"], row["direction"], elapsed_min, sig_id,
    )
    return "confirmed"


def process_pending_signals(store: Store, engine: AdaptiveEngine, cfg: Settings) -> list[dict]:
    """Check every pending setup, regardless of the session gate."""
    confirmed: list[dict] = []
    pending = store.pending_all()
    log.info("PENDING CHECK | %d pending", len(pending))
    for row in pending:
        try:
            created = _parse_ts(row["ts_utc"])
            if created is None:
                continue
            age = (pd.Timestamp.now(tz="UTC").tz_localize(None) - created).total_seconds() / 60.0
            if age < PENDING_CONFIRM_MIN:
                continue
            df = get_ohlcv(row["symbol"], row["timeframe"] or cfg.timeframe, cfg.bars)
            if df is None or df.empty:
                log.warning("%s: no data to confirm pending signal", row["symbol"])
                continue
            action = _confirm_pending_row(store, engine, row, df, cfg.dry_run)
            if action == "confirmed":
                confirmed.append({"id": int(row["id"]), "symbol": row["symbol"]})
        except Exception as exc:  # noqa: BLE001
            log.exception("%s: pending confirmation failed - %s", row["symbol"], exc)
            store.log_event("error", f"{row['symbol']}: pending confirmation failed: {exc}")
    if confirmed:
        try:
            engine.save()
        except Exception as exc:  # noqa: BLE001
            log.warning("engine save after confirmation failed - %s", exc)
    return confirmed


# --------------------------------------------------------------------------- #
#  Session gate (asset-aware)
# --------------------------------------------------------------------------- #
def _base_symbol(symbol: str) -> str:
    s = symbol.upper()
    for suffix in ("=X", "=F", "-USD"):
        if s.endswith(suffix):
            s = s[: -len(suffix)]
    return s


def asset_class(symbol: str) -> str:
    """forex | metals | crypto - drives the dynamic kill-zone map."""
    s = _base_symbol(symbol)
    if symbol.upper().endswith("-USD") or s in {"BTC", "ETH"}:
        return "crypto"
    if s in {"GC", "SI"} or s.startswith(("XAU", "XAG")):
        return "metals"
    return "forex"


def _in_zone(t, session) -> bool:
    return session.start <= t <= session.end


def active_session(symbol: str | None = None, now: datetime | None = None) -> str | None:
    """
    Dynamic kill zones (UTC):
        FOREX  - London 07:00-10:00, New York 12:00-15:00.
        GOLD   - Asian range 00:00-04:00, London sweep 07:00-10:00.
        CRYPTO - 24/7, with the NY AM window flagged as priority.
    """
    now = now or datetime.now(timezone.utc)
    t = now.time()
    cls = asset_class(symbol) if symbol else "forex"

    if cls == "crypto":
        if _in_zone(t, CRYPTO_PRIORITY_ZONE):
            return "Crypto 24/7 - NY AM Priority"
        return "Crypto 24/7"

    zones = GOLD_KILL_ZONES if cls == "metals" else KILL_ZONES
    for session in zones:
        if _in_zone(t, session):
            return session.name
    return None


def in_macro_window(now: datetime | None = None) -> bool:
    """20-minute macro timing: entries only between :50 and :10 past the hour."""
    now = now or datetime.now(timezone.utc)
    return now.minute >= MACRO_WINDOW_START_MIN or now.minute <= MACRO_WINDOW_END_MIN


def _institutional_insight(setup, plan, macro: dict[str, float]) -> str:
    """Narrative insight anchored to the trigger, VWAP, daily map and target."""
    side = "selling" if setup.direction == "short" else "buying"
    bias = "bearish" if setup.direction == "short" else "bullish"
    dxy = float(macro.get("DXY_pct", 0.0))
    yld = float(macro.get("US10Y_pct", 0.0))
    daily = ""
    if setup.daily is not None:
        daily = (
            f"Daily bias {setup.daily.bias.upper()} with PDH {setup.daily.pdh:.5f} "
            f"and PDL {setup.daily.pdl:.5f}. Prior POC {setup.daily.prior_poc:.5f}. "
        )
    target = (
        f"TP1 is {plan.take_profits[0].label} at {plan.take_profits[0].price:.5f}; "
        f"final pool is {plan.target_label} at {plan.target_price:.5f} "
        f"({plan.target_pips:.0f} pips / {plan.runway_rr:.1f}R). "
        f"Daily ADR {plan.adr_pips:.0f} pips. "
        f"DXY {dxy:+.2f}% | US10Y {yld:+.2f}%."
    )
    vwap_text = (
        f"VWAP at {setup.vwap:.5f} confirms {bias} bias. "
        if setup.vwap_aligned
        else f"VWAP at {setup.vwap:.5f} opposed - soft bias accepted. "
    )

    if getattr(setup, "trigger_kind", "absorption") == "structural":
        zone = setup.zones[0] if setup.zones else None
        zone_text = (
            f"{zone.kind.upper()} {zone.bottom:.5f}-{zone.top:.5f}"
            if zone is not None
            else "fresh order flow"
        )
        sweep = (
            f"Liquidity swept at {setup.sweep.level:.5f}. "
            if setup.sweep is not None
            else "No matching sweep; structure carried the trigger. "
        )
        return (
            f"H1 bias {setup.htf_bias.upper()} with price {setup.entry:.5f}. "
            f"{daily}"
            f"Structure anchor at {setup.structure.level:.5f}; price reacting at "
            f"{zone_text}. {sweep}"
            f"{vwap_text}"
            f"{target}"
        )

    sweep = (
        f"Sweep at {setup.sweep.level:.5f} supported the footprint. "
        if setup.sweep is not None
        else "No matching sweep; absorption carried the trigger. "
    )
    return (
        f"Aggressive {side} absorbed at {setup.absorption.extreme:.5f}. "
        f"{daily}{sweep}"
        f"{vwap_text}"
        f"{target}"
    )


# --------------------------------------------------------------------------- #
#  One pass of the tank
# --------------------------------------------------------------------------- #
def _record_rejection(store: Store, symbol: str, reason: str, write_state: bool) -> None:
    """Persist a scan/risk rejection for the 6-hour heartbeat."""
    if write_state:
        store.log_rejection(symbol, reason)


def scan_for_new_setups(
    cfg: Settings,
    store: Store,
    engine: AdaptiveEngine,
    ignore_session: bool = False,
    write_state: bool = True,
) -> list[dict]:
    """Always scan fresh 15m data and queue every eligible setup.

    This stage is independent of the pending confirmation queue. It runs on
    every pass, even when `pending_signals` is empty, and appends new setups
    instead of replacing or waiting on older ones.

    `write_state=False` is observation-only: it still scans and logs the full
    liquidity map, but it does not resolve old signals, learn from them, or
    queue a pending setup.
    """
    emitted: list[dict] = []

    macro = get_macro_snapshot()
    log.info("SCAN START | %d symbols | timeframe=%s", len(cfg.symbols), cfg.timeframe)
    log.info("Macro snapshot: %s", macro)

    for symbol in cfg.symbols:
        try:
            session = active_session(symbol)

            # Fresh OHLCV on every pass, regardless of the pending queue.
            df = get_ohlcv(symbol, cfg.timeframe, cfg.bars)
            if df.empty or len(df) < 50:
                _record_rejection(store, symbol, "insufficient data", write_state)
                log.warning("%s: insufficient data (%d bars)", symbol, len(df))
                continue

            if write_state:
                try:
                    resolve_open_signals(store, engine, symbol, df)
                except Exception as exc:  # noqa: BLE001
                    log.exception("%s: outcome resolution failed - %s", symbol, exc)
                    store.log_event("error", f"{symbol}: outcome resolution failed: {exc}")

            daily_df = get_ohlcv(symbol, "1d", 180)
            daily = build_daily_context(symbol, df, daily_df)
            setup = scan_for_absorption(
                symbol, df, engine=engine, macro=macro, daily=daily
            )
            if setup is None:
                log.info("%s: no setup trigger", symbol)
                continue

            log.info(
                "SCAN HIT | %s %s | trigger=%s | anchor=%.5f | score=%s",
                symbol, setup.direction, setup.trigger_kind,
                setup.absorption.extreme, setup.score,
            )

            # Session gate is an entry gate, not a scanner gate. The scan above
            # already ran; outside a kill zone the setup is observed but not
            # added to the confirmation queue.
            if session is None and not ignore_session:
                _record_rejection(
                    store, symbol, "outside kill zone", write_state
                )
                log.info(
                    "%s: setup found outside %s kill zone - not queued",
                    symbol, asset_class(symbol),
                )
                continue

            flow = analyse_flow(df)
            rejection: list[str] = []
            plan = build_trade_plan(
                setup,
                df,
                cfg.risk,
                cfg.account_balance,
                daily_df=daily_df,
                win_rate=setup.confidence,
                resolved_trades_count=engine.resolved_trades_count,
                rejection=rejection,
            )
            if plan is None:
                reason = rejection[0] if rejection else "risk model rejected"
                _record_rejection(store, symbol, reason, write_state)
                log.info("%s: rejected at risk stage | %s", symbol, reason)
                continue
            if not validate_plan(plan, cfg.risk):
                _record_rejection(store, symbol, "risk validation failed", write_state)
                log.info("%s: rejected at risk stage | validation failed", symbol)
                continue

            # Scheduled runs obey the 20-minute macro window. A manual
            # --force-run is an explicit override (Kanha trading now), so it
            # bypasses this gate the same way it bypasses kill zones.
            if not ignore_session and not in_macro_window():
                _record_rejection(store, symbol, "outside macro window", write_state)
                log.info("%s: Outside 20m Macro - entry skipped", symbol)
                continue

            if store.was_recent(symbol, plan.direction) or store.was_recent_pending(
                symbol, plan.direction
            ):
                _record_rejection(store, symbol, "duplicate signal cooldown", write_state)
                log.info("%s: duplicate %s signal within cooldown", symbol, plan.direction)
                continue

            reasoning = "; ".join(setup.notes)
            features = setup_features(setup, flow, macro)
            features.update(
                {
                    "invalidation_level": plan.invalidation_level,
                    "invalidation_is_ob": 1.0 if plan.stop_anchor_kind == "order_block" else 0.0,
                    "stop_anchor": plan.stop_anchor,
                    "atr_ratio": plan.vol_ratio,
                    "kelly_p": plan.kelly_p,
                    "kelly_quarter": plan.kelly_quarter,
                }
            )
            daily_line = plan.daily_line
            if setup.daily_opposed:
                warning = "Macro Warning: Trading against Daily Bias"
                daily_line = f"{daily_line} || {warning}" if daily_line else warning
            insight = _institutional_insight(setup, plan, macro)
            if write_state:
                pending_id = store.log_pending(
                    symbol=plan.symbol,
                    direction=plan.direction,
                    timeframe=cfg.timeframe,
                    entry=plan.entry,
                    stop_loss=plan.stop_loss,
                    take_profits=[tp.price for tp in plan.take_profits],
                    tp_labels=[tp.label for tp in plan.take_profits],
                    tp_rrs=[tp.rr for tp in plan.take_profits],
                    lots=plan.lots,
                    risk_pct=plan.risk_pct,
                    score=setup.score,
                    confidence=setup.confidence,
                    reasoning=reasoning,
                    setup_type=setup.pattern,
                    daily_line=daily_line,
                    features=features,
                    extreme=setup.absorption.extreme,
                    trigger_price=plan.entry,
                    session_label=session,
                    insight=insight,
                )
                emitted.append({"id": pending_id, "symbol": symbol, "direction": plan.direction,
                                "entry": plan.entry, "sl": plan.stop_loss,
                                "score": setup.score, "confidence": setup.confidence,
                                "status": "PENDING"})
                log.info(
                    "PENDING %s %s %s entry=%.5f anchor=%.5f | waiting 5m confirmation",
                    setup.trigger_kind.upper(), symbol, plan.direction,
                    plan.entry, setup.absorption.extreme,
                )
            else:
                emitted.append({"id": None, "symbol": symbol, "direction": plan.direction,
                                "entry": plan.entry, "sl": plan.stop_loss,
                                "score": setup.score, "confidence": setup.confidence,
                                "status": "OBSERVED"})
                log.info(
                    "OBSERVED %s %s %s entry=%.5f anchor=%.5f | scan-only, not queued",
                    setup.trigger_kind.upper(), symbol, plan.direction,
                    plan.entry, setup.absorption.extreme,
                )

        except Exception as exc:  # noqa: BLE001 - one symbol must never kill the loop
            log.exception("%s: unhandled error - %s", symbol, exc)
            store.log_event("error", f"{symbol}: {exc}")

    log.info("SCAN COMPLETE | %d new pending", len(emitted))
    return emitted


def maybe_send_heartbeat(cfg: Settings, store: Store) -> bool:
    """Send the 6-hour ops heartbeat when the persisted window has elapsed."""
    now = datetime.now(timezone.utc)
    interval = timedelta(hours=max(float(cfg.heartbeat_hours), 0.01))
    last = store.last_event_ts("heartbeat")
    if last is not None and now - last < interval:
        return False

    since = now - interval
    rejections = store.top_rejections(since.isoformat(), 5)
    pending = len(store.pending_all())
    open_signals = store.count_open()
    active_scans = len(cfg.symbols)

    sent = send_heartbeat(
        active_scans=active_scans,
        pending=pending,
        open_signals=open_signals,
        rejections=rejections,
        window_hours=float(cfg.heartbeat_hours),
    )
    if sent:
        store.log_event(
            "heartbeat",
            f"active={active_scans} pending={pending} open={open_signals}",
        )
        log.info(
            "HEARTBEAT SENT | active=%d pending=%d open=%d rejections=%d",
            active_scans, pending, open_signals, len(rejections),
        )
    return sent


def run_pass(
    cfg: Settings,
    store: Store,
    engine: AdaptiveEngine,
    ignore_session: bool = False,
    write_state: bool = True,
    confirm_pending: bool = True,
) -> list[dict]:
    """Scan for new setups first, then confirm older pending absorptions.

    Both stages run on every live pass. There is no `if pending: ... else: ...`
    branch, so the scanner cannot be starved by the confirmation queue.
    Scan-only mode disables both state writes and pending confirmation.
    """
    emitted = scan_for_new_setups(
        cfg, store, engine, ignore_session=ignore_session, write_state=write_state
    )
    if confirm_pending:
        process_pending_signals(store, engine, cfg)
    if write_state:
        maybe_send_heartbeat(cfg, store)
    return emitted


def send_test_signal(cfg: Settings, store: Store) -> bool:
    """
    Broadcast a format test using live EURUSD price geometry.

    Used by the workflow's manual `test_signal` input to prove the JTECH layout
    end-to-end without waiting for a full confluence setup.
    """
    symbol = "EURUSD=X"
    df = get_ohlcv(symbol, cfg.timeframe, cfg.bars)
    if df.empty or len(df) < 50:
        log.warning("Test signal skipped: no EURUSD data")
        return False

    entry = float(df["close"].iloc[-1])
    atr_val = float(atr(df, cfg.risk.atr_period).iloc[-1])
    pip = pip_size(symbol)
    distance = max(1.2 * atr_val, entry * 0.0006)
    sl = entry - distance

    daily_df = get_ohlcv(symbol, "1d", 180)
    daily = build_daily_context(symbol, df, daily_df)
    daily_line = daily.telegram_line() if daily else ""

    pools: list[tuple[float, str]] = []
    if daily is not None:
        for price, label in (
            (daily.pdh, "Previous Day High"),
            (daily.pwh, "Previous Week High"),
            (daily.asia_high, "Asian Session High"),
            (daily.london_high, "London Session High"),
            (daily.ny_high, "NY Session High"),
        ):
            if float(price or 0.0) > entry + distance:
                pools.append((float(price), label))
    if not pools:
        pools = [
            (entry + 1.5 * distance, "Liquidity Projection"),
            (entry + 2.5 * distance, "Liquidity Projection"),
            (entry + 4.0 * distance, "Liquidity Projection"),
        ]
    unique: dict[float, str] = {}
    for price, label in sorted(pools, key=lambda item: item[0]):
        unique.setdefault(round(price, 5), label)
    selected = list(unique.items())[:3]
    tps = [price for price, _ in selected]
    labels = [label for _, label in selected]
    ratios = [round((price - entry) / distance, 2) for price in tps]
    tp_pips = [(price - entry) / pip for price in tps]
    target_distance = tps[-1] - entry

    macro = get_macro_snapshot()
    dxy = float(macro.get("DXY_pct", 0.0))
    yields = float(macro.get("US10Y_pct", 0.0))
    insight = (
        f"Liquidity target {labels[-1]} at {tps[-1]:.5f} "
        f"({target_distance / pip:.0f} pips). "
        f"DXY {dxy:+.2f}% | US10Y {yields:+.2f}% - live engine preview broadcast."
    )

    ok = send_trade_signal(
        symbol=symbol,
        direction="long",
        entry=entry,
        sl=sl,
        tps=tps,
        reasoning="JTECH premium format preview - live engine online.",
        tp_rrs=ratios,
        tp_pips=tp_pips,
        tp_labels=labels,
        lots=0.10,
        risk_pct=cfg.risk.max_risk_per_trade * 100,
        score=90,
        timeframe=cfg.timeframe,
        macro_insight=insight,
        hook="\U0001F525 INSTITUTIONAL ABSORPTION DETECTED. MASSIVE ASYMMETRIC SETUP.",
        session_label=active_session(symbol) or "JTECH 24/5 Desk",
        daily_line=daily_line,
    )
    store.log_event("info", f"Test signal broadcast: {ok}")
    log.info("Test signal broadcast: %s", ok)
    return ok


# --------------------------------------------------------------------------- #
#  CLI
# --------------------------------------------------------------------------- #
def _install_signal_handlers(stop: dict) -> None:
    def _handle(signum, _frame):  # noqa: ANN001
        log.info("Received signal %s - shutting down after current pass", signum)
        stop["run"] = False

    for sig in (os_signal.SIGINT, os_signal.SIGTERM):
        try:
            os_signal.signal(sig, _handle)
        except (ValueError, OSError):
            pass


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Institutional Heavy Tank")
    parser.add_argument("--once", action="store_true", help="single pass then exit")
    parser.add_argument("--loop", action="store_true", help="continuous loop")
    parser.add_argument("--live", action="store_true", help="continuous low-latency mode (rotating groups)")
    parser.add_argument("--group-size", type=int, default=8, help="symbols per live sweep")
    parser.add_argument("--interval", type=int, default=300, help="seconds between passes")
    parser.add_argument("--symbols", type=str, default="", help="comma-separated override")
    parser.add_argument("--ignore-session", action="store_true", help="scan outside kill zones")
    parser.add_argument("--force-run", action="store_true", help="bypass kill-zone gate and scan now")
    parser.add_argument(
        "--scan-only",
        action="store_true",
        help="observation-only scan: no pending queue, no confirmation, no learning writes",
    )
    parser.add_argument("--test-signal", action="store_true", help="broadcast a JTECH format test signal")
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)-7s %(name)s | %(message)s",
    )

    cfg = load_settings()
    if args.symbols:
        cfg = dataclasses.replace(
            cfg, symbols=tuple(s.strip().upper() for s in args.symbols.split(",") if s.strip())
        )

    if not args.once and not args.loop:
        args.once = True
    if args.live:
        args.loop = True
        args.once = False

    store = Store(cfg.sqlite_path)
    engine = AdaptiveEngine(path=Path(__file__).resolve().parent / "adaptive_engine.pkl")
    # The DB is the source of truth for resolved live trades. Fakeout updates
    # train the model but never advance this bootstrap counter.
    engine.resolved_trades_count = store.count_resolved_trades()
    store.log_event(
        "info",
        f"Tank start | dry_run={cfg.dry_run} | symbols={len(cfg.symbols)} | "
        f"engine_updates={engine.updates} | resolved_trades={engine.resolved_trades_count}",
    )

    stop = {"run": True}
    _install_signal_handlers(stop)

    if args.test_signal:
        send_test_signal(cfg, store)
        store.log_event("info", "Test signal complete")
        store.close()
        return 0

    def _sleep(seconds: int) -> None:
        for _ in range(max(1, seconds)):
            if not stop["run"]:
                break
            time.sleep(1)

    try:
        if args.live:
            # Low-latency mode: sweep a rotating slice of the basket, then
            # immediately move to the next slice. Full coverage lands every
            # (group_size x cadence), but every cycle produces fresh checks.
            symbols = list(cfg.symbols)
            size = max(1, args.group_size)
            groups = [symbols[i:i + size] for i in range(0, len(symbols), size)]
            log.info(
                "LIVE mode | %d symbols in %d groups | cadence %ds + sweep time",
                len(symbols), len(groups), args.interval,
            )
            gi = 0
            while stop["run"]:
                group = groups[gi % len(groups)]
                log.info("LIVE sweep %d/%d | %s", gi % len(groups) + 1, len(groups), ",".join(group))
                run_pass(
                    dataclasses.replace(cfg, symbols=tuple(group)),
                    store,
                    engine,
                    ignore_session=args.force_run,
                    write_state=not args.scan_only,
                    confirm_pending=not args.scan_only,
                )
                gi += 1
                if not stop["run"]:
                    break
                _sleep(args.interval)
        else:
            while stop["run"]:
                run_pass(
                    cfg,
                    store,
                    engine,
                    ignore_session=args.ignore_session or args.force_run,
                    write_state=not args.scan_only,
                    confirm_pending=not args.scan_only,
                )
                if args.once:
                    break
                log.info("Sleeping %ds until next pass", args.interval)
                _sleep(args.interval)
    finally:
        store.log_event("info", "Tank shutdown")
        store.close()

    return 0


if __name__ == "__main__":
    sys.exit(main())
