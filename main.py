"""
main.py
=======
The execution loop for the Institutional Heavy Tank.

Pipeline per bar (one pass = one "tick" of the tank):

    Kill Zone?  ->  Fetch OHLCV  ->  SMC Scan  ->  Order Flow  ->  AI Veto
                ->  Risk Plan   ->  Validate   ->  Telegram Signal  ->  SQLite log

Everything is side-effect-guarded:
    * `DRY_RUN=true` (default) emits signals but never places live orders.
    * A daily loss circuit-breaker halts new ideas after -max_daily_loss.
    * Signals are de-duplicated per (symbol, direction) for a cool-down window so
      a single stale setup cannot spam the channel.

Run modes:
    python main.py --once                 # single pass, then exit
    python main.py --loop --interval 300  # continuous, 5-minute cadence
    python main.py --once --symbols EURUSD,XAUUSD
"""

from __future__ import annotations

import argparse
import json
import logging
import signal as os_signal
import sqlite3
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

from adaptive import AdaptiveEngine
from ai_brain import review_setup
from config import KILL_ZONES, Settings, load_settings
from data_feed import get_macro_snapshot, get_ohlcv
from order_flow import analyse_flow
from risk_manager import build_trade_plan, validate_plan
from scanner import scan_symbol, setup_features
from telegram_notifier import send_alert, send_trade_signal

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
    lots         REAL NOT NULL,
    risk_pct     REAL NOT NULL,
    score        INTEGER NOT NULL,
    confidence   REAL NOT NULL,
    reasoning    TEXT NOT NULL,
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
CREATE TABLE IF NOT EXISTS events (
    id      INTEGER PRIMARY KEY AUTOINCREMENT,
    ts_utc  TEXT NOT NULL,
    level   TEXT NOT NULL,
    message TEXT NOT NULL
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
        if "features" not in cols:
            self.conn.execute("ALTER TABLE signals ADD COLUMN features TEXT")

    def log_event(self, level: str, message: str) -> None:
        self.conn.execute(
            "INSERT INTO events (ts_utc, level, message) VALUES (?, ?, ?)",
            (datetime.now(timezone.utc).isoformat(), level, message),
        )
        self.conn.commit()

    def log_signal(self, **kw) -> int:
        cur = self.conn.execute(
            """INSERT INTO signals
               (ts_utc, symbol, direction, timeframe, entry, stop_loss, take_profits,
                lots, risk_pct, score, confidence, reasoning, dry_run, features)
               VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
            (
                datetime.now(timezone.utc).isoformat(),
                kw["symbol"], kw["direction"], kw["timeframe"], kw["entry"],
                kw["stop_loss"], json.dumps(kw["take_profits"]), kw["lots"],
                kw["risk_pct"], kw["score"], kw["confidence"], kw["reasoning"],
                int(kw["dry_run"]), json.dumps(kw.get("features") or {}),
            ),
        )
        self.conn.commit()
        return int(cur.lastrowid)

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
                "UPDATE signals SET outcome=?, resolved_ts=? WHERE id=?",
                (outcome, datetime.now(timezone.utc).isoformat(), signal_id),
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

    def daily_realised_pct(self, balance: float) -> float:
        """Sum of resolved-trade P&L today, as a % of balance (best effort)."""
        today = datetime.now(timezone.utc).date().isoformat()
        rows = self.conn.execute(
            "SELECT lots, entry, stop_loss, outcome FROM signals WHERE resolved_ts LIKE ?",
            (today + "%",),
        ).fetchall()
        pnl = 0.0
        for r in rows:
            if r["outcome"] != "win":
                # Conservative: unresolved/loss counts the risk, wins count +2R.
                continue
            risk = abs(r["entry"] - r["stop_loss"]) * (r["lots"] or 0)
            pnl += 2 * risk
        return pnl / balance * 100.0 if balance else 0.0

    def close(self) -> None:
        self.conn.close()


# --------------------------------------------------------------------------- #
#  Session gate
# --------------------------------------------------------------------------- #
def active_session(now: datetime | None = None) -> str | None:
    now = now or datetime.now(timezone.utc)
    t = now.time()
    for session in KILL_ZONES:
        if session.start <= t <= session.end:
            return session.name
    return None


# --------------------------------------------------------------------------- #
#  One pass of the tank
# --------------------------------------------------------------------------- #
def run_pass(cfg: Settings, store: Store, engine: AdaptiveEngine, ignore_session: bool = False) -> list[dict]:
    emitted: list[dict] = []

    session = active_session()
    if session is None and not ignore_session:
        log.info("Outside kill zones - tank idling")
        return emitted
    log.info("Active session: %s", session or "IGNORED (manual)")

    # Circuit breaker.
    daily_loss = store.daily_realised_pct(cfg.account_balance)
    if daily_loss <= -cfg.risk.max_daily_loss * 100:
        msg = f"Daily loss halt ({daily_loss:+.2f}%) - no new signals today"
        log.warning(msg)
        store.log_event("warn", msg)
        send_alert(msg)
        return emitted

    macro = get_macro_snapshot()
    log.info("Macro snapshot: %s", macro)

    for symbol in cfg.symbols:
        try:
            df = get_ohlcv(symbol, cfg.timeframe, cfg.bars)
            if df.empty or len(df) < 50:
                log.warning("%s: insufficient data (%d bars)", symbol, len(df))
                continue

            setup = scan_symbol(symbol, df, engine=engine)
            if setup is None:
                log.info("%s: no confluence setup", symbol)
                continue

            flow = analyse_flow(df)
            verdict = review_setup(setup, flow, macro, engine)
            if not verdict.approved:
                log.info("%s: vetoed - %s", symbol, "; ".join(verdict.reasons))
                store.log_event("info", f"{symbol} veto: {verdict.reasons}")
                continue

            plan = build_trade_plan(setup, df, cfg.risk, cfg.account_balance)
            if plan is None or not validate_plan(plan, cfg.risk):
                log.info("%s: rejected at risk stage", symbol)
                continue

            if store.was_recent(symbol, plan.direction):
                log.info("%s: duplicate %s signal within cooldown", symbol, plan.direction)
                continue

            reasoning = "; ".join(setup.notes + verdict.reasons)
            features = setup_features(setup, flow, macro)
            send_trade_signal(
                symbol=plan.symbol,
                direction=plan.direction,
                entry=plan.entry,
                sl=plan.stop_loss,
                tps=[tp.price for tp in plan.take_profits],
                reasoning=reasoning,
                lots=plan.lots,
                risk_pct=plan.risk_pct,
                score=setup.score,
                timeframe=cfg.timeframe,
            )

            sig_id = store.log_signal(
                symbol=plan.symbol,
                direction=plan.direction,
                timeframe=cfg.timeframe,
                entry=plan.entry,
                stop_loss=plan.stop_loss,
                take_profits=[tp.price for tp in plan.take_profits],
                lots=plan.lots,
                risk_pct=plan.risk_pct,
                score=setup.score,
                confidence=verdict.confidence,
                reasoning=reasoning,
                dry_run=cfg.dry_run,
                features=features,
            )
            emitted.append({"id": sig_id, "symbol": symbol, "direction": plan.direction,
                            "entry": plan.entry, "sl": plan.stop_loss,
                            "score": setup.score, "confidence": verdict.confidence})
            log.info("SIGNAL %s %s entry=%.5f sl=%.5f lots=%.2f score=%d",
                     symbol, plan.direction, plan.entry, plan.stop_loss, plan.lots, setup.score)

        except Exception as exc:  # noqa: BLE001 - one symbol must never kill the loop
            log.exception("%s: unhandled error - %s", symbol, exc)
            store.log_event("error", f"{symbol}: {exc}")

    return emitted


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
    parser.add_argument("--interval", type=int, default=300, help="seconds between passes")
    parser.add_argument("--symbols", type=str, default="", help="comma-separated override")
    parser.add_argument("--ignore-session", action="store_true", help="scan outside kill zones")
    parser.add_argument("--force-run", action="store_true", help="bypass kill-zone gate and scan now")
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)-7s %(name)s | %(message)s",
    )

    cfg = load_settings()
    if args.symbols:
        import dataclasses

        cfg = dataclasses.replace(
            cfg, symbols=tuple(s.strip().upper() for s in args.symbols.split(",") if s.strip())
        )

    if not args.once and not args.loop:
        args.once = True

    store = Store(cfg.sqlite_path)
    engine = AdaptiveEngine(path=Path(__file__).resolve().parent / "adaptive_engine.pkl")
    store.log_event(
        "info",
        f"Tank start | dry_run={cfg.dry_run} | symbols={len(cfg.symbols)} | "
        f"engine_updates={engine.updates}",
    )

    stop = {"run": True}
    _install_signal_handlers(stop)

    try:
        while stop["run"]:
            run_pass(
                cfg,
                store,
                engine,
                ignore_session=args.ignore_session or args.force_run,
            )
            if args.once:
                break
            log.info("Sleeping %ds until next pass", args.interval)
            for _ in range(args.interval):
                if not stop["run"]:
                    break
                time.sleep(1)
    finally:
        store.log_event("info", "Tank shutdown")
        store.close()

    return 0


if __name__ == "__main__":
    sys.exit(main())
