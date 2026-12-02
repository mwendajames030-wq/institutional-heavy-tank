"""
status_report.py
================
Print the adaptive engine state and signal/outcome counts from the cached
GitHub Actions state. Used by the manual Tank Status workflow only.
"""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

from adaptive import AdaptiveEngine

HERE = Path(__file__).resolve().parent


def main() -> int:
    engine = AdaptiveEngine(path=HERE / "adaptive_engine.pkl")
    report: dict = {
        "engine_updates": engine.updates,
        "drift_events": engine.drift_events,
        "dominant_expert": engine.dominant_expert,
        "weights": {k: round(float(v), 4) for k, v in engine.hedge.weights.items()},
        "symbols_with_detectors": len(engine.detectors),
        "adaptive_state_present": (HERE / "adaptive_engine.pkl").exists(),
    }

    db_path = HERE / "heavy_tank.db"
    if db_path.exists():
        conn = sqlite3.connect(db_path)
        conn.row_factory = sqlite3.Row
        try:
            report["signals_total"] = conn.execute("SELECT COUNT(*) FROM signals").fetchone()[0]
            report["signals_resolved"] = conn.execute(
                "SELECT COUNT(*) FROM signals WHERE outcome IS NOT NULL"
            ).fetchone()[0]
            report["signals_by_outcome"] = {
                row["outcome"]: row["n"]
                for row in conn.execute(
                    "SELECT outcome, COUNT(*) AS n FROM signals "
                    "WHERE outcome IS NOT NULL GROUP BY outcome"
                )
            }
            report["trade_outcomes_total"] = conn.execute(
                "SELECT COUNT(*) FROM trade_outcomes"
            ).fetchone()[0]
            report["pending_signals"] = conn.execute(
                "SELECT COUNT(*) FROM pending_signals WHERE status='PENDING'"
            ).fetchone()[0]
            pending_cols = {
                row["name"] for row in conn.execute("PRAGMA table_info(pending_signals)")
            }
            signal_cols = {
                row["name"] for row in conn.execute("PRAGMA table_info(signals)")
            }
            pending_daily = ", daily_line" if "daily_line" in pending_cols else ""
            signal_daily = ", daily_line" if "daily_line" in signal_cols else ""
            report["pending_detail"] = [
                dict(row)
                for row in conn.execute(
                    "SELECT id, ts_utc, symbol, direction, entry, extreme, status"
                    f"{pending_daily} FROM pending_signals ORDER BY id DESC LIMIT 10"
                )
            ]
            report["last_signals"] = [
                dict(row)
                for row in conn.execute(
                    "SELECT id, ts_utc, symbol, direction, entry, stop_loss, "
                    f"outcome, resolved_ts{signal_daily} FROM signals "
                    "ORDER BY id DESC LIMIT 10"
                )
            ]
        finally:
            conn.close()
    else:
        report["db_present"] = False

    print("TANK_STATUS_JSON")
    print(json.dumps(report, indent=2, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
