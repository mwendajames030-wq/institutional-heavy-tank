"""
verify_learning.py
==================
Isolated end-to-end check of the learning feedback loop.

Creates a throwaway DB + adaptive state, inserts a synthetic OPEN signal,
resolves it against synthetic bars, and asserts that:

  * the signal is graded and written to trade_outcomes,
  * AdaptiveEngine.updates increments,
  * the state file is created and reloads with the same counters.

Safe to run on CI: it never touches the production DB or state.
"""

from __future__ import annotations

import tempfile
from pathlib import Path

import pandas as pd

from adaptive import AdaptiveEngine
from main import Store, resolve_open_signals


def _frame(win: bool) -> pd.DataFrame:
    idx = pd.date_range(
        end=pd.Timestamp.now(tz="UTC").floor("15min"),
        periods=12,
        freq="15min",
        tz="UTC",
    )
    df = pd.DataFrame(
        {"open": 1.0, "high": 1.005, "low": 0.998, "close": 1.0, "volume": 100.0},
        index=idx,
    )
    if win:
        df.loc[idx[3], "high"] = 1.030
    else:
        df.loc[idx[3], "low"] = 0.985
    return df


def _insert(store: Store, symbol: str, ts: str) -> int:
    return store.log_signal(
        symbol=symbol,
        direction="long",
        timeframe="15m",
        entry=1.0,
        stop_loss=0.99,
        take_profits=[1.02, 1.05, 1.10, 1.20],
        lots=0.1,
        risk_pct=0.5,
        score=80,
        confidence=0.8,
        reasoning="verification fixture",
        setup_type="JUDAS SWING",
        dry_run=True,
        features={"symbol": symbol, "score": 80.0},
    )


def main() -> int:
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        store = Store(str(tmp_path / "test.db"))
        engine_path = tmp_path / "adaptive_engine.pkl"
        engine = AdaptiveEngine(path=engine_path)

        win_df = _frame(win=True)
        loss_df = _frame(win=False)
        start = (win_df.index[0] - pd.Timedelta(minutes=1)).isoformat()

        win_id = _insert(store, "EURUSD=X", start)
        loss_id = _insert(store, "GBPUSD=X", start)
        store.conn.execute("UPDATE signals SET ts_utc=?", (start,))
        store.conn.commit()

        assert resolve_open_signals(store, engine, "EURUSD=X", win_df) == 1
        assert resolve_open_signals(store, engine, "GBPUSD=X", loss_df) == 1

        win = store.get_signal(win_id)
        loss = store.get_signal(loss_id)
        assert win["outcome"] == "win" and win["status"] == "WIN", dict(win)
        assert loss["outcome"] == "loss" and loss["status"] == "LOSS", dict(loss)
        assert engine.updates == 2, engine.updates
        assert engine_path.exists(), "adaptive state was not persisted"
        assert len(store.all_outcomes()) == 2

        reloaded = AdaptiveEngine(path=engine_path)
        assert reloaded.updates == 2, reloaded.updates

        print("VERIFY_OK")
        print(
            "updates=%d drift_events=%d dominant=%s weights=%s"
            % (
                reloaded.updates,
                reloaded.drift_events,
                reloaded.dominant_expert,
                {k: round(float(v), 4) for k, v in reloaded.hedge.weights.items()},
            )
        )
        print(f"state_file={engine_path.name} bytes={engine_path.stat().st_size}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
