"""Isolated verification of the scanner, dynamic 100+ pip target engine and partial-fill resolver."""

from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

from adaptive import AdaptiveEngine
from main import Store, _confirm_pending_row, resolve_open_signals
from risk_manager import MIN_TARGET_RR, build_trade_plan, validate_plan
from scanner import detect_absorption, macro_diverges, scan_symbol


def _frame(n: int = 120) -> pd.DataFrame:
    idx = pd.date_range(
        end=pd.Timestamp.now(tz="UTC").floor("15min"), periods=n, freq="15min", tz="UTC"
    )
    op = np.full(n, 1.0)
    high = np.full(n, 1.0015)
    low = np.full(n, 0.9985)
    close = np.full(n, 1.0)
    vol = np.full(n, 100.0)
    low[90] = 0.9940
    close[90] = 0.9990
    low[100] = 0.9935
    close[100] = 1.0005
    high[100] = 1.0012
    vol[100] = 150.0
    op[118] = 1.0002
    high[118] = 1.0009
    low[118] = 1.0000
    close[118] = 1.0008
    vol[118] = 320.0
    op[119] = 1.0008
    high[119] = 1.0009
    low[119] = 1.0007
    close[119] = 1.0008
    vol[119] = 100.0
    return pd.DataFrame(
        {"open": op, "high": high, "low": low, "close": close, "volume": vol}, index=idx
    )


def _daily() -> pd.DataFrame:
    idx = pd.date_range(
        end=pd.Timestamp.now(tz="UTC").floor("1D"), periods=30, freq="1D", tz="UTC"
    )
    close = np.linspace(1.02, 1.00, 30)
    return pd.DataFrame(
        {
            "open": close - 0.001,
            "high": close + 0.01,
            "low": close - 0.01,
            "close": close,
            "volume": np.full(30, 500.0),
        },
        index=idx,
    )


def main() -> int:
    df = _frame()
    ab = detect_absorption(df)
    assert ab is not None and ab.direction == "bullish"

    setup = scan_symbol("EURUSD=X", df, macro={"DXY_pct": -0.3, "US10Y_pct": -0.2})
    assert setup is not None, "absorption + VWAP should produce a setup"
    assert "Absorption + VWAP Bias" in setup.pattern
    assert setup.vwap < setup.entry

    blocked, _ = macro_diverges("EURUSD=X", "long", {"DXY_pct": 0.4})
    assert blocked, "rising DXY must veto a long EURUSD"

    plan = build_trade_plan(setup, df, daily_df=_daily())
    assert plan is not None and validate_plan(plan)
    assert plan.runway_rr >= MIN_TARGET_RR
    assert plan.target_pips >= 100.0 - 1e-6
    assert all(tp.pips >= 100.0 - 1e-6 for tp in plan.take_profits)
    assert len({round(tp.rr, 2) for tp in plan.take_profits}) == 4, "TP ladder is fixed-R"

    # Target too close -> abort.
    thin = _daily().copy()
    thin["close"] = 1.0008
    thin["open"] = 1.0007
    thin["high"] = 1.0010
    thin["low"] = 1.0006
    assert build_trade_plan(setup, df, daily_df=thin) is None, "thin VP target must abort"

    # Exact-R resolver: the touched level must record its own R, not a flat +1.
    with tempfile.TemporaryDirectory() as tmp:
        store = Store(str(Path(tmp) / "t.db"))
        engine = AdaptiveEngine(path=Path(tmp) / "adaptive_engine.pkl")
        idx = pd.date_range(
            end=pd.Timestamp.now(tz="UTC").floor("15min"), periods=6, freq="15min", tz="UTC"
        )
        bars = pd.DataFrame(
            {"open": 1.0, "high": 1.001, "low": 0.999, "close": 1.0, "volume": 100.0},
            index=idx,
        )
        bars.loc[idx[2], "high"] = 1.052
        sig_id = store.log_signal(
            symbol="EURUSD=X", direction="long", timeframe="15m", entry=1.0,
            stop_loss=0.99, take_profits=[1.05, 1.10, 1.15, 1.20], lots=0.1,
            risk_pct=0.5, score=80, confidence=0.8, reasoning="verify",
            setup_type="Institutional Absorption", dry_run=True, features={"score": 0.8},
        )
        start = (idx[0] - pd.Timedelta(minutes=1)).isoformat()
        store.conn.execute("UPDATE signals SET ts_utc=? WHERE id=?", (start, sig_id))
        store.conn.commit()
        assert resolve_open_signals(store, engine, "EURUSD=X", bars, "15m") == 1
        row = store.get_signal(sig_id)
        assert row["outcome"] == "win", dict(row)
        outcome = store.all_outcomes()[-1]
        # TP1 pays 35% of 5R, then the runner is stopped at breakeven.
        assert abs(float(outcome["r_multiple"]) - 1.75) < 1e-6, dict(outcome)
        assert engine.updates == 1

    # Pending confirmation: 5m retest held -> CONFIRMED; extreme breach -> fakeout.
    with tempfile.TemporaryDirectory() as tmp:
        pstore = Store(str(Path(tmp) / "p.db"))
        pengine = AdaptiveEngine(path=Path(tmp) / "p.pkl")
        pidx = pd.date_range(
            end=pd.Timestamp.now(tz="UTC").floor("15min"), periods=10, freq="15min", tz="UTC"
        )
        calm = pd.DataFrame(
            {"open": 1.002, "high": 1.004, "low": 1.001, "close": 1.003, "volume": 100.0},
            index=pidx,
        )
        old = (pd.Timestamp.now(tz="UTC") - pd.Timedelta(minutes=6)).isoformat()
        pid = pstore.log_pending(
            symbol="EURUSD=X", direction="long", timeframe="15m", entry=1.002,
            stop_loss=0.999, take_profits=[1.008, 1.011, 1.014, 1.017],
            tp_rrs=[2, 3, 4, 5], lots=0.1, risk_pct=0.5, score=85, confidence=0.8,
            reasoning="verify", setup_type="Institutional Absorption",
            features={"score": 0.8}, extreme=1.0, trigger_price=1.002,
            session_label="London", insight="verify",
        )
        pstore.conn.execute("UPDATE pending_signals SET ts_utc=? WHERE id=?", (old, pid))
        pstore.conn.commit()
        prow = pstore.conn.execute("SELECT * FROM pending_signals WHERE id=?", (pid,)).fetchone()
        assert _confirm_pending_row(pstore, pengine, prow, calm, True) == "confirmed"
        assert pstore.conn.execute(
            "SELECT status FROM pending_signals WHERE id=?", (pid,)
        ).fetchone()[0] == "CONFIRMED"

        pid2 = pstore.log_pending(
            symbol="GBPUSD=X", direction="short", timeframe="15m", entry=1.0,
            stop_loss=1.003, take_profits=[0.994, 0.991, 0.988, 0.985],
            tp_rrs=[2, 3, 4, 5], lots=0.1, risk_pct=0.5, score=80, confidence=0.7,
            reasoning="verify", setup_type="Institutional Absorption",
            features={"score": 0.7}, extreme=1.01, trigger_price=1.0,
            session_label="NY", insight="verify",
        )
        pstore.conn.execute("UPDATE pending_signals SET ts_utc=? WHERE id=?", (old, pid2))
        pstore.conn.commit()
        spike = calm.copy()
        spike.loc[spike.index[-1], "high"] = 1.02
        prow2 = pstore.conn.execute("SELECT * FROM pending_signals WHERE id=?", (pid2,)).fetchone()
        assert _confirm_pending_row(pstore, pengine, prow2, spike, True) == "discarded"
        assert pstore.conn.execute(
            "SELECT status FROM pending_signals WHERE id=?", (pid2,)
        ).fetchone()[0] == "DISCARDED"
        assert pstore.all_outcomes()[-1]["outcome"] == "fakeout"

    # Continuous scan: run_pass must scan and confirm on every pass, even when
    # the pending queue is empty. The scanner is never gated by the queue.
    import dataclasses
    from unittest.mock import patch

    import main as tank
    from config import settings

    with tempfile.TemporaryDirectory() as tmp:
        astore = Store(str(Path(tmp) / "arch.db"))
        aengine = AdaptiveEngine(path=Path(tmp) / "arch.pkl")
        cfg = dataclasses.replace(settings, symbols=("EURUSD=X",))
        calls: list[str] = []
        with patch.object(
            tank, "process_pending_signals",
            side_effect=lambda *a, **k: calls.append("confirm"),
        ), patch.object(
            tank, "scan_for_absorption",
            side_effect=lambda *a, **k: calls.append("scan") or None,
        ), patch.object(
            tank, "get_ohlcv", return_value=_frame(),
        ), patch.object(
            tank, "get_macro_snapshot", return_value={},
        ), patch.object(
            tank, "build_daily_context", return_value=None,
        ), patch.object(
            tank, "active_session", return_value=None,
        ), patch.object(
            tank, "resolve_open_signals", return_value=None,
        ):
            tank.run_pass(cfg, astore, aengine)
        assert calls == ["scan", "confirm"], calls
        assert astore.pending_all() == []
        astore.close()

    print("VERIFY_CONTINUOUS_SCAN_OK")
    print("VERIFY_PENDING_OK")
    print("VERIFY_INSTITUTIONAL_OK")
    print(
        f"absorption_z={ab.volume_z:.2f} range_ratio={ab.range_ratio:.2f} "
        f"target={plan.target_label} {plan.target_pips:.0f}pips {plan.runway_rr:.2f}R "
        f"tp_rrs={[tp.rr for tp in plan.take_profits]}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
