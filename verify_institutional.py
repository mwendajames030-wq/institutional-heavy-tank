"""Isolated verification of the scanner, liquidity target map and resolver."""

from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

from adaptive import AdaptiveEngine
from config import RiskConfig
from main import Store, _confirm_pending_row, resolve_open_signals
from risk_manager import (
    _structural_stop,
    build_trade_plan,
    floor_lots,
    quarter_kelly,
    select_risk_fraction,
    tp_weights_for_count,
    validate_plan,
    volatility_multiplier,
)
from scanner import (
    HTFBias,
    StructureBreak,
    Sweep,
    VolumeProfile,
    Zone,
    atr,
    detect_absorption,
    detect_structural_setup,
    macro_diverges,
    scan_symbol,
)
from target_mapper import LiquidityTarget, select_liquidity_targets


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
    assert setup.trigger_kind == "absorption"

    # Structural path: H1 bias + fresh OB/FVG reaction + sweep confirmation.
    # This path exists so a clean SMC entry is not invisible when no absorption
    # printed on the last few M15 candles.
    entry = float(df["close"].iloc[-1])
    structural = detect_structural_setup(
        "EURUSD=X",
        df,
        atr(df),
        [],
        [StructureBreak(len(df) - 2, "bullish", 1.0000, False)],
        [Zone("fvg", "bullish", 1.0010, 1.0005, len(df) - 3)],
        [Zone("ob", "bullish", 1.0012, 1.0004, len(df) - 4)],
        [Sweep(len(df) - 3, "bullish", 1.0002, 0.9998)],
        VolumeProfile(1.0008, 1.0020, 0.9990, entry),
        0.9995,
        HTFBias("bullish", 0.9995, entry, True, False),
    )
    assert structural is not None, "SMC confluence should produce a setup"
    assert structural.trigger_kind == "structural"
    assert "SMC Confluence" in structural.pattern

    blocked, _ = macro_diverges("EURUSD=X", "long", {"DXY_pct": 0.4})
    assert blocked, "rising DXY must veto a long EURUSD"

    # Quarter Kelly: p < 40% or negative edge => zero size.
    assert quarter_kelly(0.39, 2.0)[2] == 0.0
    assert quarter_kelly(0.30, 3.0)[2] == 0.0
    p, f_star, quarter = quarter_kelly(0.60, 2.0)
    assert abs(p - 0.60) < 1e-12
    assert abs(f_star - 0.40) < 1e-12
    assert abs(quarter - 0.10) < 1e-12

    # ATR volatility targeting: 1.5x => half size, 1.25x => 75%.
    assert volatility_multiplier(1.60, 1.00)[1] == 0.50
    assert volatility_multiplier(1.30, 1.00)[1] == 0.75
    assert volatility_multiplier(1.00, 1.00)[1] == 1.00

    # Bootstrap risk: 1% baseline until 20 resolved trades, then Quarter Kelly.
    # Kelly <= 0.1% floors at 0.25% until the 50-trade edge window closes.
    rcfg = RiskConfig()
    assert select_risk_fraction(0, 0.20, rcfg) == (0.01, "BASELINE")
    assert select_risk_fraction(19, 0.0, rcfg) == (0.01, "BASELINE")
    assert select_risk_fraction(20, 0.0005, rcfg) == (0.0025, "KELLY_FLOOR")
    assert select_risk_fraction(49, 0.0, rcfg) == (0.0025, "KELLY_FLOOR")
    assert select_risk_fraction(50, 0.0, rcfg) == (0.0, "KELLY")
    assert select_risk_fraction(20, 0.02, rcfg) == (0.01, "KELLY")

    # TP1 is a 50% partial for every multi-target ladder.
    assert tp_weights_for_count(1) == [1.0]
    assert tp_weights_for_count(2) == [0.5, 0.5]
    assert tp_weights_for_count(3) == [0.5, 0.3, 0.2]

    # Nearest pools win; the mapper no longer collapses to a far final pool.
    pools = [
        LiquidityTarget(1.01, "Swing High", "internal", 0.01, 1.0),
        LiquidityTarget(1.02, "FVG", "internal", 0.02, 2.0),
        LiquidityTarget(1.03, "PDH", "external", 0.03, 3.0),
    ]
    assert [p.price for p in select_liquidity_targets(pools)] == [1.01, 1.02, 1.03]

    # Lot step floors, never rounds up: 0.0253 -> 0.02, so risk cannot cross cap.
    assert abs(floor_lots(0.0253) - 0.02) < 1e-12
    assert abs(floor_lots(0.0600) - 0.06) < 1e-12
    assert floor_lots(0.004) == 0.0

    plan = build_trade_plan(setup, df, daily_df=_daily())
    assert plan is not None and validate_plan(plan)
    assert 1 <= len(plan.take_profits) <= 3, "liquidity map must not force a 4-tier ladder"
    assert plan.rr_to_first >= 1.0 - 1e-9, "TP1 must clear the 1:1 minimum"
    assert plan.runway_rr + 0.01 >= plan.rr_to_first
    assert all(tp.label for tp in plan.take_profits), "every TP needs a liquidity label"
    assert all(tp.pips > 0 for tp in plan.take_profits)
    assert plan.risk_mode == "BASELINE", plan.risk_mode
    assert abs(plan.risk_fraction - 0.01) < 1e-12
    assert plan.resolved_trades_count == 0
    assert plan.vol_mult == 1.0, "bootstrap risk bypasses volatility cuts"

    # Structural stop: recent M15 OB boundary invalidates the idea; the stop
    # sits beyond the supporting structure with a 1.5*ATR buffer.
    atr_val = float(atr(df).iloc[-1])
    ob = Zone("ob", "bullish", 1.0006, 0.9997, 118)
    setup.order_blocks = [ob]
    stop, anchor, kind, invalidation = _structural_stop(
        setup, setup.entry, True, atr_val, RiskConfig()
    )
    assert kind == "order_block"
    assert abs(invalidation - ob.bottom) < 1e-12
    assert stop < anchor
    assert stop <= ob.bottom - 1.5 * atr_val + 1e-9
    setup.order_blocks = []

    # Target too close -> abort.
    thin = _daily().copy()
    thin["close"] = 1.0008
    thin["open"] = 1.0007
    thin["high"] = 1.0010
    thin["low"] = 1.0006
    assert build_trade_plan(setup, df, daily_df=thin) is None, "no liquidity beyond stop must abort"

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
        # TP1 pays 50% of 5R, then the runner is stopped at breakeven.
        assert abs(float(outcome["r_multiple"]) - 2.5) < 1e-6, dict(outcome)
        assert engine.updates == 1
        assert engine.resolved_trades_count == 1

    # Trailing stop: after TP2 the runner follows the most recent M15 swing low
    # instead of sitting at break-even. A later wick through that swing books the
    # trailed runner R, not a flat partials-only result.
    with tempfile.TemporaryDirectory() as tmp:
        tstore = Store(str(Path(tmp) / "trail.db"))
        tengine = AdaptiveEngine(path=Path(tmp) / "trail.pkl")
        tidx = pd.date_range(
            end=pd.Timestamp.now(tz="UTC").floor("15min"), periods=6, freq="15min", tz="UTC"
        )
        trail_bars = pd.DataFrame(
            {
                "open": [1.0, 1.035, 1.03, 1.025, 1.05, 1.05],
                "high": [1.041, 1.045, 1.04, 1.055, 1.058, 1.052],
                "low": [1.02, 1.018, 1.015, 1.018, 1.025, 1.012],
                "close": [1.035, 1.03, 1.025, 1.05, 1.05, 1.03],
                "volume": 100.0,
            },
            index=tidx,
        )
        tid = tstore.log_signal(
            symbol="EURUSD=X", direction="long", timeframe="15m", entry=1.0,
            stop_loss=0.99, take_profits=[1.02, 1.04, 1.06], lots=0.1,
            risk_pct=0.5, score=80, confidence=0.8, reasoning="verify trail",
            setup_type="Institutional Absorption", dry_run=True, features={"score": 0.8},
        )
        tstart = (tidx[0] - pd.Timedelta(minutes=1)).isoformat()
        tstore.conn.execute("UPDATE signals SET ts_utc=? WHERE id=?", (tstart, tid))
        tstore.conn.commit()
        assert resolve_open_signals(tstore, tengine, "EURUSD=X", trail_bars, "15m") == 1
        trail_out = tstore.all_outcomes()[-1]
        # 50% * 2R + 30% * 4R + 20% * trailed 1.5R = 2.50R
        assert abs(float(trail_out["r_multiple"]) - 2.50) < 1e-6, dict(trail_out)
        assert "trailed M15 swing" in trail_out["notes"], dict(trail_out)
        tstore.close()

    # Single final liquidity pool: no partial ladder. The full position trails
    # the M15 swing from the first bar and exits at the trailed stop.
    with tempfile.TemporaryDirectory() as tmp:
        sstore = Store(str(Path(tmp) / "single.db"))
        sengine = AdaptiveEngine(path=Path(tmp) / "single.pkl")
        sid = sstore.log_signal(
            symbol="EURUSD=X", direction="long", timeframe="15m", entry=1.0,
            stop_loss=0.99, take_profits=[1.06], lots=0.1,
            risk_pct=0.5, score=80, confidence=0.8, reasoning="verify single",
            setup_type="Institutional Absorption", dry_run=True, features={"score": 0.8},
        )
        sstore.conn.execute("UPDATE signals SET ts_utc=?", (tstart,))
        sstore.conn.commit()
        assert resolve_open_signals(sstore, sengine, "EURUSD=X", trail_bars, "15m") == 1
        single_out = sstore.all_outcomes()[-1]
        assert single_out["outcome"] == "win", dict(single_out)
        assert abs(float(single_out["r_multiple"]) - 1.50) < 1e-6, dict(single_out)
        assert "trailing stop hit" in single_out["notes"], dict(single_out)
        sstore.close()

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

        # A close back through the order-block boundary invalidates even when
        # the wick has not tagged the buffered stop or the absorption extreme.
        pid3 = pstore.log_pending(
            symbol="EURUSD=X", direction="long", timeframe="15m", entry=1.002,
            stop_loss=0.995, take_profits=[1.008, 1.011, 1.014, 1.017],
            tp_rrs=[2, 3, 4, 5], lots=0.1, risk_pct=0.5, score=80, confidence=0.7,
            reasoning="verify", setup_type="Institutional Absorption",
            features={"score": 0.7, "invalidation_level": 1.004},
            extreme=1.0, trigger_price=1.002,
            session_label="London", insight="verify",
        )
        pstore.conn.execute("UPDATE pending_signals SET ts_utc=? WHERE id=?", (old, pid3))
        pstore.conn.commit()
        prow3 = pstore.conn.execute("SELECT * FROM pending_signals WHERE id=?", (pid3,)).fetchone()
        assert _confirm_pending_row(pstore, pengine, prow3, calm, True) == "discarded"
        reason = pstore.conn.execute(
            "SELECT notes FROM pending_signals WHERE id=?", (pid3,)
        ).fetchone()[0]
        assert "structural anchor" in reason, reason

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

        # Scan-only must not resolve old signals, confirm pending rows, or
        # write a new pending setup. It is observation, not execution.
        with patch.object(
            tank, "resolve_open_signals",
            side_effect=AssertionError("scan-only must not resolve"),
        ), patch.object(
            tank, "process_pending_signals",
            side_effect=AssertionError("scan-only must not confirm"),
        ):
            tank.run_pass(
                cfg, astore, aengine,
                write_state=False, confirm_pending=False,
            )
        assert astore.pending_all() == []
        astore.close()

    # Six-hour heartbeat: send once, persist the window, then stay quiet.
    with tempfile.TemporaryDirectory() as tmp:
        hstore = Store(str(Path(tmp) / "heartbeat.db"))
        hstore.log_rejection("EURUSD=X", "insufficient liquidity target")
        hstore.log_rejection("EURUSD=X", "insufficient liquidity target")
        hstore.log_rejection("GBPUSD=X", "outside kill zone")
        hcfg = dataclasses.replace(
            settings, symbols=("EURUSD=X", "GBPUSD=X"), heartbeat_hours=6.0
        )
        with patch.object(tank, "send_heartbeat", return_value=True) as hb:
            assert tank.maybe_send_heartbeat(hcfg, hstore) is True
            hb.assert_called_once()
            assert hstore.last_event_ts("heartbeat") is not None
            assert tank.maybe_send_heartbeat(hcfg, hstore) is False
        top = hstore.top_rejections("2000-01-01T00:00:00+00:00", 5)
        assert top[0] == ("insufficient liquidity target", 2), top
        hstore.close()

    print("VERIFY_CONTINUOUS_SCAN_OK")
    print("VERIFY_HEARTBEAT_OK")
    print("VERIFY_PENDING_OK")
    print("VERIFY_INSTITUTIONAL_OK")
    print(
        f"absorption_z={ab.volume_z:.2f} range_ratio={ab.range_ratio:.2f} "
        f"final={plan.target_label} {plan.target_pips:.0f}pips {plan.runway_rr:.2f}R "
        f"tp_labels={[tp.label for tp in plan.take_profits]} "
        f"tp_rrs={[tp.rr for tp in plan.take_profits]}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
