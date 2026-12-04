"""Isolated verification of the daily-context layer and its integration."""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

import main as tank_main
import telegram_notifier as tg
from adaptive import AdaptiveEngine
from daily_context import DailyContext, build_daily_context
from main import Store, _confirm_pending_row
from risk_manager import build_trade_plan, validate_plan
from scanner import scan_symbol, setup_features


def _intraday_frame() -> pd.DataFrame:
    """Three UTC days of 15m bars with clean prior-day extrema."""
    end = pd.Timestamp("2026-12-03 12:00", tz="UTC")
    start = pd.Timestamp("2026-12-01 00:00", tz="UTC")
    idx = pd.date_range(start, end, freq="15min")
    rows = []
    for ts in idx:
        day = ts.date()
        if day == pd.Timestamp("2026-12-01").date():
            base, high, low, close = 1.0000, 1.0060, 0.9940, 1.0040
        elif day == pd.Timestamp("2026-12-02").date():
            base, high, low, close = 1.0040, 1.0120, 1.0020, 1.0110
        else:
            base, high, low, close = 1.0110, 1.0130, 1.0090, 1.0120
        op = base
        cl = close if (ts.hour == 23 and ts.minute == 45) else base
        hi = high if (ts.hour == 14 and ts.minute == 0) else max(op, cl) + 0.0002
        lo = low if (ts.hour == 3 and ts.minute == 0) else min(op, cl) - 0.0002
        rows.append((ts, op, hi, lo, cl, 1000.0))
    return pd.DataFrame(
        rows, columns=["time", "open", "high", "low", "close", "volume"]
    ).set_index("time")


def _daily_frame() -> pd.DataFrame:
    idx = pd.date_range("2026-11-03", "2026-12-02", freq="D", tz="UTC")
    rows = []
    for i, ts in enumerate(idx):
        if ts.date() == pd.Timestamp("2026-12-02").date():
            op, hi, lo, cl = 1.0040, 1.0120, 1.0020, 1.0110
        else:
            op = 1.0000 + i * 0.0002
            hi, lo, cl = op + 0.006, op - 0.004, op + 0.003
        rows.append((ts, op, hi, lo, cl, 1000.0))
    return pd.DataFrame(
        rows, columns=["time", "open", "high", "low", "close", "volume"]
    ).set_index("time")


def _setup_frame(n: int = 120) -> pd.DataFrame:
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


def _risk_daily() -> pd.DataFrame:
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


def _context(**overrides) -> DailyContext:
    values = dict(
        symbol="EURUSD=X",
        date="2026-12-02",
        pdh=1.0200,
        pdl=0.9800,
        pdc=1.0100,
        pdo=1.0000,
        pwh=1.0300,
        pwl=0.9700,
        adr=0.0200,
        prior_poc=1.0000,
        prior_vah=1.0050,
        prior_val=0.9950,
        prior_vwap=1.0005,
        bias="bullish",
        bias_score=0.60,
        daily_trend="bullish",
        sweep_state="inside prior range",
        sweep_bias="neutral",
        gap_state="inside prior range",
    )
    values.update(overrides)
    return DailyContext(**values)


def main() -> int:
    intraday = _intraday_frame()
    daily = _daily_frame()
    ctx = build_daily_context("EURUSD=X", intraday, daily)
    assert ctx is not None
    assert abs(ctx.pdh - 1.0120) < 1e-9, "must use the completed prior day, not today"
    assert abs(ctx.pdl - 1.0020) < 1e-9
    assert ctx.adr > 0
    assert ctx.prior_poc > 0 and ctx.prior_vah >= ctx.prior_poc >= ctx.prior_val
    assert ctx.prior_vwap > 0
    assert ctx.levels and any(level.label == "PDH" for level in ctx.levels)
    assert ctx.bias in {"bullish", "bearish", "neutral"}
    assert "PDH" in ctx.telegram_line() and "PDL" in ctx.telegram_line()
    assert set(ctx.as_features("long")) >= {
        "daily_bias", "daily_aligned", "daily_sweep", "daily_range_pct",
    }
    hit, label, _ = ctx.level_confluence(ctx.prior_poc)
    assert hit and label == "Prior POC"
    picked = ctx.context_target(1.0000, "long", 0.0100, 0.0300)
    assert picked is not None and picked[0] > 1.0000
    opp_price, opp_label, opp_dist = ctx.opposing_level(1.0000, "long")
    assert opp_price > 1.0000 and opp_label and opp_dist > 0

    # Scanner integration: daily bias is attached, scored and added to features.
    setup = scan_symbol(
        "EURUSD=X", _setup_frame(), macro={"DXY_pct": -0.3, "US10Y_pct": -0.2},
        daily=_context(),
    )
    assert setup is not None
    assert setup.daily is not None and setup.daily.bias == "bullish"
    assert setup.daily_aligned
    features = setup_features(setup)
    assert features["daily_bias"] == 1.0
    assert features["daily_aligned"] == 1.0
    assert "daily_level_confluence" in features

    # Liquidity map: daily context supplies ERL targets; TP1 must beat the
    # structural stop distance and every TP carries its pool name.
    plan = build_trade_plan(setup, _setup_frame(), daily_df=_risk_daily())
    assert plan is not None and validate_plan(plan)
    assert plan.daily_bias == "bullish"
    assert "BULLISH BIAS" in plan.daily_line
    labels = [tp.label for tp in plan.take_profits]
    assert any("Previous Day High" in label or "PDH" in label for label in labels), labels
    assert plan.rr_to_first > 1.0
    assert plan.target_price >= setup.daily.pdh - 1e-9, plan.target_price

    # A daily level sitting directly ahead is context only; it must not veto.
    blocked = _context(prior_vah=1.0015)
    setup_blocked = scan_symbol(
        "EURUSD=X", _setup_frame(), macro={"DXY_pct": -0.3, "US10Y_pct": -0.2},
        daily=blocked,
    )
    assert setup_blocked is not None
    assert build_trade_plan(
        setup_blocked, _setup_frame(), daily_df=_risk_daily()
    ) is not None, "level directly ahead must not abort"

    # Telegram renders the daily line without leaking debug text.
    captured: list[str] = []
    original_post = tg._post
    tg._post = lambda text, parse_mode="HTML": captured.append(text) or True  # type: ignore[assignment]
    try:
        assert tg.send_trade_signal(
            symbol="EURUSD=X", direction="long", entry=1.0, sl=0.999,
            tps=[1.01, 1.013, 1.016, 1.02], reasoning="verify",
            tp_rrs=[10, 13, 16, 20], tp_pips=[100, 130, 160, 200],
            tp_labels=[
                "Asian Session High", "London Session High",
                "NY Session High", "Previous Day High",
            ],
            pattern="Absorption + VWAP Bias",
            daily_line=(
                "BULLISH BIAS | PDH 1.02000 | PDL 0.98000"
                " || Macro Warning: Trading against Daily Bias"
            ),
            confirmed_after_min=5.0,
        )
    finally:
        tg._post = original_post  # type: ignore[assignment]
    assert captured and "DAILY:" in captured[0]
    assert "BULLISH BIAS" in captured[0]
    assert "CONFLUENCE:" in captured[0]
    assert "Absorption + VWAP Bias" in captured[0]
    assert "Asian Session High" in captured[0]
    assert "TRAIL:" in captured[0]
    assert "Macro Warning: Trading against Daily Bias" in captured[0]

    # Pending confirmation carries the daily line into the published signal.
    with tempfile.TemporaryDirectory() as tmp:
        store = Store(str(Path(tmp) / "daily.db"))
        engine = AdaptiveEngine(path=Path(tmp) / "daily.pkl")
        idx = pd.date_range(
            end=pd.Timestamp.now(tz="UTC").floor("15min"), periods=8, freq="15min", tz="UTC"
        )
        calm = pd.DataFrame(
            {"open": 1.002, "high": 1.004, "low": 1.001, "close": 1.003, "volume": 100.0},
            index=idx,
        )
        old = (pd.Timestamp.now(tz="UTC") - pd.Timedelta(minutes=6)).isoformat()
        pid = store.log_pending(
            symbol="EURUSD=X", direction="long", timeframe="15m", entry=1.002,
            stop_loss=0.999, take_profits=[1.008, 1.011, 1.014, 1.017],
            tp_labels=[
                "Asian Session High", "London Session High",
                "NY Session High", "Previous Day High",
            ],
            tp_rrs=[2, 3, 4, 5], lots=0.1, risk_pct=0.5, score=85, confidence=0.8,
            reasoning="verify", setup_type="Institutional Absorption",
            daily_line="BULLISH BIAS | PDH 1.02000 | PDL 0.98000",
            features={"score": 0.8}, extreme=1.0, trigger_price=1.002,
            session_label="London", insight="verify",
        )
        store.conn.execute("UPDATE pending_signals SET ts_utc=? WHERE id=?", (old, pid))
        store.conn.commit()
        row = store.conn.execute(
            "SELECT * FROM pending_signals WHERE id=?", (pid,)
        ).fetchone()
        assert row["daily_line"].startswith("BULLISH BIAS")

        captured_kw: list[dict] = []
        original_send = tank_main.send_trade_signal
        tank_main.send_trade_signal = lambda **kw: captured_kw.append(kw) or True  # type: ignore[assignment]
        try:
            assert _confirm_pending_row(store, engine, row, calm, True) == "confirmed"
        finally:
            tank_main.send_trade_signal = original_send  # type: ignore[assignment]
        assert captured_kw and captured_kw[0]["daily_line"].startswith("BULLISH BIAS")
        assert captured_kw[0]["tp_labels"][0] == "Asian Session High"
        stored = store.get_signal(int(store.conn.execute(
            "SELECT id FROM signals ORDER BY id DESC LIMIT 1"
        ).fetchone()[0]))
        assert stored["daily_line"].startswith("BULLISH BIAS")
        assert json.loads(stored["tp_labels"])[0] == "Asian Session High"

    print("VERIFY_DAILY_CONTEXT_OK")
    print(
        f"daily_date={ctx.date} bias={ctx.bias} adr={ctx.adr:.5f} "
        f"poc={ctx.prior_poc:.5f} target={plan.target_label} "
        f"{plan.target_pips:.0f}pips"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
