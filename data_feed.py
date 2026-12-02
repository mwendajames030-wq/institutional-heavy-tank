"""
data_feed.py
============
Unified market-data access with graceful degradation.

Priority chain for OHLCV:
    1. MetaTrader5 terminal (Windows only) - lowest latency, broker-native.
    2. biquote.io REST feed          - free, keyless, MT5-sourced, cross-platform.
    3. yfinance                      - best-effort fallback for DXY / US10Y.

All functions return pandas DataFrames with a canonical schema:
    index : UTC DatetimeIndex, ascending
    cols  : open, high, low, close, volume

Nothing here raises on a missing network: it returns an empty, well-typed frame
so the scanner simply reports "no data" instead of crashing the loop.
"""

from __future__ import annotations

import logging
from datetime import datetime, timezone

import pandas as pd
import requests

from config import settings

log = logging.getLogger("heavy_tank.feed")

_OHLC_COLS = ["open", "high", "low", "close", "volume"]


def _empty() -> pd.DataFrame:
    return pd.DataFrame(columns=_OHLC_COLS, dtype=float)


# --------------------------------------------------------------------------- #
#  1. MetaTrader5
# --------------------------------------------------------------------------- #
def _mt5_frames(symbol: str, timeframe: str, bars: int) -> pd.DataFrame:
    """Pull bars from a running MT5 terminal. Windows only."""
    try:
        import MetaTrader5 as mt5  # type: ignore
    except Exception:
        return _empty()

    tf_map = {
        "1m": mt5.TIMEFRAME_M1,
        "5m": mt5.TIMEFRAME_M5,
        "15m": mt5.TIMEFRAME_M15,
        "30m": mt5.TIMEFRAME_M30,
        "1h": mt5.TIMEFRAME_H1,
        "4h": mt5.TIMEFRAME_H4,
        "1d": mt5.TIMEFRAME_D1,
    }
    tf = tf_map.get(timeframe, mt5.TIMEFRAME_M15)

    if not mt5.initialize():
        log.debug("MT5 initialize() failed: %s", mt5.last_error())
        return _empty()

    try:
        rates = mt5.copy_rates_from_pos(symbol, tf, 0, bars)
    finally:
        mt5.shutdown()

    if rates is None or len(rates) == 0:
        return _empty()

    df = pd.DataFrame(rates)
    df["time"] = pd.to_datetime(df["time"], unit="s", utc=True)
    df = df.rename(columns={"tick_volume": "volume"})
    df = df.set_index("time")[["open", "high", "low", "close", "volume"]]
    return df.astype(float)


# --------------------------------------------------------------------------- #
#  2. biquote.io (free, keyless)
# --------------------------------------------------------------------------- #
def _biquote_frames(symbol: str, timeframe: str, bars: int) -> pd.DataFrame:
    interval = timeframe if timeframe in {"1m", "5m", "15m", "30m", "1h", "4h", "1d"} else "15m"
    url = f"{settings.biquote_base_url}/api/{symbol}/ohlc"
    try:
        resp = requests.get(url, params={"interval": interval, "limit": bars}, timeout=10)
        resp.raise_for_status()
        payload = resp.json()
    except Exception as exc:  # noqa: BLE001
        log.debug("biquote OHLC failed for %s: %s", symbol, exc)
        return _empty()

    if isinstance(payload, dict):
        rows = payload.get("bars") or payload.get("candles") or payload.get("data") or []
    else:
        rows = payload or []
    if not rows:
        return _empty()

    df = pd.DataFrame(rows)
    # Normalise whatever keys the feed uses into the canonical schema.
    rename = {}
    for cand in df.columns:
        low = str(cand).lower()
        if low in {"time", "timestamp", "date", "t", "opentime", "open_time"}:
            rename[cand] = "time"
        elif low in {"open", "o"}:
            rename[cand] = "open"
        elif low in {"high", "h"}:
            rename[cand] = "high"
        elif low in {"low", "l"}:
            rename[cand] = "low"
        elif low in {"close", "c"}:
            rename[cand] = "close"
        elif low in {"volume", "v"}:
            rename[cand] = "volume"
        elif low in {"tickvolume", "tick_volume"}:
            rename[cand] = "tickVolume"
    df = df.rename(columns=rename)

    if "time" not in df.columns:
        return _empty()

    df["time"] = pd.to_datetime(df["time"], utc=True, errors="coerce")
    if "volume" not in df.columns or (df["volume"].fillna(0) == 0).all():
        df["volume"] = df.get("tickVolume", 1.0)
    df = df.dropna(subset=["time"]).set_index("time").sort_index()
    for col in ("open", "high", "low", "close"):
        if col not in df.columns:
            return _empty()
    if "volume" not in df.columns:
        df["volume"] = 1.0
    return df[["open", "high", "low", "close", "volume"]].astype(float)


# --------------------------------------------------------------------------- #
#  3. yfinance fallback (macro series: DXY, US10Y)
# --------------------------------------------------------------------------- #
_YF_MAP = {"DXY": "DX-Y.NYB", "US10Y": "^TNX"}


def _is_yf_symbol(symbol: str) -> bool:
    """Yahoo Finance tickers used by the expanded 31-asset basket."""
    s = symbol.upper()
    return s.endswith("=X") or s.endswith("=F") or s.endswith("-USD") or s in _YF_MAP


def _yfinance_frames(symbol: str, timeframe: str, bars: int) -> pd.DataFrame:
    try:
        import yfinance as yf
    except Exception:
        return _empty()

    ticker = _YF_MAP.get(symbol, symbol)
    period_map = {"1m": "5d", "5m": "1mo", "15m": "1mo", "30m": "1mo",
                  "1h": "3mo", "4h": "6mo", "1d": "1y"}
    try:
        raw = yf.download(
            ticker,
            period=period_map.get(timeframe, "1mo"),
            interval=timeframe if timeframe != "4h" else "1h",
            progress=False,
            auto_adjust=True,
        )
    except Exception as exc:  # noqa: BLE001
        log.debug("yfinance failed for %s: %s", symbol, exc)
        return _empty()

    if raw is None or raw.empty:
        return _empty()

    if isinstance(raw.columns, pd.MultiIndex):
        raw.columns = raw.columns.get_level_values(0)

    df = raw.rename(columns=str.lower)
    if "adj close" in df.columns and "close" not in df.columns:
        df = df.rename(columns={"adj close": "close"})
    df.index = pd.to_datetime(df.index, utc=True)
    if "volume" not in df.columns:
        df["volume"] = 0.0
    df = df[[c for c in ["open", "high", "low", "close", "volume"] if c in df.columns]]
    for col in ("open", "high", "low", "close"):
        if col not in df.columns:
            return _empty()
    return df.tail(bars).astype(float)


# --------------------------------------------------------------------------- #
#  Public API
# --------------------------------------------------------------------------- #
def get_ohlcv(symbol: str, timeframe: str | None = None, bars: int | None = None) -> pd.DataFrame:
    """Return canonical OHLCV for `symbol`, trying each source in turn."""
    timeframe = timeframe or settings.timeframe
    bars = bars or settings.bars

    # Yahoo-style tickers (EURUSD=X, GC=F, BTC-USD, DXY, US10Y) go straight to
    # yfinance; the biquote/MT5 endpoints don't understand these symbols.
    if _is_yf_symbol(symbol):
        return _yfinance_frames(symbol, timeframe, bars)

    for fetcher in (_mt5_frames, _biquote_frames):
        df = fetcher(symbol, timeframe, bars)
        if not df.empty:
            return df

    log.warning("No data for %s (%s) from any source", symbol, timeframe)
    return _empty()


def get_macro_snapshot() -> dict[str, float]:
    """
    Latest DXY and US10Y values plus their % change over the loaded window.

    Used by the AI brain for the inverse-correlation veto (a long-DXY / rising
    yields tape argues against long risk-FX ideas).
    """
    out: dict[str, float] = {}
    for sym in settings.macro_symbols:
        df = get_ohlcv(sym, "1h", 48)
        if df.empty or len(df) < 2:
            continue
        last, first = df["close"].iloc[-1], df["close"].iloc[-2]
        out[sym] = float(last)
        out[f"{sym}_pct"] = float((last - first) / first * 100.0) if first else 0.0
    return out


if __name__ == "__main__":  # pragma: no cover - manual smoke test
    logging.basicConfig(level=logging.INFO)
    for s in ("EURUSD", "XAUUSD", "DXY", "US10Y"):
        frame = get_ohlcv(s)
        print(f"{s:8} rows={len(frame)} last={None if frame.empty else frame.index[-1]}")
