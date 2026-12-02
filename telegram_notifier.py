"""
telegram_notifier.py
====================
Signal routing to Telegram via the Bot API.

Deliberately dependency-light: a single `requests.post` to
`https://api.telegram.org/bot<TOKEN>/sendMessage`. No bot framework, no polling,
no event loop - this runs inside the headless execution loop and must never block
it for long (10s hard timeout, one retry).

If Telegram credentials are absent the notifier degrades to a structured log line
so the tank still runs in development.
"""

from __future__ import annotations

import logging
import time
from typing import Iterable

import requests

from config import settings
from risk_manager import TradePlan

log = logging.getLogger("heavy_tank.telegram")

_API = "https://api.telegram.org/bot{token}/sendMessage"

_DIRECTION_EMOJI = {"long": "\U0001F7E2", "short": "\U0001F534"}  # green/red circle
_BIAS_EMOJI = {"bullish": "\u25B2", "bearish": "\u25BC"}


def _pretty(symbol: str) -> str:
    """Readable label for broker/yfinance tickers."""
    s = symbol.upper()
    for suffix in ("=X", "=F", "-USD"):
        if s.endswith(suffix):
            s = s[: -len(suffix)]
    return {"GC": "XAUUSD", "SI": "XAGUSD", "BTC": "BTCUSD"}.get(s, s)


def _post(text: str, parse_mode: str = "HTML") -> bool:
    if not settings.telegram.enabled:
        log.info("[telegram-disabled] %s", text.replace("<b>", "").replace("</b>", ""))
        return False

    url = _API.format(token=settings.telegram.token)
    payload = {
        "chat_id": settings.telegram.chat_id,
        "text": text,
        "parse_mode": parse_mode,
        "disable_web_page_preview": True,
    }

    for attempt in range(2):
        try:
            resp = requests.post(url, json=payload, timeout=10)
            if resp.status_code == 200 and resp.json().get("ok"):
                return True
            log.warning("Telegram HTTP %s: %s", resp.status_code, resp.text[:200])
        except requests.RequestException as exc:
            log.warning("Telegram post failed (attempt %d): %s", attempt + 1, exc)
        time.sleep(1.0 * (attempt + 1))
    return False


def send_trade_signal(
    symbol: str,
    direction: str,
    entry: float,
    sl: float,
    tps: Iterable[float],
    reasoning: str,
    *,
    lots: float | None = None,
    risk_pct: float | None = None,
    score: int | None = None,
    timeframe: str | None = None,
) -> bool:
    """
    Format and dispatch a trade signal.

    Parameters mirror the execution layer: `tps` is the ordered price ladder;
    `reasoning` is a short human-readable confluence summary (already vetted by
    the AI veto upstream).
    """
    tps = list(tps)
    emoji = _DIRECTION_EMOJI.get(direction.lower(), "\u26AA")
    dir_label = direction.upper()
    tf = timeframe or settings.timeframe

    lines = [
        f"{emoji} <b>HEAVY TANK SIGNAL</b> {emoji}",
        f"<b>{_pretty(symbol)}</b>  |  {dir_label}  |  {tf}",
        "",
        f"Entry:  <code>{entry:.5f}</code>",
        f"Stop:   <code>{sl:.5f}</code>",
    ]
    for i, tp in enumerate(tps, start=1):
        lines.append(f"TP{i}:    <code>{tp:.5f}</code>")

    if lots is not None:
        lines.append(f"Lots:   <code>{lots:.2f}</code>")
    if risk_pct is not None:
        lines.append(f"Risk:   <code>{risk_pct:.2f}%</code>")
    if score is not None:
        lines.append(f"Score:  <code>{score}/100</code>")

    lines += ["", f"<i>{reasoning}</i>"]

    if settings.dry_run:
        lines.append("\n\U0001F6A7 <b>DRY RUN</b> - no order placed")

    text = "\n".join(lines)
    return _post(text)


def send_alert(message: str) -> bool:
    """Free-form operational alert (drawdown halt, data outage, etc.)."""
    return _post(f"\u26A0\uFE0F <b>Heavy Tank</b>\n{message}")


if __name__ == "__main__":  # pragma: no cover - manual smoke test
    logging.basicConfig(level=logging.INFO)
    send_trade_signal(
        symbol="EURUSD",
        direction="long",
        entry=1.0842,
        sl=1.0810,
        tps=[1.0906, 1.1002, 1.1162, 1.1482],
        reasoning="Sell-side sweep at 1.0815 + bullish CHoCH + discount below VAL.",
        lots=0.42,
        risk_pct=0.5,
        score=85,
    )
