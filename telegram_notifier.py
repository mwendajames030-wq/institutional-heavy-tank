"""
telegram_notifier.py
====================
JTECH TRADING COMPANY signal routing.

Premium, research-backed layout: brand header, asset + direction block, the
psychological hook, entry/stop, a four-tier TP ladder with explicit R:R, the
AI macro insight, and the VIP call-to-action. No dry-run disclaimers are ever
included in the published signal.

Deliberately dependency-light: a single `requests.post` to the Bot API with a
10s timeout and one retry. If credentials are absent the notifier degrades to a
structured log line so the tank still runs in development.
"""

from __future__ import annotations

import html
import logging
import time
from typing import Iterable

import requests

from config import settings
from risk_manager import TradePlan

log = logging.getLogger("heavy_tank.telegram")

_API = "https://api.telegram.org/bot{token}/sendMessage"

VIP_LINK = "https://t.me/+5V8km6iPrD45MTY0"
_DEFAULT_RRS = (2.0, 5.0, 10.0, 20.0)

_DIRECTION_EMOJI = {"long": "\U0001F7E2", "short": "\U0001F534"}  # green/red circle
_ASSET_EMOJI = {
    "GC": "\U0001F7E1",   # gold
    "SI": "\u26AA",       # silver
    "BTC": "\U0001F7E0",  # bitcoin
}


def _pretty(symbol: str) -> str:
    """Readable label for broker/yfinance tickers."""
    s = symbol.upper()
    for suffix in ("=X", "=F", "-USD"):
        if s.endswith(suffix):
            s = s[: -len(suffix)]
    return {"GC": "XAUUSD", "SI": "XAGUSD", "BTC": "BTCUSD"}.get(s, s)


def _base(symbol: str) -> str:
    s = symbol.upper()
    for suffix in ("=X", "=F", "-USD"):
        if s.endswith(suffix):
            s = s[: -len(suffix)]
    return s


def _asset_emoji(symbol: str) -> str:
    return _ASSET_EMOJI.get(_base(symbol), "\U0001F48E")


def _clean(value: str | None, limit: int = 420) -> str:
    text = " ".join((value or "").split())
    return html.escape(text[:limit])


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
    tp_rrs: Iterable[float] | None = None,
    lots: float | None = None,
    risk_pct: float | None = None,
    score: int | None = None,
    timeframe: str | None = None,
    macro_insight: str | None = None,
    hook: str | None = None,
    pattern: str | None = None,
    session_label: str | None = None,
) -> bool:
    """Format and dispatch the JTECH premium signal."""
    tps = list(tps)
    rrs = list(tp_rrs) if tp_rrs is not None else list(_DEFAULT_RRS)
    if len(rrs) < len(tps):
        rrs += list(_DEFAULT_RRS)[len(rrs):]

    is_long = direction.lower() == "long"
    dir_label = "BUY" if is_long else "SELL"
    dir_emoji = _DIRECTION_EMOJI.get(direction.lower(), "\u26AA")
    tf = timeframe or settings.timeframe

    if hook:
        hook_text = hook
    elif (pattern or "").upper() == "JUDAS SWING":
        hook_text = "\U0001F525 LIQUIDITY TRAPPED \u2014 JUDAS SWING"
    else:
        hook_text = "\U0001F4B0 MASSIVE ASYMMETRIC SETUP"

    medals = ("\U0001F947", "\U0001F948", "\U0001F949", "\U0001F3C6")
    insight = macro_insight or "Macro structure aligned with the order-flow bias."

    lines = [
        "\u26A1\uFE0F <b>JTECH TRADING COMPANY</b> \u26A1\uFE0F",
        "\u2501\u2501\u2501\u2501\u2501\u2501\u2501\u2501\u2501\u2501\u2501\u2501\u2501\u2501\u2501\u2501\u2501\u2501\u2501\u2501",
        f"{_asset_emoji(symbol)} <b>{html.escape(_pretty(symbol))}</b>  \u2022  "
        f"{dir_emoji} <b>{dir_label}</b>  \u2022  {html.escape(tf)}",
        f"<b>{_clean(hook_text, 120)}</b>",
    ]
    if session_label:
        lines.append(f"\U0001F552 <i>{_clean(session_label, 60)}</i>")
    lines += [
        "\u2501\u2501\u2501\u2501\u2501\u2501\u2501\u2501\u2501\u2501\u2501\u2501\u2501\u2501\u2501\u2501\u2501\u2501\u2501\u2501",
        "",
        f"\U0001F3AF <b>ENTRY:</b> <code>{entry:.5f}</code>",
        f"\U0001F6D1 <b>STOP LOSS:</b> <code>{sl:.5f}</code>",
        "",
        "\U0001F4B0 <b>TAKE PROFITS</b>",
    ]

    for i, (tp, rr) in enumerate(zip(tps, rrs), start=1):
        medal = medals[i - 1] if i <= len(medals) else "\u2022"
        lines.append(
            f"{medal} <b>TP{i}</b>  <code>{tp:.5f}</code>  \u2022  <b>1:{rr:g}</b>"
        )

    lines.append("")
    if score is not None:
        lines.append(f"\U0001F4CA <b>SETUP SCORE:</b> <code>{score}/100</code>")
    if lots is not None:
        lines.append(f"\U0001F4E6 <b>POSITION:</b> <code>{lots:.2f} lots</code>")
    if risk_pct is not None:
        lines.append(f"\u2696\uFE0F <b>RISK:</b> <code>{risk_pct:.2f}%</code>")

    lines += [
        "",
        "\U0001F9E0 <b>AI MACRO INSIGHT</b>",
        f"<i>{_clean(insight)}</i>",
    ]
    if reasoning:
        lines += ["", f"\U0001F50E <b>CONFLUENCE:</b> <i>{_clean(reasoning, 300)}</i>"]

    lines += [
        "",
        "\u2501\u2501\u2501\u2501\u2501\u2501\u2501\u2501\u2501\u2501\u2501\u2501\u2501\u2501\u2501\u2501\u2501\u2501\u2501\u2501",
        f"\U0001F680 Want live entries? Join JTECH VIP: {VIP_LINK}",
    ]

    return _post("\n".join(lines))


def send_alert(message: str) -> bool:
    """Free-form operational alert (drawdown halt, data outage, etc.)."""
    return _post(f"\u26A0\uFE0F <b>JTECH Ops</b>\n{html.escape(message)}")


if __name__ == "__main__":  # pragma: no cover - manual smoke test
    logging.basicConfig(level=logging.INFO)
    send_trade_signal(
        symbol="EURUSD=X",
        direction="long",
        entry=1.08420,
        sl=1.08100,
        tps=[1.09060, 1.10020, 1.11620, 1.14820],
        tp_rrs=[2.0, 5.0, 10.0, 20.0],
        reasoning="Sell-side sweep at 1.0815 + bullish CHoCH + discount below VAL.",
        lots=0.42,
        risk_pct=0.5,
        score=85,
        macro_insight="DXY -0.21% and US10Y cooling: dollar liquidity is rotating into risk.",
        pattern="JUDAS SWING",
        session_label="London Open",
    )
