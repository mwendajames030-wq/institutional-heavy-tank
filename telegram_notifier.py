"""
telegram_notifier.py
====================
JTECH TRADING COMPANY signal routing.

Institutional narrative only: no debug counters, no model names, no confidence
internals. Brand header, absorption hook, trade geometry, narrative AI insight,
VIP footer. Every published message is the same visual standard.
"""

from __future__ import annotations

import html
import logging
import time
from datetime import datetime, timezone
from typing import Iterable

import requests

from config import settings
from risk_manager import pips_between

log = logging.getLogger("heavy_tank.telegram")

_API = "https://api.telegram.org/bot{token}/sendMessage"

VIP_LINK = "https://t.me/+5V8km6iPrD45MTY0"

_DIRECTION_EMOJI = {"long": "\U0001F7E2", "short": "\U0001F534"}
_ASSET_EMOJI = {
    "GC": "\U0001F7E1",
    "SI": "\u26AA",
    "BTC": "\U0001F7E0",
}


def _pretty(symbol: str) -> str:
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
    tp_pips: Iterable[float] | None = None,
    tp_labels: Iterable[str] | None = None,
    lots: float | None = None,
    risk_pct: float | None = None,
    score: int | None = None,
    timeframe: str | None = None,
    macro_insight: str | None = None,
    hook: str | None = None,
    pattern: str | None = None,
    session_label: str | None = None,
    daily_line: str | None = None,
    confirmed_after_min: float | None = None,
) -> bool:
    """Format and dispatch the JTECH institutional signal."""
    tps = list(tps)
    rrs = list(tp_rrs) if tp_rrs is not None else []
    labels = list(tp_labels) if tp_labels is not None else []
    pips = list(tp_pips) if tp_pips is not None else [
        pips_between(symbol, entry, tp) for tp in tps
    ]
    tf = timeframe or settings.timeframe

    is_long = direction.lower() == "long"
    dir_label = "BUY" if is_long else "SELL"
    dir_emoji = _DIRECTION_EMOJI.get(direction.lower(), "\u26AA")

    hook_text = hook or "\U0001F525 ABSORPTION CONFIRMED AFTER 5M RETEST."
    insight = macro_insight or (
        "Aggressive flow absorbed into passive liquidity. VWAP and daily value "
        "area agree with the institutional bias."
    )
    medals = ("\U0001F947", "\U0001F948", "\U0001F949", "\U0001F3C6")

    lines = [
        "\u26A1 <b>JTECH INSTITUTIONAL CONFIRMED</b> \u26A1",
        "\u2501\u2501\u2501\u2501\u2501\u2501\u2501\u2501\u2501\u2501\u2501\u2501\u2501\u2501\u2501\u2501\u2501\u2501\u2501\u2501",
        f"{_asset_emoji(symbol)} <b>{html.escape(_pretty(symbol))}</b>  \u2022  "
        f"{dir_emoji} <b>{dir_label}</b>  \u2022  {html.escape(tf)}",
        f"<b>{_clean(hook_text, 140)}</b>",
    ]
    if session_label:
        lines.append(f"\U0001F552 <i>{_clean(session_label, 60)}</i>")
    if confirmed_after_min is not None:
        lines.append(
            f"\u23F1 <b>CONFIRMED AFTER:</b> <code>{confirmed_after_min:.1f} min</code> "
            "of absorption retest"
        )
    if pattern:
        lines.append(f"\U0001F9E9 <b>CONFLUENCE:</b> <i>{_clean(pattern, 100)}</i>")
    if daily_line:
        daily_text, _, warning = daily_line.partition(" || ")
        if daily_text:
            lines.append(
                f"\U0001F4CA <b>DAILY:</b> <i>{_clean(daily_text, 180)}</i>"
            )
        if warning:
            lines.append(f"\u26A0\uFE0F <b>{_clean(warning, 120)}</b>")

    lines += [
        "\u2501\u2501\u2501\u2501\u2501\u2501\u2501\u2501\u2501\u2501\u2501\u2501\u2501\u2501\u2501\u2501\u2501\u2501\u2501\u2501",
        "",
        f"\U0001F3AF <b>ENTRY:</b> <code>{entry:.5f}</code>",
        f"\U0001F6D1 <b>STOP LOSS:</b> <code>{sl:.5f}</code>",
    ]
    if pips:
        final_label = labels[-1] if labels else ""
        label_suffix = f"  \u2022  <i>{_clean(final_label, 40)}</i>" if final_label else ""
        lines.append(
            f"\U0001F3C1 <b>TARGET:</b> <code>{tps[-1]:.5f}</code>  \u2022  "
            f"<b>{pips[-1]:.0f} PIPS</b>{label_suffix}"
        )
    lines += [
        "",
        "\U0001F4B0 <b>TAKE PROFITS</b>",
    ]
    for i, tp in enumerate(tps, start=1):
        medal = medals[i - 1] if i <= len(medals) else "\u2022"
        rr = rrs[i - 1] if i - 1 < len(rrs) else None
        pip = pips[i - 1] if i - 1 < len(pips) else None
        label = labels[i - 1] if i - 1 < len(labels) else ""
        pip_suffix = f"  \u2022  <b>+{pip:.0f} pips</b>" if pip is not None else ""
        rr_suffix = f"  \u2022  <b>1:{rr:g}</b>" if rr is not None else ""
        label_suffix = f"  \u2022  <i>{_clean(label, 40)}</i>" if label else ""
        lines.append(
            f"{medal} <b>TP{i}</b>  <code>{tp:.5f}</code>"
            f"{pip_suffix}{rr_suffix}{label_suffix}"
        )

    if len(tps) == 1:
        lines.append(
            "\U0001F504 <b>TRAIL:</b> <i>M15 swing trail to final liquidity pool</i>"
        )
    else:
        lines.append(
            "\U0001F504 <b>TRAIL:</b> <i>SL to breakeven after TP1; "
            "trail M15 swing after TP2</i>"
        )

    lines += [
        "",
        "\U0001F9E0 <b>AI MACRO INSIGHT</b>",
        f"<i>{_clean(insight)}</i>",
        "",
        "\u2501\u2501\u2501\u2501\u2501\u2501\u2501\u2501\u2501\u2501\u2501\u2501\u2501\u2501\u2501\u2501\u2501\u2501\u2501\u2501",
        f"\U0001F680 Want live entries? Join JTECH VIP: {VIP_LINK}",
    ]

    return _post("\n".join(lines))


def send_heartbeat(
    *,
    active_scans: int,
    pending: int,
    open_signals: int,
    rejections: list[tuple[str, int]] | None = None,
    window_hours: float = 6.0,
) -> bool:
    """Six-hour ops heartbeat: live coverage, queue, and top rejection reasons."""
    stamp = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    lines = [
        "<b>JTECH OPS HEARTBEAT</b>",
        "\u2501\u2501\u2501\u2501\u2501\u2501\u2501\u2501\u2501\u2501\u2501\u2501\u2501\u2501\u2501\u2501\u2501\u2501\u2501\u2501",
        f"<b>TIME:</b> <code>{stamp}</code>",
        f"<b>WINDOW:</b> last {window_hours:.0f}h",
        f"<b>ACTIVE SCANS:</b> <code>{active_scans}</code> symbols",
        f"<b>OPEN SIGNALS:</b> <code>{open_signals}</code>",
        f"<b>PENDING CONFIRMATIONS:</b> <code>{pending}</code>",
        "",
        "<b>TOP REJECTION REASONS</b>",
    ]
    if rejections:
        for index, (reason, hits) in enumerate(rejections, start=1):
            lines.append(
                f"{index}. <i>{_clean(reason, 100)}</i> \u2014 <b>{hits}</b>"
            )
    else:
        lines.append("<i>No rejections logged in this window.</i>")
    lines += [
        "",
        "\u2501\u2501\u2501\u2501\u2501\u2501\u2501\u2501\u2501\u2501\u2501\u2501\u2501\u2501\u2501\u2501\u2501\u2501\u2501\u2501",
        "<i>Engine alive. Live chain running.</i>",
    ]
    return _post("\n".join(lines))


def send_alert(message: str) -> bool:
    return _post(f"\u26A0\uFE0F <b>JTECH Ops</b>\n{html.escape(message)}")
