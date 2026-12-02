"""
ai_brain.py
===========
The veto layer: macro context, news risk, correlation sanity, an optional LLM
review, and an always-on incremental model (River) that learns from outcomes.

Three independent gates, each able to veto a setup:

    1. NEWS VETO      - a high-impact economic release is imminent.
    2. MACRO VETO     - DXY / US10Y are fighting the trade (correlation check).
    3. EDGE MODEL     - the online River classifier's probability is too low.

If an LLM is configured (OpenAI or a local Ollama endpoint) it is asked to
synthesize a one-paragraph judgement; otherwise the deterministic rules decide.
The LLM is never on the critical path: a timeout or missing key just skips it.
"""

from __future__ import annotations

import logging
import pickle
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import requests

from config import settings
from order_flow import FlowState
from scanner import Setup

log = logging.getLogger("heavy_tank.ai")


# --------------------------------------------------------------------------- #
#  Verdict
# --------------------------------------------------------------------------- #
@dataclass
class Verdict:
    approved: bool
    confidence: float            # 0..1
    reasons: list[str]
    llm_comment: str | None = None


# --------------------------------------------------------------------------- #
#  Online edge model (River) - learns from every resolved trade
# --------------------------------------------------------------------------- #
class OnlineEdgeModel:
    """
    Incremental logistic regression over setup features. Predicts P(win) before
    the trade opens and is updated with the realised label afterwards. Persisted
    to disk so learning survives restarts.

    River is imported lazily; if it is not installed the model abstains (returns
    0.5) instead of breaking the loop.
    """

    def __init__(self, path: Path | None = None):
        self.path = path or Path(__file__).resolve().parent / "edge_model.pkl"
        self._model = None
        self._init_model()

    def _init_model(self) -> None:
        try:
            from river import compose, linear_model, preprocessing  # type: ignore
        except Exception:  # noqa: BLE001
            log.info("River not installed - edge model abstains")
            return
        self._model = compose.Pipeline(
            preprocessing.StandardScaler(),
            linear_model.LogisticRegression(optimizer=None),
        )
        self._load()

    def _features(self, setup: Setup, flow: FlowState | None, macro: dict[str, float]) -> dict[str, float]:
        return {
            "score": setup.score / 100.0,
            "is_choch": float(setup.structure.is_choch),
            "vp_discount_or_premium": 1.0 if setup.vp.position != "value" else 0.0,
            "n_zones": float(len(setup.zones)),
            "cvd_slope": float(flow.cvd_slope) if flow else 0.0,
            "flow_agrees": float(flow is not None and flow.bias == setup.bias),
            "dxy_pct": float(macro.get("DXY_pct", 0.0)),
            "us10y_pct": float(macro.get("US10Y_pct", 0.0)),
            "direction_long": 1.0 if setup.direction == "long" else 0.0,
        }

    def predict(self, setup: Setup, flow: FlowState | None, macro: dict[str, float]) -> float:
        if self._model is None:
            return 0.5
        try:
            proba = self._model.predict_proba_one(self._features(setup, flow, macro))
            return float(proba.get(True, 0.5))
        except Exception as exc:  # noqa: BLE001
            log.debug("edge predict failed: %s", exc)
            return 0.5

    def learn(self, setup: Setup, flow: FlowState | None, macro: dict[str, float], won: bool) -> None:
        if self._model is None:
            return
        try:
            self._model.learn_one(self._features(setup, flow, macro), won)
            self._save()
        except Exception as exc:  # noqa: BLE001
            log.debug("edge learn failed: %s", exc)

    def _load(self) -> None:
        if self._model is None or not self.path.exists():
            return
        try:
            with self.path.open("rb") as fh:
                self._model = pickle.load(fh)
        except Exception as exc:  # noqa: BLE001
            log.warning("Could not load edge model (%s) - starting fresh", exc)

    def _save(self) -> None:
        try:
            with self.path.open("wb") as fh:
                pickle.dump(self._model, fh)
        except Exception as exc:  # noqa: BLE001
            log.debug("Could not persist edge model: %s", exc)


# --------------------------------------------------------------------------- #
#  News veto (biquote economic calendar)
# --------------------------------------------------------------------------- #
def _news_veto(setup: Setup) -> tuple[bool, str | None]:
    """
    Veto if a high-impact release for the pair's currencies lands within 30 min.
    Pair -> currencies: first 3 chars and last 3 chars (EUR/USD).
    """
    try:
        resp = requests.get(
            f"{settings.biquote_base_url}/api/calendar/upcoming",
            params={"importance": "high", "limit": 25},
            timeout=8,
        )
        resp.raise_for_status()
        events = resp.json()
    except Exception as exc:  # noqa: BLE001
        log.debug("calendar fetch failed: %s", exc)
        return False, None

    if isinstance(events, dict):
        events = events.get("events", [])

    leg = {setup.symbol[:3].upper(), setup.symbol[3:6].upper()}
    now = datetime.now(timezone.utc)

    for ev in events:
        currency = str(ev.get("currency", ev.get("country", ""))).upper()
        when = ev.get("time") or ev.get("date")
        if not when or not (currency in leg or currency in {"USD", "EUR", "GBP", "JPY", "ALL"}):
            continue
        try:
            ts = datetime.fromisoformat(str(when).replace("Z", "+00:00"))
            if ts.tzinfo is None:
                ts = ts.replace(tzinfo=timezone.utc)
        except ValueError:
            continue
        minutes = (ts - now).total_seconds() / 60.0
        if 0 <= minutes <= 30:
            return True, f"High-impact {currency} event '{ev.get('title', ev.get('event', 'release'))}' in {minutes:.0f} min"
    return False, None


# --------------------------------------------------------------------------- #
#  Macro / correlation veto
# --------------------------------------------------------------------------- #
def _macro_veto(setup: Setup, macro: dict[str, float]) -> tuple[bool, str | None]:
    """
    Simple, defensible correlation rules:

        * Long risk-FX (EUR/GBP/AUD) into a rising DXY or rising US10Y  -> veto.
        * Long USDJPY wants a *rising* DXY / yields; falling -> veto.
        * Gold (XAU) is inversely correlated to real yields / DXY:
          long XAU into rising DXY or yields -> veto.
    """
    dxy = macro.get("DXY_pct", 0.0)
    yields = macro.get("US10Y_pct", 0.0)
    sym = setup.symbol.upper()
    long = setup.direction == "long"
    threshold = 0.05  # percent move considered directional

    dxy_up, dxy_down = dxy > threshold, dxy < -threshold

    if sym.startswith("XAU"):
        if long and (dxy_up or yields > threshold):
            return True, f"Long gold vs rising DXY ({dxy:+.2f}%) / yields ({yields:+.2f}%)"
        if not long and (dxy_down or yields < -threshold):
            return True, f"Short gold vs falling DXY ({dxy:+.2f}%) / yields ({yields:+.2f}%)"
        return False, None

    if sym.endswith("JPY"):
        # USDJPY: dollar strength supports long.
        if long and dxy_down:
            return True, f"Long USDJPY vs falling DXY ({dxy:+.2f}%)"
        if not long and dxy_up:
            return True, f"Short USDJPY vs rising DXY ({dxy:+.2f}%)"
        return False, None

    # Default: risk-FX pairs quoted in USD (EURUSD, GBPUSD, AUDUSD...).
    if long and (dxy_up or yields > threshold):
        return True, f"Long {sym} vs rising DXY ({dxy:+.2f}%) / yields ({yields:+.2f}%)"
    if not long and (dxy_down or yields < -threshold):
        return True, f"Short {sym} vs falling DXY ({dxy:+.2f}%) / yields ({yields:+.2f}%)"
    return False, None


# --------------------------------------------------------------------------- #
#  Optional LLM review
# --------------------------------------------------------------------------- #
def _llm_review(setup: Setup, flow: FlowState | None, macro: dict[str, float]) -> str | None:
    if not settings.llm.enabled:
        return None

    context = (
        f"Instrument: {setup.symbol} ({setup.direction}, {settings.timeframe})\n"
        f"Entry: {setup.entry:.5f}\n"
        f"Confluence score: {setup.score}/100\n"
        f"Notes: {'; '.join(setup.notes)}\n"
        f"Value area: POC {setup.vp.poc:.5f} VAH {setup.vp.vah:.5f} VAL {setup.vp.val:.5f}\n"
        f"Order flow: {flow}\n"
        f"Macro: DXY {macro.get('DXY_pct', 0):+.2f}% | US10Y {macro.get('US10Y_pct', 0):+.2f}%\n"
    )
    prompt = (
        "You are a prop-desk risk reviewer. Given this pre-trade context, reply with "
        "exactly two lines:\nLINE1: APPROVE or VETO\nLINE2: one sentence of reasoning.\n\n"
        + context
    )

    try:
        if settings.llm.openai_key:
            from langchain_openai import ChatOpenAI  # type: ignore

            kwargs = {
                "model": settings.llm.openai_model,
                "temperature": 0.0,
                "timeout": 20,
            }
            if settings.llm.openai_base_url:
                # OpenAI-compatible providers (Groq, OpenRouter, vLLM...) work here.
                kwargs["base_url"] = settings.llm.openai_base_url
            llm = ChatOpenAI(**kwargs)
            return str(llm.invoke(prompt).content).strip()

        from langchain_community.chat_models import ChatOllama  # type: ignore

        llm = ChatOllama(model=settings.llm.ollama_model, base_url=settings.llm.ollama_base_url, temperature=0.0)
        return str(llm.invoke(prompt).content).strip()
    except Exception as exc:  # noqa: BLE001
        log.warning("LLM review unavailable: %s", exc)
        return None


# --------------------------------------------------------------------------- #
#  The brain
# --------------------------------------------------------------------------- #
def review_setup(
    setup: Setup,
    flow: FlowState | None,
    macro: dict[str, float],
    edge_model: OnlineEdgeModel | None = None,
) -> Verdict:
    reasons: list[str] = []
    confidence = 0.5

    news_block, news_reason = _news_veto(setup)
    if news_block:
        reasons.append(f"NEWS VETO: {news_reason}")
        return Verdict(False, 0.0, reasons)

    macro_block, macro_reason = _macro_veto(setup, macro)
    if macro_block:
        reasons.append(f"MACRO VETO: {macro_reason}")
        return Verdict(False, 0.0, reasons)

    if flow is not None:
        if flow.bias == setup.bias:
            confidence += 0.15
            reasons.append(f"Order flow confirms bias ({flow.bias}); CVD slope {flow.cvd_slope:+.1f}")
        elif flow.bias != "neutral":
            confidence -= 0.15
            reasons.append(f"Order flow disagrees ({flow.bias})")
        if flow.absorption:
            reasons.append(f"absorption ({flow.absorption})")
        if flow.iceberg:
            reasons.append(f"iceberg @ {flow.iceberg_level}")

    if edge_model is not None:
        p_win = edge_model.predict(setup, flow, macro)
        confidence = 0.6 * confidence + 0.4 * p_win
        reasons.append(f"online edge P(win)={p_win:.2f}")
        if p_win < 0.45:
            reasons.append("VETO: online edge below 0.45")
            return Verdict(False, confidence, reasons)

    llm_comment = _llm_review(setup, flow, macro)
    if llm_comment:
        reasons.append(f"LLM: {llm_comment}")
        if llm_comment.upper().lstrip().startswith("VETO"):
            return Verdict(False, confidence, reasons, llm_comment)

    return Verdict(True, min(confidence, 0.99), reasons, llm_comment)
