"""
adaptive.py
===========
Adaptive learning layer: ADWIN drift detection + a Hedge-weighted expert
ensemble.

Why a local `HedgeRegressor`?
-----------------------------
River ships many ensembles (EWARegressor, BaggingRegressor, StackingRegressor,
BanditRegressor ...) but **not** a class named `HedgeRegressor` in its public
API (there is no `river.expert` module in 0.27). To provide the requested
Hedge-weighted regressor we implement the Hedge / multiplicative-weights
algorithm directly on top of River regressors. The behaviour is the textbook
Hedge update: each expert's weight is multiplied by `exp(-eta * loss)` after
every labelled outcome, so better experts dominate over time.

River itself is a hard dependency here: the imports below are unconditional, so
a missing/broken River install crashes the process instead of silently degrading.

The `AdaptiveEngine` combines:
    * per-engine + per-symbol `ADWIN(delta=0.002)` drift detectors, fed the
      win/loss stream;
    * a `HedgeRegressor` that predicts the R-multiple of a setup from features;
    * a `confidence()` that blends the model prediction with a deterministic
      prior (the scanner's confluence score), which is what the scanner gates on.
"""

from __future__ import annotations

import logging
import math
import pickle
from dataclasses import dataclass, field
from pathlib import Path

from river import linear_model, preprocessing  # mandatory - no silent fallback
from river.drift import ADWIN

log = logging.getLogger("heavy_tank.adaptive")

DEFAULT_DELTA = 0.002


# --------------------------------------------------------------------------- #
#  Hedge (multiplicative weights) regressor
# --------------------------------------------------------------------------- #
class HedgeRegressor:
    """
    Online ensemble of `river` regressors using Hedge weighting.

    Each expert predicts the outcome (R-multiple). After the truth arrives we
    score each expert by squared error, multiply its weight by
    `exp(-learning_rate * loss)`, then renormalise. This is the standard Hedge
    algorithm with an exponential potential.
    """

    def __init__(self, experts: dict, learning_rate: float = 0.5):
        if not experts:
            raise ValueError("HedgeRegressor needs at least one expert")
        self.experts = experts
        self.eta = learning_rate
        self.weights: dict[str, float] = {name: 1.0 for name in experts}

    def _clip_pred(self, value) -> float:
        try:
            v = float(value)
        except (TypeError, ValueError):
            return 0.0
        if math.isnan(v) or math.isinf(v):
            return 0.0
        return max(-5.0, min(5.0, v))

    def predict_one(self, x: dict) -> float:
        if not self.experts:
            return 0.0
        total_w = sum(self.weights.values())
        if total_w <= 1e-12:
            return 0.0
        acc = 0.0
        for name, expert in self.experts.items():
            acc += self.weights[name] * self._clip_pred(expert.predict_one(x))
        return acc / total_w

    def learn_one(self, x: dict, y: float) -> None:
        y = float(y)
        for name, expert in self.experts.items():
            pred = self._clip_pred(expert.predict_one(x))
            loss = min((pred - y) ** 2, 25.0)          # cap to avoid underflow
            self.weights[name] *= math.exp(-self.eta * loss)
            expert.learn_one(x, y)

        total = sum(self.weights.values())
        if total <= 1e-12:                              # re-seed on extreme decay
            self.weights = {name: 1.0 for name in self.experts}
        else:
            self.weights = {name: w / total for name, w in self.weights.items()}

    @property
    def dominant_expert(self) -> str:
        return max(self.weights, key=self.weights.get) if self.weights else "none"


# --------------------------------------------------------------------------- #
#  Adaptive engine
# --------------------------------------------------------------------------- #
@dataclass
class AdaptiveEngine:
    delta: float = DEFAULT_DELTA
    path: Path | None = None
    drift_events: int = 0
    updates: int = 0
    resolved_trades_count: int = 0
    # symbol -> ADWIN detector; the global detector lives in __post_init__
    detectors: dict[str, ADWIN] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.adwin = ADWIN(delta=self.delta)
        self.hedge = HedgeRegressor(
            {
                "linear": linear_model.LinearRegression(),
                "scaled_linear": preprocessing.StandardScaler()
                | linear_model.LinearRegression(),
                "passive_aggressive": linear_model.PARegressor(),
            }
        )
        if self.path is not None:
            self._load()

    # ---- prediction ---------------------------------------------------- #
    def confidence(self, features: dict, prior: float = 0.5) -> float:
        """Blend model-implied P(win) with the deterministic prior."""
        pred_r = self.hedge.predict_one(features)
        model_p = 1.0 / (1.0 + math.exp(-pred_r))
        conf = 0.6 * float(prior) + 0.4 * model_p
        return max(0.0, min(1.0, conf))

    # ---- learning ------------------------------------------------------ #
    def save(self) -> None:
        """Public persistence hook used after batch resolutions."""
        self._save()

    def update(
        self,
        features: dict,
        r_multiple: float,
        symbol: str | None = None,
        count_trade: bool = True,
    ) -> bool:
        """Feed a resolved outcome back in. Returns True if drift was detected.

        `count_trade=False` is used for pre-entry fakeouts: they train the
        model, but they do not advance the live-trade bootstrap counter.
        """
        # River's VectorDict only accepts real numbers. Drop anything that is
        # not coercible so a stray label can never stop the learning loop.
        clean: dict[str, float] = {}
        for key, value in (features or {}).items():
            try:
                clean[str(key)] = float(value)
            except (TypeError, ValueError):
                continue
        features = clean
        r_multiple = float(r_multiple)
        self.hedge.learn_one(features, r_multiple)
        self.updates += 1
        if count_trade:
            self.resolved_trades_count += 1

        won = 1.0 if r_multiple > 0 else 0.0
        self.adwin.update(won)
        drifted = False
        if self.adwin.drift_detected:
            self.drift_events += 1
            drifted = True
            log.warning("ADWIN drift detected (global) after %d updates", self.updates)

        if symbol:
            det = self.detectors.setdefault(symbol, ADWIN(delta=self.delta))
            det.update(won)
            if det.drift_detected:
                self.drift_events += 1
                drifted = True
                log.warning("ADWIN drift detected on %s", symbol)

        self._save()
        return drifted

    # ---- persistence --------------------------------------------------- #
    def _load(self) -> None:
        if self.path is None or not Path(self.path).exists():
            return
        try:
            with open(self.path, "rb") as fh:
                state = pickle.load(fh)
            self.hedge = state["hedge"]
            self.adwin = state["adwin"]
            self.detectors = state["detectors"]
            self.drift_events = state["drift_events"]
            self.updates = state["updates"]
            self.resolved_trades_count = int(
                state.get("resolved_trades_count", state["updates"])
            )
        except Exception as exc:  # noqa: BLE001
            log.warning("Could not load adaptive state (%s) - starting fresh", exc)

    def _save(self) -> None:
        if self.path is None:
            return
        try:
            with open(self.path, "wb") as fh:
                pickle.dump(
                    {
                        "hedge": self.hedge,
                        "adwin": self.adwin,
                        "detectors": self.detectors,
                        "drift_events": self.drift_events,
                        "updates": self.updates,
                        "resolved_trades_count": self.resolved_trades_count,
                    },
                    fh,
                )
        except Exception as exc:  # noqa: BLE001
            log.debug("Could not persist adaptive state: %s", exc)

    @property
    def dominant_expert(self) -> str:
        return self.hedge.dominant_expert
