"""
update_outcome.py
=================
Feed a resolved trade outcome back into the adaptive engine and persist it in
the `trade_outcomes` table.

The engine uses:
    * River `ADWIN(delta=0.002)` drift detectors over the win/loss stream;
    * a Hedge-weighted ensemble of River regressors predicting the R-multiple.

Usage
-----
    # resolve an existing signal by id (features are read from the signal row)
    python update_outcome.py --signal-id 42 --outcome win --r 2.0

    # log an ad-hoc outcome with an explicit feature vector
    python update_outcome.py --symbol EURUSD=X --direction long --outcome loss \
        --r -1.0 --features '{"score":0.8,"confluence":4,"is_choch":1,...}'

    # inspect the engine state
    python update_outcome.py --status
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

from adaptive import AdaptiveEngine
from config import load_settings
from main import Store

log = logging.getLogger("heavy_tank.outcome")

HERE = Path(__file__).resolve().parent
ENGINE_PATH = HERE / "adaptive_engine.pkl"


def _r_from_outcome(outcome: str) -> float:
    return {"win": 2.0, "loss": -1.0, "breakeven": 0.0}.get(outcome, 0.0)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Resolve a trade and update the adaptive engine")
    parser.add_argument("--signal-id", type=int, help="signal row id to resolve")
    parser.add_argument("--symbol", help="instrument (required without --signal-id)")
    parser.add_argument("--direction", choices=("long", "short"))
    parser.add_argument("--outcome", choices=("win", "loss", "breakeven"))
    parser.add_argument("--r", type=float, dest="r_multiple", help="realised R-multiple")
    parser.add_argument("--features", help="JSON feature dict (defaults to the signal row)")
    parser.add_argument("--notes", default="")
    parser.add_argument("--status", action="store_true", help="print engine state and exit")
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)-7s %(name)s | %(message)s",
    )

    cfg = load_settings()
    engine = AdaptiveEngine(path=ENGINE_PATH)

    if args.status:
        print(
            json.dumps(
                {
                    "updates": engine.updates,
                    "drift_events": engine.drift_events,
                    "dominant_expert": engine.dominant_expert,
                    "weights": engine.hedge.weights,
                },
                indent=2,
            )
        )
        return 0

    if args.outcome is None:
        parser.error("--outcome is required unless --status is used")

    store = Store(cfg.sqlite_path)
    signal_id = args.signal_id
    symbol = args.symbol
    direction = args.direction
    features: dict = {}

    if signal_id is not None:
        row = store.get_signal(signal_id)
        if row is None:
            print(f"signal {signal_id} not found", file=sys.stderr)
            return 1
        symbol = symbol or row["symbol"]
        direction = direction or row["direction"]
        if args.features:
            features = json.loads(args.features)
        elif row["features"]:
            features = json.loads(row["features"])
    elif args.features:
        features = json.loads(args.features)

    if not symbol or not direction:
        parser.error("provide --signal-id or both --symbol and --direction")

    r_multiple = args.r_multiple
    if r_multiple is None:
        r_multiple = _r_from_outcome(args.outcome)

    drifted = engine.update(features, r_multiple, symbol=symbol)
    outcome_id = store.log_outcome(
        symbol=symbol,
        direction=direction,
        outcome=args.outcome,
        r_multiple=r_multiple,
        features=features,
        signal_id=signal_id,
        notes=args.notes,
    )
    store.log_event(
        "info",
        f"outcome {outcome_id}: {symbol} {direction} {args.outcome} R={r_multiple:+.2f}"
        f" drift={drifted}",
    )
    store.close()

    print(
        json.dumps(
            {
                "outcome_id": outcome_id,
                "signal_id": signal_id,
                "symbol": symbol,
                "direction": direction,
                "outcome": args.outcome,
                "r_multiple": r_multiple,
                "drift_detected": drifted,
                "engine_updates": engine.updates,
                "dominant_expert": engine.dominant_expert,
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
