"""
config.py
=========
Central configuration for the Institutional Heavy Tank trading system.

Design notes
------------
* All secrets come from the environment (`.env` via python-dotenv). Nothing is
  hard-coded at import time and nothing is written to disk.
* Every tunable lives on a frozen dataclass so a running process cannot mutate
  its own risk envelope by accident.
* Session / kill-zone windows are expressed in UTC. Prop-desk execution favours
  the London open and the New York overlap because that is when liquidity is
  deepest and stop-runs are most reliable.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from datetime import time
from pathlib import Path

from dotenv import load_dotenv

# Load .env from the project root if present. Silent if it is missing.
load_dotenv(Path(__file__).resolve().parent / ".env")


def _env(key: str, default: str | None = None) -> str | None:
    val = os.getenv(key)
    return val if val not in (None, "") else default


def _env_bool(key: str, default: bool = False) -> bool:
    raw = os.getenv(key)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def _env_float(key: str, default: float) -> float:
    try:
        return float(os.getenv(key, default))
    except (TypeError, ValueError):
        return default


# --------------------------------------------------------------------------- #
#  Kill zones (UTC). A "kill zone" is the high-liquidity window a prop desk
#  actually trades; outside it the tank idles instead of donating spread.
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class Session:
    name: str
    start: time
    end: time


KILL_ZONES: tuple[Session, ...] = (
    Session("London Open", time(7, 0), time(10, 0)),
    Session("New York AM", time(12, 0), time(15, 0)),
)

# Asset-specific windows (UTC). Traded only when the relevant window is open;
# crypto is 24/7 with a NY-AM priority flag handled in main.active_session().
FOREX_KILL_ZONES: tuple[Session, ...] = KILL_ZONES
GOLD_KILL_ZONES: tuple[Session, ...] = (
    Session("Asian Range", time(0, 0), time(4, 0)),
    Session("London Sweep", time(7, 0), time(10, 0)),
)
CRYPTO_PRIORITY_ZONE: Session = Session("NY AM Priority", time(12, 0), time(15, 0))

# 20-minute macro timing window: entries only fire in the last 10 minutes of
# one hour and the first 10 minutes of the next (:50 -> :10).
MACRO_WINDOW_START_MIN = 50
MACRO_WINDOW_END_MIN = 10


@dataclass(frozen=True)
class RiskConfig:
    """Position-level risk envelope.

    Targets are mapped to real liquidity pools, not fixed-R or fixed-pip
    ladders. The engine keeps every pool that sits at or beyond the structural
    stop, assigns TP1..TP3 to the nearest pools, and enforces a 1:1 minimum on
    TP1. Until 20 resolved trades, risk is pinned to the 1% baseline; after
    that, Quarter Kelly runs with a 0.25% floor through the 50-trade edge
    window.
    """

    max_risk_per_trade: float = 0.01       # hard cap: 1.0% of equity per idea
    max_open_positions: int = 3
    atr_period: int = 14
    atr_stop_buffer: float = 1.5           # SL = structure +/- 1.5*ATR

    # --- Quarter Kelly bootstrap ------------------------------------------ #
    kelly_fraction: float = 0.25           # quarter Kelly
    kelly_min_win_rate: float = 0.40       # p below 40% => no Kelly edge
    bootstrap_trades: int = 20             # baseline risk until this many closes
    bootstrap_risk: float = 0.01           # 1% baseline while bootstrapping
    edge_window_trades: int = 50           # floor Kelly until this many closes
    kelly_floor_trigger: float = 0.001     # Kelly <= 0.1% triggers the floor
    kelly_floor: float = 0.0025            # 0.25% floor during the edge window

    # --- ATR volatility targeting ----------------------------------------- #
    vol_lookback: int = 20                 # 20-period average ATR
    vol_expansion_ratio: float = 1.50      # current ATR >= 1.5x average
    vol_expansion_cut: float = 0.50        # cut size in half
    vol_mid_ratio: float = 1.25            # 1.25x average => mild cut
    vol_mid_cut: float = 0.75

    # --- target engine ---------------------------------------------------- #
    adr_period: int = 20                   # daily average true range (context)
    min_adr_room: float = 0.35             # warn if >65% of ADR already spent
    structure_lookback: int = 3            # daily fractal swing width
    daily_level_buffer: float = 0.20       # warn on a level inside 20% ADR


@dataclass(frozen=True)
class ScannerConfig:
    swing_lookback: int = 3                # fractal swing window each side
    eq_tolerance_pct: float = 0.1          # equal highs/lows tolerance (% of price)
    fvg_min_atr: float = 0.15              # FVG must exceed this * ATR
    ob_displacement_atr: float = 1.2       # displacement leg for an order block
    sweep_lookback: int = 20               # bars to search for the swept level
    vp_bins: int = 50                      # volume-profile resolution
    min_confluence: int = 3                # legacy research threshold; not a signal gate
    min_confidence: float = 0.55           # legacy adaptive threshold; not a signal gate
    absorption_z: float = 1.5              # volume Z-score trigger
    absorption_range_ratio: float = 0.5    # range must be < 0.5x average
    absorption_lookback: int = 12          # closed bars to search for absorption
    absorption_max_atr: float = 1.5        # entry must stay this close to absorption
    structure_recent_bars: int = 10        # BOS/CHoCH must be this fresh
    zone_recent_bars: int = 40             # OB/FVG must be this fresh
    zone_touch_atr: float = 0.6            # price must be this close to the zone


@dataclass(frozen=True)
class TelegramConfig:
    token: str | None
    chat_id: str | None

    @property
    def enabled(self) -> bool:
        return bool(self.token and self.chat_id)


@dataclass(frozen=True)
class LLMConfig:
    openai_key: str | None
    openai_model: str
    openai_base_url: str | None
    ollama_base_url: str
    ollama_model: str

    @property
    def enabled(self) -> bool:
        return bool(self.openai_key) or bool(self.ollama_base_url)


@dataclass(frozen=True)
class Settings:
    # instrument basket: 28 FX majors/crosses + Gold + Silver + Bitcoin
    # (yfinance tickers; data_feed routes them to the Yahoo feed)
    symbols: tuple[str, ...] = (
        "EURUSD=X", "GBPUSD=X", "USDJPY=X", "AUDUSD=X",
        "USDCAD=X", "USDCHF=X", "NZDUSD=X", "EURGBP=X",
        "EURJPY=X", "EURCHF=X", "EURAUD=X", "EURCAD=X",
        "EURNZD=X", "GBPJPY=X", "GBPCHF=X", "GBPAUD=X",
        "GBPCAD=X", "GBPNZD=X", "AUDJPY=X", "AUDCHF=X",
        "AUDCAD=X", "AUDNZD=X", "NZDJPY=X", "NZDCHF=X",
        "NZDCAD=X", "CADJPY=X", "CADCHF=X", "CHFJPY=X",
        "GC=F", "SI=F", "BTC-USD",
    )
    macro_symbols: tuple[str, ...] = ("DXY", "US10Y")
    timeframe: str = "15m"
    bars: int = 300

    risk: RiskConfig = field(default_factory=RiskConfig)
    scanner: ScannerConfig = field(default_factory=ScannerConfig)
    telegram: TelegramConfig = field(default_factory=TelegramConfig)
    llm: LLMConfig = field(default_factory=LLMConfig)

    account_balance: float = 10_000.0
    dry_run: bool = True
    heartbeat_hours: float = 6.0
    sqlite_path: str = "heavy_tank.db"
    biquote_base_url: str = "https://biquote.io"

    # MT5 credentials (optional; empty strings on non-Windows hosts)
    mt5_login: int | None = None
    mt5_password: str | None = None
    mt5_server: str | None = None
    mt5_path: str | None = None


def load_settings() -> Settings:
    """Build an immutable Settings object from the current environment."""
    login_raw = _env("MT5_LOGIN")
    try:
        mt5_login = int(login_raw) if login_raw else None
    except ValueError:
        mt5_login = None

    risk = RiskConfig(
        max_risk_per_trade=_env_float("MAX_RISK_PER_TRADE", RiskConfig.max_risk_per_trade),
        daily_level_buffer=_env_float(
            "DAILY_LEVEL_BUFFER", RiskConfig.daily_level_buffer
        ),
    )

    return Settings(
        risk=risk,
        telegram=TelegramConfig(
            token=_env("TELEGRAM_BOT_TOKEN"),
            chat_id=_env("TELEGRAM_CHAT_ID"),
        ),
        llm=LLMConfig(
            openai_key=_env("OPENAI_API_KEY"),
            openai_model=_env("OPENAI_MODEL", "gpt-4o-mini"),
            openai_base_url=_env("OPENAI_BASE_URL"),
            ollama_base_url=_env("OLLAMA_BASE_URL", ""),
            ollama_model=_env("OLLAMA_MODEL", "llama3.1"),
        ),
        account_balance=_env_float("ACCOUNT_BALANCE", 10_000.0),
        dry_run=_env_bool("DRY_RUN", True),
        heartbeat_hours=_env_float("HEARTBEAT_HOURS", 6.0),
        sqlite_path=_env("SQLITE_PATH", "heavy_tank.db"),
        biquote_base_url=_env("BIQUOTE_BASE_URL", "https://biquote.io"),
        mt5_login=mt5_login,
        mt5_password=_env("MT5_PASSWORD"),
        mt5_server=_env("MT5_SERVER"),
        mt5_path=_env("MT5_PATH"),
    )


settings = load_settings()
