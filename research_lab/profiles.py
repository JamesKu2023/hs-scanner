"""Named risk/execution profiles for research_lab CLI runs."""

from __future__ import annotations

from dataclasses import replace
from typing import Any

from research_lab.portfolio import RiskConfig

V51_BASELINE_12_SYMBOLS = (
    "AAVEUSDT",
    "ADAUSDT",
    "APTUSDT",
    "ARBUSDT",
    "ATOMUSDT",
    "DOGEUSDT",
    "DOTUSDT",
    "INJUSDT",
    "LTCUSDT",
    "NEARUSDT",
    "OPUSDT",
    "UNIUSDT",
)


def default_risk_config(**overrides: Any) -> RiskConfig:
    cfg = RiskConfig()
    return replace(cfg, **overrides) if overrides else cfg


def v51_baseline_12_config(**overrides: Any) -> RiskConfig:
    """Locked matching profile for the original 12-coin v5.1-SHORT book."""
    cfg = RiskConfig(
        risk_pct=0.025,
        max_notional_mult=3.0,
        max_unprotected_positions=2,
        max_open_risk_pct=0.05,
        max_concurrent=2,
        max_per_symbol=1,
        init_equity=1000.0,
        profile="v51_baseline_12",
        equity_mode="realized",
        funding_mode="bar_close",
        year_tz="bj_entry",
        enforce_liquidation=False,
        enforce_unprotected_cap=False,
        cb_mode="bars",
        cb_bars=12,
        month_tz="bj",
        cooldown_on_full_loss=True,
        open_risk_add_risk_pct=True,
        skip_entry_sets_cooldown=True,
    )
    return replace(cfg, **overrides) if overrides else cfg


def load_profile(name: str | None) -> RiskConfig:
    key = (name or "default").strip()
    if key in {"", "default"}:
        return default_risk_config()
    if key == "v51_baseline_12":
        return v51_baseline_12_config()
    raise KeyError(f"unknown profile {name!r}; known: default, v51_baseline_12")
