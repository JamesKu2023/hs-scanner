"""Portfolio-level risk gates, sizing, liquidation headroom, and circuit breaker."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Iterable

from research_lab.costs import DEFAULT_MMR, LIQ_STOP_HEADROOM


MS_PER_HOUR = 3_600_000
PAUSE_MS = 48 * MS_PER_HOUR


@dataclass
class RiskConfig:
    risk_pct: float = 0.02
    max_notional_mult: float = 3.0
    max_unprotected_positions: int = 1
    max_open_risk_pct: float = 0.02
    max_concurrent: int = 2
    max_per_symbol: int = 1
    consecutive_full_losses: int = 5
    monthly_dd_pause_pct: float = 12.0
    pause_ms: int = PAUSE_MS
    mmr: float = DEFAULT_MMR
    liq_stop_headroom: float = LIQ_STOP_HEADROOM
    init_equity: float = 10_000.0
    # Matching / reporting modes. Defaults preserve the new-strategy book.
    profile: str = "default"
    equity_mode: str = "mtm"  # mtm | realized
    funding_mode: str = "strict"  # strict | bar_close
    year_tz: str = "utc_exit"  # utc_exit | bj_entry
    enforce_liquidation: bool = True
    enforce_unprotected_cap: bool = True
    cb_mode: str = "time"  # time | bars
    cb_bars: int = 12
    month_tz: str = "utc"  # utc | bj
    cooldown_on_full_loss: bool = False
    open_risk_add_risk_pct: bool = False
    skip_entry_sets_cooldown: bool = False
    cooldown_bars: int | None = None


@dataclass
class OpenRiskView:
    symbol: str
    strategy: str
    side: str
    unprotected: bool
    open_risk_u: float
    notional: float


@dataclass
class CircuitBreaker:
    pause_until_ms: int = 0
    consecutive_full_losses: int = 0
    month_key: str | None = None
    month_start_equity: float | None = None
    reasons: list[str] = field(default_factory=list)

    def is_paused(self, now_ms: int) -> bool:
        return now_ms < self.pause_until_ms

    def _month_key(self, now_ms: int) -> str:
        dt = datetime.fromtimestamp(now_ms / 1000.0, tz=timezone.utc)
        return f"{dt.year:04d}-{dt.month:02d}"

    def on_mark(self, now_ms: int, equity: float, cfg: RiskConfig) -> None:
        key = self._month_key(now_ms)
        if self.month_key != key:
            self.month_key = key
            self.month_start_equity = equity
            return
        start = self.month_start_equity if self.month_start_equity is not None else equity
        if start > 0:
            dd_pct = (start - equity) / start * 100.0
            if dd_pct >= cfg.monthly_dd_pause_pct:
                self._trip(now_ms, cfg, f"monthly_dd_{dd_pct:.4f}")

    def on_closed_trade(self, now_ms: int, full_loss: bool, cfg: RiskConfig) -> None:
        if full_loss:
            self.consecutive_full_losses += 1
            if self.consecutive_full_losses >= cfg.consecutive_full_losses:
                self._trip(now_ms, cfg, f"consecutive_full_losses_{self.consecutive_full_losses}")
        else:
            self.consecutive_full_losses = 0

    def _trip(self, now_ms: int, cfg: RiskConfig, reason: str) -> None:
        until = now_ms + int(cfg.pause_ms)
        if until > self.pause_until_ms:
            self.pause_until_ms = until
        self.reasons.append(reason)
        self.consecutive_full_losses = 0


def estimate_isolated_liq_price(entry: float, side: str, leverage: float, mmr: float) -> float:
    """Approximate isolated liquidation price.

    Long:  entry * (1 - 1/leverage + mmr)
    Short: entry * (1 + 1/leverage - mmr)
    """
    lev = max(float(leverage), 1e-12)
    if side == "long":
        return entry * (1.0 - 1.0 / lev + mmr)
    return entry * (1.0 + 1.0 / lev - mmr)


def stop_inside_liquidation(
    entry: float,
    stop: float,
    side: str,
    leverage: float,
    mmr: float,
    headroom: float = LIQ_STOP_HEADROOM,
) -> bool:
    liq = estimate_isolated_liq_price(entry, side, leverage, mmr)
    stop_dist = abs(entry - stop)
    liq_dist = abs(entry - liq)
    if stop_dist <= 0:
        return False
    if side == "long" and not (stop < entry and liq < entry):
        return False
    if side == "short" and not (stop > entry and liq > entry):
        return False
    return liq_dist >= headroom * stop_dist


def max_leverage_for_stop(
    entry: float,
    stop: float,
    side: str,
    mmr: float,
    headroom: float = LIQ_STOP_HEADROOM,
) -> float:
    """Largest isolated leverage that keeps liquidation ``headroom`` beyond stop."""
    stop_pct = abs(entry - stop) / entry if entry else 0.0
    denom = headroom * stop_pct + mmr
    if denom <= 0:
        return 1.0
    # long: 1/L - mmr >= headroom * stop_pct  => L <= 1 / (headroom*stop_pct + mmr)
    # short: 1/L - mmr >= headroom * stop_pct  => same bound
    return max(1.0, 1.0 / denom)


def size_position(
    *,
    equity: float,
    entry: float,
    stop: float,
    cfg: RiskConfig,
) -> tuple[float, float, str | None]:
    """Return ``(qty, notional, reject_reason)``.

    Risk budget is ``equity * risk_pct``. Notional is capped by
    ``max_notional_mult`` and by isolated liquidation headroom.
    """
    stop_dist = abs(entry - stop)
    if equity <= 0 or entry <= 0 or stop_dist <= 0:
        return 0.0, 0.0, "invalid_size_inputs"
    risk_u = equity * cfg.risk_pct
    qty = risk_u / stop_dist
    notional = qty * entry
    max_notional = equity * cfg.max_notional_mult
    if notional > max_notional:
        notional = max_notional
        qty = notional / entry
    leverage = notional / equity if equity else 0.0
    if cfg.enforce_liquidation and not stop_inside_liquidation(entry, stop, "long" if stop < entry else "short", leverage, cfg.mmr, cfg.liq_stop_headroom):
        side = "long" if stop < entry else "short"
        max_lev = min(cfg.max_notional_mult, max_leverage_for_stop(entry, stop, side, cfg.mmr, cfg.liq_stop_headroom))
        capped_notional = equity * max_lev
        if capped_notional <= 0:
            return 0.0, 0.0, "liquidation_headroom"
        # Re-check at 1x; if even unlevered isolated margin cannot fit, reject.
        if not stop_inside_liquidation(entry, stop, side, 1.0, cfg.mmr, cfg.liq_stop_headroom):
            return 0.0, 0.0, "liquidation_headroom"
        notional = min(notional, capped_notional)
        qty = notional / entry
        leverage = notional / equity if equity else 0.0
        if not stop_inside_liquidation(entry, stop, side, max(leverage, 1.0), cfg.mmr, cfg.liq_stop_headroom):
            return 0.0, 0.0, "liquidation_headroom"
    if qty <= 0:
        return 0.0, 0.0, "zero_qty"
    return qty, qty * entry, None


def gate_new_entry(
    *,
    symbol: str,
    now_ms: int,
    open_positions: Iterable[OpenRiskView],
    cfg: RiskConfig,
    breaker: CircuitBreaker,
    equity: float,
    proposed_risk_u: float,
) -> str | None:
    """Return a reject reason, or ``None`` if the entry is allowed."""
    if breaker.is_paused(now_ms):
        return "circuit_breaker"
    positions = list(open_positions)
    if any(p.symbol == symbol for p in positions) and cfg.max_per_symbol <= 1:
        return "same_symbol"
    same_symbol = sum(1 for p in positions if p.symbol == symbol)
    if same_symbol >= cfg.max_per_symbol:
        return "same_symbol"
    if len(positions) >= cfg.max_concurrent:
        return "max_concurrent"
    unprotected = [p for p in positions if p.unprotected]
    if cfg.enforce_unprotected_cap and len(unprotected) >= cfg.max_unprotected_positions:
        return "max_unprotected"
    if cfg.open_risk_add_risk_pct:
        open_risk = sum(p.open_risk_u for p in unprotected) + equity * cfg.risk_pct
        if equity > 0 and open_risk > equity * cfg.max_open_risk_pct + 1e-9:
            return "max_open_risk"
    else:
        open_risk = sum(p.open_risk_u for p in unprotected) + proposed_risk_u
        if equity > 0 and (open_risk / equity) > cfg.max_open_risk_pct + 1e-9:
            # Allow the first unprotected trade even if risk_pct == max_open_risk_pct.
            if unprotected:
                return "max_open_risk"
    return None
