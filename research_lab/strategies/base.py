"""Minimal strategy plugin contract for the research lab."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Mapping, Protocol, Sequence


Closed1dFn = Callable[[int], Sequence[Any]]
BtcRegimeFn = Callable[[int], str]


@dataclass
class SignalIntent:
    bar_index: int
    signal_time_ms: int
    symbol: str
    strategy: str
    side: str  # "short" / "long"
    stop_price: float
    tp1_r: float | None = None
    tp1_frac: float = 0.5
    be_buffer_pct: float = 0.0035
    trail_donchian_n: int | None = 10
    cooldown_bars: int = 12
    meta: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        side = str(self.side).strip().lower()
        if side not in ("short", "long"):
            raise ValueError(f"side must be 'short' or 'long', got {self.side!r}")
        self.side = side
        if self.meta is None:
            self.meta = {}


class StrategyModule(Protocol):
    NAME: str
    DEFAULT_PARAMS: Mapping[str, Any]

    def generate_signals(
        self,
        symbol: str,
        bars: Sequence[Any],
        closed_1d_fn: Closed1dFn,
        btc_regime_fn: BtcRegimeFn,
        params: Mapping[str, Any],
    ) -> list[SignalIntent]:
        ...
