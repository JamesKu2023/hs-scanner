"""Locked transaction-cost and liquidation constants for the research lab."""

from __future__ import annotations

TAKER_FEE = 0.0005
MAKER_FEE = 0.0002
ENTRY_SLIP = 0.00025
STOP_SLIP = 0.0005

# Isolated-margin maintenance margin rate used only for the liquidation
# headroom check. Conservative default for USDT-M perpetuals.
DEFAULT_MMR = 0.005
LIQ_STOP_HEADROOM = 1.25
