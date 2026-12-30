"""Synthetic fixtures for research_lab tests. No external market dumps."""

from __future__ import annotations

import csv
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from research_lab.data_loader import Bar, FundingEvent, MarketData, SymbolData


TF_MS = {"1h": 3_600_000, "2h": 7_200_000, "4h": 14_400_000, "1d": 86_400_000}


def make_bar(open_time: int, tf: str, o: float, h: float, l: float, c: float, v: float) -> Bar:
    close_time = open_time + TF_MS[tf] - 1
    return Bar(open_time=open_time, close_time=close_time, open=o, high=h, low=l, close=c, volume=v)


def write_bars_csv(path: Path, bars: list[Bar]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["open_time", "close_time", "open", "high", "low", "close", "volume"])
        for b in bars:
            w.writerow([b.open_time, b.close_time, b.open, b.high, b.low, b.close, b.volume])


def write_funding_csv(path: Path, events: list[FundingEvent]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["funding_time", "funding_rate"])
        for e in events:
            w.writerow([e.funding_time, e.funding_rate])


def trending_daily(n: int, start_ms: int, start_px: float, drift: float) -> list[Bar]:
    bars: list[Bar] = []
    px = start_px
    t = start_ms
    for i in range(n):
        o = px
        c = px * (1.0 + drift)
        h = max(o, c) * 1.002
        l = min(o, c) * 0.998
        bars.append(make_bar(t, "1d", o, h, l, c, 1000.0 + i))
        px = c
        t += TF_MS["1d"]
    return bars


def flat_then_series(
    n: int,
    start_ms: int,
    tf: str,
    px: float,
    volume: float = 100.0,
) -> list[Bar]:
    bars: list[Bar] = []
    t = start_ms
    for _ in range(n):
        bars.append(make_bar(t, tf, px, px * 1.001, px * 0.999, px, volume))
        t += TF_MS[tf]
    return bars


@pytest.fixture
def repo_root() -> Path:
    return ROOT
