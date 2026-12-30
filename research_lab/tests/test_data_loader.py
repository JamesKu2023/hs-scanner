from __future__ import annotations

from pathlib import Path

import pytest

from research_lab.data_loader import (
    DataError,
    closed_1d_bars,
    load_bars,
    load_funding,
    read_bars_csv,
    resample_1h_to_2h,
)
from research_lab.tests.conftest import TF_MS, make_bar, write_bars_csv, write_funding_csv
from research_lab.data_loader import FundingEvent


def test_read_bars_and_monotonic(tmp_path: Path) -> None:
    bars = [
        make_bar(1_704_067_200_000, "4h", 100, 101, 99, 100.5, 10),
        make_bar(1_704_067_200_000 + TF_MS["4h"], "4h", 100.5, 102, 100, 101, 11),
    ]
    path = tmp_path / "BTCUSDT_4h.csv"
    write_bars_csv(path, bars)
    loaded = read_bars_csv(path)
    assert len(loaded) == 2
    assert loaded[0].open == 100
    assert loaded[1].close == 101


def test_non_monotonic_rejected(tmp_path: Path) -> None:
    bars = [
        make_bar(1_704_067_200_000 + TF_MS["4h"], "4h", 100, 101, 99, 100, 10),
        make_bar(1_704_067_200_000, "4h", 100, 101, 99, 100, 10),
    ]
    path = tmp_path / "ETHUSDT_4h.csv"
    write_bars_csv(path, bars)
    with pytest.raises(DataError, match="ascending"):
        read_bars_csv(path)


def test_resample_1h_to_2h_deterministic(tmp_path: Path) -> None:
    start = 1_704_067_200_000  # 2024-01-01 00:00 UTC, even hour
    h1 = [
        make_bar(start, "1h", 10, 12, 9, 11, 5),
        make_bar(start + TF_MS["1h"], "1h", 11, 13, 10, 12, 7),
        make_bar(start + 2 * TF_MS["1h"], "1h", 12, 12.5, 11.5, 12.2, 3),
        make_bar(start + 3 * TF_MS["1h"], "1h", 12.2, 14, 12, 13, 4),
    ]
    resampled = resample_1h_to_2h(h1)
    assert len(resampled) == 2
    assert resampled[0].open == 10
    assert resampled[0].high == 13
    assert resampled[0].low == 9
    assert resampled[0].close == 12
    assert resampled[0].volume == 12
    write_bars_csv(tmp_path / "SOLUSDT_1h.csv", h1)
    loaded = load_bars(tmp_path, "SOLUSDT", "2h")
    assert [b.close for b in loaded] == [b.close for b in resampled]


def test_closed_1d_no_lookahead() -> None:
    start = 1_704_067_200_000
    daily = [
        make_bar(start, "1d", 1, 1, 1, 1, 1),
        make_bar(start + TF_MS["1d"], "1d", 2, 2, 2, 2, 1),
        make_bar(start + 2 * TF_MS["1d"], "1d", 3, 3, 3, 3, 1),
    ]
    # Decision at first daily close: only first daily bar is closed.
    visible = closed_1d_bars(daily, daily[0].close_time)
    assert len(visible) == 1
    # A 4h bar that closes before the second daily close cannot see day 2.
    mid = daily[1].open_time + TF_MS["4h"] - 1
    visible_mid = closed_1d_bars(daily, mid)
    assert len(visible_mid) == 1
    visible_after = closed_1d_bars(daily, daily[1].close_time)
    assert len(visible_after) == 2


def test_funding_loader(tmp_path: Path) -> None:
    events = [
        FundingEvent(1_704_067_200_000, 0.0001),
        FundingEvent(1_704_067_200_000 + 8 * TF_MS["1h"], -0.0002),
    ]
    write_funding_csv(tmp_path / "BTCUSDT_funding.csv", events)
    loaded = load_funding(tmp_path, "BTCUSDT")
    assert loaded[1].funding_rate == -0.0002
