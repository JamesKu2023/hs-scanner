"""Local CSV loader for 3-year Binance UM research dumps.

Expected files in ``data_dir``:

* ``{SYMBOL}_{tf}.csv`` with columns
  ``open_time, close_time, open, high, low, close, volume``
* ``{SYMBOL}_funding.csv`` with columns ``funding_time, funding_rate``

Timestamps may be integer milliseconds or ISO-8601 strings. Bars are required
to be strictly monotonic ascending. Daily lookups used by strategies only
return bars whose ``close_time <=`` the decision bar's ``close_time``.
"""

from __future__ import annotations

import csv
from bisect import bisect_right
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Iterable, Sequence

SUPPORTED_TFS = ("1h", "2h", "4h", "1d")
TF_MS = {
    "1h": 3_600_000,
    "2h": 7_200_000,
    "4h": 14_400_000,
    "1d": 86_400_000,
}
DEFAULT_DATA_DIR = "/workspace/backtest_3y_data_20261229/binance_um"


class DataError(ValueError):
    """Raised when a CSV is missing, malformed, or non-monotonic."""


@dataclass(frozen=True)
class Bar:
    open_time: int
    close_time: int
    open: float
    high: float
    low: float
    close: float
    volume: float

    @property
    def open_time_ms(self) -> int:
        return self.open_time

    @property
    def close_time_ms(self) -> int:
        return self.close_time


@dataclass(frozen=True)
class FundingEvent:
    funding_time: int
    funding_rate: float


def parse_timestamp_ms(value: str | int | float) -> int:
    if isinstance(value, bool):
        raise DataError(f"invalid timestamp: {value!r}")
    if isinstance(value, (int, float)):
        ts = int(value)
        if ts < 10_000_000_000:  # seconds
            return ts * 1000
        return ts
    text = str(value).strip()
    if not text:
        raise DataError("empty timestamp")
    if text.isdigit() or (text.startswith("-") and text[1:].isdigit()):
        return parse_timestamp_ms(int(text))
    try:
        as_float = float(text)
    except ValueError:
        as_float = None
    if as_float is not None and text.replace(".", "", 1).isdigit():
        return parse_timestamp_ms(as_float)
    iso = text.replace("Z", "+00:00")
    try:
        dt = datetime.fromisoformat(iso)
    except ValueError as exc:
        raise DataError(f"unparseable timestamp: {value!r}") from exc
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return int(dt.timestamp() * 1000)


def _require_columns(fieldnames: Sequence[str] | None, required: Sequence[str], path: Path) -> None:
    if not fieldnames:
        raise DataError(f"{path} has no header row")
    missing = [c for c in required if c not in fieldnames]
    if missing:
        raise DataError(f"{path} missing columns {missing}; got {list(fieldnames)}")


def _assert_monotonic(bars: Sequence[Bar], path: Path | str) -> None:
    prev_open: int | None = None
    prev_close: int | None = None
    for i, bar in enumerate(bars):
        if bar.close_time < bar.open_time:
            raise DataError(f"{path}: bar {i} close_time < open_time")
        if prev_open is not None and bar.open_time <= prev_open:
            raise DataError(
                f"{path}: open_time not strictly ascending at index {i}: "
                f"{bar.open_time} <= {prev_open}"
            )
        if prev_close is not None and bar.close_time <= prev_close:
            raise DataError(
                f"{path}: close_time not strictly ascending at index {i}: "
                f"{bar.close_time} <= {prev_close}"
            )
        prev_open = bar.open_time
        prev_close = bar.close_time


def _assert_funding_monotonic(events: Sequence[FundingEvent], path: Path | str) -> None:
    prev: int | None = None
    for i, ev in enumerate(events):
        if prev is not None and ev.funding_time <= prev:
            raise DataError(
                f"{path}: funding_time not strictly ascending at index {i}: "
                f"{ev.funding_time} <= {prev}"
            )
        prev = ev.funding_time


def read_bars_csv(path: Path | str) -> list[Bar]:
    path = Path(path)
    if not path.is_file():
        raise DataError(f"missing bar file: {path}")
    bars: list[Bar] = []
    with path.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        _require_columns(
            reader.fieldnames,
            ("open_time", "close_time", "open", "high", "low", "close", "volume"),
            path,
        )
        for row in reader:
            bars.append(
                Bar(
                    open_time=parse_timestamp_ms(row["open_time"]),
                    close_time=parse_timestamp_ms(row["close_time"]),
                    open=float(row["open"]),
                    high=float(row["high"]),
                    low=float(row["low"]),
                    close=float(row["close"]),
                    volume=float(row["volume"]),
                )
            )
    _assert_monotonic(bars, path)
    return bars


def read_funding_csv(path: Path | str) -> list[FundingEvent]:
    path = Path(path)
    if not path.is_file():
        raise DataError(f"missing funding file: {path}")
    events: list[FundingEvent] = []
    with path.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        _require_columns(reader.fieldnames, ("funding_time", "funding_rate"), path)
        for row in reader:
            events.append(
                FundingEvent(
                    funding_time=parse_timestamp_ms(row["funding_time"]),
                    funding_rate=float(row["funding_rate"]),
                )
            )
    _assert_funding_monotonic(events, path)
    return events


def resample_1h_to_2h(bars_1h: Sequence[Bar]) -> list[Bar]:
    """Deterministic 1h -> 2h resample aligned to even UTC hours.

    A 2h bar is emitted only when both constituent 1h bars are present and
    consecutive. Incomplete buckets are dropped.
    """
    if not bars_1h:
        return []
    by_open = {b.open_time: b for b in bars_1h}
    hour = TF_MS["1h"]
    two = TF_MS["2h"]
    out: list[Bar] = []
    first = bars_1h[0].open_time
    aligned = first - (first % two)
    last = bars_1h[-1].open_time
    t = aligned
    while t <= last:
        a = by_open.get(t)
        b = by_open.get(t + hour)
        if a is not None and b is not None:
            out.append(
                Bar(
                    open_time=a.open_time,
                    close_time=b.close_time,
                    open=a.open,
                    high=max(a.high, b.high),
                    low=min(a.low, b.low),
                    close=b.close,
                    volume=a.volume + b.volume,
                )
            )
        t += two
    _assert_monotonic(out, "resampled_2h")
    return out


def bar_path(data_dir: Path | str, symbol: str, tf: str) -> Path:
    return Path(data_dir) / f"{symbol}_{tf}.csv"


def funding_path(data_dir: Path | str, symbol: str) -> Path:
    return Path(data_dir) / f"{symbol}_funding.csv"


def load_bars(data_dir: Path | str, symbol: str, tf: str) -> list[Bar]:
    if tf not in SUPPORTED_TFS:
        raise DataError(f"unsupported timeframe {tf!r}; expected one of {SUPPORTED_TFS}")
    path = bar_path(data_dir, symbol, tf)
    if path.is_file():
        return read_bars_csv(path)
    if tf == "2h":
        src = bar_path(data_dir, symbol, "1h")
        if src.is_file():
            return resample_1h_to_2h(read_bars_csv(src))
    raise DataError(f"missing {tf} bars for {symbol}: {path}")


def load_funding(data_dir: Path | str, symbol: str) -> list[FundingEvent]:
    path = funding_path(data_dir, symbol)
    if not path.is_file():
        return []
    return read_funding_csv(path)


def list_symbols(data_dir: Path | str, tf: str = "4h") -> list[str]:
    root = Path(data_dir)
    if not root.is_dir():
        raise DataError(f"data_dir is not a directory: {root}")
    found: set[str] = set()
    suffix = f"_{tf}.csv"
    for path in root.glob(f"*{suffix}"):
        found.add(path.name[: -len(suffix)])
    if tf == "2h":
        for path in root.glob("*_1h.csv"):
            found.add(path.name[: -len("_1h.csv")])
    return sorted(found)


def closed_1d_bars(daily: Sequence[Bar], bar_close_time: int) -> list[Bar]:
    """Return daily bars whose close_time is <= the decision bar close.

    Uses binary search. Never includes a still-open daily candle.
    """
    if not daily:
        return []
    closes = [b.close_time for b in daily]
    idx = bisect_right(closes, int(bar_close_time))
    return list(daily[:idx])


def make_closed_1d_fn(daily: Sequence[Bar]) -> Callable[[int], list[Bar]]:
    closes = [b.close_time for b in daily]

    def _fn(bar_close_time: int) -> list[Bar]:
        idx = bisect_right(closes, int(bar_close_time))
        return list(daily[:idx])

    return _fn


def slice_bars(
    bars: Sequence[Bar],
    start_ms: int | None = None,
    end_ms: int | None = None,
) -> list[Bar]:
    out: list[Bar] = []
    for bar in bars:
        if start_ms is not None and bar.close_time < start_ms:
            continue
        if end_ms is not None and bar.open_time > end_ms:
            continue
        out.append(bar)
    return out


def funding_in_window(
    events: Sequence[FundingEvent],
    entry_time: int,
    exit_time: int,
) -> list[FundingEvent]:
    """Funding events with ``funding_time`` in ``(entry_time, exit_time]``."""
    return [e for e in events if entry_time < e.funding_time <= exit_time]


@dataclass
class SymbolData:
    symbol: str
    bars: list[Bar]
    daily: list[Bar]
    funding: list[FundingEvent]


@dataclass
class MarketData:
    data_dir: str
    tf: str
    symbols: dict[str, SymbolData]
    btc_daily: list[Bar]

    def closed_1d_fn(self, symbol: str) -> Callable[[int], list[Bar]]:
        daily = self.symbols[symbol].daily
        return make_closed_1d_fn(daily)


def base_timeframe(tfs: Sequence[str]) -> str:
    order = sorted(tfs, key=lambda tf: TF_MS[tf])
    if not order:
        raise DataError("at least one timeframe is required")
    return order[0]


def load_market_multi(
    data_dir: Path | str,
    symbols: Iterable[str],
    tfs: Sequence[str],
    *,
    start_ms: int | None = None,
    end_ms: int | None = None,
    btc_symbol: str = "BTCUSDT",
) -> dict[str, MarketData]:
    """Load one MarketData book per timeframe. 2h may be resampled from 1h."""
    wanted = [tf.strip() for tf in tfs if tf.strip()]
    if not wanted:
        raise DataError("tfs is empty")
    for tf in wanted:
        if tf not in SUPPORTED_TFS:
            raise DataError(f"unsupported timeframe {tf!r}")
    return {
        tf: load_market(data_dir, symbols, tf, start_ms=start_ms, end_ms=end_ms, btc_symbol=btc_symbol)
        for tf in wanted
    }


def load_market(
    data_dir: Path | str,
    symbols: Iterable[str],
    tf: str,
    *,
    start_ms: int | None = None,
    end_ms: int | None = None,
    btc_symbol: str = "BTCUSDT",
) -> MarketData:
    data_dir = Path(data_dir)
    loaded: dict[str, SymbolData] = {}
    wanted = list(symbols)
    if btc_symbol not in wanted:
        # BTC daily is required for regime; load it even if not traded.
        btc_daily = load_bars(data_dir, btc_symbol, "1d") if bar_path(data_dir, btc_symbol, "1d").is_file() else []
    else:
        btc_daily = []
    for symbol in wanted:
        bars = slice_bars(load_bars(data_dir, symbol, tf), start_ms, end_ms)
        daily_path = bar_path(data_dir, symbol, "1d")
        daily = read_bars_csv(daily_path) if daily_path.is_file() else []
        funding = load_funding(data_dir, symbol)
        loaded[symbol] = SymbolData(symbol=symbol, bars=bars, daily=daily, funding=funding)
        if symbol == btc_symbol:
            btc_daily = daily
    if not btc_daily and bar_path(data_dir, btc_symbol, "1d").is_file():
        btc_daily = read_bars_csv(bar_path(data_dir, btc_symbol, "1d"))
    return MarketData(data_dir=str(data_dir), tf=tf, symbols=loaded, btc_daily=btc_daily)
