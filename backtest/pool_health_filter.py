#!/usr/bin/env python3
"""Unified dynamic liquidity & market-behavior health filter for Binance & OKX perps.

Replaces rigid Top-100 count quotas with multi-dimensional market-health gates:
  1. Basic liquidity: 24h quote volume floor (venue-share normalized: Binance >= 10M, OKX >= 3M USDT)
  2. Funding rate gate: |fundingRate| <= 0.10% per 8h (blocks short-squeeze / funding manipulation)
  3. Order-book spread gate: (ask - bid) / mid <= 15 bps (0.15%, O(1) batch ticker/bookTicker)
  4. Fast 24h extreme range gate: (high24h - low24h) / low24h <= 50% (blocks single-day pump/dump)
     (paired with Layer-2 7d 15m kline microstructure filter in pool_anomaly_filter.py)
  5. Listing age & contract hygiene: >= 14d history, crypto-only, USDT-perp, excludes stables,
     gold/RWA, non-trading, or delisting-soon contracts; elastic cap max_pool_size=150.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import time
from typing import Any, Iterable

STABLE_BASES = {
    "USDT", "USDC", "BUSD", "TUSD", "FDUSD", "DAI", "USDP", "USDE", "USTC", "UST",
    "USD1", "USDD", "PYUSD", "GUSD", "EUR", "AEUR", "EURI", "BFUSD", "XUSD",
    "PAX", "USD",
}

GOLD_OR_RWA_BASES = {"PAXG", "XAUT"}

# Binance perpetual delisting sentinel: perpetual contracts carry deliveryDate ~ year 2100.
_PERP_FAR_FUTURE_MS = 3_000_000_000_000  # ~2065-01-24


@dataclass(frozen=True)
class PoolFilterConfig:
    exchange: str
    min_quote_volume_24h: float
    max_abs_funding: float = 0.001       # 0.10% per 8h
    max_spread_bps: float = 15.0         # 0.15% top-of-book relative spread
    max_24h_range_ratio: float = 0.50    # 50% (high24h - low24h) / low24h
    min_list_days: int = 14              # >= 14 days (strictly > 7d, covers 7d anomaly + 4H HTF)
    max_pool_size: int = 150             # elastic cap per venue to keep cloud scan < 10 min
    min_delist_buffer_days: int = 3      # exclude contracts scheduled to expire/delist within 3d


BINANCE_CONFIG = PoolFilterConfig(
    exchange="binance",
    min_quote_volume_24h=10_000_000.0,   # 10M USDT
    max_abs_funding=0.001,
    max_spread_bps=15.0,
    max_24h_range_ratio=0.50,
    min_list_days=14,
    max_pool_size=150,
)

OKX_CONFIG = PoolFilterConfig(
    exchange="okx",
    min_quote_volume_24h=3_000_000.0,    # 3M USDT (venue-share normalized ~30% of Binance)
    max_abs_funding=0.001,
    max_spread_bps=15.0,
    max_24h_range_ratio=0.50,
    min_list_days=14,
    max_pool_size=150,
)


@dataclass
class CandidateMetrics:
    symbol: str
    base_asset: str
    is_usdt_perp: bool = True
    is_trading: bool = True
    is_crypto: bool = True
    quote_volume_24h: float = 0.0
    bid: float | None = None
    ask: float | None = None
    high_24h: float | None = None
    low_24h: float | None = None
    last: float | None = None
    funding_rate: float | None = None
    list_time_ms: int = 0
    delist_time_ms: int | None = None
    has_ticker: bool = True
    extra: dict[str, Any] = field(default_factory=dict)


@dataclass
class PoolFilterResult:
    total_seen: int
    passed: list[dict[str, Any]]
    excluded_counts: dict[str, int]
    excluded_samples: dict[str, list[str]]
    config: PoolFilterConfig


def compute_spread_bps(bid: float | None, ask: float | None) -> float | None:
    if bid is None or ask is None:
        return None
    if bid <= 0 or ask <= 0 or ask < bid:
        return None
    mid = 0.5 * (bid + ask)
    if mid <= 0:
        return None
    return (ask - bid) / mid * 10_000.0


def compute_24h_range_ratio(high_24h: float | None, low_24h: float | None) -> float | None:
    if high_24h is None or low_24h is None:
        return None
    if low_24h <= 0 or high_24h < low_24h:
        return None
    return (high_24h - low_24h) / low_24h


def _record_excl(
    counts: dict[str, int],
    samples: dict[str, list[str]],
    reason: str,
    sample_label: str,
    max_samples: int = 8,
) -> None:
    counts[reason] = counts.get(reason, 0) + 1
    bucket = samples.setdefault(reason, [])
    if len(bucket) < max_samples:
        bucket.append(sample_label)


def filter_candidates(
    candidates: Iterable[CandidateMetrics],
    config: PoolFilterConfig,
    now_ms: int | None = None,
    require_funding: bool = True,
) -> PoolFilterResult:
    """Apply all health & liquidity gates, sort by 24h volume desc, apply elastic cap."""
    now_ms = int(time.time() * 1000) if now_ms is None else int(now_ms)
    counts: dict[str, int] = {
        "not_usdt_perp": 0,
        "not_trading": 0,
        "delisting_soon": 0,
        "stable": 0,
        "gold_rwa": 0,
        "not_crypto": 0,
        "no_ticker": 0,
        "short_history": 0,
        "low_volume": 0,
        "wide_spread": 0,
        "extreme_24h_range": 0,
        "extreme_funding": 0,
        "capped_by_max_pool_size": 0,
    }
    samples: dict[str, list[str]] = {}
    qualified: list[dict[str, Any]] = []
    total_seen = 0

    for c in candidates:
        total_seen += 1
        sym = c.symbol
        base = (c.base_asset or "").upper()

        if not c.is_usdt_perp:
            _record_excl(counts, samples, "not_usdt_perp", sym)
            continue
        if not c.is_trading:
            _record_excl(counts, samples, "not_trading", sym)
            continue
        if c.delist_time_ms is not None and 0 < c.delist_time_ms < _PERP_FAR_FUTURE_MS:
            days_to_delist = (c.delist_time_ms - now_ms) / 86_400_000.0
            if days_to_delist <= config.min_delist_buffer_days:
                _record_excl(counts, samples, "delisting_soon", f"{sym}({days_to_delist:.1f}d)")
                continue
        if base in STABLE_BASES:
            _record_excl(counts, samples, "stable", sym)
            continue
        if base in GOLD_OR_RWA_BASES or sym in {b + "USDT" for b in GOLD_OR_RWA_BASES}:
            _record_excl(counts, samples, "gold_rwa", sym)
            continue
        if not c.is_crypto:
            _record_excl(counts, samples, "not_crypto", sym)
            continue
        if not c.has_ticker:
            _record_excl(counts, samples, "no_ticker", sym)
            continue

        # Listing age gate
        if c.list_time_ms <= 0:
            _record_excl(counts, samples, "short_history", f"{sym}(no_list_time)")
            continue
        age_days = (now_ms - c.list_time_ms) / 86_400_000.0
        if age_days < config.min_list_days:
            _record_excl(counts, samples, "short_history", f"{sym}({age_days:.1f}d)")
            continue

        # Basic liquidity gate (24h quote volume)
        qvol = float(c.quote_volume_24h or 0.0)
        if qvol < config.min_quote_volume_24h:
            _record_excl(counts, samples, "low_volume", f"{sym}({qvol/1e6:.2f}M)")
            continue

        # Order-book bid-ask spread gate
        spread_bps = compute_spread_bps(c.bid, c.ask)
        if spread_bps is None or spread_bps > config.max_spread_bps:
            sp_str = "na" if spread_bps is None else f"{spread_bps:.1f}bps"
            _record_excl(counts, samples, "wide_spread", f"{sym}({sp_str})")
            continue

        # Fast 24h extreme range / pump-dump gate
        range_ratio = compute_24h_range_ratio(c.high_24h, c.low_24h)
        if range_ratio is not None and range_ratio > config.max_24h_range_ratio:
            _record_excl(counts, samples, "extreme_24h_range", f"{sym}({range_ratio*100:.1f}%)")
            continue

        # Funding rate gate (when provided or required)
        if require_funding:
            if c.funding_rate is None or abs(c.funding_rate) > config.max_abs_funding:
                fr_str = "na" if c.funding_rate is None else f"{c.funding_rate*100:.3f}%"
                _record_excl(counts, samples, "extreme_funding", f"{sym}({fr_str})")
                continue
        elif c.funding_rate is not None and abs(c.funding_rate) > config.max_abs_funding:
            _record_excl(counts, samples, "extreme_funding", f"{sym}({c.funding_rate*100:.3f}%)")
            continue

        row = dict(c.extra)
        row.update({
            "symbol": sym,
            "base_asset": base,
            "quote_volume_24h": qvol,
            "spread_bps": round(spread_bps, 2),
            "range_24h_pct": round(range_ratio * 100.0, 2) if range_ratio is not None else None,
            "age_days": round(age_days, 1),
            "funding_rate": c.funding_rate,
        })
        qualified.append(row)

    qualified.sort(key=lambda x: x["quote_volume_24h"], reverse=True)
    if config.max_pool_size > 0 and len(qualified) > config.max_pool_size:
        overflow = qualified[config.max_pool_size:]
        for item in overflow:
            _record_excl(
                counts,
                samples,
                "capped_by_max_pool_size",
                f"{item['symbol']}({item['quote_volume_24h']/1e6:.2f}M)",
            )
        qualified = qualified[:config.max_pool_size]

    return PoolFilterResult(
        total_seen=total_seen,
        passed=qualified,
        excluded_counts=counts,
        excluded_samples=samples,
        config=config,
    )


def format_filter_summary(res: PoolFilterResult, extra_excluded: dict[str, int] | None = None) -> str:
    counts = dict(res.excluded_counts)
    if extra_excluded:
        for k, v in extra_excluded.items():
            counts[k] = counts.get(k, 0) + v
    key_dims = [
        "low_volume", "extreme_funding", "wide_spread",
        "extreme_24h_range", "short_history", "delisting_soon",
        "capped_by_max_pool_size",
    ]
    dim_parts = [f"{k}={counts.get(k, 0)}" for k in key_dims if counts.get(k, 0) > 0]
    sample_parts = []
    for k in ("extreme_funding", "wide_spread", "extreme_24h_range", "short_history", "delisting_soon"):
        s = res.excluded_samples.get(k)
        if s:
            sample_parts.append(f"{k}:[{', '.join(s[:5])}]")
    line = (
        f"[pool_health:{res.config.exchange}] seen={res.total_seen} passed={len(res.passed)} "
        f"(vol>={res.config.min_quote_volume_24h/1e6:.1f}M |fr|<={res.config.max_abs_funding*100:.2f}% "
        f"sp<={res.config.max_spread_bps:.0f}bps amp<={res.config.max_24h_range_ratio*100:.0f}% "
        f"age>={res.config.min_list_days}d cap={res.config.max_pool_size})"
    )
    if dim_parts:
        line += " | excl: " + ", ".join(dim_parts)
    if sample_parts:
        line += " | samples: " + " ; ".join(sample_parts)
    return line
