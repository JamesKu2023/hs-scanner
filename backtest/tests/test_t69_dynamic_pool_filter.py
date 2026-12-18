"""T-69 unit tests for unified dynamic liquidity & market-behavior pool filter (no network)."""
from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import build_core_pool as bcp  # noqa: E402
import okx_market  # noqa: E402
from pool_health_filter import (  # noqa: E402
    BINANCE_CONFIG,
    OKX_CONFIG,
    CandidateMetrics,
    PoolFilterConfig,
    compute_24h_range_ratio,
    compute_spread_bps,
    filter_candidates,
    format_filter_summary,
)

NOW_MS = 1_797_600_000_000  # 2026-12-18 approx
OLD_LIST_MS = NOW_MS - 120 * 86_400_000


def _healthy(sym: str, base: str, vol: float = 20_000_000.0, **kw) -> CandidateMetrics:
    defaults = dict(
        symbol=sym,
        base_asset=base,
        is_usdt_perp=True,
        is_trading=True,
        is_crypto=True,
        quote_volume_24h=vol,
        bid=100.0,
        ask=100.04,        # ~4 bps
        high_24h=106.0,
        low_24h=98.0,      # ~8.16% range
        last=102.0,
        funding_rate=0.0001,
        list_time_ms=OLD_LIST_MS,
        delist_time_ms=None,
        has_ticker=True,
    )
    defaults.update(kw)
    return CandidateMetrics(**defaults)


def test_spread_and_range_helpers():
    assert abs(compute_spread_bps(100.0, 100.10) - 9.9950025) < 1e-4
    assert compute_spread_bps(0.0, 100.0) is None
    assert compute_spread_bps(101.0, 100.0) is None
    assert abs(compute_24h_range_ratio(150.0, 100.0) - 0.50) < 1e-9
    assert compute_24h_range_ratio(100.0, 0.0) is None


def test_all_five_health_gates_and_hygiene():
    cands = [
        _healthy("BTCUSDT", "BTC", vol=500_000_000.0),
        _healthy("EDENUSDT", "EDEN", vol=71_000_000.0),
        _healthy("THINUSDT", "THIN", vol=2_500_000.0),
        _healthy("SQUEEZEUSDT", "SQUEEZE", vol=80_000_000.0, funding_rate=-0.0035),
        _healthy("WIDESPREADUSDT", "WIDE", vol=25_000_000.0, bid=100.0, ask=100.25),
        _healthy("PUMPUSDT", "PUMP", vol=90_000_000.0, high_24h=165.0, low_24h=100.0),
        _healthy("NEWCOINUSDT", "NEWCOIN", vol=60_000_000.0, list_time_ms=NOW_MS - 5 * 86_400_000),
        _healthy("USDCUSDT", "USDC", vol=200_000_000.0),
        _healthy("PAXGUSDT", "PAXG", vol=40_000_000.0),
        _healthy("NVDAUSDT", "NVDA", vol=40_000_000.0, is_crypto=False),
        _healthy("DELISTUSDT", "DELIST", vol=30_000_000.0, delist_time_ms=NOW_MS + 2 * 86_400_000),
        _healthy("BTCUSD_PERP", "BTC", vol=100_000_000.0, is_usdt_perp=False),
    ]
    res = filter_candidates(cands, config=BINANCE_CONFIG, now_ms=NOW_MS, require_funding=True)
    passed_syms = [r["symbol"] for r in res.passed]
    assert passed_syms == ["BTCUSDT", "EDENUSDT"]
    assert res.excluded_counts["low_volume"] == 1
    assert res.excluded_counts["extreme_funding"] == 1
    assert res.excluded_counts["wide_spread"] == 1
    assert res.excluded_counts["extreme_24h_range"] == 1
    assert res.excluded_counts["short_history"] == 1
    assert res.excluded_counts["stable"] == 1
    assert res.excluded_counts["gold_rwa"] == 1
    assert res.excluded_counts["not_crypto"] == 1
    assert res.excluded_counts["delisting_soon"] == 1
    assert res.excluded_counts["not_usdt_perp"] == 1
    summary = format_filter_summary(res)
    assert "[pool_health:binance]" in summary
    assert "SQUEEZEUSDT" in summary


def test_elastic_cap_and_descending_volume_sort():
    cfg = PoolFilterConfig(exchange="binance", min_quote_volume_24h=1_000_000.0, max_pool_size=3)
    cands = [
        _healthy(f"C{i}USDT", f"C{i}", vol=float(i * 10_000_000))
        for i in range(1, 6)
    ]
    res = filter_candidates(cands, config=cfg, now_ms=NOW_MS)
    assert [r["symbol"] for r in res.passed] == ["C5USDT", "C4USDT", "C3USDT"]
    assert res.excluded_counts["capped_by_max_pool_size"] == 2


def test_binance_and_okx_adapters():
    bn_info = {
        "symbols": [
            {
                "symbol": "EDENUSDT",
                "baseAsset": "EDEN",
                "quoteAsset": "USDT",
                "contractType": "PERPETUAL",
                "status": "TRADING",
                "underlyingType": "COIN",
                "onboardDate": OLD_LIST_MS,
                "deliveryDate": 4133404800000,
            }
        ]
    }
    bn_tk = {"EDENUSDT": {"symbol": "EDENUSDT", "quoteVolume": "71000000", "highPrice": "0.064", "lowPrice": "0.055", "lastPrice": "0.061"}}
    bn_bk = {"EDENUSDT": {"symbol": "EDENUSDT", "bidPrice": "0.0609", "askPrice": "0.06092"}}
    bn_pm = {"EDENUSDT": {"symbol": "EDENUSDT", "lastFundingRate": "-0.00023"}}
    bn_cands = bcp.build_binance_candidates(bn_info, bn_tk, bn_bk, bn_pm)
    bn_res = filter_candidates(bn_cands, config=BINANCE_CONFIG, now_ms=NOW_MS, require_funding=True)
    assert [r["symbol"] for r in bn_res.passed] == ["EDENUSDT"]
    assert bn_res.passed[0]["spread_bps"] < 5.0

    okx_tk = [
        {"instId": "EDEN-USDT-SWAP", "last": "0.061", "volCcy24h": "393442622", "bidPx": "0.06099", "askPx": "0.06101", "high24h": "0.064", "low24h": "0.055"},
        {"instId": "KAITO-USDT-SWAP", "last": "0.111", "volCcy24h": "31801801", "bidPx": "0.11095", "askPx": "0.11105", "high24h": "0.115", "low24h": "0.105"},
        {"instId": "TINY-USDT-SWAP", "last": "1.0", "volCcy24h": "500000", "bidPx": "0.999", "askPx": "1.001", "high24h": "1.05", "low24h": "0.95"},
    ]
    okx_inst = [
        {"instId": "EDEN-USDT-SWAP", "instCategory": "1", "state": "live", "settleCcy": "USDT", "listTime": str(OLD_LIST_MS), "expTime": ""},
        {"instId": "KAITO-USDT-SWAP", "instCategory": "1", "state": "live", "settleCcy": "USDT", "listTime": str(OLD_LIST_MS), "expTime": ""},
        {"instId": "TINY-USDT-SWAP", "instCategory": "1", "state": "live", "settleCcy": "USDT", "listTime": str(OLD_LIST_MS), "expTime": ""},
    ]
    okx_cands = okx_market.build_okx_candidates(okx_tk, okx_inst)
    okx_res = filter_candidates(okx_cands, config=OKX_CONFIG, now_ms=NOW_MS, require_funding=False)
    assert [r["instId"] for r in okx_res.passed] == ["EDEN-USDT-SWAP", "KAITO-USDT-SWAP"]
    assert okx_res.excluded_counts["low_volume"] == 1
