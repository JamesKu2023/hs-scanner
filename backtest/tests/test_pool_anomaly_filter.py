#!/usr/bin/env python3
"""Unit tests for pool anomaly filter (no network)."""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
from pool_anomaly_filter import (  # noqa: E402
    ANOMALY_CACHE_MAX_AGE_SEC,
    anomaly_cache_path,
    apply_anomaly_to_top_n,
    decide_kick,
    evaluate_symbol,
    filter_pool_symbols,
    LOOKBACK_BARS,
)
import build_core_pool  # noqa: E402


def _df_from_ranges(ranges, volumes=None, base=100.0, trail_quiet=8):
    # need len > LOOKBACK_BARS + 5
    quiet = [0.1] * LOOKBACK_BARS
    trail = [0.1] * trail_quiet
    all_r = quiet + list(ranges) + trail
    n = len(all_r)
    if volumes is None:
        volumes = [1.0] * n
    elif len(volumes) < n:
        volumes = list(volumes) + [1.0] * (n - len(volumes))
    rows = []
    t0 = 1_700_000_000_000
    px = base
    for i, (rg, vol) in enumerate(zip(all_r, volumes)):
        o = px
        h = o + rg
        l = o
        c = o + rg * 0.8
        rows.append({
            "open_time": t0 + i * 900_000,
            "open": o, "high": h, "low": l, "close": c, "volume": float(vol),
        })
        px = c
    return pd.DataFrame(rows)


def test_aeon_like_kicks_mid_quartile():
    # one 15.6x range vs quiet 0.1 → mult 156; use 1.56 on quiet 0.1 → 15.6
    ranges = [1.56]
    vols = [1.0] * LOOKBACK_BARS + [25.0]
    df = _df_from_ranges(ranges, volumes=vols)
    st = evaluate_symbol("AEON", df, 3e6, set(), vol_quartile=2)
    assert st.aeon_class_count >= 1, st
    assert st.kick, st.reasons


def test_aeon_single_bar_top_quartile_alone_no_kick():
    ranges = [1.56]
    vols = [1.0] * LOOKBACK_BARS + [25.0]
    df = _df_from_ranges(ranges, volumes=vols)
    st = evaluate_symbol("EDEN", df, 4e8, set(), vol_quartile=4)
    assert st.aeon_class_count >= 1
    # decide_kick should not kick on aeon alone at q4
    kick, reasons = decide_kick(
        aeon_class_count=st.aeon_class_count,
        spike12_idio_count=st.spike12_idio_count,
        pump_dump_count=st.pump_dump_count,
        flat_or_zero_count=st.flat_or_zero_count,
        vol_quartile=4,
    )
    assert kick is False or "pump_dump" in str(reasons) or "spike" in str(reasons)


def test_decide_kick_rules():
    assert decide_kick(aeon_class_count=1, spike12_idio_count=0, pump_dump_count=0,
                       flat_or_zero_count=0, vol_quartile=2)[0] is True
    assert decide_kick(aeon_class_count=1, spike12_idio_count=0, pump_dump_count=0,
                       flat_or_zero_count=0, vol_quartile=4)[0] is False
    assert decide_kick(aeon_class_count=2, spike12_idio_count=0, pump_dump_count=0,
                       flat_or_zero_count=0, vol_quartile=4)[0] is True
    assert decide_kick(aeon_class_count=0, spike12_idio_count=3, pump_dump_count=0,
                       flat_or_zero_count=0, vol_quartile=4)[0] is True
    assert decide_kick(aeon_class_count=0, spike12_idio_count=0, pump_dump_count=3,
                       flat_or_zero_count=0, vol_quartile=4)[0] is True
    assert decide_kick(aeon_class_count=0, spike12_idio_count=0, pump_dump_count=0,
                       flat_or_zero_count=2, vol_quartile=1)[0] is True


def test_market_wide_excluded_from_idio():
    # two symbols same timestamp extreme → market-wide if frac met
    # Build identical extreme at same time for 5 symbols so frac>=0.2
    frames = {}
    vols = {}
    for i in range(5):
        sym = f"S{i}"
        ranges = [1.0]  # 10x vs 0.1 quiet — below 15 aeon but >=8 market thr
        # bump to 1.0 → 10x; for market wide need >=8
        df = _df_from_ranges(ranges, volumes=[1.0]*LOOKBACK_BARS + [1.0])
        frames[sym] = df
        vols[sym] = 1e6 * (i + 1)
    kept, stats, wide = filter_pool_symbols(frames, vols)
    assert len(wide) >= 1, wide
    # after market-wide, aeon_class should be 0 (10x < 15 anyway)
    assert all(s.aeon_class_count == 0 for s in stats)


def test_anomaly_cache_path_uses_kline_cache_dir(monkeypatch, tmp_path):
    cache_root = tmp_path / "kline_cache"
    monkeypatch.setenv("HS_KLINE_CACHE_DIR", str(cache_root))
    bn = anomaly_cache_path("binance")
    okx = anomaly_cache_path("okx")
    assert bn == (cache_root / "anomaly" / "anomaly_cache_binance.json").resolve()
    assert okx == (cache_root / "anomaly" / "anomaly_cache_okx.json").resolve()
    assert build_core_pool.anomaly_cache_file() == bn
    assert bn.parent.is_dir()


def test_anomaly_cache_path_relative_dir_resolves_against_repo_root(monkeypatch, tmp_path):
    monkeypatch.setenv("HS_KLINE_CACHE_DIR", "data/kline_cache")
    monkeypatch.chdir(tmp_path)
    bn = anomaly_cache_path("binance")
    okx = anomaly_cache_path("okx")
    assert bn == (ROOT / "data" / "kline_cache" / "anomaly" / "anomaly_cache_binance.json").resolve()
    assert okx == (ROOT / "data" / "kline_cache" / "anomaly" / "anomaly_cache_okx.json").resolve()


def test_anomaly_cache_path_falls_back_to_scan_out(monkeypatch):
    monkeypatch.delenv("HS_KLINE_CACHE_DIR", raising=False)
    assert anomaly_cache_path("binance") == HERE / "scan_out" / "anomaly_cache_binance.json"
    assert anomaly_cache_path("okx") == HERE / "scan_out" / "anomaly_cache_okx.json"
    monkeypatch.setenv("HS_KLINE_CACHE_DIR", "   ")
    assert anomaly_cache_path("binance") == HERE / "scan_out" / "anomaly_cache_binance.json"
    assert anomaly_cache_path("okx") == HERE / "scan_out" / "anomaly_cache_okx.json"


def test_anomaly_cache_ttl_hit_skips_fetch_and_expiry_refetches(tmp_path):
    cache = tmp_path / "anomaly" / "anomaly_cache_binance.json"
    symbols = ["AAAUSDT", "BBBUSDT"]
    volumes = {"AAAUSDT": 20e6, "BBBUSDT": 10e6}
    calls: list[str] = []
    logs: list[str] = []

    def fetch_fn(sym: str):
        calls.append(sym)
        return _df_from_ranges([0.1], volumes=[1.0] * LOOKBACK_BARS + [1.0])

    kept, _kicked, _payload = apply_anomaly_to_top_n(
        exchange="binance",
        ordered_symbols=symbols,
        volumes=volumes,
        fetch_fn=fetch_fn,
        cache_path=cache,
        log=logs.append,
    )
    assert kept == symbols
    assert calls == symbols
    assert cache.is_file()

    calls.clear()
    logs.clear()
    kept_hit, _kicked_hit, _payload_hit = apply_anomaly_to_top_n(
        exchange="binance",
        ordered_symbols=symbols,
        volumes=volumes,
        fetch_fn=fetch_fn,
        cache_path=cache,
        log=logs.append,
    )
    assert kept_hit == symbols
    assert calls == []
    assert any("anomaly filter binance: cache hit" in line for line in logs)

    payload = json.loads(cache.read_text(encoding="utf-8"))
    payload["asof_unix"] = time.time() - ANOMALY_CACHE_MAX_AGE_SEC - 5
    cache.write_text(json.dumps(payload), encoding="utf-8")
    calls.clear()
    logs.clear()
    kept_expired, _kicked_exp, _payload_exp = apply_anomaly_to_top_n(
        exchange="binance",
        ordered_symbols=symbols,
        volumes=volumes,
        fetch_fn=fetch_fn,
        cache_path=cache,
        log=logs.append,
    )
    assert kept_expired == symbols
    assert calls == symbols
    assert any("anomaly filter binance: fetch" in line for line in logs)


def test_okx_anomaly_cache_hit_log(tmp_path):
    cache = tmp_path / "anomaly" / "anomaly_cache_okx.json"
    symbols = ["BTC-USDT-SWAP"]
    volumes = {"BTC-USDT-SWAP": 50e6}
    logs: list[str] = []

    def fetch_fn(sym: str):
        return _df_from_ranges([0.1], volumes=[1.0] * LOOKBACK_BARS + [1.0])

    apply_anomaly_to_top_n(
        exchange="okx",
        ordered_symbols=symbols,
        volumes=volumes,
        fetch_fn=fetch_fn,
        cache_path=cache,
        log=logs.append,
    )
    logs.clear()
    apply_anomaly_to_top_n(
        exchange="okx",
        ordered_symbols=symbols,
        volumes=volumes,
        fetch_fn=fetch_fn,
        cache_path=cache,
        log=logs.append,
    )
    assert any("anomaly filter okx: cache hit" in line for line in logs)


def test_no_backfill_order_preserved():
    # quiet symbols kept in volume order
    frames = {}
    vols = {"A": 100.0, "B": 50.0, "C": 10.0}
    for sym, v in vols.items():
        frames[sym] = _df_from_ranges([0.1], volumes=[1.0]*LOOKBACK_BARS + [1.0])
    # make C extreme aeon-class
    frames["C"] = _df_from_ranges([1.56], volumes=[1.0]*LOOKBACK_BARS + [25.0])
    kept, stats, _ = filter_pool_symbols(frames, vols)
    assert "C" not in kept
    assert kept == ["A", "B"]


if __name__ == "__main__":
    test_decide_kick_rules()
    test_aeon_like_kicks_mid_quartile()
    test_aeon_single_bar_top_quartile_alone_no_kick()
    test_market_wide_excluded_from_idio()
    test_no_backfill_order_preserved()
    print("OK all tests passed")
