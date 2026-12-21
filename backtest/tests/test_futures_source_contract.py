"""Futures-only kline/ticker contract: no silent Binance spot fallback."""
from __future__ import annotations

import json
import pickle
import sys
import time
from pathlib import Path

import pandas as pd
import pytest

HERE = Path(__file__).resolve().parents[1]
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import binance_data as BD  # noqa: E402
import kline_cache as KC  # noqa: E402
import scan_health as SH  # noqa: E402
import stage_tracking_followup as STF  # noqa: E402


def _raw_frame(n=5, start=1_700_000_000_000, step=900_000, px=1.0):
    rows = [[start + i * step, px, px * 1.01, px * 0.99, px, 10.0, start + (i + 1) * step - 1, 10.0, 1, 0, 0, 0]
            for i in range(n)]
    return BD._frame(rows)


def _bars(n, *, start, step, px=1.0):
    rows = []
    for i in range(n):
        ot = start + i * step
        rows.append({
            "open_time": ot, "open": px, "high": px + 0.1, "low": px - 0.1,
            "close": px, "volume": 10.0, "close_time": ot + step - 1,
        })
    return pd.DataFrame(rows)


@pytest.fixture(autouse=True)
def _reset_bd(monkeypatch):
    monkeypatch.setitem(BD.STATE, "fapi_blocked", False)
    monkeypatch.setitem(BD.STATE, "fapi_www_blocked", False)
    BD.SOURCE_BY_SYMBOL.clear()
    BD.NO_SPOT.clear()
    monkeypatch.delenv("HS_BINANCE_SOURCE", raising=False)
    monkeypatch.delenv("HS_SIM_FAPI_451", raising=False)
    monkeypatch.delenv("HS_SIM_FAPI_WWW_451", raising=False)
    yield


@pytest.fixture
def cache_env(tmp_path, monkeypatch):
    monkeypatch.setenv("HS_KLINE_CACHE", "1")
    monkeypatch.setenv("HS_KLINE_CACHE_DIR", str(tmp_path / "kline"))
    KC.reset_runtime()
    yield tmp_path
    KC.reset_runtime()


def test_dual_binance_futures_outage_uses_okx_even_if_in_okx_pool(monkeypatch):
    monkeypatch.setenv("HS_SIM_FAPI_451", "1")
    monkeypatch.setenv("HS_SIM_FAPI_WWW_451", "1")
    seen_urls = []

    def boom_get(url, params=None, timeout=None):
        seen_urls.append(str(url))
        raise AssertionError(f"unexpected HTTP {url}")

    monkeypatch.setattr(BD.SESSION, "get", boom_get)
    monkeypatch.setattr(BD, "_spot", lambda *a, **k: pytest.fail("must not request spot klines"))
    monkeypatch.setattr(BD, "okx_pool_set", lambda: {"BTC-USDT-SWAP"})
    import okx_market
    monkeypatch.setattr(okx_market, "fetch_okx_klines",
                        lambda inst, bar, limit, start_ms=None: _raw_frame())
    df = BD.fetch("BTCUSDT", "15m", 800)
    assert len(df) == 5
    assert BD.source_of("BTCUSDT") == "okx_perp_proxy"
    assert not any("data-api.binance.vision" in u or "/api/v3/klines" in u for u in seen_urls)


def test_dual_binance_and_okx_failure_raises_without_spot(monkeypatch):
    monkeypatch.setenv("HS_SIM_FAPI_451", "1")
    monkeypatch.setenv("HS_SIM_FAPI_WWW_451", "1")
    seen_urls = []

    def boom_get(url, params=None, timeout=None):
        seen_urls.append(str(url))
        raise AssertionError(f"unexpected HTTP {url}")

    monkeypatch.setattr(BD.SESSION, "get", boom_get)
    monkeypatch.setattr(BD, "_spot", lambda *a, **k: pytest.fail("must not request spot klines"))
    import okx_market

    def no_okx(*a, **k):
        raise RuntimeError("okx down")

    monkeypatch.setattr(okx_market, "fetch_okx_klines", no_okx)
    with pytest.raises(BD.SourceUnavailable) as ei:
        BD.fetch("ETHUSDT", "15m", 800)
    assert "no futures source" in str(ei.value)
    assert not any("data-api.binance.vision" in u or "/api/v3/" in u for u in seen_urls)
    assert BD.SOURCE_BY_SYMBOL.get("ETHUSDT") != "binance_spot"


def test_explicit_spot_mode_is_rejected(monkeypatch):
    monkeypatch.setenv("HS_BINANCE_SOURCE", "spot")
    monkeypatch.setattr(BD, "_spot", lambda *a, **k: pytest.fail("spot mode must not fetch spot klines"))
    with pytest.raises(BD.SourceUnavailable):
        BD.fetch("BTCUSDT", "15m", 10)


def test_www_futures_source_id(monkeypatch):
    monkeypatch.setenv("HS_SIM_FAPI_451", "1")
    monkeypatch.setattr(BD, "_fapi_www", lambda s, p: _raw_frame())
    BD.fetch("SOLUSDT", "15m", 5)
    assert BD.source_of("SOLUSDT") == "binance_fapi_web"


def test_cache_version_bumped_and_old_cache_invalidated(cache_env):
    assert KC.CACHE_VERSION >= 2
    now = 1_700_000_000_000
    step = 900_000
    expected = KC.expected_latest_closed_open_ms("15m", now_ms=now)
    start = expected - 4 * step
    df = _bars(5, start=start, step=step)
    path = KC._path_for("binance", "BTCUSDT", "15m")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(pickle.dumps({
        "v": 1,
        "exchange": "binance",
        "symbol": "BTCUSDT",
        "interval": "15m",
        "saved_at": time.time(),
        "checksum": KC._checksum(df),
        "bars": df,
    }))
    assert KC.load_cached("binance", "BTCUSDT", "15m") is None
    assert not path.exists()


def test_new_cache_records_source_and_cross_process_stats(cache_env):
    now = 1_700_000_000_000
    step = 900_000
    expected = KC.expected_latest_closed_open_ms("15m", now_ms=now)
    start = expected - 4 * step
    df = _bars(5, start=start, step=step)
    assert KC.save_cached("binance", "ETHUSDT", "15m", df, now_ms=now, source="binance_fapi_web")
    payload = pickle.loads(KC._path_for("binance", "ETHUSDT", "15m").read_bytes())
    assert payload["v"] == KC.CACHE_VERSION
    assert payload["source"] == "binance_fapi_web"
    loaded = KC.load_cached("binance", "ETHUSDT", "15m")
    assert loaded is not None and len(loaded) == 5
    assert KC.cached_source("binance", "ETHUSDT", "15m") == "binance_fapi_web"

    calls = {"n": 0}

    def full_fetch(n):
        calls["n"] += 1
        return df.tail(n)

    out = KC.fetch_closed("binance", "ETHUSDT", "15m", 5, full_fetch=full_fetch, now_ms=now)
    assert len(out) == 5
    stats = KC.stats()
    assert stats["hits"] >= 1
    assert int((stats.get("sources") or {}).get("binance_fapi_web") or 0) >= 1

    KC.reset_runtime()
    # Cross-process: wipe memory counters, keep disk stats file written by the hit above.
    # reset_runtime deletes the stats file, so persist a synthetic cross-process snapshot.
    stats_path = KC._stats_path()
    stats_path.parent.mkdir(parents=True, exist_ok=True)
    stats_path.write_text(json.dumps({
        "hits": 3, "incremental": 0, "full": 1, "fallback": 0,
        "write_fail": 0, "live": 0,
        "sources": {"binance_fapi": 2, "okx_perp_proxy": 1},
    }), encoding="utf-8")
    with KC._STATS_LOCK:
        for k in KC._STATS:
            KC._STATS[k] = 0
        KC._SOURCE_STATS.clear()
    disk = KC.stats()
    assert disk["hits"] == 3
    assert disk["sources"]["binance_fapi"] == 2
    assert disk["sources"]["okx_perp_proxy"] == 1


def test_cache_refuses_binance_spot_source(cache_env):
    now = 1_700_000_000_000
    step = 900_000
    expected = KC.expected_latest_closed_open_ms("15m", now_ms=now)
    df = _bars(5, start=expected - 4 * step, step=step)
    assert KC.save_cached("binance", "BTCUSDT", "15m", df, now_ms=now, source="binance_spot") is False
    path = KC._path_for("binance", "BTCUSDT", "15m")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(pickle.dumps({
        "v": KC.CACHE_VERSION,
        "exchange": "binance",
        "symbol": "BTCUSDT",
        "interval": "15m",
        "saved_at": time.time(),
        "checksum": KC._checksum(df),
        "source": "binance_spot",
        "bars": df,
    }))
    assert KC.load_cached("binance", "BTCUSDT", "15m") is None


def test_health_flags_binance_spot_from_fetch_or_cache():
    ok = SH.evaluate(
        scan_seconds=20, htf_tfs=[],
        fetch_stats={"failed": 0, "scanned": 10, "kline_sources": {
            "binance_fapi": 4, "binance_fapi_web": 3, "okx_perp_proxy": 3,
        }},
        extra={"cache": {"sources": {"binance_fapi": 4, "okx_perp_proxy": 1}}},
    )
    assert ok["ok"] is True
    assert not any("binance_spot" in r for r in ok["reasons"])

    bad_fetch = SH.evaluate(
        scan_seconds=20, htf_tfs=[],
        fetch_stats={"failed": 0, "scanned": 10, "kline_sources": {"binance_spot": 1, "binance_fapi": 9}},
    )
    assert bad_fetch["ok"] is False
    assert any("binance_spot" in r for r in bad_fetch["reasons"])

    bad_cache = SH.evaluate(
        scan_seconds=20, htf_tfs=[],
        fetch_stats={"failed": 0, "scanned": 10, "kline_sources": {"binance_fapi": 10}},
        extra={"cache": {"sources": {"binance_spot": 2}}},
    )
    assert bad_cache["ok"] is False
    assert any("binance_spot" in r for r in bad_cache["reasons"])


def test_stage_ticker_falls_back_to_okx_perp_never_spot(monkeypatch):
    seen = []

    def fake_http(url, timeout_s=4.0):
        seen.append(url)
        if "data-api.binance.vision" in url or "/api/v3/ticker" in url:
            raise AssertionError(f"spot ticker requested: {url}")
        if "fapi.binance.com" in url or "www.binance.com/fapi" in url:
            raise RuntimeError("binance futures ticker down")
        if "okx.com/api/v5/market/ticker" in url:
            assert "BTC-USDT-SWAP" in url
            return {"data": [{"last": "101.5"}]}
        raise AssertionError(url)

    monkeypatch.setattr(STF, "_t86_http_json", fake_http)
    px = STF._t86_binance_futures_last_price("BTCUSDT")
    assert px == 101.5
    assert any("okx.com/api/v5/market/ticker" in u for u in seen)
    assert not any("data-api.binance.vision" in u for u in seen)


def test_stage_ticker_okx_failure_returns_none_without_spot(monkeypatch):
    seen = []

    def fake_http(url, timeout_s=4.0):
        seen.append(url)
        if "data-api.binance.vision" in url or "/api/v3/ticker" in url:
            raise AssertionError(f"spot ticker requested: {url}")
        raise RuntimeError("down")

    monkeypatch.setattr(STF, "_t86_http_json", fake_http)
    px = STF._t86_binance_futures_last_price("ETHUSDT")
    assert px is None
    assert any("fapi.binance.com" in u for u in seen)
    assert any("www.binance.com/fapi" in u for u in seen)
    assert any("ETH-USDT-SWAP" in u for u in seen)
    assert not any("data-api.binance.vision" in u for u in seen)
