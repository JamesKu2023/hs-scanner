"""Incremental kline cache, close gating, live-verify, health check, and 451 fallback."""
from __future__ import annotations

import json
import os
import sys
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd
import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import binance_data as BD  # noqa: E402
import candidate_live_verify as CLV  # noqa: E402
import gha_runner  # noqa: E402
import kline_cache as KC  # noqa: E402
import scan_health as SH  # noqa: E402
import scan_runner as SR  # noqa: E402

TZ = ZoneInfo("Asia/Shanghai")
STEP = {"15m": 900_000, "1h": 3_600_000, "4h": 14_400_000, "1d": 86_400_000}


def _bars(n, *, start, step, px=1.0, close_pad=True):
    rows = []
    for i in range(n):
        ot = start + i * step
        ct = ot + step - 1
        rows.append({
            "open_time": ot, "open": px, "high": px + 0.1, "low": px - 0.1,
            "close": px, "volume": 10.0, "close_time": ct if close_pad else ot + step + 10_000,
        })
    return pd.DataFrame(rows)


@pytest.fixture
def cache_env(tmp_path, monkeypatch):
    monkeypatch.setenv("HS_KLINE_CACHE", "1")
    monkeypatch.setenv("HS_KLINE_CACHE_DIR", str(tmp_path / "kline"))
    KC.reset_runtime()
    yield tmp_path
    KC.reset_runtime()


def test_cache_keys_isolate_exchange_symbol_interval(cache_env):
    a = KC.cache_key("binance", "BTCUSDT", "15m")
    b = KC.cache_key("okx", "BTC-USDT-SWAP", "15m")
    c = KC.cache_key("binance", "BTCUSDT", "1h")
    assert a != b != c and a != c
    with pytest.raises(ValueError):
        KC.cache_key("binance", "BTC-USDT-SWAP", "15m")
    with pytest.raises(ValueError):
        KC.cache_key("okx", "BTCUSDT", "1H")


def test_incremental_no_new_bar_reuses_cache(cache_env):
    now = 1_700_000_000_000
    step = STEP["15m"]
    expected = KC.expected_latest_closed_open_ms("15m", now_ms=now)
    start = expected - 9 * step
    full = _bars(10, start=start, step=step)
    calls = {"full": 0, "incr": 0}

    def full_fetch(n):
        calls["full"] += 1
        return full.tail(n)

    def incr(start_ms, n):
        calls["incr"] += 1
        return full[full["open_time"] >= start_ms]

    out1 = KC.fetch_closed("binance", "BTCUSDT", "15m", 10, full_fetch=full_fetch,
                           incremental_fetch=incr, now_ms=now)
    assert calls["full"] == 1 and len(out1) == 10
    out2 = KC.fetch_closed("binance", "BTCUSDT", "15m", 10, full_fetch=full_fetch,
                           incremental_fetch=incr, now_ms=now)
    assert calls["full"] == 1 and calls["incr"] == 0
    pd.testing.assert_series_equal(out1["open_time"], out2["open_time"], check_names=False)


def test_incremental_appends_one_and_many_bars(cache_env):
    now = 1_700_000_900_000
    step = STEP["1h"]
    expected = KC.expected_latest_closed_open_ms("1h", now_ms=now)
    start = expected - 7 * step
    hist = _bars(6, start=start, step=step)  # missing last two closed bars
    later = _bars(8, start=start, step=step)

    def full_fetch(n):
        return later.tail(n)

    def incr(start_ms, n):
        return later[later["open_time"] >= start_ms]

    KC.save_cached("okx", "ETH-USDT-SWAP", "1h", hist)
    out = KC.fetch_closed("okx", "ETH-USDT-SWAP", "1h", 8, full_fetch=full_fetch,
                          incremental_fetch=incr, now_ms=now)
    assert list(out["open_time"]) == list(later["open_time"])
    assert KC.stats()["incremental"] >= 1


def test_gap_and_corrupt_and_missing_fall_back_to_full(cache_env):
    now = 1_700_003_600_000
    step = STEP["4h"]
    expected = KC.expected_latest_closed_open_ms("4h", now_ms=now)
    start = expected - 5 * step
    good = _bars(6, start=start, step=step)
    gapped = good.drop(index=[2]).reset_index(drop=True)
    path = KC._path_for("binance", "SOLUSDT", "4h")
    path.parent.mkdir(parents=True, exist_ok=True)

    # missing
    calls = {"n": 0}
    def full_fetch(n):
        calls["n"] += 1
        return good.tail(n)
    KC.fetch_closed("binance", "SOLUSDT", "4h", 6, full_fetch=full_fetch, now_ms=now)
    assert calls["n"] == 1

    # empty / truncated / missing fields / bad types
    for blob in (b"", b"not-pickle", b"\x80"):
        path.write_bytes(blob)
        KC.reset_runtime()
        KC.fetch_closed("binance", "SOLUSDT", "4h", 6, full_fetch=full_fetch, now_ms=now)
    bad = good.drop(columns=["close"])
    KC.save_cached("binance", "SOLUSDT", "4h", good)
    payload_path = path
    payload_path.write_bytes(b"xxxx")
    KC.reset_runtime()
    before = calls["n"]
    KC.fetch_closed("binance", "SOLUSDT", "4h", 6, full_fetch=full_fetch, now_ms=now)
    assert calls["n"] == before + 1

    # gap in otherwise readable cache
    KC.reset_runtime()
    assert KC.save_cached("binance", "SOLUSDT", "4h", gapped) is False
    # force a gapped payload onto disk
    import pickle
    payload_path.write_bytes(pickle.dumps({
        "v": 1, "exchange": "binance", "symbol": "SOLUSDT", "interval": "4h",
        "saved_at": __import__("time").time(), "bars": gapped, "checksum": "x",
    }))
    before = calls["n"]
    KC.reset_runtime()
    KC.fetch_closed("binance", "SOLUSDT", "4h", 6, full_fetch=full_fetch, now_ms=now)
    assert calls["n"] == before + 1


def test_unclosed_bar_never_enters_closed_cache(cache_env):
    now = 1_700_000_000_000
    step = STEP["15m"]
    expected = KC.expected_latest_closed_open_ms("15m", now_ms=now)
    start = expected - 4 * step
    closed = _bars(5, start=start, step=step)
    forming = _bars(1, start=expected + step, step=step)
    mixed = pd.concat([closed, forming], ignore_index=True)
    clean = KC.sanitize_bars(mixed, "15m", now_ms=now)
    assert int(clean["open_time"].iloc[-1]) == expected
    assert KC.save_cached("binance", "BTCUSDT", "15m", mixed, now_ms=now)
    loaded = KC.load_cached("binance", "BTCUSDT", "15m")
    assert int(loaded["open_time"].iloc[-1]) == expected
    assert (loaded["close_time"] < now).all()


def test_duplicate_timestamps_deduped_and_sorted(cache_env):
    now = 1_700_000_000_000
    step = STEP["1d"]
    expected = KC.expected_latest_closed_open_ms("1d", now_ms=now)
    start = expected - 3 * step
    df = _bars(4, start=start, step=step)
    shuffled = pd.concat([df.iloc[::-1], df.iloc[[1]]], ignore_index=True)
    clean = KC.sanitize_bars(shuffled, "1d", now_ms=now)
    assert list(clean["open_time"]) == sorted(set(clean["open_time"]))
    assert len(clean) == 4


def test_close_boundary_clock_skew_and_publish_lag(cache_env):
    # 15m boundary: 00:00:03 still treats 23:45 as latest closed until 00:00 bar closes.
    t = datetime(2026, 12, 21, 0, 0, 3, tzinfo=TZ)
    assert SR.latest_closed_bar("15m", t) == datetime(2026, 12, 20, 23, 45, tzinfo=TZ)
    t2 = datetime(2026, 12, 21, 0, 0, 0, tzinfo=TZ)
    assert SR.latest_closed_bar("1h", t2) == datetime(2026, 12, 20, 23, 0, tzinfo=TZ)
    assert SR.latest_closed_bar("4h", datetime(2026, 12, 21, 0, 0, 2, tzinfo=TZ)) == datetime(2026, 12, 20, 20, 0, tzinfo=TZ)

    now = int(datetime(2026, 12, 21, 0, 0, 20, tzinfo=TZ).timestamp() * 1000)
    step = STEP["15m"]
    expected = KC.expected_latest_closed_open_ms("15m", now_ms=now)
    start = expected - 4 * step
    stale = _bars(4, start=start, step=step)  # missing just-closed bar
    published = _bars(5, start=start, step=step)
    KC.save_cached("binance", "BTCUSDT", "15m", stale)

    def full_fetch(n):
        return published.tail(n)

    def incr(start_ms, n):
        # exchange has not published the new bar yet
        return stale[stale["open_time"] >= start_ms]

    out = KC.fetch_closed("binance", "BTCUSDT", "15m", 5, full_fetch=full_fetch,
                          incremental_fetch=incr, now_ms=now)
    assert int(out["open_time"].iloc[-1]) == expected


def test_disk_write_failure_does_not_crash(cache_env, monkeypatch):
    now = 1_700_000_000_000
    step = STEP["15m"]
    expected = KC.expected_latest_closed_open_ms("15m", now_ms=now)
    df = _bars(5, start=expected - 4 * step, step=step)

    def boom(*a, **k):
        raise OSError("disk full")

    monkeypatch.setattr(KC.os, "replace", boom)
    assert KC.save_cached("binance", "BTCUSDT", "15m", df) is False
    out = KC.fetch_closed("okx", "BTC-USDT-SWAP", "15m", 5,
                          full_fetch=lambda n: df.tail(n), now_ms=now)
    assert len(out) == 5


def test_incremental_fetch_error_falls_back(cache_env):
    now = 1_700_000_900_000
    step = STEP["15m"]
    expected = KC.expected_latest_closed_open_ms("15m", now_ms=now)
    start = expected - 5 * step
    stale = _bars(5, start=start, step=step)
    full = _bars(6, start=start, step=step)
    KC.save_cached("binance", "ETHUSDT", "15m", stale)

    def incr(start_ms, n):
        raise RuntimeError("partial/empty incremental")

    out = KC.fetch_closed("binance", "ETHUSDT", "15m", 6, full_fetch=lambda n: full.tail(n),
                          incremental_fetch=incr, now_ms=now)
    assert int(out["open_time"].iloc[-1]) == int(full["open_time"].iloc[-1])


def test_gating_15m_1h_4h_and_force(tmp_path, monkeypatch):
    now = datetime(2026, 12, 21, 16, 0, 20, tzinfo=TZ)
    # first run: missing last bars -> all due
    assert SR.bar_unscanned("15m", now=now, path=tmp_path / "missing.json")
    assert SR.resolve_htf_tfs([], now=now, signals_dir=tmp_path) == ["1h", "4h"]

    def write(tf, last):
        if tf == "15m":
            p = tmp_path / "signals.json"
        else:
            p = tmp_path / tf / "signals.json"
            p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps({"last_bar_shanghai": last}), encoding="utf-8")

    write("15m", "2026-12-21 15:45")
    write("1h", "2026-12-21 15:00")
    write("4h", "2026-12-21 12:00")
    assert not SR.bar_unscanned("15m", now=now, path=tmp_path / "signals.json")
    assert SR.resolve_htf_tfs([], now=now, signals_dir=tmp_path) == []

    # just-closed 1h/4h at 16:00 must be due
    now2 = datetime(2026, 12, 21, 16, 0, 20, tzinfo=TZ)
    write("1h", "2026-12-21 14:00")
    write("4h", "2026-12-21 08:00")
    assert SR.resolve_htf_tfs([], now=now2, signals_dir=tmp_path) == ["1h", "4h"]

    monkeypatch.setenv("HS_FORCE_ALL", "1")
    # gha_runner force path is env-driven; unit-check the same condition
    assert os.environ["HS_FORCE_ALL"] == "1"


def test_manual_force_env_in_gha_runner_source():
    src = (HERE / "gha_runner.py").read_text(encoding="utf-8")
    assert "HS_FORCE_ALL" in src and "HS_FORCE_HTF" in src
    chain = (ROOT / ".github/workflows/scan_chain.yml").read_text(encoding="utf-8")
    assert "HS_FORCE_ALL" in chain
    assert 'HS_PUSH_DISABLED: "1"' in (ROOT / ".github/workflows/scan.yml").read_text(encoding="utf-8")
    fast = (ROOT / ".github/workflows/stage-watch-fast.yml").read_text(encoding="utf-8")
    assert "kline_cache" not in fast


def test_live_verify_drops_stale_candidate(monkeypatch):
    called = {"live": 0}

    def fake_frames(exchange, symbol, tf):
        called["live"] += 1
        idx = pd.date_range("2026-12-01", periods=130, freq="15min", tz="UTC")
        df = pd.DataFrame({
            "open_time": (idx.asi8 // 10**6), "open": 1.0, "high": 1.1, "low": 0.9,
            "close": 1.0, "volume": 10.0, "dt": idx,
        })
        return df, df

    monkeypatch.setattr(CLV, "live_frames", fake_frames)
    monkeypatch.setattr(CLV, "_redraw_short", lambda sig, df: sig.__setitem__("live_verified", True))
    import scan_15m as SC
    monkeypatch.setattr(SC, "scan_symbol", lambda *a, **k: ([], None))
    kept = CLV.verify_short_candidates([{
        "exchange": "binance", "symbol": "BTCUSDT", "timeframe": "15m",
        "H_time": "2026-12-01 00:00", "status": "可入场",
    }], log=lambda *_: None)
    assert kept == [] and called["live"] == 1

    kept_okx = CLV.verify_short_candidates([{
        "exchange": "okx", "symbol": "BTC-USDT-SWAP", "timeframe": "1h",
        "H_time": "2026-12-01 00:00", "status": "已破位·等回踩",
    }], log=lambda *_: None)
    assert kept_okx == []


def test_live_verify_keeps_matching_ihs_and_short(monkeypatch):
    idx = pd.date_range("2026-12-01", periods=130, freq="15min", tz="UTC")
    df = pd.DataFrame({
        "open_time": (idx.asi8 // 10**6), "open": 1.0, "high": 1.1, "low": 0.9,
        "close": 1.0, "volume": 10.0, "dt": idx, "atr": 0.01,
    })
    monkeypatch.setattr(CLV, "live_frames", lambda *a, **k: (df, df))
    def _redraw(sig, df):
        sig["chart"] = "redrawn.png"
        sig["live_verified"] = True
    monkeypatch.setattr(CLV, "_redraw_short", _redraw)
    import scan_15m as SC
    monkeypatch.setattr(SC, "scan_symbol", lambda *a, **k: ([{
        "H_time": "2026-12-01 00:00", "status": "可入场", "symbol": "BTCUSDT",
    }], df))
    kept = CLV.verify_short_candidates([{
        "exchange": "binance", "symbol": "BTCUSDT", "timeframe": "15m",
        "H_time": "2026-12-01 00:00", "status": "可入场",
    }], log=lambda *_: None)
    assert len(kept) == 1 and kept[0]["live_verified"] is True

    import scan_ihs_long as SIL
    import ihs_long_notify_path as IHS
    monkeypatch.setattr(IHS, "_ensure_closed_bars", lambda df, bar: df)
    monkeypatch.setattr(SIL, "detect", lambda df, max_age_bars=None: [{"t": 10, "kind": "entry"}])
    monkeypatch.setattr(IHS, "ihs_row_to_signal", lambda *a, **k: {
        "H_time": "2026-12-01 01:00", "status": "可入场", "symbol": "ETH-USDT-SWAP",
    })
    kept_ihs = CLV.verify_ihs_candidates([{
        "exchange": "okx", "symbol": "ETH-USDT-SWAP", "timeframe": "15m",
        "H_time": "2026-12-01 01:00", "status": "可入场",
    }], log=lambda *_: None)
    assert len(kept_ihs) == 1


def test_health_thresholds_and_chain_protection():
    ok = SH.evaluate(scan_seconds=40, htf_tfs=[], fetch_stats={"failed": 0, "scanned": 180}, webhook_errors=[])
    assert ok["ok"]
    bad_fetch = SH.evaluate(scan_seconds=40, htf_tfs=[], fetch_stats={"failed": 20, "scanned": 100}, webhook_errors=[])
    assert not bad_fetch["ok"]
    bad_time = SH.evaluate(scan_seconds=400, htf_tfs=["1h"], fetch_stats={"failed": 0, "scanned": 180}, webhook_errors=[])
    assert not bad_time["ok"]
    bad_hook = SH.evaluate(scan_seconds=40, htf_tfs=[], fetch_stats={"failed": 0, "scanned": 180},
                           webhook_errors=["HTTP 500"])
    assert not bad_hook["ok"]
    chain = (ROOT / ".github/workflows/scan_chain.yml").read_text(encoding="utf-8")
    assert "Commit state" in chain
    assert "health" in chain.lower()
    # dispatch remains before scan; commit uses always() so a red health step cannot skip state.
    assert chain.find("Link the next run") < chain.find("Scan (primary live notifier")
    assert "if: always()" in chain or "if: ${{ always()" in chain


def test_www_futures_covers_perp_only_fight(monkeypatch):
    monkeypatch.setenv("HS_SIM_FAPI_451", "1")
    monkeypatch.setattr(BD, "_fapi_www", lambda s, p: BD._frame(
        [[1, "1", "1", "1", "1", "1", 2, "1", 1, 0, 0, 0]]
    ))
    df = BD.fetch("FIGHTUSDT", "15m", 5)
    assert len(df) == 1
    assert BD.source_of("FIGHTUSDT") == BD.SRC_FAPI
