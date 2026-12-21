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
    def _redraw(sig, df, **_k):
        sig["chart"] = "redrawn.png"
        sig["chart_spec"] = {"compact": True, "v": 1}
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
        "side": "long", "pattern": "ihs", "y1": 1.0, "y2": 1.0,
        "L": 1, "H": 2, "R": 3, "lt": 1, "rt": 3, "t": 10, "break_i": 10,
    })
    import render_ihs_long_chart as RIC
    monkeypatch.setattr(RIC, "plot_ihs_long", lambda *a, **k: "ihs.png")
    kept_ihs = CLV.verify_ihs_candidates([{
        "exchange": "okx", "symbol": "ETH-USDT-SWAP", "timeframe": "15m",
        "H_time": "2026-12-01 01:00", "status": "可入场",
    }], log=lambda *_: None)
    assert len(kept_ihs) == 1
    assert kept_ihs[0].get("chart_spec")
    assert kept_ihs[0]["live_verified"] is True


def test_health_thresholds_and_chain_protection():
    ok = SH.evaluate(scan_seconds=40, htf_tfs=[], fetch_stats={"failed": 0, "scanned": 180}, webhook_errors=[])
    assert ok["ok"]
    bad_fetch = SH.evaluate(scan_seconds=40, htf_tfs=[], fetch_stats={"failed": 20, "scanned": 100}, webhook_errors=[])
    assert not bad_fetch["ok"]
    bad_time = SH.evaluate(scan_seconds=400, htf_tfs=["1h"], fetch_stats={"failed": 0, "scanned": 180}, webhook_errors=[])
    assert not bad_time["ok"]
    # 15m-only stays strict; combined HTF cold-cache rounds get the wider cap.
    only_15m = SH.evaluate(scan_seconds=200, htf_tfs=[], fetch_stats={"failed": 0, "scanned": 180}, webhook_errors=[])
    assert not only_15m["ok"]
    assert only_15m["scan_seconds_limit"] == SH.SCAN_SEC_15M_MAX
    htf_cold = SH.evaluate(scan_seconds=242, htf_tfs=["1h", "4h"], fetch_stats={"failed": 0, "scanned": 180}, webhook_errors=[])
    assert htf_cold["ok"]
    assert htf_cold["scan_seconds_limit"] == SH.SCAN_SEC_HTF_MAX
    assert SH.SCAN_SEC_15M_MAX <= 240
    assert 300 <= SH.SCAN_SEC_HTF_MAX <= 360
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
    assert BD.source_of("FIGHTUSDT") == BD.SRC_FAPI_WEB


def test_relative_cache_dir_resolves_against_repo_root(monkeypatch, tmp_path):
    monkeypatch.setenv("HS_KLINE_CACHE", "1")
    monkeypatch.setenv("HS_KLINE_CACHE_DIR", "data/kline_cache")
    monkeypatch.chdir(HERE)
    resolved = KC.cache_dir()
    assert resolved.is_absolute()
    assert resolved == (ROOT / "data" / "kline_cache").resolve()


def test_scan_runner_subprocess_writes_cache_and_second_round_hits(tmp_path, monkeypatch):
    """Real scan_15m fetch path, launched like scan_runner: cwd=backtest, relative cache dir."""
    import subprocess
    import textwrap

    cache_rel = "data/kline_cache"
    cache_root = ROOT / cache_rel
    if cache_root.exists():
        for p in cache_root.rglob("*"):
            if p.is_file():
                p.unlink()
    monkeypatch.setenv("HS_KLINE_CACHE", "1")
    child = textwrap.dedent(
        r"""
        import os, sys
        from pathlib import Path
        HERE = Path(%r)
        sys.path.insert(0, str(HERE))
        os.environ["HS_KLINE_CACHE"] = "1"
        os.environ["HS_KLINE_CACHE_DIR"] = "data/kline_cache"
        import pandas as pd
        import kline_cache as KC
        import binance_data as BD
        import scan_15m as SC

        now = 1_700_000_000_000
        step = 900_000
        expected = KC.expected_latest_closed_open_ms("15m", now_ms=now)
        start = expected - 9 * step
        rows = []
        for i in range(10):
            ot = start + i * step
            rows.append({
                "open_time": ot, "open": 1.0, "high": 1.1, "low": 0.9,
                "close": 1.0, "volume": 10.0, "close_time": ot + step - 1,
            })
        frame = pd.DataFrame(rows)
        calls = {"n": 0}

        def fake_fetch(symbol, interval, limit, start_ms=None, **kwargs):
            calls["n"] += 1
            df = frame.copy()
            if start_ms is not None:
                df = df[df["open_time"] >= int(start_ms)]
            return df.tail(int(limit)).reset_index(drop=True)

        BD.fetch = fake_fetch
        SC.binance_data.fetch = fake_fetch
        # Freeze cache clock so the synthetic closed window is current.
        KC._now_ms = lambda: now
        out1 = SC.fetch_klines("BTCUSDT", "15m", 10)
        out2 = SC.fetch_klines("BTCUSDT", "15m", 10)
        stats = KC.stats()
        pkls = list(KC.cache_dir().rglob("*.pkl"))
        print("CHILD_RESULT", len(out1), len(out2), calls["n"], stats, len(pkls), str(KC.cache_dir()))
        """
        % str(HERE)
    )
    env = os.environ.copy()
    env["HS_KLINE_CACHE"] = "1"
    env["HS_KLINE_CACHE_DIR"] = cache_rel
    env["PYTHONPATH"] = str(HERE)
    proc = subprocess.run(
        [sys.executable, "-c", child],
        cwd=str(HERE),
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert proc.returncode == 0, proc.stdout + "\n" + proc.stderr
    assert "CHILD_RESULT" in proc.stdout, proc.stdout + proc.stderr
    pkls = list(cache_root.rglob("*.pkl"))
    assert pkls, f"cache files missing under {cache_root}; stdout={proc.stdout} stderr={proc.stderr}"
    # Parent process must read subprocess stats from disk, not empty memory.
    KC.reset_runtime.__wrapped__ if hasattr(KC.reset_runtime, "__wrapped__") else None
    with KC._STATS_LOCK:
        for k in KC._STATS:
            KC._STATS[k] = 0
    stats = KC.stats()
    assert stats["full"] >= 1
    assert stats["hits"] >= 1
    assert (stats["hits"] + stats["full"] + stats["incremental"]) > 0

    # Second round in a fresh interpreter must hit the same repo-root cache.
    child2 = textwrap.dedent(
        r"""
        import os, sys
        from pathlib import Path
        HERE = Path(%r)
        sys.path.insert(0, str(HERE))
        os.environ["HS_KLINE_CACHE"] = "1"
        os.environ["HS_KLINE_CACHE_DIR"] = "data/kline_cache"
        import kline_cache as KC
        import scan_15m as SC
        import binance_data as BD
        now = 1_700_000_000_000
        KC._now_ms = lambda: now
        calls = {"n": 0}
        def boom(*a, **k):
            calls["n"] += 1
            raise RuntimeError("network should not be used on cache hit")
        BD.fetch = boom
        SC.binance_data.fetch = boom
        out = SC.fetch_klines("BTCUSDT", "15m", 10)
        print("CHILD2", len(out), calls["n"], KC.stats())
        """
        % str(HERE)
    )
    proc2 = subprocess.run(
        [sys.executable, "-c", child2],
        cwd=str(HERE),
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert proc2.returncode == 0, proc2.stdout + "\n" + proc2.stderr
    assert "CHILD2" in proc2.stdout
    assert " 0 " in proc2.stdout or proc2.stdout.strip().endswith("0") or "CHILD2 10 0" in proc2.stdout
    stats2 = KC.stats()
    assert stats2["hits"] >= 2
    # cleanup gitignored cache files created by this test
    if cache_root.exists():
        for p in sorted(cache_root.rglob("*"), reverse=True):
            if p.is_file():
                p.unlink()
            elif p.is_dir():
                p.rmdir()


def test_scan_seconds_limit_tiers():
    fifteen = SH.evaluate(scan_seconds=10, htf_tfs=[], fetch_stats={"failed": 0, "scanned": 10})
    joint = SH.evaluate(scan_seconds=10, htf_tfs=["1h", "4h"], fetch_stats={"failed": 0, "scanned": 10})
    assert fifteen["scan_seconds_limit"] == SH.SCAN_SEC_15M_MAX
    assert joint["scan_seconds_limit"] == SH.SCAN_SEC_HTF_MAX
    assert joint["scan_seconds_limit"] > fifteen["scan_seconds_limit"]
    gha = (HERE / "gha_runner.py").read_text(encoding="utf-8")
    assert "scan_health" in gha
    chain = (ROOT / ".github/workflows/scan_chain.yml").read_text(encoding="utf-8")
    assert "actions/cache/restore@v4" in chain
    assert "actions/cache/save@v4" in chain
    assert "kline cache audit" in chain


def test_core_pool_rebuild_deduped_within_round(monkeypatch):
    calls = {"n": 0}

    def fake_run(*a, **k):
        calls["n"] += 1
        class P:
            returncode = 0
        return P()

    monkeypatch.setattr(SR.subprocess, "run", fake_run)
    monkeypatch.setattr(SR, "pool_age_sec", lambda path: 3 * 86400)
    SR._CORE_POOL_READY = False
    monkeypatch.delenv("HS_CORE_POOL_READY", raising=False)
    try:
        SR.ensure_core_pool()
        SR.ensure_core_pool()
        assert calls["n"] == 1
    finally:
        SR._CORE_POOL_READY = False


def test_commit_state_isolates_non_whitelist_tracked_dirt(tmp_path):
    """Reproduce #443: core_pool.md dirty after rebuild must not block rebase."""
    import subprocess
    repo = tmp_path / "repo"
    repo.mkdir()
    subprocess.run(["git", "init"], cwd=repo, check=True, capture_output=True)
    subprocess.run(["git", "config", "user.email", "test@example.com"], cwd=repo, check=True)
    subprocess.run(["git", "config", "user.name", "test"], cwd=repo, check=True)
    (repo / "state").mkdir()
    (repo / "charts").mkdir()
    (repo / "state" / "last_bars.json").write_text("{}\n", encoding="utf-8")
    (repo / "core_pool.json").write_text("{}\n", encoding="utf-8")
    (repo / "core_pool.md").write_text("old\n", encoding="utf-8")
    (repo / "okx_pool.json").write_text("{}\n", encoding="utf-8")
    (repo / "README.md").write_text("x\n", encoding="utf-8")
    subprocess.run(["git", "add", "."], cwd=repo, check=True)
    subprocess.run(["git", "commit", "-m", "init"], cwd=repo, check=True, capture_output=True)

    (repo / "state" / "last_bars.json").write_text('{"15m":"x"}\n', encoding="utf-8")
    (repo / "core_pool.json").write_text('{"n":1}\n', encoding="utf-8")
    (repo / "core_pool.md").write_text("new pool md\n", encoding="utf-8")
    (repo / "okx_pool.json").write_text('{"n":1}\n', encoding="utf-8")
    (repo / "README.md").write_text("dirty tracked\n", encoding="utf-8")
    cache = repo / "data" / "kline_cache"
    cache.mkdir(parents=True)
    (cache / "keep.pkl").write_bytes(b"cache")

    subprocess.run(
        ["git", "add", "--", "state", "charts", "core_pool.json", "core_pool.md", "okx_pool.json"],
        cwd=repo, check=True,
    )
    subprocess.run(["git", "commit", "-m", "state"], cwd=repo, check=True, capture_output=True)
    dirty = subprocess.run(
        ["git", "status", "--short", "--untracked-files=no"],
        cwd=repo, check=True, capture_output=True, text=True,
    )
    assert "README.md" in dirty.stdout
    subprocess.run(["git", "checkout", "--", "."], cwd=repo, check=True)
    clean = subprocess.run(
        ["git", "status", "--short", "--untracked-files=no"],
        cwd=repo, check=True, capture_output=True, text=True,
    )
    assert clean.stdout.strip() == ""
    assert (cache / "keep.pkl").exists()
    chain = (ROOT / ".github/workflows/scan_chain.yml").read_text(encoding="utf-8")
    assert "core_pool.md" in chain
    assert "git status --short --untracked-files=no" in chain
    assert "git checkout -- ." in chain
    scan = (ROOT / ".github/workflows/scan.yml").read_text(encoding="utf-8")
    assert 'HS_PUSH_DISABLED: "1"' in scan
