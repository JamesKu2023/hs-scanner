"""T-85: scan_htf prebreak ingest hoist + OKX pool short-cycle cache reuse.

- After scan_htf fetched 1H/4H frames, it ingests them into the prebreak watch pool and
  records ingest marks (same state file / key format as scan_15m), with one write.
- The next scan_15m round on the same closed HTF bars must hit ingest_unchanged for every
  symbol and call ingest_frame zero times.
- If scan_htf did not run, or a new HTF bar arrived, scan_15m fallback still ingests.
- OKX pool: reuse within 1800s, rebuild when expired / missing / corrupt.

Engineering timing only. Frozen gates and SCAN_SEC_15M_MAX / SCAN_SEC_HTF_MAX untouched.
Passing tests is not profitability proof.
"""
from __future__ import annotations

import copy
import json
import sys
from pathlib import Path

import pandas as pd
import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parent
for _p in (str(HERE), str(ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import kline_cache as KC  # noqa: E402
import okx_market  # noqa: E402
import prebreak_watch_pool as PWP  # noqa: E402
import scan_15m as S15  # noqa: E402
import scan_health as SH  # noqa: E402
import scan_htf as HTF  # noqa: E402
import stage_tracking_followup as STF  # noqa: E402

BIN = ["AAAUSDT", "BBBUSDT", "CCCUSDT"]
OKX = ["AAA-USDT-SWAP", "BBB-USDT-SWAP"]
BASE = 1_766_600_000_000


def _frame(n: int, step_ms: int = 3_600_000) -> pd.DataFrame:
    return pd.DataFrame({
        "open_time": [BASE + i * step_ms for i in range(n)],
        "open": [1.0] * n,
        "high": [1.1] * n,
        "low": [0.9] * n,
        "close": [1.0] * n,
        "volume": [10.0] * n,
        "dt": pd.date_range("2026-12-25", periods=n, freq=pd.Timedelta(milliseconds=step_ms), tz="UTC"),
    })


def _write_state(path: Path, state: dict) -> None:
    path.write_text(json.dumps(state, ensure_ascii=False, indent=1, default=str) + "\n", encoding="utf-8")


def _counting_ingest(calls: list):
    def fake(pool, *, exchange, symbol, tf, df, df_up=None, log=None):
        calls.append((exchange, symbol, str(tf).lower(), int(df["open_time"].iloc[-1])))
        key = f"{exchange}|{symbol}|{tf}"
        pool[key] = {"exchange": exchange, "symbol": symbol, "tf": tf,
                     "last_bar": int(df["open_time"].iloc[-1])}
        return 1
    return fake


@pytest.fixture
def env(tmp_path, monkeypatch):
    state_path = tmp_path / "stage_tracking_followup_state.json"
    _write_state(state_path, {"emitted": {}, "tickets": {}, "delivered_tickets": {}, PWP.POOL_KEY: {}})
    monkeypatch.setattr(STF, "STATE_PATH", state_path)
    monkeypatch.setenv("HS_SCAN_WORKERS_BINANCE", "1")
    monkeypatch.setenv("HS_SCAN_WORKERS_OKX", "1")
    df4 = _frame(70, 4 * 3_600_000)
    monkeypatch.setattr(KC, "load_cached", lambda *a, **k: df4.copy())
    calls: list = []
    monkeypatch.setattr(PWP, "ingest_frame", _counting_ingest(calls))
    return state_path, df4, calls


def _htf_cache(df1, *, exchanges=True, tfs=("1h",)):
    cache = {}
    pairs = [("binance", s) for s in BIN] + ([("okx", s) for s in OKX] if exchanges else [])
    for ex, sym in pairs:
        if "1h" in tfs:
            cache[(ex, sym, "1h")] = df1.copy()
            cache[(ex, sym, "4h")] = _frame(70, 4 * 3_600_000)  # 4H up-frame of the 1H scan
        if "4h" in tfs and "1h" not in tfs:
            cache[(ex, sym, "4h")] = _frame(70, 4 * 3_600_000)
            cache[(ex, sym, "1d")] = _frame(30, 24 * 3_600_000)
    return cache


def _run_15m(df1):
    df15 = _frame(130, 900_000)
    monkeypatch_fetch = lambda sym, interval, limit: (df15 if interval == "15m" else df1).copy()
    now = pd.Timestamp("2026-12-25 04:00", tz="UTC")
    for ex, syms in (("binance", BIN), ("okx", OKX)):
        S15.run_exchange(ex, list(syms), monkeypatch_fetch, now, [])


def _marks(state_path):
    return json.loads(state_path.read_text(encoding="utf-8")).get(PWP.INGEST_MARKS_KEY, {}).get("marks", {})


def test_htf_ingest_then_15m_skips_all(env, monkeypatch):
    state_path, df4, calls = env
    df15 = _frame(130, 900_000)
    monkeypatch.setattr(S15, "scan_symbol", lambda exchange, sym, a, b, now: ([], df15))
    df1 = _frame(90)
    HTF._prebreak_ingest_from_htf_frames(_htf_cache(df1))
    n = len(BIN) + len(OKX)
    assert len(calls) == 2 * n  # 1h + 4h for every Binance and OKX symbol
    assert {c[0] for c in calls} == {"binance", "okx"}
    marks = _marks(state_path)
    assert len(marks) == 2 * n
    assert marks["okx|AAA-USDT-SWAP|4h"] == int(df4["open_time"].iloc[-1])
    assert marks["binance|AAAUSDT|1h"] == int(df1["open_time"].iloc[-1])
    calls.clear()
    _run_15m(df1)
    assert calls == []  # adjacent 15m-only round: 100% ingest_unchanged, zero repeated detection


def test_htf_second_run_same_bars_writes_nothing(env):
    state_path, df4, calls = env
    df1 = _frame(90)
    HTF._prebreak_ingest_from_htf_frames(_htf_cache(df1))
    before = state_path.read_text(encoding="utf-8")
    calls.clear()
    HTF._prebreak_ingest_from_htf_frames(_htf_cache(df1))
    assert calls == []
    assert state_path.read_text(encoding="utf-8") == before


def test_15m_fallback_when_htf_not_run(env, monkeypatch):
    state_path, df4, calls = env
    df15 = _frame(130, 900_000)
    monkeypatch.setattr(S15, "scan_symbol", lambda exchange, sym, a, b, now: ([], df15))
    _run_15m(_frame(90))
    assert len(calls) == 2 * (len(BIN) + len(OKX))


def test_15m_fallback_when_new_4h_bar_after_htf(env, monkeypatch):
    state_path, df4, calls = env
    df15 = _frame(130, 900_000)
    monkeypatch.setattr(S15, "scan_symbol", lambda exchange, sym, a, b, now: ([], df15))
    df1 = _frame(90)
    HTF._prebreak_ingest_from_htf_frames(_htf_cache(df1))
    calls.clear()
    df4_new = _frame(71, 4 * 3_600_000)
    monkeypatch.setattr(KC, "load_cached", lambda *a, **k: df4_new.copy())
    _run_15m(df1)
    n = len(BIN) + len(OKX)
    assert sorted(calls) == sorted((ex, s, "4h", int(df4_new["open_time"].iloc[-1]))
                                   for ex, s in [("binance", x) for x in BIN] + [("okx", x) for x in OKX])
    assert len(calls) == n


def test_4h_only_htf_round_ingests_4h_only(env):
    state_path, df4, calls = env
    HTF._prebreak_ingest_from_htf_frames(_htf_cache(_frame(90), tfs=("4h",)))
    assert calls and all(c[2] == "4h" for c in calls)
    assert len(calls) == len(BIN) + len(OKX)


def test_htf_short_1h_history_skipped_like_15m(env):
    state_path, df4, calls = env
    HTF._prebreak_ingest_from_htf_frames(_htf_cache(_frame(50)))
    assert calls == []


def test_htf_symbol_error_isolated(env, monkeypatch):
    state_path, df4, calls = env
    real = _counting_ingest(calls)

    def flaky(pool, **kw):
        if kw["symbol"] == "BBBUSDT":
            raise RuntimeError("boom")
        return real(pool, **kw)

    monkeypatch.setattr(PWP, "ingest_frame", flaky)
    HTF._prebreak_ingest_from_htf_frames(_htf_cache(_frame(90)))
    marks = _marks(state_path)
    assert "binance|BBBUSDT|1h" not in marks
    assert "binance|AAAUSDT|1h" in marks and "okx|BBB-USDT-SWAP|4h" in marks


def test_scan_htf_calls_hoist_after_cache_save():
    import inspect
    src = inspect.getsource(HTF.scan)
    assert src.index("_save_htf_cycle_bars_cache(htf_bars_cache)") < src.index("_prebreak_ingest_from_htf_frames(htf_bars_cache)")


# ---------------- OKX pool cache ----------------

def _pool_file(path: Path, inst: str, age_sec: float) -> None:
    asof = pd.Timestamp.now(tz="UTC") - pd.Timedelta(seconds=age_sec)
    path.write_text(json.dumps({"asof_utc": asof.strftime("%Y-%m-%dT%H:%M:%SZ"),
                                "symbols": [{"instId": inst}]}) + "\n", encoding="utf-8")


@pytest.fixture
def okx_env(tmp_path, monkeypatch):
    okx_market._POOL_MEMO["key"] = None
    okx_market._POOL_MEMO["syms"] = None
    monkeypatch.delenv("HS_OKX_POOL_READY", raising=False)
    builds = []

    def build():
        builds.append(1)
        return {"symbols": [{"instId": "NEW-USDT-SWAP"}],
                "asof_utc": pd.Timestamp.now(tz="UTC").strftime("%Y-%m-%dT%H:%M:%SZ")}

    monkeypatch.setattr(okx_market, "build_okx_pool", build)
    try:
        import contract_trading_filter as CTF
        monkeypatch.setattr(CTF, "filter_symbols", lambda exchange, syms: list(syms))
    except Exception:
        pass
    yield tmp_path / "okx_pool.json", builds
    okx_market._POOL_MEMO["key"] = None
    okx_market._POOL_MEMO["syms"] = None


def _reset():
    okx_market._POOL_MEMO["key"] = None
    okx_market._POOL_MEMO["syms"] = None


def test_okx_default_max_age_is_1800(monkeypatch):
    monkeypatch.delenv("HS_OKX_POOL_MAX_AGE_SEC", raising=False)
    assert okx_market._okx_pool_max_age_from_env() == 1800.0
    monkeypatch.setenv("HS_OKX_POOL_MAX_AGE_SEC", "0")
    assert okx_market._okx_pool_max_age_from_env() == 0.0
    monkeypatch.setenv("HS_OKX_POOL_MAX_AGE_SEC", "bad")
    assert okx_market._okx_pool_max_age_from_env() == 1800.0


def test_okx_pool_cache_hit_within_max_age(okx_env):
    path, builds = okx_env
    _pool_file(path, "OLD-USDT-SWAP", age_sec=600)
    out = okx_market.load_okx_pool(path=path, max_age=1800, log=lambda *_: None)
    assert out == ["OLD-USDT-SWAP"]
    assert builds == []


def test_okx_pool_rebuilds_when_expired(okx_env):
    path, builds = okx_env
    _pool_file(path, "OLD-USDT-SWAP", age_sec=2400)
    out = okx_market.load_okx_pool(path=path, max_age=1800, log=lambda *_: None)
    assert out == ["NEW-USDT-SWAP"]
    assert builds == [1]


def test_okx_pool_rebuilds_when_missing_or_corrupt(okx_env, monkeypatch):
    path, builds = okx_env
    out = okx_market.load_okx_pool(path=path, max_age=1800, log=lambda *_: None)
    assert out == ["NEW-USDT-SWAP"] and builds == [1]
    _reset()
    monkeypatch.delenv("HS_OKX_POOL_READY", raising=False)  # new process / next round
    path.write_text("{not json", encoding="utf-8")
    out = okx_market.load_okx_pool(path=path, max_age=1800, log=lambda *_: None)
    assert out == ["NEW-USDT-SWAP"] and builds == [1, 1]
    _reset()
    monkeypatch.delenv("HS_OKX_POOL_READY", raising=False)
    path.write_text(json.dumps({"asof_utc": pd.Timestamp.now(tz="UTC").strftime("%Y-%m-%dT%H:%M:%SZ"),
                                "symbols": []}), encoding="utf-8")
    out = okx_market.load_okx_pool(path=path, max_age=1800, log=lambda *_: None)
    assert out == ["NEW-USDT-SWAP"] and builds == [1, 1, 1]


def test_scan_timeout_gates_unchanged():
    assert SH.SCAN_SEC_15M_MAX == 180.0
    assert SH.SCAN_SEC_HTF_MAX == 360.0
