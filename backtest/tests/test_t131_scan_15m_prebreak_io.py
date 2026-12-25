"""T-131: scan_15m prebreak pool I/O hoist.

run_exchange used to load, parse, merge, serialize and atomically rewrite the multi-MB
stage_tracking_followup_state.json once per symbol. It now loads once per exchange,
ingests every symbol into the same in-memory pool, and writes at most once at the end,
and only when the file would actually change.

refresh_from_scan(bars_cache=None) is an empty refresh from scan_runner; it no longer
rewrites the state file when nothing changed, but still persists prune / migrate changes.

Engineering I/O only. Frozen gates and SCAN_SEC_15M_MAX untouched.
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
import prebreak_watch_pool as PWP  # noqa: E402
import scan_15m as S15  # noqa: E402
import scan_health as SH  # noqa: E402
import stage_tracking_followup as STF  # noqa: E402

SYMS = ["AAAUSDT", "BBBUSDT", "CCCUSDT", "DDDUSDT", "EEEUSDT"]


def _frame(n: int) -> pd.DataFrame:
    base = 1_766_600_000_000
    return pd.DataFrame({
        "open_time": [base + i * 900_000 for i in range(n)],
        "open": [1.0] * n,
        "high": [1.1] * n,
        "low": [0.9] * n,
        "close": [1.0] * n,
        "volume": [10.0] * n,
        "dt": pd.date_range("2026-12-25", periods=n, freq="15min", tz="UTC"),
    })


def _item(symbol: str, *, rs: bool = True) -> dict:
    it = {
        "exchange": "binance",
        "symbol": symbol,
        "tf": "1h",
        "side": "short",
        "H_time": "2026-12-24 08:00",
        "status": "观望",
    }
    if rs:
        it["R_time"] = "2026-12-24 20:00"
        it["rs_ms"] = 1_766_577_600_000
    return it


def _write_state(path: Path, state: dict) -> None:
    # Same serialization as STF._atomic_write so an unchanged state compares equal on disk.
    path.write_text(json.dumps(state, ensure_ascii=False, indent=1, default=str) + "\n", encoding="utf-8")


class _Counter:
    def __init__(self, fn):
        self.fn = fn
        self.calls = 0

    def __call__(self, *a, **k):
        self.calls += 1
        return self.fn(*a, **k)


def _setup(tmp_path, monkeypatch, pool: dict, *, fail_syms=(), partial_fail=()):
    state_path = tmp_path / "stage_tracking_followup_state.json"
    state = {"emitted": {}, "tickets": {}, "delivered_tickets": {}, PWP.POOL_KEY: copy.deepcopy(pool)}
    _write_state(state_path, state)
    monkeypatch.setattr(STF, "STATE_PATH", state_path)
    monkeypatch.setattr(KC, "load_cached", lambda *a, **k: None)
    monkeypatch.setenv("HS_SCAN_WORKERS_BINANCE", "1")

    df15 = _frame(130)
    df1 = _frame(90)

    def fetch(sym, interval, limit):
        return (df15 if interval == "15m" else df1).copy()

    monkeypatch.setattr(S15, "scan_symbol", lambda exchange, sym, a, b, now: ([], df15))

    def fake_ingest(pool, *, exchange, symbol, tf, df, df_up=None, log=None):
        if symbol in fail_syms:
            raise RuntimeError(f"boom {symbol}")
        if symbol in partial_fail:
            pool[f"partial|{symbol}"] = {"symbol": symbol, "partial": True}
            raise RuntimeError(f"partial boom {symbol}")
        it = _item(symbol)
        key = PWP.pool_key(it)
        prev = pool.get(key) if isinstance(pool.get(key), dict) else {}
        merged = dict(prev)
        merged.update(it)
        merged["pool_key"] = key
        pool[key] = merged
        return 1

    monkeypatch.setattr(PWP, "ingest_frame", fake_ingest)

    loads = _Counter(STF._load_stage_state)
    writes = _Counter(STF._atomic_write)
    monkeypatch.setattr(STF, "_load_stage_state", loads)
    monkeypatch.setattr(STF, "_atomic_write", writes)
    return state_path, fetch, loads, writes


def _run(fetch, syms=SYMS):
    rows: list[dict] = []
    now = pd.Timestamp("2026-12-25 04:00", tz="UTC")
    return S15.run_exchange("binance", list(syms), fetch, now, rows), rows


def _legacy_reference(pool: dict, syms, fail_syms=(), partial_fail=()) -> dict:
    """Old per-symbol semantics: load, ingest, save each symbol; a failing symbol saves nothing."""
    st = {"emitted": {}, "tickets": {}, "delivered_tickets": {}, PWP.POOL_KEY: copy.deepcopy(pool)}
    for sym in syms:
        p = PWP.load_pool(st)
        snap = dict(p)
        try:
            if sym in fail_syms:
                raise RuntimeError
            if sym in partial_fail:
                p[f"partial|{sym}"] = {"symbol": sym}
                raise RuntimeError
            it = _item(sym)
            key = PWP.pool_key(it)
            prev = p.get(key) if isinstance(p.get(key), dict) else {}
            m = dict(prev)
            m.update(it)
            m["pool_key"] = key
            p[key] = m
        except RuntimeError:
            p = snap
            continue
        PWP.save_pool(st, p)
    return st


def _pool_of(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8")).get(PWP.POOL_KEY)


def test_five_symbols_load_once_write_once_and_match_legacy(tmp_path, monkeypatch):
    pool = {PWP.pool_key(_item("OLDUSDT")): dict(_item("OLDUSDT"), pool_key=PWP.pool_key(_item("OLDUSDT")))}
    state_path, fetch, loads, writes = _setup(tmp_path, monkeypatch, pool)
    before = state_path.read_text(encoding="utf-8")
    (newest, n_ok, n_fail), rows = _run(fetch)
    assert (n_ok, n_fail) == (5, 0)
    assert loads.calls <= 1 and loads.calls == 1
    assert writes.calls == 1
    expected = _legacy_reference(pool, SYMS)
    got = json.loads(state_path.read_text(encoding="utf-8"))
    assert got[PWP.POOL_KEY] == expected[PWP.POOL_KEY]
    assert len(got[PWP.POOL_KEY]) == 6
    assert before != state_path.read_text(encoding="utf-8")


def test_no_change_writes_zero_times(tmp_path, monkeypatch):
    pool = {}
    for s in SYMS:
        it = _item(s)
        it["pool_key"] = PWP.pool_key(it)
        pool[it["pool_key"]] = it
    state_path, fetch, loads, writes = _setup(tmp_path, monkeypatch, pool)
    # ingest that changes nothing
    monkeypatch.setattr(PWP, "ingest_frame", lambda pool, **k: 0)
    before = state_path.read_text(encoding="utf-8")
    _run(fetch)
    # First round records the per-(symbol, tf) last-closed-bar marks once (small metadata).
    assert writes.calls == 1
    assert _pool_of(state_path) == pool
    mid = state_path.read_text(encoding="utf-8")
    assert mid != before
    _run(fetch)
    # Second round on the same closed bars: nothing changes, no write.
    assert loads.calls == 2
    assert writes.calls == 1
    assert state_path.read_text(encoding="utf-8") == mid


def test_prune_only_change_is_persisted_once(tmp_path, monkeypatch):
    legacy = _item("LEGUSDT", rs=False)
    lkey = PWP.legacy_pool_key(legacy)
    legacy["pool_key"] = lkey
    valid = _item("OLDUSDT")
    vkey = PWP.pool_key(valid)
    valid["pool_key"] = vkey
    state_path, fetch, loads, writes = _setup(tmp_path, monkeypatch, {lkey: legacy, vkey: valid})
    monkeypatch.setattr(PWP, "ingest_frame", lambda pool, **k: 0)
    _run(fetch)
    assert loads.calls == 1
    assert writes.calls == 1
    saved = _pool_of(state_path)
    assert lkey not in saved
    assert vkey in saved


def test_single_symbol_ingest_error_is_isolated_and_rolled_back(tmp_path, monkeypatch, capsys):
    pool = {}
    state_path, fetch, loads, writes = _setup(
        tmp_path, monkeypatch, pool, fail_syms=("CCCUSDT",), partial_fail=("DDDUSDT",)
    )
    (newest, n_ok, n_fail), rows = _run(fetch)
    assert (n_ok, n_fail) == (5, 0)
    assert loads.calls == 1
    assert writes.calls == 1
    saved = _pool_of(state_path)
    syms = {v.get("symbol") for v in saved.values()}
    assert {"AAAUSDT", "BBBUSDT", "EEEUSDT"} <= syms
    assert "CCCUSDT" not in syms
    assert "DDDUSDT" not in syms
    assert not any(k.startswith("partial|") for k in saved)
    out = capsys.readouterr().out
    assert "prebreak watch ingest binance:CCCUSDT" in out
    assert "prebreak watch ingest binance:DDDUSDT" in out
    expected = _legacy_reference(pool, SYMS, fail_syms=("CCCUSDT",), partial_fail=("DDDUSDT",))
    assert saved == expected[PWP.POOL_KEY]


def test_all_symbols_fail_ingest_writes_nothing(tmp_path, monkeypatch):
    state_path, fetch, loads, writes = _setup(tmp_path, monkeypatch, {}, fail_syms=tuple(SYMS))
    before = state_path.read_text(encoding="utf-8")
    _run(fetch)
    assert writes.calls == 0
    assert state_path.read_text(encoding="utf-8") == before


def test_refresh_from_scan_none_skips_write_when_unchanged(tmp_path, monkeypatch):
    valid = _item("OLDUSDT")
    vkey = PWP.pool_key(valid)
    valid["pool_key"] = vkey
    state_path = tmp_path / "stage_tracking_followup_state.json"
    _write_state(state_path, {"emitted": {}, "tickets": {}, "delivered_tickets": {}, PWP.POOL_KEY: {vkey: valid}})
    monkeypatch.setattr(STF, "STATE_PATH", state_path)
    writes = _Counter(STF._atomic_write)
    monkeypatch.setattr(STF, "_atomic_write", writes)
    before = state_path.read_text(encoding="utf-8")
    assert PWP.refresh_from_scan(bars_cache=None) == 0
    assert writes.calls == 0
    assert state_path.read_text(encoding="utf-8") == before


def test_refresh_from_scan_none_persists_prune(tmp_path, monkeypatch):
    legacy = _item("LEGUSDT", rs=False)
    lkey = PWP.legacy_pool_key(legacy)
    legacy["pool_key"] = lkey
    valid = _item("OLDUSDT")
    vkey = PWP.pool_key(valid)
    valid["pool_key"] = vkey
    state_path = tmp_path / "stage_tracking_followup_state.json"
    _write_state(state_path, {"emitted": {}, "tickets": {}, "delivered_tickets": {}, PWP.POOL_KEY: {lkey: legacy, vkey: valid}})
    monkeypatch.setattr(STF, "STATE_PATH", state_path)
    writes = _Counter(STF._atomic_write)
    monkeypatch.setattr(STF, "_atomic_write", writes)
    PWP.refresh_from_scan(bars_cache=None)
    assert writes.calls == 1
    saved = _pool_of(state_path)
    assert lkey not in saved and vkey in saved


def _counting_ingest(calls):
    def fake(pool, *, exchange, symbol, tf, df, df_up=None, log=None):
        calls.append((symbol, tf, int(df["open_time"].iloc[-1])))
        it = _item(symbol)
        it["tf"] = tf
        it["last_bar"] = int(df["open_time"].iloc[-1])
        key = PWP.pool_key(it)
        prev = pool.get(key) if isinstance(pool.get(key), dict) else {}
        m = dict(prev)
        m.update(it)
        m["pool_key"] = key
        pool[key] = m
        return 1
    return fake


def test_same_htf_closed_bar_second_round_skips_ingest_and_write(tmp_path, monkeypatch):
    state_path, fetch, loads, writes = _setup(tmp_path, monkeypatch, {})
    df4 = _frame(70)
    monkeypatch.setattr(KC, "load_cached", lambda *a, **k: df4.copy())
    calls = []
    monkeypatch.setattr(PWP, "ingest_frame", _counting_ingest(calls))
    _run(fetch)
    assert len(calls) == 2 * len(SYMS)  # 1h + 4h per symbol on first round
    assert writes.calls == 1
    first_pool = _pool_of(state_path)
    marks = json.loads(state_path.read_text(encoding="utf-8"))[PWP.INGEST_MARKS_KEY]
    assert marks["v"] == PWP.INGEST_MARKS_VERSION
    assert len(marks["marks"]) == 2 * len(SYMS)
    calls.clear()
    _run(fetch)
    assert calls == []  # same last closed 1H/4H bar: zero recomputation
    assert writes.calls == 1  # and zero writes
    assert _pool_of(state_path) == first_pool
    assert loads.calls == 2


def test_new_htf_closed_bar_reingests_with_correct_result(tmp_path, monkeypatch):
    state_path, fetch, loads, writes = _setup(tmp_path, monkeypatch, {})
    df4 = _frame(70)
    monkeypatch.setattr(KC, "load_cached", lambda *a, **k: df4.copy())
    calls = []
    monkeypatch.setattr(PWP, "ingest_frame", _counting_ingest(calls))
    _run(fetch)
    calls.clear()
    # New 1H closed bar for every symbol; 4H unchanged.
    df15 = _frame(130)
    df1_new = _frame(91)

    def fetch2(sym, interval, limit):
        return (df15 if interval == "15m" else df1_new).copy()

    _run(fetch2)
    assert sorted(calls) == sorted((s, "1h", int(df1_new["open_time"].iloc[-1])) for s in SYMS)
    assert writes.calls == 2
    saved = _pool_of(state_path)
    for s in SYMS:
        it = dict(_item(s), tf="1h")
        assert saved[PWP.pool_key(it)]["last_bar"] == int(df1_new["open_time"].iloc[-1])
    # New 4H closed bar only: 4H re-ingests, 1H stays skipped.
    calls.clear()
    df4_new = _frame(71)
    monkeypatch.setattr(KC, "load_cached", lambda *a, **k: df4_new.copy())
    _run(fetch2)
    assert sorted(calls) == sorted((s, "4h", int(df4_new["open_time"].iloc[-1])) for s in SYMS)
    saved = _pool_of(state_path)
    for s in SYMS:
        it = dict(_item(s), tf="4h")
        assert saved[PWP.pool_key(it)]["last_bar"] == int(df4_new["open_time"].iloc[-1])


def test_marks_version_change_disables_skip_and_15m_never_skipped(tmp_path, monkeypatch):
    state_path, fetch, loads, writes = _setup(tmp_path, monkeypatch, {})
    calls = []
    monkeypatch.setattr(PWP, "ingest_frame", _counting_ingest(calls))
    _run(fetch)
    st = json.loads(state_path.read_text(encoding="utf-8"))
    st[PWP.INGEST_MARKS_KEY]["v"] = PWP.INGEST_MARKS_VERSION + 1
    _write_state(state_path, st)
    calls.clear()
    _run(fetch)
    assert len(calls) == len(SYMS)
    df = _frame(10)
    assert PWP.ingest_unchanged(
        {PWP.INGEST_MARKS_KEY: {"v": PWP.INGEST_MARKS_VERSION, "marks": {"binance|AAAUSDT|15m": int(df["open_time"].iloc[-1])}}},
        exchange="binance", symbol="AAAUSDT", tf="15m", df=df,
    ) is False


def test_scan_timeout_gate_unchanged():
    assert SH.SCAN_SEC_15M_MAX == 180.0
