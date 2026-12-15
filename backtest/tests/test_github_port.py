"""GitHub Actions port: data-source fallback, webhook secrets handling, ids, chart re-render,
state round-trip. No network, never POSTs."""
from __future__ import annotations

import json
import re
import sys
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd
import pytest

HERE = Path(__file__).resolve().parents[1]
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import binance_data as BD  # noqa: E402
import gha_runner  # noqa: E402
import render_from_payload as RP  # noqa: E402
import scan_15m  # noqa: E402
import scan_htf  # noqa: E402
import scan_runner as SR  # noqa: E402
from test_htf import supporting_higher_tf, synth_hs  # noqa: E402

TZ = ZoneInfo("Asia/Shanghai")


def _raw_frame(n=5, start=1_700_000_000_000, step=900_000, px=1.0):
    rows = [[start + i * step, px, px * 1.01, px * 0.99, px, 10.0, start + (i + 1) * step - 1, 10.0, 1, 0, 0, 0]
            for i in range(n)]
    return BD._frame(rows)


@pytest.fixture(autouse=True)
def _reset_bd(monkeypatch):
    monkeypatch.setitem(BD.STATE, "fapi_blocked", False)
    BD.SOURCE_BY_SYMBOL.clear()
    BD.NO_SPOT.clear()
    monkeypatch.delenv("HS_BINANCE_SOURCE", raising=False)
    monkeypatch.delenv("HS_SIM_FAPI_451", raising=False)
    yield


def test_spot_symbol_mapping():
    assert BD.spot_symbol("BTCUSDT") == ("BTCUSDT", 1.0)
    assert BD.spot_symbol("1000PEPEUSDT") == ("PEPEUSDT", 1000.0)
    assert BD.okx_inst("1000PEPEUSDT") == "PEPE-USDT-SWAP"
    assert BD.okx_inst("EDGEUSDT") == "EDGE-USDT-SWAP"


def test_fapi_451_falls_back_to_spot_and_sticks(monkeypatch):
    monkeypatch.setenv("HS_SIM_FAPI_451", "1")
    calls = []
    monkeypatch.setattr(BD, "_spot", lambda s, p: calls.append(s) or _raw_frame())
    df = BD.fetch("BTCUSDT", "15m", 800)
    assert len(df) == 5 and BD.STATE["fapi_blocked"]
    assert BD.source_of("BTCUSDT") == BD.SRC_SPOT
    monkeypatch.setattr(BD, "_fapi", lambda *a: pytest.fail("fapi must not be retried after 451"))
    BD.fetch("ETHUSDT", "1h", 300)
    assert calls == ["BTCUSDT", "ETHUSDT"]


def test_spot_scales_1000_prefix(monkeypatch):
    class R:
        status_code = 200
        def raise_for_status(self): pass
        def json(self): return [[1, "0.00001", "0.00002", "0.000005", "0.00001", "5000000", 2, "50", 1, 0, 0, 0]]
    seen = {}
    monkeypatch.setattr(BD.SESSION, "get", lambda url, params, timeout: seen.update(params) or R())
    df = BD._spot("1000PEPEUSDT", {"interval": "15m", "limit": 1500})
    assert seen["symbol"] == "PEPEUSDT" and seen["limit"] == 1000
    assert df["close"].iloc[0] == pytest.approx(0.01)
    assert df["volume"].iloc[0] == pytest.approx(5000.0)


def test_perp_only_coin_uses_okx_proxy_unless_in_okx_pool(monkeypatch):
    monkeypatch.setenv("HS_BINANCE_SOURCE", "spot")
    def no_spot(s, p):
        raise BD.SourceUnavailable("no spot pair")
    monkeypatch.setattr(BD, "_spot", no_spot)
    import okx_market
    monkeypatch.setattr(okx_market, "fetch_okx_klines", lambda inst, bar, limit, start_ms=None: _raw_frame())
    monkeypatch.setattr(BD, "okx_pool_set", lambda: set())
    BD.fetch("ARIAUSDT", "15m", 800)
    assert BD.source_of("ARIAUSDT") == BD.SRC_OKX_PROXY
    monkeypatch.setattr(BD, "okx_pool_set", lambda: {"EDGE-USDT-SWAP"})
    with pytest.raises(BD.SourceUnavailable):
        BD.fetch("EDGEUSDT", "15m", 800)


def test_post_webhook_skips_without_secret(monkeypatch, tmp_path):
    monkeypatch.delenv("HS_WEBHOOK_KEY", raising=False)
    monkeypatch.setattr(SR, "ENV_FILE", tmp_path / "none.env")
    monkeypatch.setattr(SR, "LOG_PATH", tmp_path / "log.txt")
    monkeypatch.setattr(SR, "PUSH_DISABLED_FLAG", tmp_path / "flag")
    monkeypatch.setattr(SR.requests, "post", lambda *a, **k: pytest.fail("must not POST"))
    status, style, _ = SR.post_webhook({"kind": "signals", "signals": []})
    assert status == 0 and style == "no-key"
    assert "跳过推送" in (tmp_path / "log.txt").read_text()


def test_box_standby_flag_blocks_push(monkeypatch, tmp_path):
    monkeypatch.setenv("HS_WEBHOOK_KEY", "x")
    flag = tmp_path / "box_push_disabled"
    flag.write_text("1")
    monkeypatch.setattr(SR, "PUSH_DISABLED_FLAG", flag)
    monkeypatch.setattr(SR, "LOG_PATH", tmp_path / "log.txt")
    monkeypatch.setattr(SR.requests, "post", lambda *a, **k: pytest.fail("must not POST"))
    assert SR.post_webhook({"signals": []})[0] == 0


def test_signal_id_and_summary_fields():
    sig = {"exchange": "binance", "symbol": "SOLUSDT", "timeframe": "1h", "H_time": "2026-11-12 01:00",
           "status": "已破位·等回踩", "data_source": "binance_spot", "chart_spec": {"v": 1}}
    d = SR.summarize_htf(sig)
    assert d["signal_id"] == "binance|SOLUSDT|1h|2026-11-12 01:00|已破位·等回踩"
    assert d["data_source"] == "binance_spot" and d["chart_spec"] == {"v": 1}
    p = SR.decorate_payload({"signals": [d]})
    assert p["data_source_note"] == SR.DATA_SOURCE_NOTE_SPOT
    assert SR.signal_id({"symbol": "X", "status": "可入场"}).split("|")[2] == "15m"
    assert SR.signal_id({"symbol": "X", "nested_signal": True, "timeframe": "4h"}).split("|")[2] == "nested-4h"


def test_night_flag_uses_beijing_time_even_from_utc_clock():
    utc = ZoneInfo("UTC")
    assert SR.is_quiet_hours(datetime(2026, 11, 13, 17, 30, tzinfo=utc))      # 01:30 Beijing
    assert not SR.is_quiet_hours(datetime(2026, 11, 13, 2, 30, tzinfo=utc))   # 10:30 Beijing


def test_pool_age_from_asof(tmp_path):
    p = tmp_path / "pool.json"
    p.write_text(json.dumps({"asof_utc": "2020-01-01T00:00:00Z"}))
    assert SR.pool_age_sec(p) > 365 * 86400   # mtime is now, asof wins


def test_chart_spec_roundtrip_renders(tmp_path, monkeypatch):
    df = synth_hs()
    df["open_time"] = (df["dt"].astype("int64") // 1_000_000).astype("int64")
    rows = scan_htf.live_rows("TESTUSDT", "1h", df, supporting_higher_tf(df))
    assert rows
    r = rows[0]
    r["exchange"] = "binance"
    spec = scan_15m.chart_spec(df, r, "1h", tf_label="1H")
    json.dumps(spec)  # JSON-safe
    sig = SR.summarize_htf({**{k: v for k, v in r.items() if k not in ("L", "H", "R", "lt", "rt", "y1", "y2")},
                            "chart_spec": spec, "data_source": "binance_fapi"})
    raw = df[["open_time", "open", "high", "low", "close", "volume"]].copy()
    monkeypatch.setattr(RP, "fetch_frame", lambda s, sp: raw.assign(
        dt=pd.to_datetime(raw["open_time"], unit="ms", utc=True)))
    out = RP.render_one(json.loads(json.dumps(sig, ensure_ascii=False, default=str)), tmp_path)
    assert out.exists() and out.stat().st_size > 10_000


def test_gha_state_roundtrip(tmp_path, monkeypatch):
    here, state = tmp_path / "backtest", tmp_path / "state"
    (here / "scan_out" / "htf" / "1h").mkdir(parents=True)
    monkeypatch.setattr(gha_runner, "HERE", here)
    monkeypatch.setattr(gha_runner, "STATE", state)
    (here / "pushed_state.json").write_text('{"pushed": {"a": {}}}')
    (here / "scan_out" / "paper_journal.json").write_text("{}")
    (here / "scan_out" / "htf" / "1h" / "signals.json").write_text('{"last_bar_shanghai": "2026-11-13 16:00"}')
    bars = gha_runner.save_state()
    assert bars["1h"] == "2026-11-13 16:00" and (state / "scan_out" / "paper_journal.json").exists()
    import shutil
    shutil.rmtree(here)
    gha_runner.restore_state()
    assert json.loads((here / "pushed_state.json").read_text())["pushed"] == {"a": {}}
    stub = json.loads((here / "scan_out" / "htf" / "1h" / "signals.json").read_text())
    assert stub["last_bar_shanghai"] == "2026-11-13 16:00"
    assert "paper_journal.json" in " ".join(gha_runner.STATE_FILES)
    assert "paper_trades.csv" in " ".join(gha_runner.STATE_FILES)


def _sh(text: str) -> datetime:
    return datetime.strptime(text, "%Y-%m-%d %H:%M:%S").replace(tzinfo=TZ)


def _isolate_cursor(monkeypatch, tmp_path):
    monkeypatch.setattr(SR, "CURSOR_PATH", tmp_path / "scan_cursor.json")
    monkeypatch.setattr(SR, "BRIEF_LOG_PATH", tmp_path / "scan_brief.log")
    monkeypatch.setattr(SR, "BRIEF_JSON_PATH", tmp_path / "scan_brief.json")
    monkeypatch.setattr(SR, "LOG_PATH", tmp_path / "scan_runner.log")
    monkeypatch.setattr(SR, "SIGNALS_PATH", tmp_path / "missing-signals.json")
    monkeypatch.setattr(SR, "HTF_OUT_DIR", tmp_path / "htf")
    saved = dict(SR.ROUND_STATS)
    SR.ROUND_STATS.clear()
    return saved


def _restore_stats(saved: dict) -> None:
    SR.ROUND_STATS.clear()
    SR.ROUND_STATS.update(saved)


def _put_cursor(path: Path, bars: dict, incomplete: list[str] | None = None,
                updated: str = "2026-12-15 22:47:00") -> None:
    payload = {"updated_shanghai": updated, "mode": "incremental", "last_closed_bars": bars}
    if incomplete:
        payload["incomplete_tfs"] = incomplete
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload), encoding="utf-8")


def test_planned_timeout_keeps_previous_bar_and_forces_catchup(tmp_path, monkeypatch):
    """A planned 15m scan with no last_bar must not jump to the planned end bar."""
    saved = _isolate_cursor(monkeypatch, tmp_path)
    try:
        now = _sh("2026-12-15 23:02:00")
        _put_cursor(SR.CURSOR_PATH, {
            "15m": "2026-12-15 22:00",
            "1h": "2026-12-15 22:00",
            "4h": "2026-12-15 16:00",
        })
        plan = {"mode": "incremental", "bars": {
            "15m": ["2026-12-15 22:15", "2026-12-15 22:30"],
        }}
        SR.finish_round(plan, now=now)
        cursor = json.loads(SR.CURSOR_PATH.read_text(encoding="utf-8"))
        assert cursor["last_closed_bars"]["15m"] == "2026-12-15 22:00"
        assert cursor["last_closed_bars"]["15m"] != "2026-12-15 22:30"
        assert cursor["incomplete_tfs"] == ["15m"]
        assert SR.scan_mode(now, cursor=cursor) == "catchup_valid_window"
        caught = SR.round_plan(now=now, mode="catchup_valid_window", cursor=cursor)
        assert "2026-12-15 22:15" in caught["bars"]["15m"]
        assert "2026-12-15 22:30" in caught["bars"]["15m"]
        # The old advance-to-plan-end cursor would drop those bars from the next incremental window.
        skipped = SR.increment_bars(
            "15m", now=now, last=_sh("2026-12-15 22:30:00"), mode="incremental")
        skipped_text = [b.strftime("%Y-%m-%d %H:%M") for b in skipped]
        assert "2026-12-15 22:15" not in skipped_text
        assert "2026-12-15 22:30" not in skipped_text
    finally:
        _restore_stats(saved)


def test_previous_incomplete_stays_incomplete_until_a_last_bar(tmp_path, monkeypatch):
    saved = _isolate_cursor(monkeypatch, tmp_path)
    try:
        now = _sh("2026-12-15 23:02:00")
        _put_cursor(SR.CURSOR_PATH, {
            "15m": "2026-12-15 22:00",
            "1h": "2026-12-15 20:00",
            "4h": "2026-12-15 12:00",
        }, incomplete=["15m", "1h"])
        SR.ROUND_STATS["15m"] = {"last_bar": "2026-12-15 22:45", "fresh": 1, "n_entry": 1, "n_retest": 0}
        plan = {"mode": "incremental", "bars": {"15m": ["2026-12-15 22:15", "2026-12-15 22:30", "2026-12-15 22:45"]}}
        SR.finish_round(plan, now=now)
        cursor = json.loads(SR.CURSOR_PATH.read_text(encoding="utf-8"))
        assert cursor["last_closed_bars"]["15m"] == "2026-12-15 22:45"
        assert cursor["last_closed_bars"]["1h"] == "2026-12-15 20:00"
        assert cursor["incomplete_tfs"] == ["1h"]
        assert "15m" not in cursor["incomplete_tfs"]
        # 4h was not planned and was not incomplete, and it is behind the latest close, so it still advances.
        assert cursor["last_closed_bars"]["4h"] == "2026-12-15 16:00"
    finally:
        _restore_stats(saved)


def test_successful_round_omits_incomplete_tfs(tmp_path, monkeypatch):
    saved = _isolate_cursor(monkeypatch, tmp_path)
    try:
        now = _sh("2026-12-15 23:02:00")
        _put_cursor(SR.CURSOR_PATH, {
            "15m": "2026-12-15 22:00",
            "1h": "2026-12-15 22:00",
            "4h": "2026-12-15 16:00",
        }, incomplete=["15m"])
        SR.ROUND_STATS["15m"] = {"last_bar": "2026-12-15 22:45", "fresh": 0, "n_entry": 0, "n_retest": 0}
        SR.finish_round({"mode": "incremental", "bars": {"15m": ["2026-12-15 22:45"]}}, now=now)
        cursor = json.loads(SR.CURSOR_PATH.read_text(encoding="utf-8"))
        assert cursor["last_closed_bars"]["15m"] == "2026-12-15 22:45"
        assert "incomplete_tfs" not in cursor
        assert SR.scan_mode(now, cursor=cursor) == "incremental"
    finally:
        _restore_stats(saved)


def test_gha_timeout_does_not_advance_last_bar(tmp_path, monkeypatch):
    """GitHub progress is the signals last_bar. A scan that never rewrites it cannot skip ahead."""
    here, state = tmp_path / "backtest", tmp_path / "state"
    (here / "scan_out").mkdir(parents=True)
    monkeypatch.setattr(gha_runner, "HERE", here)
    monkeypatch.setattr(gha_runner, "STATE", state)
    (here / "scan_out" / "signals.json").write_text(
        json.dumps({"last_bar_shanghai": "2026-12-15 22:00", "signals": []}), encoding="utf-8")
    bars = gha_runner.save_state()
    assert bars["15m"] == "2026-12-15 22:00"
    now = _sh("2026-12-15 23:02:00")
    assert SR.bar_unscanned("15m", now=now, path=here / "scan_out" / "signals.json")


def _aged_pool(n: int, source: str | None) -> dict:
    rules = {} if source is None else {"source": source}
    return {
        "asof_utc": "2020-01-01T00:00:00Z",
        "rules": rules,
        "symbols": [{"symbol": f"C{i}USDT", "base_asset": f"C{i}"} for i in range(n)],
    }


def _spot_ranked(tag: str = "S") -> dict:
    return {
        "asof_utc": "2026-12-15T00:00:00Z",
        "rules": {"source": "spot_fallback"},
        "n": 100,
        "symbols": [{"symbol": f"{tag}{i}USDT", "base_asset": f"{tag}{i}"} for i in range(100)],
    }


def _fapi_rebuild_fails(*_a, **_k):
    raise SR.subprocess.CalledProcessError(1, ["build_core_pool.py"])


def test_failed_futures_rebuild_keeps_qualified_pool(tmp_path, monkeypatch):
    pool_path = tmp_path / "core_pool.json"
    original = _aged_pool(100, None)  # production futures pool has no spot_fallback source
    pool_path.write_text(json.dumps(original), encoding="utf-8")
    monkeypatch.setattr(SR, "POOL_PATH", pool_path)
    monkeypatch.setattr(SR, "LOG_PATH", tmp_path / "scan_runner.log")

    monkeypatch.setattr(SR.subprocess, "run", _fapi_rebuild_fails)
    monkeypatch.setattr(BD, "build_pool_from_spot", lambda **_k: pytest.fail("spot ranking must not replace a qualified pool"))
    SR.ensure_core_pool()
    assert json.loads(pool_path.read_text(encoding="utf-8"))["symbols"][0]["symbol"] == "C0USDT"
    assert "spot_fallback" not in pool_path.read_text(encoding="utf-8")


def test_failed_futures_rebuild_still_replaces_spot_fallback_pool(tmp_path, monkeypatch):
    pool_path = tmp_path / "core_pool.json"
    pool_path.write_text(json.dumps(_aged_pool(100, "spot_fallback")), encoding="utf-8")
    monkeypatch.setattr(SR, "POOL_PATH", pool_path)
    monkeypatch.setattr(SR, "LOG_PATH", tmp_path / "scan_runner.log")
    monkeypatch.setattr(SR.subprocess, "run", _fapi_rebuild_fails)
    monkeypatch.setattr(BD, "build_pool_from_spot", lambda top_n=100: _spot_ranked("N"))
    SR.ensure_core_pool()
    saved = json.loads(pool_path.read_text(encoding="utf-8"))
    assert saved["rules"]["source"] == "spot_fallback"
    assert saved["symbols"][0]["symbol"] == "N0USDT"


def test_failed_futures_rebuild_does_not_keep_a_short_pool(tmp_path, monkeypatch):
    pool_path = tmp_path / "core_pool.json"
    pool_path.write_text(json.dumps(_aged_pool(99, None)), encoding="utf-8")
    monkeypatch.setattr(SR, "POOL_PATH", pool_path)
    monkeypatch.setattr(SR, "LOG_PATH", tmp_path / "scan_runner.log")
    monkeypatch.setattr(SR.subprocess, "run", _fapi_rebuild_fails)
    monkeypatch.setattr(BD, "build_pool_from_spot", lambda top_n=100: _spot_ranked("Q"))
    SR.ensure_core_pool()
    saved = json.loads(pool_path.read_text(encoding="utf-8"))
    assert saved["symbols"][0]["symbol"] == "Q0USDT"


def test_checked_in_pool_is_qualified_usdt_m_and_survives_fapi_451(tmp_path, monkeypatch):
    """The committed pool is the production futures ranking, and a 451 rebuild must not replace it."""
    repo_pool = json.loads((HERE.parent / "core_pool.json").read_text(encoding="utf-8"))
    rules = repo_pool.get("rules") or {}
    names = [s["symbol"] if isinstance(s, dict) else s for s in repo_pool["symbols"]]
    assert rules.get("source") != "spot_fallback"
    assert "SPOT" not in (rules.get("market") or "")
    assert rules.get("market") == "Binance USDT-M perpetual"
    assert len(names) >= 100 and len(names) == 100
    assert "USELESSUSDT" in names
    assert "PAXGUSDT" not in names and "XAUTUSDT" not in names
    pool_path = tmp_path / "core_pool.json"
    pool_path.write_text(json.dumps(repo_pool), encoding="utf-8")
    before = pool_path.read_text(encoding="utf-8")
    monkeypatch.setattr(SR, "POOL_PATH", pool_path)
    monkeypatch.setattr(SR, "LOG_PATH", tmp_path / "scan_runner.log")
    monkeypatch.setattr(SR.subprocess, "run", _fapi_rebuild_fails)
    monkeypatch.setattr(BD, "build_pool_from_spot", lambda **_k: pytest.fail("spot ranking must not replace the qualified pool"))
    SR.ensure_core_pool()
    assert pool_path.read_text(encoding="utf-8") == before


_COMMIT_ALLOW = re.compile(r"^(state/|charts/|core_pool.json$|okx_pool.json$)")
_COMMIT_REFUSE = re.compile(r"webhook|secret|\.env|sqlite|box_push|notify_runtime", re.I)


def test_dedup_ledgers_roundtrip_without_delivery_db(tmp_path, monkeypatch):
    here, state = tmp_path / "backtest", tmp_path / "state"
    (here / "notify_runtime").mkdir(parents=True)
    (here / "scan_out").mkdir(parents=True)
    monkeypatch.setattr(gha_runner, "HERE", here)
    monkeypatch.setattr(gha_runner, "STATE", state)
    (here / "scan_out" / "ihs_long_notify_state.json").write_text(
        '{"pushed": {"ihs-long|binance|USELESSUSDT|15m|2026-12-15 20:00|可入场": {}}}', encoding="utf-8")
    (here / "notify_runtime" / "neckline_retest_followup_state.json").write_text(
        '{"emitted": {"retest-fail|abc": {"event_id": "evt-1"}}}', encoding="utf-8")
    (here / "notify_runtime" / "neckline_retest_cutover.json").write_text(
        '{"cutover_start_shanghai": "2026-12-15T21:00:00+08:00"}', encoding="utf-8")
    (here / "notify_runtime" / "delivery.sqlite").write_bytes(b"not-a-ledger")
    (here / "notify_runtime" / "neckline_retest_candidates").mkdir()
    (here / "notify_runtime" / "neckline_retest_candidates" / "last_report.json").write_text("{}", encoding="utf-8")
    gha_runner.save_state()
    persisted = {rel for _runtime, rel in gha_runner.DEDUP_FILES}
    assert persisted == {
        "dedup/ihs_long_notify_state.json",
        "dedup/neckline_retest_followup_state.json",
        "dedup/neckline_retest_cutover.json",
    }
    for rel in persisted:
        committed = f"state/{rel}"
        assert _COMMIT_ALLOW.match(committed)
        assert _COMMIT_REFUSE.search(committed) is None
        assert (state / rel).is_file()
    assert not (state / "notify_runtime").exists()
    assert not list(state.rglob("*.sqlite"))
    assert not list(state.rglob("delivery.sqlite"))
    # STATE_FILES stays the journal/pushed set. The box sync must not pull these ledgers.
    assert not any(rel in gha_runner.STATE_FILES for _runtime, rel in gha_runner.DEDUP_FILES)
    assert not any("ihs_long" in rel or "neckline" in rel for rel in gha_runner.STATE_FILES)
    import shutil
    shutil.rmtree(here)
    gha_runner.restore_state()
    ihs = json.loads((here / "scan_out" / "ihs_long_notify_state.json").read_text(encoding="utf-8"))
    assert "ihs-long|binance|USELESSUSDT|15m|2026-12-15 20:00|可入场" in ihs["pushed"]
    neck = json.loads((here / "notify_runtime" / "neckline_retest_followup_state.json").read_text(encoding="utf-8"))
    assert "retest-fail|abc" in neck["emitted"]
    cut = json.loads((here / "notify_runtime" / "neckline_retest_cutover.json").read_text(encoding="utf-8"))
    assert cut["cutover_start_shanghai"].startswith("2026-12-15")
    assert not (here / "notify_runtime" / "delivery.sqlite").exists()


def test_save_dedup_does_not_erase_history_when_runtime_file_is_missing(tmp_path, monkeypatch):
    here, state = tmp_path / "backtest", tmp_path / "state"
    monkeypatch.setattr(gha_runner, "HERE", here)
    monkeypatch.setattr(gha_runner, "STATE", state)
    kept = state / "dedup" / "ihs_long_notify_state.json"
    kept.parent.mkdir(parents=True)
    kept.write_text('{"pushed": {"keep": {}}}', encoding="utf-8")
    gha_runner.save_dedup()
    assert json.loads(kept.read_text(encoding="utf-8"))["pushed"] == {"keep": {}}
