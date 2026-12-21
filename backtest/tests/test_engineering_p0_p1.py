"""Regression coverage for the P0/P1 engineering fixes."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
import requests

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import notify_delivery as ND  # noqa: E402
import paper_journal as PJ  # noqa: E402
import scan_health as SH  # noqa: E402
import scan_runner as SR  # noqa: E402
import stage_tracking_followup as STF  # noqa: E402
import candidate_live_verify as CLV  # noqa: E402


def test_physical_sid_ignores_dynamic_status():
    a = {
        "exchange": "binance", "symbol": "ENAUSDT", "timeframe": "15m", "tier": "v6",
        "side": "short", "H_time": "2026-12-21 13:45", "status": "可入场",
        "signal_id": "binance|ENAUSDT|v6-15m|2026-12-21 13:45|可入场",
    }
    b = dict(a, status="已破位·等回踩",
             signal_id="binance|ENAUSDT|v6-15m|2026-12-21 13:45|已破位·等回踩")
    assert ND.sid(a) == ND.sid(b)
    assert ND.eid(a) == ND.eid(b)
    assert "可入场" not in ND.sid(a)
    assert "已破位" not in ND.sid(b)


def test_stage_dedup_key_uses_physical_pattern_not_status():
    cand_a = {
        "kind": "stage_first_entry_hint",
        "bar_open_ms": 1000,
        "signals": [{
            "exchange": "binance", "symbol": "ENAUSDT", "tf": "15m", "side": "short",
            "H_time": "2026-12-21 13:45", "tb": 11, "rs_t": 10,
            "source_event_id": "evt-aaa",
            "signal_id": "binance|ENAUSDT|15m|2026-12-21 13:45|可入场",
        }],
    }
    cand_b = json.loads(json.dumps(cand_a))
    cand_b["signals"][0]["source_event_id"] = "evt-bbb"
    cand_b["signals"][0]["signal_id"] = "binance|ENAUSDT|15m|2026-12-21 13:45|已破位·等回踩"
    assert STF.stage_dedup_key(cand_a) == STF.stage_dedup_key(cand_b)


def test_runtime_merge_collapses_twin_tickets_and_keeps_history():
    state = {
        "emitted": {
            "k-old": {"source_event_id": "evt-old", "push": True, "at": "t1"},
            "k-new": {"source_event_id": "evt-new", "push": True, "at": "t2"},
        },
        "tickets": {
            "evt-old": {"first_entry_hinted": True},
            "evt-new": {"valid_break_confirmed": True},
        },
        "delivered_tickets": {
            "evt-old": {
                "event_id": "evt-old",
                "signal_id": "binance|ENAUSDT|v6-15m|2026-12-21 13:45|可入场",
                "exchange": "binance", "symbol": "ENAUSDT", "tf": "15m", "side": "short",
                "tb": 1797846300000, "rs_t": 1797844500000, "delivered_ms": 100,
            },
            "evt-new": {
                "event_id": "evt-new",
                "signal_id": "binance|ENAUSDT|v6-15m|2026-12-21 13:45|已破位·等回踩",
                "exchange": "binance", "symbol": "ENAUSDT", "tf": "15m", "side": "short",
                "tb": 1797846300000, "rs_t": 1797844500000, "delivered_ms": 200,
            },
        },
        "sent_dedup_keys": {
            "evt-old|stage_first_entry_hint|1": {"at": "t1"},
            "evt-new|stage_first_entry_hint|1": {"at": "t2"},
        },
    }
    merged = STF.merge_twin_tickets_in_state(state)
    assert len(merged["delivered_tickets"]) == 1
    survivor = next(iter(merged["delivered_tickets"].values()))
    assert survivor["event_id"] == "evt-old"
    assert "evt-new" in (survivor.get("alias_event_ids") or [])
    rec = merged["tickets"]["evt-old"]
    assert rec.get("first_entry_hinted") is True
    assert rec.get("valid_break_confirmed") is True
    assert merged["emitted"]["k-new"]["source_event_id"] == "evt-old"
    assert "evt-old|stage_first_entry_hint|1" in merged["sent_dedup_keys"]


def test_load_current_main_state_dedups_ena_twins_in_memory():
    path = ROOT / "state" / "stage_tracking" / "stage_tracking_followup_state.json"
    raw = json.loads(path.read_text(encoding="utf-8"))
    before = [
        tk for tk in (raw.get("delivered_tickets") or {}).values()
        if isinstance(tk, dict) and tk.get("symbol") == "ENAUSDT"
        and "2026-12-21 13:45" in str(tk.get("signal_id") or "")
    ]
    merged = STF.merge_twin_tickets_in_state(json.loads(json.dumps(raw)))
    after = [
        tk for tk in (merged.get("delivered_tickets") or {}).values()
        if isinstance(tk, dict) and tk.get("symbol") == "ENAUSDT"
        and (
            "2026-12-21 13:45" in str(tk.get("signal_id") or "")
            or int(tk.get("tb") or 0) == 1797846300000
        )
    ]
    if len(before) >= 2:
        assert len(after) == 1
    else:
        assert len(after) <= max(1, len(before))


def test_health_fails_on_zero_scan_single_exchange_and_core_errors():
    zero = SH.evaluate(
        scan_seconds=10, htf_tfs=[],
        fetch_stats={"failed": 0, "scanned": 0, "coverage": {}},
        extra={"need_15m": True, "scanned_tfs": ["15m"]},
    )
    assert zero["ok"] is False
    assert any("scanned=0" in r for r in zero["reasons"])

    skipped = SH.evaluate(
        scan_seconds=1, htf_tfs=[],
        fetch_stats={"failed": 0, "scanned": 0, "coverage": {}},
        extra={"need_15m": False, "skipped_close_gate": True, "scanned_tfs": []},
    )
    assert skipped["ok"] is True

    bn0 = SH.evaluate(
        scan_seconds=10, htf_tfs=[],
        fetch_stats={
            "failed": 0, "scanned": 10,
            "coverage": {"15m": {"binance_scanned": 0, "okx_scanned": 10, "okx_ok": True}},
        },
        extra={"need_15m": True, "scanned_tfs": ["15m"]},
    )
    assert bn0["ok"] is False
    assert any("binance_scanned=0" in r for r in bn0["reasons"])

    core = SH.evaluate(
        scan_seconds=10, htf_tfs=[],
        fetch_stats={"failed": 0, "scanned": 10},
        extra={"core_errors": ["ihs_long:RuntimeError:boom"], "stage_followup_errors": [{"error": "x"}]},
    )
    assert core["ok"] is False
    assert any("ihs_long" in r for r in core["reasons"])
    assert any("stage_followup" in r for r in core["reasons"])


def test_paper_journal_missing_fields_has_no_nameerror():
    sim = PJ._simulate_trade({"symbol": "BTCUSDT"}, pd.DataFrame())
    assert sim["status"] == "missed_invalid"
    assert "缺少官方入场" in (sim.get("note") or "")


def test_calc_binance_ticker_uses_www_futures_not_spot(monkeypatch):
    from position_calc import calc as CALC

    seen = []

    def fake_http(url, timeout=None):
        seen.append(url)
        if "data-api.binance.vision" in url or "/api/v3/" in url:
            raise AssertionError(f"spot ticker must not be used: {url}")
        if "fapi.binance.com" in url:
            raise CALC.CalcError("UPSTREAM", "HTTP 451")
        if "www.binance.com/fapi/v1/ticker/price" in url:
            return {"price": "123.45"}
        raise CALC.CalcError("UPSTREAM", url)

    monkeypatch.setattr(CALC, "http_json", fake_http)
    px, src = CALC._binance_futures_ticker_price("BTCUSDT")
    assert str(px) == "123.45"
    assert "www.binance.com/fapi" in src
    assert not any("binance.vision" in u for u in seen)


def test_ihs_live_verify_redraw_failure_does_not_mark_verified(monkeypatch):
    idx = pd.date_range("2026-12-01", periods=130, freq="15min", tz="UTC")
    df = pd.DataFrame({
        "open_time": (idx.asi8 // 10**6), "open": 1.0, "high": 1.1, "low": 0.9,
        "close": 1.0, "volume": 10.0, "dt": idx, "atr": 0.01,
    })
    monkeypatch.setattr(CLV, "live_frames", lambda *a, **k: (df, df))
    import scan_ihs_long as SIL
    import ihs_long_notify_path as IHS
    import render_ihs_long_chart as RIC
    monkeypatch.setattr(IHS, "_ensure_closed_bars", lambda df, bar: df)
    monkeypatch.setattr(SIL, "detect", lambda df, max_age_bars=None: [{"t": 10, "kind": "entry"}])
    monkeypatch.setattr(IHS, "ihs_row_to_signal", lambda *a, **k: {
        "H_time": "2026-12-01 01:00", "status": "可入场", "symbol": "ETHUSDT",
        "side": "long", "pattern": "ihs", "y1": 1.0, "y2": 1.0,
        "L": 1, "H": 2, "R": 3, "lt": 1, "rt": 3, "t": 10,
    })
    monkeypatch.setattr(RIC, "plot_ihs_long", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("draw fail")))
    kept = CLV.verify_ihs_candidates([{
        "exchange": "binance", "symbol": "ETHUSDT", "timeframe": "15m",
        "H_time": "2026-12-01 01:00", "status": "可入场",
    }], log=lambda *_: None)
    assert kept == []


def test_short_live_verify_chart_spec_failure_logs_and_drops(monkeypatch):
    idx = pd.date_range("2026-12-01", periods=130, freq="15min", tz="UTC")
    df = pd.DataFrame({
        "open_time": (idx.asi8 // 10**6), "open": 1.0, "high": 1.1, "low": 0.9,
        "close": 1.0, "volume": 10.0, "dt": idx, "atr": 0.01,
    })
    monkeypatch.setattr(CLV, "live_frames", lambda *a, **k: (df, df))
    import scan_15m as SC
    monkeypatch.setattr(SC, "scan_symbol", lambda *a, **k: ([{
        "H_time": "2026-12-01 00:00", "status": "可入场", "symbol": "BTCUSDT",
        "L": 1, "H": 2, "R": 3, "lt": 1, "rt": 3, "y1": 1.0, "y2": 1.0,
    }], df))
    monkeypatch.setattr(SC, "plot_setup", lambda *a, **k: None)
    monkeypatch.setattr(SC, "chart_spec", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("spec fail")))
    logs = []
    kept = CLV.verify_short_candidates([{
        "exchange": "binance", "symbol": "BTCUSDT", "timeframe": "15m",
        "H_time": "2026-12-01 00:00", "status": "可入场",
    }], log=logs.append)
    assert kept == []
    blob = "\n".join(str(x) for x in logs)
    assert "chart_spec failed" in blob
    assert "spec fail" in blob


def test_webhook_retries_429_and_5xx(monkeypatch):
    monkeypatch.setattr(SR, "push_disabled", lambda: False)
    monkeypatch.setattr(SR, "webhook_key_or_none", lambda: "k")
    monkeypatch.setattr(SR, "WEBHOOK_URL", "https://example.invalid/hook")
    monkeypatch.setattr(SR, "load_webhook_url", lambda: "https://example.invalid/hook")
    monkeypatch.setattr(SR, "remembered_auth_style", lambda: "bearer")
    monkeypatch.setattr(SR, "remember_auth_style", lambda *_: None)
    sleeps = []
    monkeypatch.setattr(SR, "_WEBHOOK_SLEEP", lambda s: sleeps.append(s), raising=False)
    calls = {"n": 0}

    class Resp:
        def __init__(self, code):
            self.status_code = code
            self.text = "x"

    def fake_post(*a, **k):
        calls["n"] += 1
        if calls["n"] < 3:
            return Resp(429 if calls["n"] == 1 else 503)
        return Resp(200)

    monkeypatch.setattr(SR.requests, "post", fake_post)
    monkeypatch.setattr(SR, "decorate_payload", lambda p: p)
    status, style, excerpt = SR._post_webhook_http({"kind": "t", "signals": []})
    assert status == 200
    assert calls["n"] == 3
    assert sleeps == [1.0, 2.0]


def test_webhook_retries_network_error(monkeypatch):
    monkeypatch.setattr(SR, "push_disabled", lambda: False)
    monkeypatch.setattr(SR, "webhook_key_or_none", lambda: "k")
    monkeypatch.setattr(SR, "WEBHOOK_URL", "https://example.invalid/hook")
    monkeypatch.setattr(SR, "remembered_auth_style", lambda: "bearer")
    monkeypatch.setattr(SR, "remember_auth_style", lambda *_: None)
    monkeypatch.setattr(SR, "decorate_payload", lambda p: p)
    sleeps = []
    monkeypatch.setattr(SR, "_WEBHOOK_SLEEP", lambda s: sleeps.append(s), raising=False)
    calls = {"n": 0}

    class Resp:
        status_code = 200
        text = "ok"

    def fake_post(*a, **k):
        calls["n"] += 1
        if calls["n"] == 1:
            raise requests.ConnectionError("boom")
        return Resp()

    monkeypatch.setattr(SR.requests, "post", fake_post)
    status, _, _ = SR._post_webhook_http({"kind": "t", "signals": []})
    assert status == 200
    assert sleeps == [1.0]


def test_scan_yml_is_manual_readonly_and_chain_stage_watch_off():
    scan = (ROOT / ".github/workflows/scan.yml").read_text(encoding="utf-8")
    assert 'HS_PUSH_DISABLED: "1"' in scan
    assert "schedule:" not in scan
    assert "Commit state" not in scan
    assert "Save incremental kline cache" not in scan
    chain = (ROOT / ".github/workflows/scan_chain.yml").read_text(encoding="utf-8")
    assert 'HS_CHAIN_STAGE_WATCH: "0"' in chain
    assert "Lightweight stage watch after scan" not in chain
    fast = (ROOT / ".github/workflows/stage-watch-fast.yml").read_text(encoding="utf-8")
    assert "gha_stage_watch.py" in fast


def test_ensure_core_pool_does_not_call_spot_fallback(monkeypatch, tmp_path):
    pool = tmp_path / "core_pool.json"
    pool.write_text(json.dumps({
        "asof_utc": "2020-01-01T00:00:00Z",
        "rules": {"source": "fapi"},
        "symbols": [{"symbol": "BTCUSDT"}],
    }), encoding="utf-8")
    monkeypatch.setattr(SR, "POOL_PATH", pool)
    monkeypatch.setattr(SR, "POOL_MAX_AGE_SEC", 1)
    monkeypatch.setattr(SR.subprocess, "run", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("fapi down")))
    import binance_data as BD
    assert not hasattr(BD, "build_pool_from_spot")
    assert not hasattr(BD, "_spot")
    SR._CORE_POOL_READY = False
    SR.ensure_core_pool()
