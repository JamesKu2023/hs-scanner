"""T-84: 通知附图 chart_spec 链路 + AKE 1H 倒头肩横纵淘汰审计回归。离线，只用 fixtures。"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

import chart_payload_spec as CPS
import render_from_payload as RFP  # noqa: E402
import stage_tracking_followup as STF  # noqa: E402  (先于会把 /workspace/trading/backtest 插到 sys.path 前面的模块导入)

FIX = Path(__file__).resolve().parent / "fixtures" / "ake_usdt_swap_1h_20261219.csv"
AKE_SID = "ihs-long|okx|AKE-USDT-SWAP|1h|2026-12-18 22:00|可入场"


def _ake_frame():
    df = pd.read_csv(FIX)
    sh = pd.to_datetime(df["open_time"].astype("int64"), unit="ms", utc=True).dt.tz_convert("Asia/Shanghai")
    df = df[sh <= pd.Timestamp("2026-12-19 13:00", tz="Asia/Shanghai")].reset_index(drop=True)
    df["dt"] = pd.to_datetime(df["open_time"].astype("int64"), unit="ms", utc=True)
    from hs_backtest import add_indicators
    return add_indicators(df)


def _ake_row(df):
    import scan_ihs_long as SIL
    rows = [r for r in SIL.detect(df) if "可入场" in (r.get("status"), r.get("status_before_pr2"))]  # PR-2 F1: AKE rr_est≈4.25 被 RR_tp1<3.0 上限拦下属预期；本测试意图是图表/预备/淘汰口径，取拦截前状态
    assert rows, "AKE 1H IHS row not detected on fixture"
    r = dict(rows[-1])
    r.update(exchange="okx", symbol="AKE-USDT-SWAP", timeframe="1h", side="long", pattern="ihs")
    return r


def test_ake_1h_ihs_cull_metrics_match_audit():
    """倒头肩走与做空同一套 cull_decision；AKE 各项在现有阈值内（擦边通过，不是漏接）。"""
    import pattern_cull_and_score100 as PCS
    import ihs_notify_gate as IG
    df = _ake_frame()
    r = _ake_row(df)
    IG.attach_ihs_structure_gate(r, df, df_htf=None, htf_ts=None, htf_bar_delta=None, require_htf=False)
    PCS.attach_cull_and_score100(r, df, htf_fetch=False)
    m = r["sym_metrics"]
    assert r["pattern_cull"] is False
    assert (m["span_left"], m["span_head"], m["span_right"]) == (9, 8, 11)
    assert m["shoulder_avg_ratio"] == pytest.approx(0.5902, abs=1e-3)
    assert m["is_spike_head"] is True


def test_ihs_long_compact_chart_spec_front_and_small():
    df = _ake_frame()
    r = _ake_row(df)
    spec = CPS.build_compact_spec(df, r, "1h", side="long")
    assert spec["compact"] and spec["side"] == "long" and spec["pattern"] == "ihs"
    assert set(spec["idx_ms"]) >= {"L", "H", "R", "lt", "rt", "break_i"}
    assert len(json.dumps(spec, ensure_ascii=False).encode()) <= CPS.MAX_SPEC_BYTES
    sig = {"signal_id": AKE_SID, "symbol": "AKE-USDT-SWAP"}
    CPS.attach_front(sig, spec)
    assert next(iter(sig)) == "chart_spec"


def test_render_from_payload_draws_ihs_long(tmp_path, monkeypatch):
    df = _ake_frame()
    r = _ake_row(df)
    spec = CPS.build_compact_spec(df, r, "1h", side="long")
    monkeypatch.setattr(RFP, "fetch_frame", lambda sig, sp: df.copy())
    sig = {"signal_id": AKE_SID, "exchange": "okx", "symbol": "AKE-USDT-SWAP",
           "timeframe": "1h", "side": "long", "pattern": "ihs", "chart_spec": spec}
    out = RFP.render_one(sig, tmp_path)
    assert out.exists() and out.stat().st_size > 10_000


def test_stage_candidate_gets_chart_spec_from_ticket():
    root = Path(__file__).resolve().parents[2]
    st = json.loads((root / "state" / "stage_tracking" / "stage_tracking_followup_state.json").read_text())
    tk = next(t for t in st["delivered_tickets"].values() if t.get("signal_id") == AKE_SID)
    cand = {"kind": "stage_three_close_left", "signals": [{"signal_id": "stage|" + AKE_SID}]}
    STF.attach_stage_chart_spec(tk, [cand])
    assert next(iter(cand)) == "chart_spec"
    s0 = cand["signals"][0]
    assert next(iter(s0)) == "chart_spec"
    idx = s0["chart_spec"]["idx_ms"]
    assert idx["H"] == 1797602400000 and idx["L"] == 1797573600000 and idx["R"] == 1797649200000
    assert s0["chart_spec"]["side"] == "long"


def test_repo_state_rebuild_for_truncated_webhook():
    sigs = RFP.specs_from_repo_state(AKE_SID)
    assert sigs and sigs[0]["chart_spec"]["idx_ms"]["H"] == 1797602400000


def test_touch_spec_from_watchlist_entry():
    entry = {"L_ms": 1797573600000, "H_ms": 1797602400000, "R_ms": 1797649200000,
             "lt_ms": 1797588000000, "rt_ms": 1797616800000, "p0_ms": 1797555600000,
             "y1": 0.0006063, "y2": 0.0005876, "side": "long"}
    ev = {"exchange": "okx", "symbol": "AKE-USDT-SWAP", "side": "long", "timeframe": "1h",
          "touch_bar_shanghai": "2026-12-19 13:00"}
    spec = CPS.spec_from_touch(ev, entry)
    assert spec and spec["side"] == "long" and spec["idx_ms"]["break_i"] == 1797656400000
