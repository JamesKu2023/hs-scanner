"""T-99: 五浪未完成 / 五浪计数降为纯标注放行（2026-12-21 三栋拍板）。

覆盖 OKX ENA-USDT-SWAP 18:30 类场景：微小价差或右肩摆动尚未确认，使五浪计数
记为「五浪未完成」，但头肩形态、有效破颈、夹角、盈亏比、基础趋势均合规。
15m / 1H / 4H × 头肩顶做空 / 倒头肩做多均不得再被五浪未完成拦截；
五浪字段与通知文案仍须完整标注。夹角、无效破颈、RR、趋势、形态淘汰、
LINK 畸形等既有红线保持拦截。
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

BT = Path(__file__).resolve().parents[1]
ROOT = BT.parent
for _p in (str(BT), str(ROOT / "research"), str(ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import five_wave_notify_gate as FWG  # noqa: E402
import ihs_long_notify_path as ILN  # noqa: E402
import ihs_notify_gate as IG  # noqa: E402
import neck_slope_priority as NSP  # noqa: E402
import notify_compose as NC  # noqa: E402
import notify_wave_score_text as NWT  # noqa: E402
import pattern_cull_and_score100 as PCS  # noqa: E402
import pattern_quality as PQ  # noqa: E402
import scan_15m as SC  # noqa: E402
import scan_htf as HT  # noqa: E402
import symmetry_select_and_score100 as S100  # noqa: E402

TFS = ("15m", "1h", "4h")
ENA = "ENA-USDT-SWAP"
FLIP = 220.0


def _ena_short_frame_and_row(tf: str):
    """Valid HS short whose five-wave count is 五浪未完成 at the break bar.

    Right-shoulder swing high is not yet confirmed (SW_RIGHT=2) when the neck
    closes broken one bar later — the ENA 18:30 counting miss.
    """
    n = 90
    high = np.full(n, 101.4)
    low = np.full(n, 100.6)
    path = {
        18: (100.8, 100.0), 19: (100.4, 99.6), 20: (100.0, 99.2), 21: (99.8, 99.0),
        22: (99.6, 98.8),
        23: (100.8, 99.8), 24: (102.0, 101.0), 25: (103.2, 102.2), 26: (104.2, 103.2),
        27: (105.4, 104.4),
        28: (104.6, 103.6), 29: (103.8, 102.8), 30: (103.2, 102.4),
        31: (103.0, 102.6),
        32: (104.2, 103.2), 33: (105.6, 104.6), 34: (107.2, 106.2), 35: (108.6, 107.6),
        36: (110.2, 109.2),
        37: (109.2, 108.2), 38: (107.8, 106.8), 39: (106.4, 105.4), 40: (105.0, 104.0),
        41: (103.8, 102.8), 42: (103.2, 102.6),
        43: (104.4, 103.4), 44: (105.6, 104.6), 45: (106.6, 105.6),
        46: (107.05, 106.05),
        47: (106.90, 105.90),
    }
    for i, (h, l) in path.items():
        high[i] = h
        low[i] = l
    close = (high + low) / 2.0
    open_ = close.copy()
    t = 47
    open_[t] = 102.4
    close[t] = 100.9
    high[t] = 102.45
    low[t] = 100.7
    atr = np.full(n, 0.55)
    df = pd.DataFrame(dict(
        open=open_, high=high, low=low, close=close, atr=atr,
        volume=np.full(n, 1000.0),
    ))
    row = dict(
        L=27, H=36, R=46, lt=31, rt=42, y1=102.6, y2=102.6,
        v6_ls_start=22, break_i=t, _ev_t=t,
        head_high=110.2, status="可入场",
        symbol=ENA, exchange="okx", timeframe=tf,
        rr=1.7, official_entry=102.6, stop=107.325, target_1h=95.0,
        note=f"okx {ENA} {tf} 头肩顶做空 2026-12-21 18:30 收盘破颈",
        htf_short_support=dict(evaluated=True, supports_short=True, reason="fixture downtrend"),
    )
    return df, row


def _ena_long_frame_and_row(tf: str):
    df_s, row_s = _ena_short_frame_and_row(tf)
    df = df_s.copy()
    df["high"] = FLIP - df_s["low"]
    df["low"] = FLIP - df_s["high"]
    df["open"] = FLIP - df_s["open"]
    df["close"] = FLIP - df_s["close"]
    row = dict(
        L=row_s["L"], H=row_s["H"], R=row_s["R"], lt=row_s["lt"], rt=row_s["rt"],
        y1=FLIP - row_s["y1"], y2=FLIP - row_s["y2"],
        v6_ls_start=22, p0=22, break_i=row_s["break_i"], t=row_s["break_i"],
        head_low=FLIP - row_s["head_high"],
        ls_low=FLIP - 105.4, rs_low=FLIP - 107.05,
        status="可入场", symbol=ENA, exchange="okx", timeframe=tf,
        rr_est=1.7, watch_rr_ok=True, rr=1.7,
        entry=FLIP - 102.6, stop=FLIP - 107.05 - 0.275, target_1h=FLIP - 95.0,
        htf_long_support=dict(evaluated=True, supports_long=True, reason="fixture uptrend"),
    )
    return df, row


def _attach_short(row, df):
    NSP.attach_scoreboard(row, df, require_htf=False)
    return row


def _attach_long(row, df):
    IG.attach_ihs_structure_gate(row, df, require_htf=False)
    return row


@pytest.mark.parametrize("tf", TFS)
def test_ena_1830_short_incomplete_five_wave_annotates_and_passes(tf):
    df, row = _ena_short_frame_and_row(tf)
    _attach_short(row, df)
    gate = row["notify_structure_gate"]
    assert gate["wave_case"] == FWG.CASE_INCOMPLETE
    assert gate["waves"]["w5"] is None
    assert gate["passes"] is True
    assert gate["blocks"] == []
    assert any("五浪未完成" in n for n in (gate.get("wave_notes") or []))
    assert "五浪未完成：不得放行" not in (gate.get("blocks") or [])
    assert NSP.may_enter_neck_break_notify_review(row) is True
    line = NWT.wave_line(row)
    assert "五浪未完成" in line
    body = NC.compose_short_body(row)
    assert "五浪未完成" in body
    assert "未回踩不追空" in body
    kept = NSP.filter_neck_break_notify_rows([row])
    assert kept and kept[0]["symbol"] == ENA


@pytest.mark.parametrize("tf", TFS)
def test_ena_1830_long_incomplete_five_wave_annotates_and_passes(tf):
    df, row = _ena_long_frame_and_row(tf)
    _attach_long(row, df)
    gate = row["notify_structure_gate"]
    assert gate["wave_case"] == FWG.CASE_INCOMPLETE
    assert gate["passes"] is True
    assert gate["blocks"] == []
    assert any("五浪未完成" in n for n in (gate.get("wave_notes") or []))
    assert IG.may_enter_ihs_neck_break_notify_review(row) is True
    assert "五浪未完成" in NWT.wave_line(row)
    sig = ILN.ihs_row_to_signal(row, df, exchange="okx", symbol=ENA, timeframe=tf)
    assert sig["wave_case"] == "五浪未完成"
    assert "五浪 五浪未完成" in sig["notify_line"]
    assert "未回踩不追多" in sig["notify_line"]
    assert ILN.eligible_ihs_rows([row])


def test_scan_entries_still_route_through_notify_review():
    src_15 = Path(SC.__file__).read_text(encoding="utf-8")
    src_ht = Path(HT.__file__).read_text(encoding="utf-8")
    src_ihs = Path(ILN.__file__).read_text(encoding="utf-8")
    assert "may_enter_neck_break_notify_review" in src_15
    assert "may_enter_neck_break_notify_review" in src_ht
    assert "may_enter_ihs_neck_break_notify_review" in src_ihs
    for src in (
        Path(FWG.__file__).read_text(encoding="utf-8"),
        Path(IG.__file__).read_text(encoding="utf-8"),
    ):
        assert "五浪未完成：不得放行" not in src
        assert "五浪未判定：不得放行" not in src


@pytest.mark.parametrize("tf", TFS)
def test_other_redlines_still_block_short(tf):
    df, row = _ena_short_frame_and_row(tf)

    bad_angle = dict(row)
    bad_angle["y2"] = 108.8  # steep neck, angle out of [-6, +9]
    _attach_short(bad_angle, df)
    assert bad_angle["notify_structure_gate"]["angle_passes"] is False
    assert NSP.may_enter_neck_break_notify_review(bad_angle) is False

    no_break = dict(row)
    no_break.pop("break_i", None)
    no_break.pop("_ev_t", None)
    _attach_short(no_break, df)
    assert no_break["notify_structure_gate"]["missing_break_bar"] is True
    assert NSP.may_enter_neck_break_notify_review(no_break) is False

    bad_trend = dict(row)
    bad_trend["htf_short_support"] = dict(
        evaluated=True, supports_short=False, reason="高周期仍看多：高低点抬升且未跌破抬升低点",
    )
    _attach_short(bad_trend, df)
    assert NSP.may_enter_neck_break_notify_review(bad_trend) is False

    missing_htf = dict(row)
    missing_htf.pop("htf_short_support", None)
    FWG.attach(missing_htf, df, require_htf=True)
    assert NSP.may_enter_neck_break_notify_review(missing_htf) is False


@pytest.mark.parametrize("tf", TFS)
def test_other_redlines_still_block_long(tf):
    df, row = _ena_long_frame_and_row(tf)

    bad_angle = dict(row)
    bad_angle["y2"] = FLIP - 108.8
    _attach_long(bad_angle, df)
    assert bad_angle["notify_structure_gate"]["angle_passes"] is False
    assert IG.may_enter_ihs_neck_break_notify_review(bad_angle) is False

    no_break = dict(row)
    no_break.pop("break_i", None)
    no_break.pop("t", None)
    _attach_long(no_break, df)
    assert no_break["notify_structure_gate"]["missing_break_bar"] is True
    assert IG.may_enter_ihs_neck_break_notify_review(no_break) is False

    low_rr = dict(row)
    _attach_long(low_rr, df)
    low_rr["rr_est"] = 0.9
    low_rr["watch_rr_ok"] = True
    assert IG.may_enter_ihs_neck_break_notify_review(low_rr) is False

    bad_trend = dict(row)
    bad_trend["htf_long_support"] = dict(
        evaluated=True, supports_long=False, reason="高周期结构不支持做多",
    )
    _attach_long(bad_trend, df)
    assert IG.may_enter_ihs_neck_break_notify_review(bad_trend) is False


def test_pattern_cull_and_link_malformed_still_reject():
    n = 90
    lt, rt = 42, 66
    y1, y2 = 100.42, 99.85
    high = np.full(n, 99.40)
    low = np.full(n, 98.90)
    close = np.full(n, 99.10)
    open_ = np.full(n, 99.10)
    for i in range(0, 11):
        nk = S100.neck_at(lt, y1, rt, y2, i)
        high[i] = nk + 0.10
        low[i] = nk - 0.10
        close[i] = nk
    for i in range(11, lt):
        nk = S100.neck_at(lt, y1, rt, y2, i)
        high[i] = min(high[i], nk - 0.15)
        low[i] = high[i] - 0.30
        close[i] = (high[i] + low[i]) / 2.0
    L, H, R, brk = 36, 57, 67, 73
    low[L] = 98.50
    high[L] = 99.20
    high[lt] = y1
    low[H] = 97.47
    high[H] = 98.50
    high[rt] = y2
    low[R] = 98.86
    high[R] = 99.40
    high[brk] = 100.92
    close[brk] = 100.69
    df = pd.DataFrame(dict(open=open_, high=high, low=low, close=close, volume=np.full(n, 1000.0)))
    cand = S100.build_ls_candidate(
        df["high"].to_numpy(), df["low"].to_numpy(), L, H, R, side="long",
        close=df["close"].to_numpy(), open_=df["open"].to_numpy(), break_i=brk,
    )
    dec = S100.cull_decision(cand, side="long")
    assert dec["cull"] is True
    row = dict(L=L, H=H, R=R, lt=lt, rt=rt, y1=y1, y2=y2, break_i=brk,
               side="long", pattern="ihs", status="可入场")
    PCS.attach_cull_and_score100(row, df, htf_fetch=False)
    assert row.get("notify_blocked_by_cull") is True

    link_like = dict(L=10, H=14, R=18, lt=10, rt=16, p0=10, v6_ls_start=10,
                     v6_spans={"ls": 1, "head": 6, "rs": 2})
    reasons = PQ.hard_structure_errors(link_like)
    assert reasons, reasons
    assert any("独立" in r or "同根" in r or "跨度不足" in r for r in reasons)

    fix_dir = Path(__file__).resolve().parent / "fixtures"
    from hs_backtest import add_indicators, to_shanghai
    d15 = pd.read_csv(fix_dir / "linkusdt_15m_20261114.csv")
    d1 = pd.read_csv(fix_dir / "linkusdt_1h_20261114.csv")
    d15["dt"] = pd.to_datetime(d15["open_time"], unit="ms", utc=True)
    d1["dt"] = pd.to_datetime(d1["open_time"], unit="ms", utc=True)
    d15 = add_indicators(d15)
    d1 = add_indicators(d1)
    import scan_v6 as S6
    H_link = [i for i in range(len(d15)) if to_shanghai(d15["dt"].iloc[i]) == "2026-11-13 21:30"][0]
    evs = [e for e in S6.detect_15m("LINKUSDT", d15, d1) if e.get("H") == H_link]
    assert evs == []
    now = d15["dt"].iloc[-1] + pd.Timedelta(minutes=15)
    assert SC.live_v6("LINKUSDT", d15, d1, now) == []


@pytest.mark.parametrize("tf", TFS)
def test_short_jia_rewrite_failure_annotates_and_keeps_original_pass(tf, monkeypatch):
    """情形甲改写失败只写标注，原合格头肩仍放行，不得写入阻断 block 或 passes=False。"""
    df, row = _ena_short_frame_and_row(tf)
    original = {k: row[k] for k in ("L", "H", "R", "lt", "rt", "status")}

    def fake_eval(r, d):
        return dict(
            evaluated=True, passes=True, blocks=[], wave_blocks=[], row_blocks=[],
            rewrite_to_jia=True, notify_structure="jia",
            jia_structure=dict(L=1, H=2, R=3, lt=1, rt=2, break_i=3),
            wave_notes=[], wave_case=FWG.CASE_JIA, angle_passes=True,
        )

    monkeypatch.setattr(FWG, "evaluate_row", fake_eval)
    monkeypatch.setattr(
        FWG, "rewrite_row_to_jia",
        lambda *a, **k: dict(
            applied=False,
            live_blocks=["第三浪套交易数值无法计算（入场棒缺失或止损不高于入场）"],
        ),
    )
    FWG.attach(row, df)
    gate = row["notify_structure_gate"]
    assert gate["jia_rewrite_failed"] is True
    assert gate["rewrite_to_jia"] is False
    assert gate["notify_structure"] == "row"
    assert gate["passes"] is True
    assert gate["blocks"] == []
    assert "第三浪套改写未执行" not in (gate.get("blocks") or [])
    assert any("仅标注，不扣发" in n for n in (gate.get("wave_notes") or []))
    assert any("入场棒缺失" in n for n in (gate.get("wave_notes") or []))
    assert {k: row[k] for k in original} == original
    assert FWG.structure_gate_passes(row) is True
    assert NSP.may_enter_neck_break_notify_review(row) is True


def test_ihs_signal_id_excludes_dynamic_status():
    df, row = _ena_long_frame_and_row("15m")
    a = ILN.ihs_row_to_signal(dict(row, status="可入场"), df, exchange="okx", symbol=ENA, timeframe="15m")
    b = ILN.ihs_row_to_signal(dict(row, status="已破位·等回踩"), df, exchange="okx", symbol=ENA, timeframe="15m")
    assert a["signal_id"] == b["signal_id"]
    assert a["signal_id"].startswith("ihs-long|okx|ENA-USDT-SWAP|15m|")
    assert "可入场" not in a["signal_id"]
    assert "已破位" not in b["signal_id"]
    assert a["status"] == "可入场" and b["status"] == "已破位·等回踩"


def test_rr_min_and_angle_bands_untouched():
    import same_hr_ls as SHLS
    import ihs_same_hr_ls as IHLS
    assert float(SHLS.RR_MIN) == 1.0 and float(IHLS.RR_MIN) == 1.0
    assert tuple(float(v) for v in NSP.NECK_STANDARD_ANGLE_BAND) == (-6.0, 9.0)
    assert tuple(float(v) for v in IG.NECK_STANDARD_ANGLE_BAND) == (-9.0, 6.0)
    assert float(SHLS.STOP_ATR) == 0.5 and float(IHLS.STOP_ATR) == 0.5
    src_ht = Path(HT.__file__).read_text(encoding="utf-8")
    src_15 = Path(SC.__file__).read_text(encoding="utf-8")
    assert "RR_MIN" in src_ht and "< RR_MIN" in src_ht
    assert "RR_MIN" in src_15
