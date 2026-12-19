"""T-71: 大小级别协同有效破极值 3 条硬标准 + 分支 B 二次破颈放量确认（做空/做多严格镜像）。

覆盖：
1. 盘中影线刺破新高/新低但实体未站稳 -> 拦截；
2. 实体破极值但超出 < 0.1×ATR -> 拦截；
3. 反向影线 > 40%（长上影诱多 / 长下影诱空）-> 拦截；
4. 缩量突破（vol < MA20）-> 拦截；
5. 走幅 >= 0.75×H 或独立 RR < 1.0（分支 A 第 3 仓 & 分支 B 第 4 仓均测）-> 拦截；
6. 小级别（5m）满足 3 条硬标准率先触发（主周期未收盘或未触发），标明小级别且多空价格精确反镜像；
7. 分支 B 二次破颈缩量拦截 & 放量放行（多空双方向），正文含触发级别与量比。
"""
from __future__ import annotations

import sys
from pathlib import Path
from unittest import mock

import pytest

BT = Path(__file__).resolve().parents[1]
if str(BT) not in sys.path:
    sys.path.insert(0, str(BT))

import stage_tracking_followup as STF

STEP = 15 * 60 * 1000
STEP_5M = 5 * 60 * 1000
T0 = 1797500000000
P_MIRROR = 200.0


def _bar(t, o, h, l, c, v=1000.0):
    return [int(t), float(o), float(h), float(l), float(c), float(v)]


def _flip(b):
    return [b[0], P_MIRROR - b[1], P_MIRROR - b[3], P_MIRROR - b[2], P_MIRROR - b[4], b[5]]


def _x_short(*, stop=102.5, rs=102.0, tp1=90.0, extra=None):
    d = dict(
        event_id="evt-t71-s", signal_id="sig-t71-s",
        exchange="okx", symbol="KAITO-USDT-SWAP", tf="15m", step=STEP,
        side="short", pattern="hs",
        t1=T0 - 10 * STEP, y1=100.0, t2=T0 - 2 * STEP, y2=100.0,
        tb=T0, rs_t=T0 - 1 * STEP, stop=stop, entry=100.0, tp1=tp1, rs=rs,
        delivered_ms=T0,
        fib_ext={"1.0": tp1, "1.272": 100.0 - 1.272 * (100.0 - tp1), "1.618": 100.0 - 1.618 * (100.0 - tp1)},
    )
    if extra:
        d.update(extra)
    return d


def _x_long(*, stop=97.5, rs=98.0, tp1=110.0, extra=None):
    d = dict(
        event_id="evt-t71-l", signal_id="sig-t71-l",
        exchange="okx", symbol="KAITO-USDT-SWAP", tf="15m", step=STEP,
        side="long", pattern="ihs",
        t1=T0 - 10 * STEP, y1=100.0, t2=T0 - 2 * STEP, y2=100.0,
        tb=T0, rs_t=T0 - 1 * STEP, stop=stop, entry=100.0, tp1=tp1, rs=rs,
        delivered_ms=T0,
        fib_ext={"1.0": tp1, "1.272": 100.0 + 1.272 * (tp1 - 100.0), "1.618": 100.0 + 1.618 * (tp1 - 100.0)},
    )
    if extra:
        d.update(extra)
    return d


def _ok_ltf(*_a, **_kw):
    return {"ok": True, "score": 82, "reason_text": "LTF量化确认通过(82分)"}


def _base_branch_a_short():
    """Bars 0..4: 3 closes below neck=100, post_neck_low=97.5 at bar 3, pullback at bar 4.
    Mean volume of bars 0..4 = 1000.0; ATR ~ 1.2-1.4 (0.1*ATR ~ 0.13).
    """
    return [
        _bar(T0 + 0 * STEP, 100.0, 100.1, 99.0, 99.3, 1000.0),
        _bar(T0 + 1 * STEP, 99.3, 99.5, 98.8, 99.1, 1000.0),
        _bar(T0 + 2 * STEP, 99.1, 99.4, 98.5, 98.8, 1000.0),
        _bar(T0 + 3 * STEP, 98.8, 98.9, 97.5, 97.8, 1000.0),  # post_neck_low = 97.5
        _bar(T0 + 4 * STEP, 97.8, 99.5, 97.8, 99.2, 1000.0),  # pullback
    ]


def _eval_both(bars_s, *, x_s=None, x_l=None, ts_s=None, ts_l=None):
    x_s = x_s or _x_short()
    x_l = x_l or _x_long()
    ts_s = dict(ts_s if ts_s is not None else {"first_entry_hinted": True, "second_entry_hinted": True})
    ts_l = dict(ts_l if ts_l is not None else {"first_entry_hinted": True, "second_entry_hinted": True})
    with mock.patch.object(STF, "_ltf_gate_retest", side_effect=_ok_ltf), \
         mock.patch.object(STF, "format_size_block", return_value="仓位核算"):
        ts_s.setdefault("valid_break_confirmed", True)
        ts_l.setdefault("valid_break_confirmed", True)
        cs = STF.evaluate_ticket(x_s, bars_s, T0 - STEP, ts_s)
        cl = STF.evaluate_ticket(x_l, [_flip(b) for b in bars_s], T0 - STEP, ts_l)
    return cs, cl, ts_s, ts_l


# --------------------------------------------------------------------------- 1. Wick-only pierce blocked
def test_wick_only_extreme_pierce_blocked_both_sides():
    # Low=97.0 < post_low=97.5 and close=98.0 < neck=100, but close > post_low -> MUST be blocked
    bars_s = _base_branch_a_short() + [
        _bar(T0 + 5 * STEP, 99.2, 99.3, 97.0, 98.0, 1800.0),
    ]
    cs, cl, ts_s, ts_l = _eval_both(bars_s)
    assert "stage_third_entry_hint" not in [c["kind"] for c in cs if c.get("_push")]
    assert "stage_third_entry_hint" not in [c["kind"] for c in cl if c.get("_push")]


# --------------------------------------------------------------------------- 2. Close break < 0.1*ATR blocked
def test_close_break_less_than_01_atr_blocked_both_sides():
    # ATR ~ 1.1 -> 0.1*ATR ~ 0.11; close=97.45 is only 0.05 below 97.5 (< 0.1*ATR) -> MUST be blocked
    bars_s = _base_branch_a_short() + [
        _bar(T0 + 5 * STEP, 99.2, 99.3, 97.40, 97.45, 1800.0),
    ]
    cs, cl, _, _ = _eval_both(bars_s)
    assert "stage_third_entry_hint" not in [c["kind"] for c in cs if c.get("_push")]
    assert "stage_third_entry_hint" not in [c["kind"] for c in cl if c.get("_push")]


# --------------------------------------------------------------------------- 3. Reverse wick > 40% blocked
def test_reverse_wick_over_40pct_blocked_both_sides():
    # Short: high=99.2, low=95.0 (rng=4.2), close=97.0 -> lower wick=(97.0-95.0)/4.2=47.6% > 40% -> blocked
    # Long mirror: upper wick = 47.6% > 40% -> blocked
    bars_s = _base_branch_a_short() + [
        _bar(T0 + 5 * STEP, 99.0, 99.2, 95.0, 97.0, 1800.0),
    ]
    cs, cl, _, _ = _eval_both(bars_s)
    assert "stage_third_entry_hint" not in [c["kind"] for c in cs if c.get("_push")]
    assert "stage_third_entry_hint" not in [c["kind"] for c in cl if c.get("_push")]


# --------------------------------------------------------------------------- 4. Low volume (< MA20) blocked
def test_low_volume_extreme_break_blocked_both_sides():
    # Valid close & wick, but vol=800 < MA20=1000 -> MUST be blocked
    bars_s = _base_branch_a_short() + [
        _bar(T0 + 5 * STEP, 99.2, 99.3, 96.8, 97.0, 800.0),
    ]
    cs, cl, _, _ = _eval_both(bars_s)
    assert "stage_third_entry_hint" not in [c["kind"] for c in cs if c.get("_push")]
    assert "stage_third_entry_hint" not in [c["kind"] for c in cl if c.get("_push")]


# --------------------------------------------------------------------------- 5. Space guard (<0.75H & RR>=1.0) on Branch A & B
def test_space_guard_blocks_branch_a_and_branch_b_both_sides():
    # 5a. Branch A: moved >= 0.75*H (H=10, entry=100, tp1=90 -> 0.75*H at 92.5; close=92.2 -> 78% >= 75%)
    bars_a_far = _base_branch_a_short() + [
        _bar(T0 + 5 * STEP, 99.0, 99.1, 92.0, 92.2, 1800.0),
    ]
    cs, cl, ts_s, ts_l = _eval_both(bars_a_far)
    assert "stage_third_entry_hint" not in [c["kind"] for c in cs if c.get("_push")]
    assert "stage_third_entry_hint" not in [c["kind"] for c in cl if c.get("_push")]
    assert ts_s.get("post_neck_extreme_blocked", {}).get("ok_75") is False
    assert ts_l.get("post_neck_extreme_blocked", {}).get("ok_75") is False

    # 5b. Branch A: moved < 0.75*H (30%) but independent RR < 1.0 (tp1=94 -> H=6, moved=3/6=50%<75%, RR=(97-94)/(102.5-97)=0.55<1.0)
    bars_a_rr = _base_branch_a_short() + [
        _bar(T0 + 5 * STEP, 99.2, 99.3, 96.8, 97.0, 1800.0),
    ]
    cs2, cl2, ts_s2, ts_l2 = _eval_both(
        bars_a_rr,
        x_s=_x_short(tp1=94.0),
        x_l=_x_long(tp1=106.0),
    )
    assert "stage_third_entry_hint" not in [c["kind"] for c in cs2 if c.get("_push")]
    assert "stage_third_entry_hint" not in [c["kind"] for c in cl2 if c.get("_push")]
    assert ts_s2.get("post_neck_extreme_blocked", {}).get("ok_75") is True
    assert ts_s2.get("post_neck_extreme_blocked", {}).get("ok_rr") is False
    assert ts_l2.get("post_neck_extreme_blocked", {}).get("ok_rr") is False

    # 5c. Branch B 4th entry: valid close/wick/vol but RR < 1.0 (tp1=94.0, close=96.8 -> moved=3.2/6=53%<75%, RR=2.8/5.7=0.49<1.0)
    bars_b = [
        _bar(T0 + 0 * STEP, 100.0, 100.1, 97.5, 98.0, 1000.0),
        _bar(T0 + 1 * STEP, 98.0, 100.5, 98.0, 100.3, 1000.0),
        _bar(T0 + 2 * STEP, 100.3, 100.8, 100.1, 100.6, 1000.0),
        _bar(T0 + 3 * STEP, 100.6, 101.2, 100.5, 101.0, 1000.0),  # 3 closes above neck
        _bar(T0 + 4 * STEP, 101.0, 101.9, 100.8, 101.1, 1000.0),  # RS reject -> 35U
        _bar(T0 + 5 * STEP, 101.1, 101.2, 99.0, 99.2, 1500.0),    # high-vol rebreak -> 30U
        _bar(T0 + 6 * STEP, 99.2, 99.3, 96.5, 96.8, 1600.0),      # valid bar, RR<1.0 -> blocked
    ]
    cs3, cl3, ts_s3, ts_l3 = _eval_both(
        bars_b,
        x_s=_x_short(tp1=94.0),
        x_l=_x_long(tp1=106.0),
        ts_s={"first_entry_hinted": True},
        ts_l={"first_entry_hinted": True},
    )
    assert "stage_rebreak_third_entry" in [c["kind"] for c in cs3 if c.get("_push")]
    assert "stage_fourth_entry_hint" not in [c["kind"] for c in cs3 if c.get("_push")]
    assert "stage_fourth_entry_hint" not in [c["kind"] for c in cl3 if c.get("_push")]
    assert ts_s3.get("branch_b_fourth_blocked", {}).get("ok_rr") is False
    assert ts_l3.get("branch_b_fourth_blocked", {}).get("ok_rr") is False


# --------------------------------------------------------------------------- 6. LTF (5m) priority trigger + mirror accuracy
def test_ltf_5m_priority_trigger_both_sides():
    # HTF only has bars 0..4 (bar 4 pullback closed at T0 + 5*STEP; no HTF breakout bar yet!)
    bars_htf_s = _base_branch_a_short()
    # Build 5m bars covering pullback + first closed 5m bar after pullback (at T0 + 5*STEP)
    ltf_s = [
        _bar(T0 + 4 * STEP + 0 * STEP_5M, 97.8, 98.5, 97.8, 98.3, 300.0),
        _bar(T0 + 4 * STEP + 1 * STEP_5M, 98.3, 99.5, 98.2, 99.2, 320.0),
        _bar(T0 + 4 * STEP + 2 * STEP_5M, 99.2, 99.3, 98.4, 98.6, 310.0),
        # First closed 5m bar after HTF pullback: breaks 97.5 cleanly (close=97.0 <= 97.5 - 0.1*ATR, wick=12%, vol=650 > MA20=310)
        _bar(T0 + 5 * STEP + 0 * STEP_5M, 98.6, 98.7, 96.8, 97.0, 650.0),
    ]
    ltf_l = [_flip(b) for b in ltf_s]

    cs, cl, ts_s, ts_l = _eval_both(
        bars_htf_s,
        x_s=_x_short(extra={"_ltf_bars": ltf_s}),
        x_l=_x_long(extra={"_ltf_bars": ltf_l}),
    )
    c3_s = [c for c in cs if c["kind"] == "stage_third_entry_hint" and c.get("_push")]
    c3_l = [c for c in cl if c["kind"] == "stage_third_entry_hint" and c.get("_push")]
    assert len(c3_s) == 1 and len(c3_l) == 1
    assert "触发级别：小级别(5m)实体放量突破" in c3_s[0]["text"]
    assert "触发级别：小级别(5m)实体放量突破" in c3_l[0]["text"]
    # Verify exact unmirrored prices in Long text (post_neck_high=102.5, close=103.0)
    assert "102.5" in c3_l[0]["text"]
    assert "103" in c3_l[0]["text"]
    assert ts_s["post_neck_extreme_break"]["trigger_level"] == "ltf"
    assert ts_l["post_neck_extreme_break"]["trigger_level"] == "ltf"
    assert ts_l["post_neck_extreme_break"]["close"] == pytest.approx(103.0)


# --------------------------------------------------------------------------- 7. Branch B secondary rebreak volume gate
def test_branch_b_rebreak_volume_gate_both_sides():
    bars_base = [
        _bar(T0 + 0 * STEP, 100.0, 100.1, 97.5, 98.0, 1000.0),
        _bar(T0 + 1 * STEP, 98.0, 100.5, 98.0, 100.3, 1000.0),
        _bar(T0 + 2 * STEP, 100.3, 100.8, 100.1, 100.6, 1000.0),
        _bar(T0 + 3 * STEP, 100.6, 101.2, 100.5, 101.0, 1000.0),  # 3 closes above neck
        _bar(T0 + 4 * STEP, 101.0, 101.9, 100.8, 101.1, 1000.0),  # RS reject -> 35U
    ]
    # 7a. Low-volume close back below neck (vol=700 < MA20=1000) -> 2026-12-18 合并规则：量比仅作参考，照常推送
    bars_low_vol = bars_base + [
        _bar(T0 + 5 * STEP, 101.1, 101.2, 99.0, 99.2, 700.0),
    ]
    cs_lv, cl_lv, ts_lv_s, ts_lv_l = _eval_both(
        bars_low_vol,
        ts_s={"first_entry_hinted": True},
        ts_l={"first_entry_hinted": True},
    )
    rb_lv_s = [c for c in cs_lv if c["kind"] == "stage_rebreak_third_entry" and c.get("_push")]
    rb_lv_l = [c for c in cl_lv if c["kind"] == "stage_rebreak_third_entry" and c.get("_push")]
    assert rb_lv_s and rb_lv_l
    assert "0.70×MA20，仅作参考" in rb_lv_s[0]["text"]
    assert ts_lv_s.get("branch_b_rebreak_vol_reference", {}).get("vol_ratio") == pytest.approx(0.7)
    assert ts_lv_l.get("branch_b_rebreak_vol_reference", {}).get("vol_ratio") == pytest.approx(0.7)

    # 7b. Follow-up high-volume close below neck: the earlier low-volume close already triggered the
    #     third notification (volume is reference only), so it is emitted once and not duplicated.
    bars_hi_vol = bars_low_vol + [
        _bar(T0 + 6 * STEP, 99.2, 99.4, 98.5, 98.7, 1400.0),
    ]
    cs_hv, cl_hv, _, _ = _eval_both(
        bars_hi_vol,
        ts_s={"first_entry_hinted": True},
        ts_l={"first_entry_hinted": True},
    )
    rb_s = [c for c in cs_hv if c["kind"] == "stage_rebreak_third_entry" and c.get("_push")]
    rb_l = [c for c in cl_hv if c["kind"] == "stage_rebreak_third_entry" and c.get("_push")]
    assert len(rb_s) == 1 and len(rb_l) == 1
    assert "0.70×MA20，仅作参考" in rb_s[0]["text"]
    assert "0.70×MA20，仅作参考" in rb_l[0]["text"]

    # 7c. High-volume first close back below neck keeps the 放量 label, both sides
    bars_hv_first = bars_base + [_bar(T0 + 5 * STEP, 101.1, 101.2, 99.0, 99.2, 1500.0)]
    cs_h1, cl_h1, _, _ = _eval_both(bars_hv_first, ts_s={"first_entry_hinted": True}, ts_l={"first_entry_hinted": True})
    h_s = [c for c in cs_h1 if c["kind"] == "stage_rebreak_third_entry" and c.get("_push")]
    h_l = [c for c in cl_h1 if c["kind"] == "stage_rebreak_third_entry" and c.get("_push")]
    assert h_s and h_l
    assert "触发级别：主周期(15m)实体放量破颈" in h_s[0]["text"]
