"""T-67: 双分支反攻状态机与四仓严格镜像专项回归测试（做空头肩顶 + 做多倒头肩）。

覆盖：
1. 3 根站稳(15U) → 单根触颈静默置 retest_started=True（不推送）；
2. 分支 A：15U → 30U → 50U（总 95U，双边镜像）；
3. 分支 B 结局 1：3 根站回警示 → 打到右肩止损 / 收盘破右肩 → 终结跟踪（terminal_reason="rs_reclaim_failed"，双边镜像）；
4. 分支 B 结局 2：3 根站回警示 → 右肩反攻失败(35U，低周期五浪反攻硬拦截) → 对应周期收盘二次破颈(30U，单根影线不触发)
   → 破前低/前高(20U，验证 >=0.75×H 或 RR<1.0 被拦截，总 100U，双边镜像)。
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
T0 = 1797500000000
P_MIRROR = 200.0


def _bar(t, o, h, l, c, v=1000.0):
    return [t, float(o), float(h), float(l), float(c), float(v)]


def _flip(b):
    return [b[0], P_MIRROR - b[1], P_MIRROR - b[3], P_MIRROR - b[2], P_MIRROR - b[4], b[5]]


def _x_short(*, stop=102.5, rs=102.0, tp1=90.0):
    return dict(
        event_id="evt-t67-s", signal_id="sig-t67-s",
        exchange="okx", symbol="TEST-USDT-SWAP", tf="15m", step=STEP,
        side="short", pattern="hs",
        t1=T0 - 10 * STEP, y1=100.0, t2=T0 - 2 * STEP, y2=100.0,
        tb=T0, rs_t=T0 - 1 * STEP, stop=stop, entry=100.0, tp1=tp1, rs=rs,
        delivered_ms=T0, fib_ext={"1.0": tp1, "1.272": 100.0 - 1.272 * (100.0 - tp1), "1.618": 100.0 - 1.618 * (100.0 - tp1)},
    )


def _x_long(*, stop=97.5, rs=98.0, tp1=110.0):
    return dict(
        event_id="evt-t67-l", signal_id="sig-t67-l",
        exchange="okx", symbol="TEST-USDT-SWAP", tf="15m", step=STEP,
        side="long", pattern="ihs",
        t1=T0 - 10 * STEP, y1=100.0, t2=T0 - 2 * STEP, y2=100.0,
        tb=T0, rs_t=T0 - 1 * STEP, stop=stop, entry=100.0, tp1=tp1, rs=rs,
        delivered_ms=T0, fib_ext={"1.0": tp1, "1.272": 100.0 + 1.272 * (tp1 - 100.0), "1.618": 100.0 + 1.618 * (tp1 - 100.0)},
    )


def _ok_ltf(*_a, **_kw):
    return {"ok": True, "score": 80, "reason_text": "LTF量化确认通过(80分)"}


def _block_ltf_five_wave(*_a, **_kw):
    return {"ok": False, "score": 25, "block_reason": "低周期五浪推动反攻硬拦截", "reason_text": "低周期五浪推动反攻硬拦截"}


# --------------------------------------------------------------------------- 1. Silent retest_started (no push)
def test_silent_retest_started_both_sides():
    bars_s = [
        _bar(T0 + 0 * STEP, 100.0, 100.1, 99.0, 99.3),
        _bar(T0 + 1 * STEP, 99.3, 99.5, 98.8, 99.1),
        _bar(T0 + 2 * STEP, 99.1, 99.4, 98.5, 98.8),  # 3-close station -> 15U
        _bar(T0 + 3 * STEP, 98.8, 100.05, 98.7, 99.4),  # single intrabar touch >= 100.0 -> silent retest_started
    ]
    ts_s, ts_l = {"first_entry_hinted": True, "first_entry_close_ms": T0 + 3 * STEP}, {"first_entry_hinted": True, "first_entry_close_ms": T0 + 3 * STEP}
    with mock.patch.object(STF, "_ltf_gate_retest", side_effect=_block_ltf_five_wave),          mock.patch.object(STF, "format_size_block", return_value="仓位核算"):
        cs = STF.evaluate_ticket(_x_short(), bars_s, T0 - STEP, ts_s)
        cl = STF.evaluate_ticket(_x_long(), [_flip(b) for b in bars_s], T0 - STEP, ts_l)
    assert ts_s.get("retest_started") is True
    assert ts_s.get("retest_start_bar_ms") == T0 + 3 * STEP
    assert ts_l.get("retest_started") is True
    assert ts_l.get("retest_start_bar_ms") == T0 + 3 * STEP
    # T-76: 连续三根收盘在颈线外侧、已离开颈线的阶段通知现在要推送（三栋 2026-12-18 要求）。
    # 单根盘中触颈仍保持静默，不应产生回攻类推送。
    _allowed = {"stage_three_close_left", "stage_ltf_preentry_window", "stage_ltf_preentry_cancel"}
    assert not [c for c in cs if c.get("_push") and c.get("kind") not in _allowed]
    assert not [c for c in cl if c.get("_push") and c.get("kind") not in _allowed]


# --------------------------------------------------------------------------- 2. Branch A: 15U -> 30U -> 50U (total 95U, both sides)
def test_branch_a_15_30_50_both_sides():
    bars_s = [
        _bar(T0 + 0 * STEP, 100.0, 100.1, 99.0, 99.3),
        _bar(T0 + 1 * STEP, 99.3, 99.5, 98.8, 99.1),
        _bar(T0 + 2 * STEP, 99.1, 99.4, 98.5, 98.8),   # 1st entry (15U)
        _bar(T0 + 3 * STEP, 98.8, 98.9, 97.5, 97.8),   # post_neck_low = 97.5
        _bar(T0 + 4 * STEP, 97.8, 99.9, 97.8, 99.4),   # pullback near neck
        _bar(T0 + 5 * STEP, 99.4, 99.5, 96.8, 97.0),   # breaks post_neck_low=97.5 (< 1.0xH=90) -> 3rd entry (50U)
    ]
    ts_s = {"first_entry_hinted": True, "second_entry_hinted": True}
    ts_l = {"first_entry_hinted": True, "second_entry_hinted": True}
    with mock.patch.object(STF, "_ltf_gate_retest", side_effect=_ok_ltf),          mock.patch.object(STF, "format_size_block", return_value="仓位核算"):
        cs = STF.evaluate_ticket(_x_short(), bars_s, T0 - STEP, ts_s)
        cl = STF.evaluate_ticket(_x_long(), [_flip(b) for b in bars_s], T0 - STEP, ts_l)
    k_s = [c["kind"] for c in cs if c.get("_push")]
    k_l = [c["kind"] for c in cl if c.get("_push")]
    assert "stage_third_entry_hint" in k_s and "stage_third_entry_hint" in k_l
    assert STF._STAGE_CASH_BY_KIND["stage_first_entry_hint"] == "15"
    assert STF._STAGE_CASH_BY_KIND["stage_second_entry_hint"] == "30"
    assert STF._STAGE_CASH_BY_KIND["stage_third_entry_hint"] == "50"
    assert int(STF._STAGE_CASH_BY_KIND["stage_first_entry_hint"]) + int(STF._STAGE_CASH_BY_KIND["stage_second_entry_hint"]) + int(STF._STAGE_CASH_BY_KIND["stage_third_entry_hint"]) == 95


# --------------------------------------------------------------------------- 3. Branch B Outcome 1: reclaim -> RS stop/close break -> terminal
def test_branch_b_outcome1_rs_stop_terminal_both_sides():
    bars_s = [
        _bar(T0 + 0 * STEP, 100.0, 100.1, 98.5, 98.8),
        _bar(T0 + 1 * STEP, 98.8, 100.6, 98.8, 100.4),
        _bar(T0 + 2 * STEP, 100.4, 100.9, 100.2, 100.7),
        _bar(T0 + 3 * STEP, 100.7, 101.2, 100.5, 101.0),  # 3 closes above neck -> reclaim warn
        _bar(T0 + 4 * STEP, 101.0, 102.6, 101.0, 102.3),  # hits stop=102.5 & closes >= rs=102.0 -> B1 terminal!
    ]
    ts_s = {"first_entry_hinted": True}
    ts_l = {"first_entry_hinted": True}
    with mock.patch.object(STF, "_ltf_gate_retest", side_effect=_ok_ltf),          mock.patch.object(STF, "format_size_block", return_value="仓位核算"):
        cs = STF.evaluate_ticket(_x_short(), bars_s, T0 - STEP, ts_s)
        cl = STF.evaluate_ticket(_x_long(), [_flip(b) for b in bars_s], T0 - STEP, ts_l)
    assert ts_s.get("terminal_reason") == "rs_reclaim_failed"
    assert ts_l.get("terminal_reason") == "rs_reclaim_failed"
    assert "stage_rs_reclaim_exit" in [c["kind"] for c in cs if c.get("_push")]
    assert "stage_rs_reclaim_exit" in [c["kind"] for c in cl if c.get("_push")]
    assert "stage_rs_reject_second_entry" not in [c["kind"] for c in cs]
    assert "stage_rs_reject_second_entry" not in [c["kind"] for c in cl]


# --------------------------------------------------------------------------- 4. Branch B Outcome 2: 35U -> 30U (close only) -> 20U (<0.75H & RR>=1.0), total 100U
def test_branch_b_outcome2_full_35_30_20_and_guards_both_sides():
    # Setup: entry=100, tp1=90 (H=10), stop=102.5, rs=102.0
    # 0.75*H => price 92.5; post_neck_low = 97.5
    bars_s = [
        _bar(T0 + 0 * STEP, 100.0, 100.1, 97.5, 98.0),    # post_neck_low = 97.5
        _bar(T0 + 1 * STEP, 98.0, 100.5, 98.0, 100.3),
        _bar(T0 + 2 * STEP, 100.3, 100.8, 100.1, 100.6),
        _bar(T0 + 3 * STEP, 100.6, 101.2, 100.5, 101.0),  # 3 closes above neck -> reclaim warn
        _bar(T0 + 4 * STEP, 101.0, 101.9, 100.8, 101.1),  # RS attack rejected (high=101.9 < rs=102.0, < stop=102.5) -> 35U!
        _bar(T0 + 5 * STEP, 101.1, 101.2, 99.6, 100.1),   # single wick below neck (close=100.1 >= 100) -> MUST NOT trigger 30U!
        _bar(T0 + 6 * STEP, 100.1, 100.2, 99.0, 99.2),    # HTF close below neck (99.2 < 100) -> 30U!
        _bar(T0 + 7 * STEP, 99.2, 99.3, 96.5, 96.8),      # breaks post_neck_low=97.5; moved=3.2/10=32%<75%, RR=(96.8-90)/(102.5-96.8)=1.19>=1.0 -> 20U!
    ]

    # 4a. 2026-12-18 合并规则：LTF 五浪结果仅作参考，35U 照常推送
    ts_blk = {"first_entry_hinted": True}
    with mock.patch.object(STF, "_ltf_gate_retest", side_effect=_block_ltf_five_wave),          mock.patch.object(STF, "format_size_block", return_value="仓位核算"):
        c_blk = STF.evaluate_ticket(_x_short(), bars_s[:5], T0 - STEP, ts_blk)
    assert [c for c in c_blk if c["kind"] == "stage_rs_reject_second_entry" and c.get("_push")]
    assert ts_blk.get("branch_b_second_hinted") is True

    # 4b. Verify single wick at bar 5 does NOT trigger 30U
    ts_wick = {"first_entry_hinted": True}
    with mock.patch.object(STF, "_ltf_gate_retest", side_effect=_ok_ltf),          mock.patch.object(STF, "format_size_block", return_value="仓位核算"):
        c_wick = STF.evaluate_ticket(_x_short(), bars_s[:6], T0 - STEP, ts_wick)
    assert "stage_rs_reject_second_entry" in [c["kind"] for c in c_wick if c.get("_push")]
    assert "stage_rebreak_third_entry" not in [c["kind"] for c in c_wick if c.get("_push")]

    # 4c. Full Branch B Outcome 2 (35U -> 30U -> 20U) on BOTH Short & Long mirror
    ts_s, ts_l = {"first_entry_hinted": True}, {"first_entry_hinted": True}
    with mock.patch.object(STF, "_ltf_gate_retest", side_effect=_ok_ltf),          mock.patch.object(STF, "format_size_block", return_value="仓位核算"):
        cs = STF.evaluate_ticket(_x_short(), bars_s, T0 - STEP, ts_s)
        cl = STF.evaluate_ticket(_x_long(), [_flip(b) for b in bars_s], T0 - STEP, ts_l)
    ks = [c["kind"] for c in cs if c.get("_push")]
    kl = [c["kind"] for c in cl if c.get("_push")]
    for expected in ("stage_neck_reclaim_warn", "stage_rs_reject_second_entry", "stage_rebreak_third_entry", "stage_fourth_entry_hint"):
        assert expected in ks, ks
        assert expected in kl, kl
    # 2026-12-18 20:49：右肩失败改为观察阶段不加仓；加仓档为 15 + 30 + 20
    assert (
        int(STF._STAGE_CASH_BY_KIND["stage_first_entry_hint"])
        + int(STF._STAGE_CASH_BY_KIND["stage_rebreak_third_entry"])
        + int(STF._STAGE_CASH_BY_KIND["stage_fourth_entry_hint"])
    ) == 65
    # Verify mirror text on 4th entry
    t4_l = next(c["text"] for c in cl if c["kind"] == "stage_fourth_entry_hint")
    assert "分支B突破前高" in t4_l and "四档累计总可亏上限" in t4_l

    # 4d. Verify 4th entry (20U) is BLOCKED when moved >= 0.75*H OR RR < 1.0 (both sides)
    bars_too_far = list(bars_s[:7]) + [_bar(T0 + 7 * STEP, 99.2, 99.3, 92.0, 92.2)]  # moved=7.8/10=78% >= 75%, RR=2.2/10.3=0.21 < 1.0
    ts_far_s, ts_far_l = {"first_entry_hinted": True}, {"first_entry_hinted": True}
    with mock.patch.object(STF, "_ltf_gate_retest", side_effect=_ok_ltf),          mock.patch.object(STF, "format_size_block", return_value="仓位核算"):
        cs_f = STF.evaluate_ticket(_x_short(), bars_too_far, T0 - STEP, ts_far_s)
        cl_f = STF.evaluate_ticket(_x_long(), [_flip(b) for b in bars_too_far], T0 - STEP, ts_far_l)
    assert "stage_fourth_entry_hint" not in [c["kind"] for c in cs_f if c.get("_push")]
    assert "stage_fourth_entry_hint" not in [c["kind"] for c in cl_f if c.get("_push")]
    assert ts_far_s.get("branch_b_fourth_blocked", {}).get("ok_75") is False
    assert ts_far_s.get("branch_b_fourth_blocked", {}).get("ok_rr") is False
