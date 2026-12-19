"""T-61: 破颈后五步实战状态机（做空 + 倒头肩做多镜像）。

覆盖：
- 第2步：连续3根收盘颈下 → stage_first_entry_hint push
- 第3步：不到颈线回攻失败 + LTF → stage_second_entry_hint
- 第4步：连续3根收盘站稳颈上 → stage_neck_reclaim_warn push=True
- 第5步：反攻右肩失败 + LTF 共振 → stage_rs_reject_third_entry push + 双情景仓位档
- LTF 未确认时第5步拦截不误报
- 倒头肩做多镜像
"""
from __future__ import annotations

import os
import sys
from pathlib import Path
from unittest import mock

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))

import stage_tracking_followup as S  # noqa: E402

STEP = 900_000
TB = 1_700_000_000_000
PIV = 200.0


def _bar(t, o, h, l, c, v=100.0):
    return [t, o, h, l, c, v]


def _flip_bar(b):
    return [b[0], PIV - b[1], PIV - b[3], PIV - b[2], PIV - b[4], b[5]]


def _short_x(**kw):
    x = dict(
        event_id="evt-t61-s",
        signal_id="hs",
        exchange="binance",
        symbol="TESTUSDT",
        tf="15m",
        step=STEP,
        t1=TB - 10 * STEP,
        y1=100.0,
        t2=TB - 2 * STEP,
        y2=100.0,
        tb=TB,
        rs_t=TB - STEP,
        stop=103.0,
        entry=99.5,
        tp1=90.0,
        rs=102.0,
        fib_ext={"1.0": 95.0, "1.272": 92.0, "1.618": 88.0},
        L_ms=TB - 20 * STEP,
        delivered_ms=TB,
        notification_id="n-t61",
        neck_note="t",
        row={},
    )
    x.update(kw)
    return x


def _long_x(**kw):
    s = _short_x()
    x = dict(
        s,
        event_id="evt-t61-l",
        signal_id="ihs-long|binance|TESTUSDT|15m|x|可入场",
        side="long",
        pattern="ihs",
        y1=PIV - s["y1"],
        y2=PIV - s["y2"],
        stop=PIV - s["stop"],
        entry=PIV - s["entry"],
        tp1=PIV - s["tp1"],
        rs=PIV - s["rs"],
        rs_low=PIV - s["rs"],
        fib_ext={k: PIV - v for k, v in s["fib_ext"].items()},
        row={"side": "long", "pattern": "ihs"},
    )
    x.update(kw)
    return x


def _pre(n=20):
    return [_bar(TB - (n - i) * STEP, 101, 101.2, 100.8, 101.0, 100) for i in range(n)]


def _kinds(cands):
    return [c["kind"] for c in cands]


def _push_kinds(cands):
    return [c["kind"] for c in cands if c.get("_push")]


def _ltf_ok(node="above_neck_below_rs"):
    return {
        "ok": True,
        "node": node,
        "degraded": False,
        "reason_text": "低周期共振理由：5m 看跌吞没+放量；3m MACD柱翻绿/死叉。",
        "gate_note": "2/3",
        "merged": {"candle_ok": True, "volume_ok": True, "indicator_ok": True},
    }


def _ltf_fail(node="above_neck_below_rs"):
    return {
        "ok": False,
        "node": node,
        "degraded": False,
        "reason_text": "低周期未共振（拦截不推送）：未见明确反转K线且量能不足。",
        "gate_note": "intercept",
        "merged": {"candle_ok": False, "volume_ok": False, "indicator_ok": False},
    }


# ---------------------------------------------------------------------------
# helpers: synthetic paths
# ---------------------------------------------------------------------------

def _bars_three_below():
    """Break + 3 closes below neck near entry → first entry."""
    return _pre(5) + [
        _bar(TB, 100, 100.1, 98.0, 99.4),
        _bar(TB + STEP, 99.4, 99.5, 99.0, 99.5),
        _bar(TB + 2 * STEP, 99.5, 99.7, 99.1, 99.6),
        _bar(TB + 3 * STEP, 99.6, 99.8, 99.2, 99.6),
    ]


def _bars_not_to_neck_fail():
    """After break, bounce not reaching neck then fail → second entry."""
    return _pre() + [
        _bar(TB, 100, 100.1, 98.0, 98.5, 100),
        _bar(TB + STEP, 98.5, 96.8, 96.0, 96.5, 50),
        _bar(TB + 2 * STEP, 96.5, 99.0, 96.2, 98.0, 40),
        _bar(TB + 3 * STEP, 98.0, 98.2, 96.0, 96.5, 35),
    ]


def _bars_three_above_reclaim():
    """Break below, then 3 consecutive closes above neck (no RS touch)."""
    return _pre(5) + [
        _bar(TB, 100, 100.1, 98.0, 98.5, 100),  # break close below
        _bar(TB + STEP, 98.5, 98.6, 97.5, 98.0, 90),
        _bar(TB + 2 * STEP, 98.0, 100.8, 97.8, 100.4, 80),  # close above
        _bar(TB + 3 * STEP, 100.4, 100.9, 100.1, 100.5, 70),  # above
        _bar(TB + 4 * STEP, 100.5, 100.8, 100.2, 100.6, 60),  # 3rd above
    ]


def _bars_reclaim_then_rs_reject():
    """3 closes above neck, then a reject bar near RS (high~102, close back, not stop)."""
    return _pre(5) + [
        _bar(TB, 100, 100.1, 98.0, 98.5, 100),
        _bar(TB + STEP, 98.5, 98.6, 97.5, 98.0, 90),
        _bar(TB + 2 * STEP, 98.0, 100.8, 97.8, 100.4, 80),
        _bar(TB + 3 * STEP, 100.4, 100.9, 100.1, 100.5, 70),
        _bar(TB + 4 * STEP, 100.5, 100.8, 100.2, 100.6, 60),  # reclaim complete
        # RS reject: high micro-touches RS 102, long upper wick, close down, stop=103 not hit
        _bar(TB + 5 * STEP, 100.6, 102.05, 100.3, 100.7, 120),
    ]


# ---------------------------------------------------------------------------
# Step 2
# ---------------------------------------------------------------------------

def test_step2_first_entry_three_close_below():
    bars = _bars_three_below()
    ts = {}
    with mock.patch.object(S, "format_size_block", return_value="仓位核算（mock 15）"):
        cands = S.evaluate_ticket(_short_x(), bars, 0, ts)
    assert "stage_first_entry_hint" in _kinds(cands), _kinds(cands)
    c = next(x for x in cands if x["kind"] == "stage_first_entry_hint")
    assert c.get("_push") is True
    assert "第一次入场" in c["text"] and "可亏 15" in c["text"]
    assert ts.get("first_entry_hinted") is True


# ---------------------------------------------------------------------------
# Step 3
# ---------------------------------------------------------------------------

def test_step3_second_entry_not_to_neck_with_ltf():
    bars = _bars_not_to_neck_fail()
    x = _short_x(_ltf_result=_ltf_ok("not_to_neck"), _ltf_force=True)
    ts = {"first_entry_hinted": True}
    with mock.patch.object(S, "format_size_block", return_value="仓位核算（mock 30）"):
        cands = S.evaluate_ticket(x, bars, 0, ts)
    assert "stage_second_entry_hint" in _push_kinds(cands), (_kinds(cands), _push_kinds(cands))
    c = next(x for x in cands if x["kind"] == "stage_second_entry_hint")
    assert "第二次入场" in c["text"]
    assert "低周期共振理由" in c["text"]
    assert ts.get("second_entry_hinted") is True


# ---------------------------------------------------------------------------
# Step 4
# ---------------------------------------------------------------------------

def test_step4_neck_reclaim_warn_three_close_above_push():
    bars = _bars_three_above_reclaim()
    ts = {"valid_break_confirmed": True, "first_entry_hinted": True}
    cands = S.evaluate_ticket(_short_x(), bars, 0, ts)
    assert "stage_neck_reclaim_warn" in _kinds(cands), _kinds(cands)
    c = next(x for x in cands if x["kind"] == "stage_neck_reclaim_warn")
    assert c.get("_push") is True
    assert "持仓风险警告" in c["text"]
    assert "不作新开单" in c["text"] or "不作新开单/加仓提示" in c["text"]
    assert "连续 3 根收盘站稳颈线上方" in c["text"] or "连续3根收盘站稳颈线上方" in c["text"]
    assert ts.get("neck_reclaim_confirmed") is True
    assert ts.get("neck_reclaim_warned") is True
    # soft single-close reclaim must not push
    soft = [x for x in cands if x["kind"] == "stage_retest_success_watch"]
    for s in soft:
        assert s.get("_push") is False, s.get("situation")


def test_step4_dedup_no_second_warn():
    bars = _bars_three_above_reclaim()
    ts = {
        "first_entry_hinted": True,
        "neck_reclaim_warned": True,
        "neck_reclaim_confirmed": True,
        "neck_reclaim_bar": "already",
        "neck_reclaim_complete_i": 0,
    }
    cands = S.evaluate_ticket(_short_x(), bars, 0, ts)
    assert "stage_neck_reclaim_warn" not in _kinds(cands), _kinds(cands)


# ---------------------------------------------------------------------------
# Step 5
# ---------------------------------------------------------------------------

def test_step5_rs_reject_third_entry_with_ltf_and_sizing():
    bars = _bars_reclaim_then_rs_reject()
    x = _short_x(_ltf_result=_ltf_ok("above_neck_below_rs"), _ltf_force=True)
    ts = {"valid_break_confirmed": True, "first_entry_hinted": True}
    with mock.patch.object(S, "format_size_block", return_value="仓位核算（mock 50 双情景）"):
        cands = S.evaluate_ticket(x, bars, 0, ts)
    assert "stage_neck_reclaim_warn" in _kinds(cands), _kinds(cands)
    assert "stage_rs_reject_second_entry" in _kinds(cands), _kinds(cands)
    c = next(x for x in cands if x["kind"] == "stage_rs_reject_second_entry")
    assert c.get("_push") is True
    assert "反攻右肩失败" in c["text"]
    # 2026-12-18 20:49：回攻右肩失败改为观察阶段，暂不加仓，不再提示 35U
    assert "处于观察阶段，暂不加仓" in c["text"]
    assert "可亏 35" not in c["text"] and "35U" not in c["text"]
    assert "低周期共振理由" in c["text"]
    assert ts.get("branch_b_second_hinted") is True
    assert ts.get("branch_b_second_suggested_stop") is not None


def test_step5_blocked_when_ltf_not_ok():
    bars = _bars_reclaim_then_rs_reject()
    x = _short_x(_ltf_result=_ltf_fail("above_neck_below_rs"), _ltf_force=True)
    ts = {"valid_break_confirmed": True, "first_entry_hinted": True}
    with mock.patch.object(S, "format_size_block", return_value="仓位核算（mock）"):
        cands = S.evaluate_ticket(x, bars, 0, ts)
    # 2026-12-18 合并规则：低周期未共振仅作参考，35U 照常推送
    rej = [x for x in cands if x["kind"] == "stage_rs_reject_second_entry"]
    assert rej, _kinds(cands)
    assert rej[0].get("_push") is True
    assert "低周期未共振" in rej[0]["text"]
    assert "拦截不推送" not in rej[0]["text"]
    assert ts.get("branch_b_second_hinted") is True


def test_step5_no_false_third_without_reclaim():
    """RS-like wick without prior 3-close reclaim must not fire step-5 third."""
    bars = _pre(5) + [
        _bar(TB, 100, 100.1, 98.0, 98.5, 100),
        _bar(TB + STEP, 98.5, 98.6, 97.5, 98.0, 90),
        # single spike toward RS then down — never 3 closes above
        _bar(TB + 2 * STEP, 98.0, 102.05, 97.8, 98.2, 120),
    ]
    x = _short_x(_ltf_result=_ltf_ok(), _ltf_force=True)
    ts = {"first_entry_hinted": True}
    cands = S.evaluate_ticket(x, bars, 0, ts)
    assert "stage_rs_reject_second_entry" not in _kinds(cands), _kinds(cands)
    assert "stage_neck_reclaim_warn" not in _kinds(cands), _kinds(cands)


# ---------------------------------------------------------------------------
# IHS mirror
# ---------------------------------------------------------------------------

def test_ihs_mirror_step4_warn_and_step5_third():
    short_bars = _bars_reclaim_then_rs_reject()
    long_bars = [_flip_bar(b) for b in short_bars]
    x = _long_x(_ltf_result=_ltf_ok("above_neck_below_rs"), _ltf_force=True)
    ts = {"valid_break_confirmed": True, "first_entry_hinted": True}
    with mock.patch.object(S, "format_size_block", return_value="仓位核算（mock long 50）"):
        cands = S.evaluate_ticket(x, long_bars, 0, ts)
    assert "stage_neck_reclaim_warn" in _kinds(cands), _kinds(cands)
    assert "stage_rs_reject_second_entry" in _kinds(cands), _kinds(cands)
    w = next(c for c in cands if c["kind"] == "stage_neck_reclaim_warn")
    assert w.get("_push") is True
    assert "倒头肩做多" in w["text"]
    assert "连续 3 根收盘站稳颈线下方" in w["text"] or "连续3根收盘站稳颈线下方" in w["text"]
    t = next(c for c in cands if c["kind"] == "stage_rs_reject_second_entry")
    assert t.get("_push") is True
    assert "处于观察阶段，暂不加仓" in t["text"]
    assert "35U" not in t["text"]
    assert "追空" not in t["text"]
    assert ts.get("branch_b_second_hinted") is True


def test_find_three_close_above_helper():
    bars = _bars_three_above_reclaim()
    r = S.find_three_close_above(_short_x(), bars)
    assert r is not None
    assert r["bars_above"] == 3
    assert r["close"] >= r["neck"]


def test_find_rs_reject_helper():
    bars = _bars_reclaim_then_rs_reject()
    above = S.find_three_close_above(_short_x(), bars)
    assert above is not None
    rej = S.find_rs_reject_after_reclaim(_short_x(), bars, above["complete_i"], 0)
    assert rej is not None
    assert rej["high"] >= 102.0 * 0.997
    assert rej["close"] < 102.0
    assert rej["high"] < 103.0


if __name__ == "__main__":
    import pytest

    raise SystemExit(pytest.main([__file__, "-v"]))
