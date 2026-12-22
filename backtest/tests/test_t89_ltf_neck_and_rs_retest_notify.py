"""T-85（三栋 2026-12-19 15:38 t600u）：大周期破颈后由小周期跟踪回攻颈线 / 回攻右肩全节点通知。

覆盖：做空 + 做多镜像 × 15m→5m / 1H→15m / 4H→1H
  1) 小周期开始回攻颈线（push）且每轮只发一次
  2) 小周期连续3根收盘站回颈线内侧 → 回攻颈线成功（push），不等大周期3根
  3) 回攻颈线失败既有通知不被新节点吞掉
  4) 回攻右肩成功：盘中触及官方止损 / 收盘站破右肩，未被3根确认时急跌直穿也立刻通知
  5) 回攻颈线成功后回攻右肩失败（影线扎穿右肩、未触止损、收盘守住）→ push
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

TF_STEP = {"15m": 900_000, "1h": 3_600_000, "4h": 14_400_000}
LTF = {"15m": ("5m", 300_000), "1h": ("15m", 900_000), "4h": ("1h", 3_600_000)}
T0 = 1797500000000
P = 200.0
TFS = ["15m", "1h", "4h"]


def _bar(t, o, h, l, c, v=1000.0):
    return [int(t), float(o), float(h), float(l), float(c), float(v)]


def _flip(b):
    return [b[0], P - b[1], P - b[3], P - b[2], P - b[4], b[5]]


def _x(tf, side):
    step = TF_STEP[tf]
    base = dict(
        event_id=f"evt-t89-{tf}-{side}", signal_id=f"sig-t89-{tf}-{side}",
        exchange="okx", symbol="TEST-USDT-SWAP", tf=tf, step=step,
        t1=T0 - 10 * step, y1=100.0, t2=T0 - 2 * step, y2=100.0,
        tb=T0, rs_t=T0 - step, entry=100.0, delivered_ms=T0,
    )
    if side == "short":
        base.update(side="short", pattern="hs", stop=102.5, rs=102.0, tp1=90.0,
                    fib_ext={"1.0": 90.0, "1.272": 87.28, "1.618": 83.82})
    else:
        base.update(side="long", pattern="ihs", stop=97.5, rs=98.0, tp1=110.0,
                    fib_ext={"1.0": 110.0, "1.272": 112.72, "1.618": 116.18})
    return base


def _htf(tf):
    step = TF_STEP[tf]
    return [
        _bar(T0 - step, 100.4, 102.0, 100.2, 100.4),
        _bar(T0, 100.4, 100.5, 98.0, 98.5),          # 破位棒
        _bar(T0 + step, 98.5, 98.8, 97.5, 98.0),
    ]


def _ltf_from(tf, rows):
    """rows: list of (o,h,l,c) for small-TF bars starting at break-bar close."""
    step = TF_STEP[tf]
    ls = LTF[tf][1]
    start = T0 + step
    return [_bar(start + i * ls, *r) for i, r in enumerate(rows)]


def _eval(tf, side, ltf_rows, ts=None):
    x = _x(tf, side)
    htf = _htf(tf)
    ltf = _ltf_from(tf, ltf_rows)
    if side == "long":
        htf = [_flip(b) for b in htf]
        ltf = [_flip(b) for b in ltf]
    x["_ltf_bars"] = ltf
    ts = {} if ts is None else ts
    with mock.patch.object(STF, "format_size_block", return_value="仓位核算"):
        ts.setdefault("valid_break_confirmed", True)
        ts.setdefault("valid_break_confirm_ms", T0 + TF_STEP[tf])
        cs = STF.evaluate_ticket(x, htf, T0 - TF_STEP[tf], ts)
    return cs, ts


def _kinds(cs, push_only=True):
    return [c["kind"] for c in cs if (c.get("_push") or not push_only)]


# 价格均为做空口径（颈线 100，右肩 102，官方止损 102.5）
AWAY = [(98.5, 98.8, 97.5, 98.0), (98.0, 98.4, 97.4, 97.8)]
TOUCH = (97.8, 100.05, 97.7, 99.6)             # 触及颈线区，收盘仍在颈下
BACK_BELOW = (99.6, 99.7, 98.6, 98.8)          # 回落，收盘颈下（回攻失败方向）
ABOVE = [(98.8, 100.6, 98.7, 100.3), (100.3, 100.8, 100.1, 100.5), (100.5, 100.9, 100.3, 100.7)]
RS_WICK_HOLD = (100.7, 102.2, 100.6, 101.2)    # 影线扎穿右肩 102，未触止损 102.5，收盘守在右肩下
RS_NEAR_HOLD = (100.7, 101.9, 100.6, 101.1)    # 逼近右肩
STOP_HIT = (100.7, 102.6, 100.5, 101.9)        # 盘中触及官方止损
RS_CLOSE_BREAK = (100.7, 102.3, 100.6, 102.1)  # 收盘站上右肩

SIDES = ["short", "long"]


# ------------------------------------------------------------------ 1) 开始回攻颈线
@pytest.mark.parametrize("tf", TFS)
@pytest.mark.parametrize("side", SIDES)
def test_ltf_neck_retest_start_push_once(tf, side):
    cs, ts = _eval(tf, side, AWAY + [TOUCH])
    starts = [c for c in cs if c["kind"] == "stage_ltf_neck_retest_start"]
    assert len(starts) == 1
    # 2026-12-22 10:00：尚未入场时小周期回攻开始不推送。
    assert starts[0]["_push"] is False
    assert "已开始回攻颈线" in starts[0]["text"]
    assert starts[0]["text"].splitlines()[0].startswith("概要：小周期已开始回攻颈线")
    # 再次评估同一轮：不再重复生成新的开始通知键
    cs2, ts2 = _eval(tf, side, AWAY + [TOUCH, TOUCH], ts=ts)
    again = [c["_key"] for c in cs2 if c["kind"] == "stage_ltf_neck_retest_start"]
    assert again in ([], [starts[0]["_key"]])  # 同一轮不产生新的开始通知


# ------------------------------------------------------------------ 2) 小周期回攻颈线成功
@pytest.mark.parametrize("tf", TFS)
@pytest.mark.parametrize("side", SIDES)
def test_ltf_three_close_neck_reclaim_success(tf, side):
    cs, ts = _eval(tf, side, AWAY + [TOUCH] + ABOVE)
    succ = [c for c in cs if c["kind"] == "stage_ltf_neck_reclaim_success"]
    assert len(succ) == 1
    # 2026-12-22 10:00：尚未入场时小周期回攻成功不推送；主周期破站回线仍推送。
    assert succ[0]["_push"] is False
    assert "回攻颈线成功" in succ[0]["text"] and "紧盯右肩" in succ[0]["text"]
    assert ts.get("ltf_neck_reclaim_confirmed") is True
    # 大周期只有 1 根收回颈线内侧，旧的大周期3根确认未被触发
    assert not ts.get("neck_reclaim_confirmed")
    if side == "long":
        assert "倒头肩做多" in succ[0]["text"]


# ------------------------------------------------------------------ 3) 回攻颈线失败仍保留
def test_neck_retest_failure_kinds_still_push_capable():
    for k in ("stage_second_entry_hint", "neckline_retest_failure", "stage_retest_fail_nonideal"):
        assert k in STF._STAGE_SUMMARY_BY_KIND
        assert "回攻颈线失败" in STF._STAGE_SUMMARY_BY_KIND[k]


# ------------------------------------------------------------------ 4) 回攻右肩成功（含急跌直穿，不等3根确认）
@pytest.mark.parametrize("tf", TFS)
@pytest.mark.parametrize("side", SIDES)
@pytest.mark.parametrize("bar", [STOP_HIT, RS_CLOSE_BREAK])
def test_rs_reclaim_success_without_three_bar_reclaim(tf, side, bar):
    cs, ts = _eval(tf, side, AWAY + [TOUCH, bar])
    ex = [c for c in cs if c["kind"] == "stage_rs_reclaim_exit"]
    assert len(ex) == 1 and ex[0]["_push"] is True
    assert "回攻右肩成功" in ex[0]["text"] and "建议止损离场" in ex[0]["text"]
    assert not ts.get("neck_reclaim_confirmed")
    assert ts.get("terminal_reason") == "rs_reclaim_failed"
    assert "stage_rs_reject_second_entry" not in _kinds(cs)


# ------------------------------------------------------------------ 5) 回攻颈线成功后回攻右肩失败
@pytest.mark.parametrize("tf", TFS)
@pytest.mark.parametrize("side", SIDES)
@pytest.mark.parametrize("bar", [RS_WICK_HOLD, RS_NEAR_HOLD])
def test_rs_reject_after_ltf_reclaim_pushes(tf, side, bar):
    cs, ts = _eval(tf, side, AWAY + [TOUCH] + ABOVE + [bar])
    rej = [c for c in cs if c["kind"] == "stage_rs_reject_second_entry"]
    assert len(rej) >= 1
    # 2026-12-22 10:00：尚未入场时回攻右肩失败不推送。
    assert all(not c.get("_push") for c in rej)
    assert any("回攻右肩失败" in c["text"] for c in rej)
    assert "stage_rs_reclaim_exit" not in _kinds(cs)
    # 再评估不重复
    cs2, _ = _eval(tf, side, AWAY + [TOUCH] + ABOVE + [bar], ts=ts)
    assert not [c for c in cs2 if c["kind"] == "stage_rs_reject_second_entry" and "t85rsrej" in c["_key"]]


# ------------------------------------------------------------------ 红线：新通知文案
@pytest.mark.parametrize("tf", TFS)
@pytest.mark.parametrize("side", SIDES)
def test_new_notices_text_redlines(tf, side):
    cs, _ = _eval(tf, side, AWAY + [TOUCH] + ABOVE + [RS_WICK_HOLD])
    new = [c for c in cs if c["kind"] in ("stage_ltf_neck_retest_start", "stage_ltf_neck_reclaim_success",
                                          "stage_rs_reject_second_entry")]
    assert len(new) >= 3
    for c in new:
        t = c["text"]
        assert "保证金" not in t and "第三次通知" not in t
        assert "时间托底" not in t and "跨度滞留" not in t
        for g in ("盈亏比 A", "盈亏比 B", "盈亏比 C", "盈亏比 D"):
            assert g not in t
