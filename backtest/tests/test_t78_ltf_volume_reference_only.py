"""2026-12-18: low-timeframe check and second-break volume are reference only.

Stage notifications (30U retest-fail add, 35U right-shoulder failure, branch B 30U second
neckline break, branch A 50U, other retest notices) must stay pushed when the LTF check
fails; branch B second break must fire when volume < MA20. Fibonacci guidance stays pushed.
Short and long mirrored.
"""
from __future__ import annotations

import sys
from pathlib import Path
from unittest import mock

BT = Path(__file__).resolve().parents[1]
if str(BT) not in sys.path:
    sys.path.insert(0, str(BT))

import stage_tracking_followup as STF

STEP = 900_000
T0 = 1_797_600_000_000
PIVOT = 200.0


def _bar(t, o, h, l, c, v=1000.0):
    return [t, float(o), float(h), float(l), float(c), float(v)]


def _flip(b):
    return [b[0], PIVOT - b[1], PIVOT - b[3], PIVOT - b[2], PIVOT - b[4], b[5]]


def _fail_ltf(*_a, **_kw):
    return {"ok": False, "score": 20, "reason_text": "低周期未共振（拦截不推送）：单测挡板"}


def _short(**over):
    d = dict(
        event_id="evt-t78-s", signal_id="hs|binance|TESTUSDT|15m", exchange="binance",
        symbol="TESTUSDT", tf="15m", step=STEP, side="short", pattern="hs",
        t1=T0 - 20 * STEP, y1=100.0, t2=T0 - 10 * STEP, y2=100.0, tb=T0,
        rs_t=T0 - 2 * STEP, rs=104.0, stop=105.5, entry=100.0, tp1=92.0, tp2=88.0,
        delivered_ms=T0, fib_ext={"1.0": 90.0, "1.272": 87.28, "1.618": 83.82}, source="main_scan",
    )
    d.update(over)
    return d


def _long(**over):
    d = dict(
        event_id="evt-t78-l", signal_id="ihs-long|okx|TEST-USDT-SWAP|15m", exchange="okx",
        symbol="TEST-USDT-SWAP", tf="15m", step=STEP, side="long", pattern="ihs",
        t1=T0 - 20 * STEP, y1=100.0, t2=T0 - 10 * STEP, y2=100.0, tb=T0,
        rs_t=T0 - 2 * STEP, rs=96.0, rs_low=96.0, stop=94.5, entry=100.0, tp1=108.0, tp2=112.0,
        delivered_ms=T0, fib_ext={"1.0": 110.0, "1.272": 112.72, "1.618": 116.18}, source="main_scan",
    )
    d.update(over)
    return d


def _eval_both(bars_s, ts_s, ts_l, xs=None, xl=None):
    with mock.patch.object(STF, "_ltf_gate_retest", side_effect=_fail_ltf), \
         mock.patch.object(STF, "format_size_block", return_value="仓位核算 mock"):
        ts_s.setdefault("valid_break_confirmed", True)
        ts_l.setdefault("valid_break_confirmed", True)
        cs = STF.evaluate_ticket(xs or _short(), bars_s, cut_ms=T0 - STEP, ticket_state=ts_s)
        cl = STF.evaluate_ticket(xl or _long(), [_flip(b) for b in bars_s], cut_ms=T0 - STEP, ticket_state=ts_l)
    return cs, cl


def _pushed(cands, kind):
    return [c for c in cands if c.get("kind") == kind and c.get("_push")]


RETEST_FAIL = [
    _bar(T0 - 2 * STEP, 102.0, 104.0, 101.0, 102.5),
    _bar(T0 - 1 * STEP, 102.5, 102.6, 100.2, 100.4),
    _bar(T0 + 0 * STEP, 100.4, 100.5, 98.8, 99.2),
    _bar(T0 + 1 * STEP, 99.2, 99.5, 98.5, 99.0),
    _bar(T0 + 2 * STEP, 99.0, 99.4, 98.4, 98.9),
    _bar(T0 + 3 * STEP, 98.9, 99.3, 98.2, 98.6),
    _bar(T0 + 4 * STEP, 98.6, 100.1, 98.5, 99.8, 400.0),
    _bar(T0 + 5 * STEP, 99.8, 99.9, 98.0, 98.1, 450.0),
]

BRANCH_B = [
    _bar(T0 - 2 * STEP, 102.0, 104.0, 101.0, 102.5),
    _bar(T0 - 1 * STEP, 102.5, 102.6, 100.2, 100.4),
    _bar(T0 + 0 * STEP, 100.4, 100.5, 98.8, 99.2),
    _bar(T0 + 1 * STEP, 99.2, 101.0, 99.1, 100.6),
    _bar(T0 + 2 * STEP, 100.6, 101.5, 100.3, 101.2),
    _bar(T0 + 3 * STEP, 101.2, 102.0, 100.8, 101.6),
    _bar(T0 + 4 * STEP, 101.6, 103.9, 101.0, 101.2),
    _bar(T0 + 5 * STEP, 101.2, 101.3, 98.8, 99.1, 1500.0),
]

BRANCH_A_50 = [
    _bar(T0 + 0 * STEP, 100.0, 100.1, 99.0, 99.3),
    _bar(T0 + 1 * STEP, 99.3, 99.5, 98.8, 99.1),
    _bar(T0 + 2 * STEP, 99.1, 99.4, 98.5, 98.8),
    _bar(T0 + 3 * STEP, 98.8, 98.9, 97.5, 97.8),
    _bar(T0 + 4 * STEP, 97.8, 99.9, 97.8, 99.4),
    _bar(T0 + 5 * STEP, 99.4, 99.5, 96.8, 97.0),
]


def _assert_ref(c):
    assert "低周期未共振" in c["text"]
    assert "拦截不推送" not in c["text"]
    assert "仅作参考，不扣发" in c["text"]


def test_branch_a_30u_retest_fail_pushed_when_ltf_fails_both_sides():
    ts_s = {"first_entry_hinted": True, "first_entry_close_ms": T0 + 4 * STEP}
    ts_l = {"first_entry_hinted": True, "first_entry_close_ms": T0 + 4 * STEP}
    cs, cl = _eval_both(RETEST_FAIL, ts_s, ts_l)
    for cands in (cs, cl):
        got = _pushed(cands, "stage_second_entry_hint")
        assert got, [c.get("kind") for c in cands]
        _assert_ref(got[0])
        assert "挂限价委托加仓" in got[0]["text"]


def test_retest_failure_before_first_entry_pushed_when_ltf_fails_both_sides():
    cs, cl = _eval_both(RETEST_FAIL, {}, {})
    for cands in (cs, cl):
        # stage_retest_wick_only before first entry is now pushed (no-add notice)
        retest = [c for c in cands if str(c.get("kind", "")).startswith(("neckline_retest", "stage_retest"))]
        assert all(c.get("_push") for c in retest), [(c["kind"], c.get("_push")) for c in retest]
        held = [c["kind"] for c in cands if not c.get("_push")]
        assert not held, held


def test_branch_b_35u_and_rebreak_30u_pushed_when_ltf_fails_both_sides():
    cs, cl = _eval_both(BRANCH_B, {"first_entry_hinted": True}, {"first_entry_hinted": True})
    for cands in (cs, cl):
        r35 = _pushed(cands, "stage_rs_reject_second_entry")
        r30 = _pushed(cands, "stage_rebreak_third_entry")
        assert r35, [c.get("kind") for c in cands]
        assert r30, [c.get("kind") for c in cands]
        _assert_ref(r35[0])
        _assert_ref(r30[0])
        assert "处于观察阶段，暂不加仓" in r35[0]["text"]
        assert "35U" not in r35[0]["text"]
        assert "可市价加仓" in r30[0]["text"]


def test_branch_a_50u_pushed_when_ltf_fails_both_sides():
    xs = _short(stop=102.5, rs=102.0, tp1=90.0, tp2=85.0)
    xl = _long(stop=97.5, rs=98.0, rs_low=98.0, tp1=110.0, tp2=115.0)
    ts = lambda: {"first_entry_hinted": True, "second_entry_hinted": True}
    cs, cl = _eval_both(BRANCH_A_50, ts(), ts(), xs=xs, xl=xl)
    for cands in (cs, cl):
        got = _pushed(cands, "stage_third_entry_hint")
        assert got, [c.get("kind") for c in cands]
        assert got[0].get("_push") is True


def test_branch_b_second_break_low_volume_still_pushed_both_sides():
    bars = BRANCH_B[:-1] + [_bar(T0 + 5 * STEP, 101.2, 101.3, 98.8, 99.1, 500.0)]  # vol < MA20
    ts_s, ts_l = {"first_entry_hinted": True}, {"first_entry_hinted": True}
    with mock.patch.object(STF, "format_size_block", return_value="仓位核算 mock"):
        ts_s.setdefault("valid_break_confirmed", True)
        ts_l.setdefault("valid_break_confirmed", True)
        cs = STF.evaluate_ticket(_short(), bars, cut_ms=T0 - STEP, ticket_state=ts_s)
        cl = STF.evaluate_ticket(_long(), [_flip(b) for b in bars], cut_ms=T0 - STEP, ticket_state=ts_l)
    for cands, ts in ((cs, ts_s), (cl, ts_l)):
        got = _pushed(cands, "stage_rebreak_third_entry")
        assert got, [c.get("kind") for c in cands]
        assert "仅作参考" in got[0]["text"]
        ref = ts.get("branch_b_rebreak_vol_reference") or {}
        assert ref.get("vol_ratio") is not None and ref["vol_ratio"] < 1.0


def test_fib_guidance_pushed_when_ltf_fails_both_sides():
    bars = [
        _bar(T0 + 0 * STEP, 100.4, 100.5, 98.8, 99.2),
        _bar(T0 + 1 * STEP, 99.2, 99.5, 95.0, 95.5),
        _bar(T0 + 2 * STEP, 95.5, 95.8, 89.5, 90.5),   # short: low 89.5 <= fib 1.0 90.0
        _bar(T0 + 3 * STEP, 90.5, 90.8, 83.0, 84.0),   # passes 1.272 / 1.618
    ]
    cs, cl = _eval_both(bars, {"first_entry_hinted": True, "valid_break_confirmed": True}, {"first_entry_hinted": True, "valid_break_confirmed": True})
    for cands in (cs, cl):
        fibs = [c for c in cands if str(c.get("kind", "")).startswith("stage_fib_")]
        assert fibs, [c.get("kind") for c in cands]
        assert all(c.get("_push") for c in fibs)
        for c in fibs:
            lvl = c["kind"].split("stage_fib_")[1]
            assert c["text"].startswith(f"概要：已到斐波那契 {lvl}，可作为止盈参考。"), c["text"][:40]
            assert "仍为第一大目标" in c["text"] and "可能与某一斐波那契位重合" in c["text"]
