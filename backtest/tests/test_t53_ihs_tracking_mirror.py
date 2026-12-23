"""T-53: 倒头肩（做多）破颈后细分跟踪镜像。Offline; sizing subprocess mocked."""
from __future__ import annotations
import sys
from pathlib import Path
from unittest import mock

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
import stage_tracking_followup as S  # noqa: E402

STEP = 900_000
TB = 1_700_000_000_000
PIV = 200.0  # reflection used to build the long scenario from the short scenario


def _bar(t, o, h, l, c, v=100.0):
    return [t, o, h, l, c, v]


def _flip_bar(b):
    return [b[0], PIV - b[1], PIV - b[3], PIV - b[2], PIV - b[4], b[5]]


def _short_x():
    return dict(event_id="evt-s", signal_id="hs", exchange="binance", symbol="TESTUSDT", tf="15m",
                step=STEP, t1=TB - 10 * STEP, y1=100.0, t2=TB - 2 * STEP, y2=100.0, tb=TB, rs_t=TB - STEP,
                stop=103.0, entry=99.5, tp1=90.0, rs=102.0,
                fib_ext={"1.0": 95.0, "1.272": 92.0, "1.618": 88.0}, L_ms=TB - 20 * STEP,
                delivered_ms=TB, notification_id="n1", neck_note="t", row={})


def _long_x(**kw):
    s = _short_x()
    x = dict(s, event_id="evt-l", signal_id="ihs-long|binance|TESTUSDT|15m|x|可入场", side="long", pattern="ihs",
             y1=PIV - s["y1"], y2=PIV - s["y2"], stop=PIV - s["stop"], entry=PIV - s["entry"],
             tp1=PIV - s["tp1"], rs=PIV - s["rs"], rs_low=PIV - s["rs"],
             fib_ext={k: PIV - v for k, v in s["fib_ext"].items()}, row={"side": "long", "pattern": "ihs"})
    x.update(kw)
    return x


def _pre(n=20):
    return [_bar(TB - (n - i) * STEP, 101, 101.2, 100.8, 101.0, 100) for i in range(n)]


def _run_pair(short_bars, ticket):
    lx_bars = [_flip_bar(b) for b in short_bars]
    ts_s, ts_l = dict(ticket), dict(ticket)
    ts_s.setdefault("valid_break_confirmed", True)
    ts_l.setdefault("valid_break_confirmed", True)
    cs = S.evaluate_ticket(_short_x(), short_bars, 0, ts_s)
    with mock.patch.object(S, "format_size_block", return_value="仓位核算（mock long）"):
        cl = S.evaluate_ticket(_long_x(), lx_bars, 0, ts_l)
    return cs, cl, ts_s, ts_l


def _kinds(c):
    return [k["kind"] for k in c]


def test_first_entry_three_closes_above_neck():
    bars = _pre(5) + [_bar(TB, 100, 100.1, 98.0, 99.4), _bar(TB + STEP, 99.4, 99.5, 99.0, 99.5),
                      _bar(TB + 2 * STEP, 99.5, 99.7, 99.1, 99.6), _bar(TB + 3 * STEP, 99.6, 99.8, 99.2, 99.6)]
    cs, cl, _, tl = _run_pair(bars, {})
    assert "stage_first_entry_hint" in _kinds(cs), _kinds(cs)
    assert "stage_first_entry_hint" in _kinds(cl), _kinds(cl)
    c = next(k for k in cl if k["kind"] == "stage_first_entry_hint")
    t = c["text"]
    assert t.startswith("概要：") and "\n阶段：" in t and "入场提示：" in t and "当前：" in t and "持仓未知" not in t
    assert "倒头肩做多" in t and "收盘在颈上" in t and "未回踩不追多" in t
    assert "追空" not in t and "颈下" not in t
    assert "仓位核算（mock long）" in t
    assert c["signals"][0]["side"] == "long"
    assert tl.get("first_entry_hinted") is True


def test_first_entry_sizing_uses_long_side():
    bars = _pre(5) + [_bar(TB, 100, 100.1, 98.0, 99.4), _bar(TB + STEP, 99.4, 99.5, 99.0, 99.5),
                      _bar(TB + 2 * STEP, 99.5, 99.7, 99.1, 99.6), _bar(TB + 3 * STEP, 99.6, 99.8, 99.2, 99.6)]
    seen = {}

    def fake(x, cash):
        seen.update(side=S._ticket_side(x), entry=x["entry"], stop=x["stop"], cash=cash)
        return "仓位核算 mock"
    with mock.patch.object(S, "format_size_block", side_effect=fake):
        S.evaluate_ticket(_long_x(), [_flip_bar(b) for b in bars], 0, {})
    assert seen["side"] == "long" and seen["stop"] == 97.0 and seen["cash"] == "15" and abs(seen["entry"] - 100.5) < 1e-4, seen


def test_second_entry_below_neck_bounce_fail_low_vol():
    bars = _pre() + [_bar(TB, 100, 100.1, 98.0, 98.5, 100), _bar(TB + STEP, 98.5, 96.8, 96.0, 96.5, 50),
                     _bar(TB + 2 * STEP, 96.5, 99.0, 96.2, 98.0, 40), _bar(TB + 3 * STEP, 98.0, 98.2, 96.0, 96.5, 35)]
    cs, cl, _, tl = _run_pair(bars, {"first_entry_hinted": True})
    assert "stage_second_entry_hint" in _kinds(cs), _kinds(cs)
    assert "stage_second_entry_hint" in _kinds(cl), _kinds(cl)
    t = next(k["text"] for k in cl if k["kind"] == "stage_second_entry_hint")
    assert "没到颈线就上去" in t and "第二次入场" in t and "未回踩不追多" in t
    assert "仓位核算（mock long）" in t
    assert tl.get("second_entry_hinted") is True


def test_second_entry_wick_touch_then_rise_low_vol():
    bars = _pre() + [_bar(TB, 100, 100.1, 98.0, 98.5, 100), _bar(TB + STEP, 98.5, 98.6, 97.0, 97.5, 50),
                     _bar(TB + 2 * STEP, 97.5, 100.3, 97.2, 99.0, 40), _bar(TB + 3 * STEP, 99.0, 99.1, 97.0, 97.2, 30)]
    cs, cl, _, _ = _run_pair(bars, {"first_entry_hinted": True})
    assert "stage_second_entry_hint" in _kinds(cs), _kinds(cs)
    assert "stage_second_entry_hint" in _kinds(cl), _kinds(cl)


def test_second_entry_close_back_above_neck_low_vol():
    bars = _pre() + [_bar(TB, 100, 100.1, 98.0, 98.5, 100), _bar(TB + STEP, 98.5, 98.6, 97.0, 97.5, 50),
                     _bar(TB + 2 * STEP, 97.5, 100.5, 97.2, 100.2, 40), _bar(TB + 3 * STEP, 100.2, 100.3, 98.0, 98.5, 35),
                     _bar(TB + 4 * STEP, 98.5, 98.8, 97.5, 98.0, 30)]
    cs, cl, _, _ = _run_pair(bars, {"first_entry_hinted": True})
    assert "stage_second_entry_hint" in _kinds(cs), _kinds(cs)
    assert "stage_second_entry_hint" in _kinds(cl), _kinds(cl)
    t = next(k["text"] for k in cl if k["kind"] == "stage_second_entry_hint")
    assert "到了颈线再上去" in t


def test_high_vol_fail_not_ideal_second():
    bars = _pre() + [_bar(TB, 100, 100.1, 98.0, 98.5, 100), _bar(TB + STEP, 98.5, 98.6, 97.0, 97.5, 100),
                     _bar(TB + 2 * STEP, 97.5, 100.5, 97.2, 100.2, 300), _bar(TB + 3 * STEP, 100.2, 100.3, 98.0, 98.5, 280),
                     _bar(TB + 4 * STEP, 98.5, 98.8, 97.5, 98.0, 250)]
    cs, cl, _, _ = _run_pair(bars, {"first_entry_hinted": True})
    assert "stage_second_entry_hint" in _kinds(cl), _kinds(cl)  # combined rule: 30U add regardless of volume
    assert set(_kinds(cs)) == set(_kinds(cl))


def test_third_entry_after_second_rebreak_up():
    bars = _pre() + [_bar(TB, 100, 100.1, 98.0, 98.5, 100), _bar(TB + STEP, 98.5, 98.6, 97.0, 97.5, 50),
                     _bar(TB + 2 * STEP, 97.5, 100.5, 97.2, 100.2, 40), _bar(TB + 3 * STEP, 100.2, 100.3, 98.0, 98.5, 35),
                     _bar(TB + 4 * STEP, 98.5, 98.8, 97.5, 98.0, 30), _bar(TB + 5 * STEP, 98.0, 98.2, 96.0, 96.5, 40)]
    cs, cl, ts_s, tl = _run_pair(bars, {"first_entry_hinted": True, "second_entry_hinted": True})
    assert "stage_third_entry_hint" in _kinds(cs), _kinds(cs)
    assert "stage_third_entry_hint" in _kinds(cl), _kinds(cl)
    t = next(k["text"] for k in cl if k["kind"] == "stage_third_entry_hint")
    assert "再次收盘站上颈线" in t and "第三次入场" in t and "下方 0.5×ATR" in t
    sug_s = ts_s["third_suggested_stop"]["suggested"]
    sug_l = tl["third_suggested_stop"]["suggested"]
    assert abs((PIV - sug_s) - sug_l) < 1e-9
    assert tl["third_suggested_stop"]["suggested"] < tl["third_suggested_stop"]["official"] + 10


def test_retest_success_to_rs_low_after_hint_suggests_exit():
    bars = _pre() + [_bar(TB, 100, 100.1, 98.0, 98.5, 100), _bar(TB + STEP, 98.5, 98.6, 97.0, 97.5, 90),
                     _bar(TB + 2 * STEP, 97.5, 102.5, 97.0, 102.2, 200)]
    cs, cl, _, _ = _run_pair(bars, {"first_entry_hinted": True})
    assert "stage_retest_success_exit" in _kinds(cs), _kinds(cs)
    assert "stage_retest_success_exit" in _kinds(cl), _kinds(cl)
    t = " ".join(k["text"] for k in cl)
    assert "跌破右肩低" in t and "建议离场" in t and "唯一特别警示" in t


def test_retest_success_without_hint_is_learning_case():
    bars = _pre() + [_bar(TB, 100, 100.1, 98.0, 98.5, 100), _bar(TB + STEP, 98.5, 98.6, 97.0, 97.5, 90),
                     _bar(TB + 2 * STEP, 97.5, 102.5, 97.0, 102.2, 200)]
    cs, cl, _, tl = _run_pair(bars, {})
    assert "stage_retest_success_learn" in _kinds(cl), _kinds(cl)
    t = next(k["text"] for k in cl if k["kind"] == "stage_retest_success_learn")
    assert "学习案例" in t and "不再入场" in t
    assert tl.get("no_more_entry") is True


def test_fib_guides_upward_and_computed_when_missing():
    bars = _pre(5) + [_bar(TB, 100, 100.1, 98.0, 98.5), _bar(TB + STEP, 98.5, 98.6, 94.5, 95.0),
                      _bar(TB + 2 * STEP, 95.0, 95.2, 91.5, 92.0)]
    cs, cl, _, _ = _run_pair(bars, {"first_entry_hinted": True, "valid_break_confirmed": True})
    assert "stage_fib_1.0" in _kinds(cs) and "stage_fib_1.0" in _kinds(cl)
    t = next(k["text"] for k in cl if k["kind"] == "stage_fib_1.0")
    assert "恭喜" in t and "最高 105.5 触及指引位 105" in t, t
    fib = S.ihs_fib_ext({"head_low": 0.1195, "y2": 0.1223, "rs_low": 0.1206})
    assert abs(fib["1.0"] - (0.1206 + 0.0028)) < 1e-12
    assert abs(fib["1.618"] - (0.1206 + 1.618 * 0.0028)) < 1e-12
    assert "2.0" in fib
    # missing fib_ext on ticket -> computed from row
    x = _long_x(fib_ext=None, row={"side": "long", "pattern": "ihs", "head_low": 96.0, "y2": 100.0, "rs_low": 98.0})
    lb = [_flip_bar(b) for b in bars]
    with mock.patch.object(S, "format_size_block", return_value="仓位核算"):
        cl2 = S.evaluate_ticket(x, lb, 0, {"first_entry_hinted": True, "valid_break_confirmed": True})
    assert "stage_fib_1.0" in _kinds(cl2), _kinds(cl2)


def test_short_side_unchanged_dispatch():
    bars = _pre(5) + [_bar(TB, 100, 100.1, 98.0, 99.4), _bar(TB + STEP, 99.4, 99.5, 99.0, 99.5),
                      _bar(TB + 2 * STEP, 99.5, 99.7, 99.1, 99.6), _bar(TB + 3 * STEP, 99.6, 99.8, 99.2, 99.6)]
    a = S.evaluate_ticket(_short_x(), bars, 0, {})
    b = S._evaluate_ticket_short(_short_x(), bars, 0, {})
    _pre_kinds = {"stage_ltf_preentry_window", "stage_ltf_preentry_cancel"}
    assert [c["text"] for c in a if c.get("kind") not in _pre_kinds] == [c["text"] for c in b]
    assert not S.is_ihs_long(_short_x())
    assert S.is_ihs_long(_long_x())


def test_loader_builds_ihs_ticket_from_row():
    row = dict(exchange="okx", symbol="CRV-USDT-SWAP", timeframe="15m", kind="entry", break_i=799,
               break_bar_shanghai="2026-12-16 21:15", R=795, L=775, lt=778, rt=787, y1=0.1226, y2=0.1223,
               head_low=0.1195, rs_low=0.1206, break_level=0.1219, stop=0.12025, official_entry=0.1219,
               target_1h=0.12483, side="long", pattern="ihs")
    e = {"id": "evt-x", "receipt": {"observed_at": "2026-12-16T21:43:14+08:00"}}
    sk = []
    now = 1797468000000
    tk = S._load_ihs_ticket(e, row, row and "ihs-long|okx", now, sk)
    assert tk is not None, sk
    import neckline_retest as NRT
    assert NRT.fmt(tk["tb"]) == "12-16 21:15" and NRT.fmt(tk["rs_t"]) == "12-16 20:15"
    assert NRT.fmt(tk["t1"]) == "12-16 16:00" and NRT.fmt(tk["t2"]) == "12-16 18:15"
    assert tk["side"] == "long" and tk["rs"] == 0.1206
    assert abs(tk["fib_ext"]["1.0"] - 0.1234) < 1e-9
    # missing neck points -> skipped, not tracked
    sk2 = []
    assert S._load_ihs_ticket(e, dict(row, lt=None, rt=None, notify_structure_gate={}), "ihs-long", now, sk2) is None
    assert sk2[0][1] == "ihs_missing_neck_points"
