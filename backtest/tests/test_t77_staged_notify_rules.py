"""T-77: Staged notification rules (2026-12-18 20:15/20:26) combined with dual-branch (Branch A 15/30/50U & Branch B 15/35/30/20U).

Covers both head-and-shoulders top shorts and inverse head-and-shoulders longs (mirror):
1. First notification: wave-1 Fibonacci 0.618 suggested entry, official stop, quantity, leverage, NO margin.
2. Second notification: small-timeframe (15m->5m, 1h->15m, 4h->1h) 3 consecutive closes beyond neckline,
   pushed (even when left neckline) with 0.618 suggested entry, TP/SL/quantity/leverage, NO margin.
3. Technical confirmation: small-TF EMA5/EMA10/BB20 mid + small-TF candle evidence (reference only).
4. Neckline retest failed (Branch A 30U): notifies and suggests adding at neckline limit price.
5. Neckline retest succeeded without breaking right shoulder (Branch B warn): notifies, states pattern still
   valid with invalidation risk, does NOT suggest adding.
6. Third notification (Branch B 30U, right-shoulder failure + second neckline break): notifies and suggests
   adding at market or limit at neckline price.
7. Active tracking is not arbitrarily suppressed by invalidated marker on intermediate neckline dip.
"""
from __future__ import annotations

import sys
from pathlib import Path
from unittest import mock

import pytest

BT = Path(__file__).resolve().parents[1]
if str(BT) not in sys.path:
    sys.path.insert(0, str(BT))

import break_sizing_notify as BSN
import intrabar_touch_notify as ITN
import stage_tracking_followup as STF

STEP_15M = 900_000
STEP_5M = 300_000
T0 = 1_797_600_000_000  # arbitrary aligned ms
PIVOT = 200.0


def _bar(t, o, h, l, c, v=1000.0):
    return [t, float(o), float(h), float(l), float(c), float(v)]


def _flip_bar(b, P=PIVOT):
    return [b[0], P - b[1], P - b[3], P - b[2], P - b[4], b[5]]


def _ok_ltf(*_a, **_kw):
    return {"ok": True, "score": 82, "reason_text": "LTF共振通过(82分)"}


def _short_ticket(**over):
    d = dict(
        event_id="evt-t77-s",
        signal_id="hs|binance|TESTUSDT|15m",
        exchange="binance",
        symbol="TESTUSDT",
        tf="15m",
        step=STEP_15M,
        side="short",
        pattern="hs",
        t1=T0 - 20 * STEP_15M,
        y1=100.0,
        t2=T0 - 10 * STEP_15M,
        y2=100.0,
        tb=T0,
        rs_t=T0 - 2 * STEP_15M,
        rs=104.0,
        stop=105.5,
        entry=100.0,
        tp1=92.0,
        tp2=88.0,
        delivered_ms=T0,
        fib_ext={"1.0": 90.0, "1.272": 87.28, "1.618": 83.82},
        source="main_scan",
    )
    d.update(over)
    return d


def _long_ticket(**over):
    d = dict(
        event_id="evt-t77-l",
        signal_id="ihs-long|okx|TEST-USDT-SWAP|15m",
        exchange="okx",
        symbol="TEST-USDT-SWAP",
        tf="15m",
        step=STEP_15M,
        side="long",
        pattern="ihs",
        t1=T0 - 20 * STEP_15M,
        y1=100.0,
        t2=T0 - 10 * STEP_15M,
        y2=100.0,
        tb=T0,
        rs_t=T0 - 2 * STEP_15M,
        rs=96.0,
        rs_low=96.0,
        stop=94.5,
        entry=100.0,
        tp1=108.0,
        tp2=112.0,
        delivered_ms=T0,
        fib_ext={"1.0": 110.0, "1.272": 112.72, "1.618": 116.18},
        source="main_scan",
    )
    d.update(over)
    return d


# ---------------------------------------------------------------------------
# 1. First notification: 0.618 suggested entry, stop, quantity, leverage, NO margin
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("side", ["long", "short"])
def test_first_notification_0618_entry_and_no_margin(side):
    if side == "long":
        ev = dict(
            kind="touch", side="long", pattern="ihs",
            exchange="binance", symbol="MORPHOUSDT",
            touch_bar_shanghai="2026-12-18 17:15",
            neck=1.44, open=1.435, high=1.46, low=1.43, close=1.45,
            rs_low=1.40,
            structure_key="touch|binance|MORPHOUSDT|15m|long|1",
            official_entry=1.44, official_stop=1.39, official_rr=1.5,
        )
        # Wave 1: 1.40 -> 1.46 => 0.618 retracement = 1.46 - 0.618*(1.46 - 1.40) = 1.42292
        expected_e618 = 1.46 - 0.618 * (1.46 - 1.40)
    else:
        ev = dict(
            kind="touch", side="short", pattern="hs",
            exchange="binance", symbol="MORPHOUSDT",
            touch_bar_shanghai="2026-12-18 17:15",
            neck=1.44, open=1.445, high=1.45, low=1.42, close=1.43,
            rs_high=1.48,
            structure_key="touch|binance|MORPHOUSDT|15m|short|1",
            official_entry=1.44, official_stop=1.49, official_rr=1.5,
        )
        # Wave 1: 1.48 -> 1.42 => 0.618 retracement = 1.42 + 0.618*(1.48 - 1.42) = 1.45708
        expected_e618 = 1.42 + 0.618 * (1.48 - 1.42)

    payload = ITN.compose_touch_payload([ev])
    fake_block = (
        "三档综合加仓核算（按目标总可亏 15/30/50 USDT，binance MORPHOUSDT）\n"
        "锁定安全杠杆：15×（持仓后不改杠杆）\n"
        "第一档 轻仓（目标总可亏15）：单开 420 币，预估强平价 1.32（强平距离为止损距离 2.50 倍）"
    )
    seen_entries = []

    def fake_fetch(exchange, symbol, s, entry, stop, log=None, timeout=None):
        seen_entries.append(float(entry))
        return fake_block, None

    with mock.patch.object(BSN, "fetch_block_with_reason", side_effect=fake_fetch):
        BSN.attach_to_payload(payload)

    assert len(seen_entries) == 1
    assert seen_entries[0] == pytest.approx(expected_e618, rel=1e-5)
    body = payload["signals"][0]["notify_body"]
    assert "建议入场价（1浪回调0.618）" in body
    assert "官方止损" in body
    assert "锁定安全杠杆" in body
    assert "单开" in body
    assert "已开启小周期跟踪" in body
    assert "保证金" not in body


def test_three_stage_format_cumulative_text_omits_margin_when_disabled():
    ns = STF._three_stage_ns()
    data = {
        "exchange": "binance",
        "symbol": "TESTUSDT",
        "side": "long",
        "entry": "100",
        "stop": "95",
        "locked_leverage": "10",
        "cumulative_plan": [
            {
                "target_total_loss": "15",
                "standalone": {
                    "ok": True,
                    "size_display": "3 币",
                    "margin": "30.00",
                    "estimated_liq_price": "89.0",
                    "liq_mult": "2.20",
                },
            }
        ],
        "manual_formula": ["① 数量=可亏/止损距", "② 保证金=名义/杠杆"],
    }
    txt = ns["format_cumulative_text"](data, include_formula=True, include_margin=False)
    assert "锁定安全杠杆：10×" in txt
    assert "单开 3 币" in txt
    assert "保证金" not in txt


# ---------------------------------------------------------------------------
# 2. Second notification: small-TF (5m) 3 consecutive closes with 0.618 entry (short & long)
# ---------------------------------------------------------------------------
def test_second_notification_small_tf_three_closes_short_and_long():
    # T-87（三栋 2026-12-19 16:11）：首次轻仓入场改由本周期 15m 连续 3 根收盘站稳确认；
    # 原用例只有小周期 5m 3 根、15m 仅破位棒 1 根，按新口径不再发，故补足 15m 第 2、3 根收盘在颈下。
    htf_s = [
        _bar(T0 - 2 * STEP_15M, 102.0, 104.0, 101.0, 102.5),  # RS high = 104.0
        _bar(T0 - 1 * STEP_15M, 102.5, 102.6, 100.2, 100.4),
        _bar(T0, 100.4, 100.5, 98.0, 98.5),  # break bar
        _bar(T0 + 1 * STEP_15M, 98.5, 98.8, 97.0, 97.5),
        _bar(T0 + 2 * STEP_15M, 97.5, 97.8, 96.5, 97.0),
    ]
    # Small-TF 5m bars: 3 consecutive closes below neck=100.0, lowest low = 96.0
    # Wave 1 short: 104.0 -> 96.0 => 0.618 entry = 96.0 + 0.618*(104.0 - 96.0) = 100.944
    ltf_s = [
        _bar(T0 + 0 * STEP_5M, 100.3, 100.4, 99.0, 99.2),
        _bar(T0 + 1 * STEP_5M, 99.2, 99.3, 97.5, 98.0),
        _bar(T0 + 2 * STEP_5M, 98.0, 98.2, 96.0, 97.0),  # 3rd 5m close < 100.0 (left neckline!)
    ]
    xs = _short_ticket(_ltf_bars=ltf_s)
    xl = _long_ticket(_ltf_bars=[_flip_bar(b) for b in ltf_s])
    htf_l = [_flip_bar(b) for b in htf_s]

    seen_s, seen_l = {}, {}

    def fake_size_s(x, cash):
        seen_s.update(entry=x["entry"], cash=cash)
        return "三档综合加仓核算 mock（锁定安全杠杆 12×，单开 2.5 币）"

    def fake_size_l(x, cash):
        seen_l.update(entry=x["entry"], cash=cash)
        return "三档综合加仓核算 mock（锁定安全杠杆 12×，单开 2.5 币）"

    with mock.patch.object(STF, "format_size_block", side_effect=fake_size_s):
        cs = STF.evaluate_ticket(xs, htf_s, cut_ms=T0 - STEP_15M, ticket_state={})
    with mock.patch.object(STF, "format_size_block", side_effect=fake_size_l):
        cl = STF.evaluate_ticket(xl, htf_l, cut_ms=T0 - STEP_15M, ticket_state={})

    left_s = [c for c in cs if c.get("kind") == "stage_three_close_left"]
    left_l = [c for c in cl if c.get("kind") == "stage_three_close_left"]
    assert left_s and left_s[0].get("_push") is True
    assert left_l and left_l[0].get("_push") is True

    txt_s = left_s[0]["text"]
    txt_l = left_l[0]["text"]
    assert "15m连续3根收盘" in txt_s and "建议入场价（1浪回调0.618）" in txt_s and "TP1" in txt_s
    assert "15m连续3根收盘" in txt_l and "建议入场价（1浪回调0.618）" in txt_l and "TP1" in txt_l
    assert "保证金" not in txt_s and "保证金" not in txt_l
    assert seen_s["entry"] == pytest.approx(100.944, rel=1e-4)
    # Long mirror: rs_low = 96.0, wave1_high = 104.0 => 104.0 - 0.618*(104.0 - 96.0) = 99.056
    assert seen_l["entry"] == pytest.approx(99.056, rel=1e-4)


# ---------------------------------------------------------------------------
# 3. Technical confirmation: EMA5 / EMA10 / BB20 mid + small-TF candle note
# ---------------------------------------------------------------------------
def test_ltf_ma_evidence_includes_candle_note():
    # 25 rising 5m bars ending with strong bullish body
    bars_5m = [_bar(T0 + i * STEP_5M, 100 + i * 0.2, 100.3 + i * 0.2, 99.9 + i * 0.2, 100.25 + i * 0.2) for i in range(25)]
    line = STF.format_ltf_ma_evidence(_long_ticket(), side="long", fetch_fn=lambda *a, **kw: bars_5m)
    assert "EMA5" in line and "EMA10" in line and "BB20中轨" in line
    assert "小级别K线：" in line


# ---------------------------------------------------------------------------
# 4. Neckline retest failed (Branch A 30U): suggests adding at neckline limit price
# ---------------------------------------------------------------------------
def test_retest_failed_suggests_neckline_limit_add_both_sides():
    bars_s = [
        _bar(T0 - 2 * STEP_15M, 102.0, 104.0, 101.0, 102.5, 1000.0),
        _bar(T0 - 1 * STEP_15M, 102.5, 102.6, 100.2, 100.4, 1000.0),
        _bar(T0 + 0 * STEP_15M, 100.4, 100.5, 98.8, 99.2, 1000.0),  # break
        _bar(T0 + 1 * STEP_15M, 99.2, 99.5, 98.5, 99.0, 1000.0),
        _bar(T0 + 2 * STEP_15M, 99.0, 99.4, 98.4, 98.9, 1000.0),
        _bar(T0 + 3 * STEP_15M, 98.9, 99.3, 98.2, 98.6, 1000.0),  # 3 closes below
        # low-vol retest touching neckline 100.0 and failing back down
        _bar(T0 + 4 * STEP_15M, 98.6, 100.1, 98.5, 99.8, 400.0),
        _bar(T0 + 5 * STEP_15M, 99.8, 99.9, 98.0, 98.1, 450.0),
    ]
    ts_s = {"first_entry_hinted": True, "first_entry_close_ms": T0 + 4 * STEP_15M}
    ts_l = {"first_entry_hinted": True, "first_entry_close_ms": T0 + 4 * STEP_15M}
    with mock.patch.object(STF, "_ltf_gate_retest", side_effect=_ok_ltf),          mock.patch.object(STF, "format_size_block", return_value="仓位核算 mock"):
        cs = STF.evaluate_ticket(_short_ticket(), bars_s, cut_ms=T0 - STEP_15M, ticket_state=ts_s)
        cl = STF.evaluate_ticket(_long_ticket(), [_flip_bar(b) for b in bars_s], cut_ms=T0 - STEP_15M, ticket_state=ts_l)

    sec_s = [c for c in cs if c.get("kind") == "stage_second_entry_hint"]
    sec_l = [c for c in cl if c.get("kind") == "stage_second_entry_hint"]
    assert sec_s and sec_s[0].get("_push") is True
    assert sec_l and sec_l[0].get("_push") is True
    assert "挂限价委托加仓" in sec_s[0]["text"] and "100" in sec_s[0]["text"]
    assert "挂限价委托加仓" in sec_l[0]["text"] and "100" in sec_l[0]["text"]


# ---------------------------------------------------------------------------
# 5 & 6. Neckline retest succeeded (no RS break) -> warn no add;
#        then RS reject (Branch B 35U) + second neckline break -> 3rd notify (market or neckline limit)
# ---------------------------------------------------------------------------
def test_reclaim_warn_and_third_notification_rebreak_both_sides():
    bars_s = [
        _bar(T0 - 2 * STEP_15M, 102.0, 104.0, 101.0, 102.5, 1000.0),  # RS = 104.0
        _bar(T0 - 1 * STEP_15M, 102.5, 102.6, 100.2, 100.4, 1000.0),
        _bar(T0 + 0 * STEP_15M, 100.4, 100.5, 98.8, 99.2, 1000.0),    # break
        # 3 consecutive closes back above neckline 100.0 (not breaking RS 104.0)
        _bar(T0 + 1 * STEP_15M, 99.2, 101.0, 99.1, 100.6, 1000.0),
        _bar(T0 + 2 * STEP_15M, 100.6, 101.5, 100.3, 101.2, 1000.0),
        _bar(T0 + 3 * STEP_15M, 101.2, 102.0, 100.8, 101.6, 1000.0),  # reclaim warn
        # attack RS (high 103.9 near 104.0) and reject (close < open, < RS, < stop)
        _bar(T0 + 4 * STEP_15M, 101.6, 103.9, 101.0, 101.2, 1000.0),  # RS reject -> Branch B 35U
        # second neckline break on close (< 100.0) with volume >= MA20
        _bar(T0 + 5 * STEP_15M, 101.2, 101.3, 98.8, 99.1, 1500.0),    # 3rd notify -> Branch B 30U
    ]
    ts_s, ts_l = {"first_entry_hinted": True}, {"first_entry_hinted": True}
    with mock.patch.object(STF, "_ltf_gate_retest", side_effect=_ok_ltf),          mock.patch.object(STF, "format_size_block", return_value="仓位核算 mock"):
        cs = STF.evaluate_ticket(_short_ticket(), bars_s, cut_ms=T0 - STEP_15M, ticket_state=ts_s)
        cl = STF.evaluate_ticket(_long_ticket(), [_flip_bar(b) for b in bars_s], cut_ms=T0 - STEP_15M, ticket_state=ts_l)

    # Rule 5: reclaim warn
    w_s = [c for c in cs if c.get("kind") == "stage_neck_reclaim_warn"]
    w_l = [c for c in cl if c.get("kind") == "stage_neck_reclaim_warn"]
    assert w_s and w_s[0].get("_push") is True
    assert w_l and w_l[0].get("_push") is True
    for txt in (w_s[0]["text"], w_l[0]["text"]):
        assert "形态仍然有效，但有失效风险，暂不加仓，继续观察右肩" in txt

    # Branch B 35U preserved
    assert [c for c in cs if c.get("kind") == "stage_rs_reject_second_entry"]
    assert [c for c in cl if c.get("kind") == "stage_rs_reject_second_entry"]

    # Rule 6: 3rd notification (Branch B 30U) market or neckline limit
    rb_s = [c for c in cs if c.get("kind") == "stage_rebreak_third_entry"]
    rb_l = [c for c in cl if c.get("kind") == "stage_rebreak_third_entry"]
    assert rb_s and rb_s[0].get("_push") is True
    assert rb_l and rb_l[0].get("_push") is True
    for txt in (rb_s[0]["text"], rb_l[0]["text"]):
        assert "第三次通知" not in txt
        assert "第二次" in txt
        assert "可市价加仓" in txt
        assert "挂限价委托加仓" in txt

    # Rule 7: invalidated not arbitrarily set
    assert not ts_s.get("invalidated")
    assert not ts_l.get("invalidated")


# ---------------------------------------------------------------------------
# 8. Removed suppressions + 12 summary lines (short & long)
# ---------------------------------------------------------------------------
def test_second_notification_15u_not_suppressed_by_quant_gate():
    bars_s = [
        _bar(T0 - 2 * STEP_15M, 102.0, 104.0, 101.0, 102.5),
        _bar(T0 - 1 * STEP_15M, 102.5, 102.6, 100.2, 100.4),
        _bar(T0 + 0 * STEP_15M, 100.4, 100.5, 99.6, 99.8),
        _bar(T0 + 1 * STEP_15M, 99.8, 99.9, 99.6, 99.7),
        _bar(T0 + 2 * STEP_15M, 99.7, 99.9, 99.6, 99.8),
        _bar(T0 + 3 * STEP_15M, 99.8, 99.9, 99.7, 99.85),
    ]
    xs = _short_ticket(entry=99.5)  # close 99.85 >= 99.5 -> near -> stage_first_entry_hint
    xl = _long_ticket(entry=100.5)
    bad_q = {"ok": False, "score": 10, "block_reason": "低周期反向强反攻", "reason_text": "反向动能参考"}
    with mock.patch.object(STF, "_first_entry_quant_gate", return_value=bad_q), \
         mock.patch.object(STF, "format_size_block", return_value="仓位核算 mock"):
        cs = STF.evaluate_ticket(xs, bars_s, cut_ms=T0 - STEP_15M, ticket_state={})
        cl = STF.evaluate_ticket(xl, [_flip_bar(b) for b in bars_s], cut_ms=T0 - STEP_15M, ticket_state={})
    f_s = [c for c in cs if c.get("kind") == "stage_first_entry_hint"]
    f_l = [c for c in cl if c.get("kind") == "stage_first_entry_hint"]
    assert f_s and f_s[0].get("_push") is True
    assert f_l and f_l[0].get("_push") is True
    assert f_s[0]["text"].startswith("概要：本周期收盘站稳颈线外侧，确认有效跌破，建议第一次入场，轻仓（累计可亏上限 ")
    assert f_l[0]["text"].startswith("概要：本周期收盘站稳颈线外侧，确认有效突破，建议第一次入场，轻仓（累计可亏上限 ")


def test_branch_a_30u_emits_regardless_of_high_volume():
    bars_s = [
        _bar(T0 - 2 * STEP_15M, 102.0, 104.0, 101.0, 102.5, 1000.0),
        _bar(T0 - 1 * STEP_15M, 102.5, 102.6, 100.2, 100.4, 1000.0),
        _bar(T0 + 0 * STEP_15M, 100.4, 100.5, 98.8, 99.2, 1000.0),
        _bar(T0 + 1 * STEP_15M, 99.2, 99.5, 98.5, 99.0, 1000.0),
        _bar(T0 + 2 * STEP_15M, 99.0, 99.4, 98.4, 98.9, 1000.0),
        _bar(T0 + 3 * STEP_15M, 98.9, 99.3, 98.2, 98.6, 1000.0),
        # HIGH volume retest touching neckline 100.0 and failing back down
        _bar(T0 + 4 * STEP_15M, 98.6, 100.2, 98.5, 99.8, 2500.0),
        _bar(T0 + 5 * STEP_15M, 99.8, 99.9, 98.0, 98.1, 2200.0),
    ]
    ts_s = {"first_entry_hinted": True, "first_entry_close_ms": T0 + 4 * STEP_15M}
    ts_l = {"first_entry_hinted": True, "first_entry_close_ms": T0 + 4 * STEP_15M}
    with mock.patch.object(STF, "_ltf_gate_retest", side_effect=_ok_ltf), \
         mock.patch.object(STF, "format_size_block", return_value="仓位核算 mock"):
        cs = STF.evaluate_ticket(_short_ticket(), bars_s, cut_ms=T0 - STEP_15M, ticket_state=ts_s)
        cl = STF.evaluate_ticket(_long_ticket(), [_flip_bar(b) for b in bars_s], cut_ms=T0 - STEP_15M, ticket_state=ts_l)
    sec_s = [c for c in cs if c.get("kind") == "stage_second_entry_hint"]
    sec_l = [c for c in cl if c.get("kind") == "stage_second_entry_hint"]
    assert sec_s and sec_s[0].get("_push") is True
    assert sec_l and sec_l[0].get("_push") is True
    assert sec_s[0]["text"].startswith("概要：回攻颈线失败，提示加仓至正式仓（累计可亏上限 ")
    assert sec_l[0]["text"].startswith("概要：回攻颈线失败，提示加仓至正式仓（累计可亏上限 ")


def test_branch_b_30u_second_break_emits_without_prior_35u():
    # Reclaim happens (3 closes above 100.0), price NEVER reaches RS (104.0) so 35U never fires,
    # then price breaks neckline a second time with volume >= MA20 -> 30U MUST still fire!
    bars_s = [
        _bar(T0 - 2 * STEP_15M, 102.0, 104.0, 101.0, 102.5, 1000.0),
        _bar(T0 - 1 * STEP_15M, 102.5, 102.6, 100.2, 100.4, 1000.0),
        _bar(T0 + 0 * STEP_15M, 100.4, 100.5, 98.8, 99.2, 1000.0),
        _bar(T0 + 1 * STEP_15M, 99.2, 101.0, 99.1, 100.6, 1000.0),
        _bar(T0 + 2 * STEP_15M, 100.6, 101.4, 100.3, 101.1, 1000.0),
        _bar(T0 + 3 * STEP_15M, 101.1, 101.6, 100.8, 101.2, 1000.0),  # reclaim warn (well below RS 104)
        _bar(T0 + 4 * STEP_15M, 101.2, 101.3, 98.8, 99.0, 1500.0),    # direct 2nd neckline break!
    ]
    ts_s, ts_l = {"first_entry_hinted": True}, {"first_entry_hinted": True}
    with mock.patch.object(STF, "_ltf_gate_retest", side_effect=_ok_ltf), \
         mock.patch.object(STF, "format_size_block", return_value="仓位核算 mock"):
        cs = STF.evaluate_ticket(_short_ticket(), bars_s, cut_ms=T0 - STEP_15M, ticket_state=ts_s)
        cl = STF.evaluate_ticket(_long_ticket(), [_flip_bar(b) for b in bars_s], cut_ms=T0 - STEP_15M, ticket_state=ts_l)

    assert not [c for c in cs if c.get("kind") == "stage_rs_reject_second_entry"]
    assert not [c for c in cl if c.get("kind") == "stage_rs_reject_second_entry"]
    rb_s = [c for c in cs if c.get("kind") == "stage_rebreak_third_entry"]
    rb_l = [c for c in cl if c.get("kind") == "stage_rebreak_third_entry"]
    # Updated 2026-12-19 per 三栋 20:49 rule: branch-B rebreak add-on requires a prior REAL
    # right-shoulder reject. Without it, no stage_rebreak_third_entry (short & long).
    assert not rb_s
    assert not rb_l


def test_all_12_summary_lines_short_and_long():
    pairs = [
        ("stage_first_entry_hint",
         "概要：本周期收盘站稳颈线外侧，确认有效跌破，建议第一次入场，轻仓（累计可亏上限 10U），可切小周期择时入场，入场价参考 1 浪回调的 0.618。",
         "概要：本周期收盘站稳颈线外侧，确认有效突破，建议第一次入场，轻仓（累计可亏上限 10U），可切小周期择时入场，入场价参考 1 浪回调的 0.618。"),
        ("stage_second_entry_hint",
         "概要：回攻颈线失败，提示加仓至正式仓（累计可亏上限 20U），在颈线价挂限价。",
         "概要：回攻颈线失败，提示加仓至正式仓（累计可亏上限 20U），在颈线价挂限价。"),
        ("stage_third_entry_hint",
         "概要：已跌破前低，确认往目标走，提示第一加仓（累计可亏上限 35U）。",
         "概要：已突破前高，确认往目标走，提示第一加仓（累计可亏上限 35U）。"),
        ("stage_neck_reclaim_warn",
         "概要：连续三根收盘回到颈线内侧，回攻颈线成功，警示，暂不加仓，继续观察右肩。",
         "概要：连续三根收盘回到颈线内侧，回攻颈线成功，警示，暂不加仓，继续观察右肩。"),
        ("stage_retest_success_exit",
         "概要：回攻右肩成功，本笔持仓失败，建议止损离场。",
         "概要：回攻右肩成功，本笔持仓失败，建议止损离场。"),
        ("stage_rs_reject_second_entry",
         "概要：回攻颈线成功，但回攻右肩失败，处于观察阶段，暂不加仓。",
         "概要：回攻颈线成功，但回攻右肩失败，处于观察阶段，暂不加仓。"),
        ("stage_rebreak_third_entry",
         "概要：回攻右肩失败后，第二次跌破颈线，提示加仓至正式仓（累计可亏上限 20U），可市价加仓或在颈线挂限价。",
         "概要：回攻右肩失败后，第二次突破颈线，提示加仓至正式仓（累计可亏上限 20U），可市价加仓或在颈线挂限价。"),
        ("stage_fourth_entry_hint",
         "概要：已跌破前低，提示第二次重仓加仓（累计可亏上限 50U）。",
         "概要：已突破前高，提示第二次重仓加仓（累计可亏上限 50U）。"),
        ("stage_fib_1.0",
         "概要：已到斐波那契 1.0，可作为止盈参考。",
         "概要：已到斐波那契 1.0，可作为止盈参考。"),
        ("stage_fib_1.272",
         "概要：已到斐波那契 1.272，可作为止盈参考。",
         "概要：已到斐波那契 1.272，可作为止盈参考。"),
        ("stage_fib_1.618",
         "概要：已到斐波那契 1.618，可作为止盈参考。",
         "概要：已到斐波那契 1.618，可作为止盈参考。"),
    ]
    for kind, exp_s, exp_l in pairs:
        s = STF._summary_for_stage(kind, "阶段", "当前")
        assert s == exp_s, (kind, s)
        assert STF._long_text(s) == exp_l, (kind, STF._long_text(s))
