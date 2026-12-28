"""Right-shoulder defense pierced after neck break terminates that RS-version ticket.

Regression for OKX PIEVERSE-USDT-SWAP 15m IHS long (head 2026-12-28 16:15, RS 19:15 low 4.4594,
neck break 19:45): the 20:30 bar low 4.4573 pierced the RS defense, yet 22:00/22:15 still
triggered stage_fib_1.0 / stage_first_entry_hint on the dead RS.
"""
from __future__ import annotations

import sys
from pathlib import Path
from unittest import mock

import pytest

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
import stage_tracking_followup as S  # noqa: E402

STEP = 900_000
PV_X = {'event_id': 'evt-bc4ed176521e44f3903762b73a707389f37de63232fef3862ba3452925ff8765', 'signal_id': 'ihs-long|okx|PIEVERSE-USDT-SWAP|15m|2026-12-28 16:15|2026-12-28 19:15', 'exchange': 'okx', 'symbol': 'PIEVERSE-USDT-SWAP', 'tf': '15m', 'step': 900000, 'side': 'long', 'pattern': 'ihs', 'source': 'main_scan', 't1': 1798423200000, 'y1': 4.5911, 't2': 1798449300000, 'y2': 4.555, 'tb': 1798458300000, 'rs_t': 1798456500000, 'L_ms': 1798419600000, 'stop': 4.437310714285714, 'entry': 4.5425517241379305, 'tp1': 4.681731034482758, 'tp2': 4.751320689655172, 'rs': 4.4594, 'rs_low': 4.4594, 'head_low': 4.4208, 'valid_until_shanghai': '2026-12-29 02:15', 'delivered_ms': 1798459602561, 'notification_id': 'notification-46b2bc92be064b6bbd683bd335e18a0d', 'neck_note': 'ihs_row', 'fib_ext': {'1.0': 4.5935999999999995, '1.272': 4.630102399999999, '1.618': 4.676535599999999, '2.0': 4.727799999999999}, 'L': 1420, 'H': 1449, 'R': 1461, 'lt': 1424, 'rt': 1453, 'break_i': 1463, 'H_ms': 1798445700000, 'R_ms': 1798456500000, 'sym_span_left': 15, 'sym_span_head': 29, 'sym_span_right': 10, 'pattern_cull': False, 'H_time': '2026-12-28 16:15', 'R_time': '2026-12-28 19:15', 'L_time': '2026-12-28 09:00', 'htf_supports_long': True, 'htf_mode': 'downtrend_broken', 'htf_reason': '高周期下跌后的破坏：近端谷值之后已突破谷值前摆动高点', 'htf_support_mode': 'downtrend_broken', 'htf_support_reason': '高周期下跌后的破坏：近端谷值之后已突破谷值前摆动高点', 'htf_ema_bias': '', 'htf_align_state': '', 'htf_align_text': '', 'htf_align_tf': ''}
PV_BARS = [[1798421400000, 4.5308, 4.5783, 4.5308, 4.5441, 6685.4], [1798422300000, 4.5441, 4.5769, 4.5286, 4.5715, 5337.8], [1798423200000, 4.5715, 4.5911, 4.5368, 4.5529, 6473.4], [1798424100000, 4.5529, 4.5529, 4.5114, 4.5331, 6079.8], [1798425000000, 4.5336, 4.5545, 4.51, 4.5334, 5487.8], [1798425900000, 4.5335, 4.5424, 4.5145, 4.5161, 3097.8], [1798426800000, 4.5162, 4.5552, 4.5156, 4.5491, 4382.8], [1798427700000, 4.5504, 4.5573, 4.5217, 4.5449, 3966.0], [1798428600000, 4.5448, 4.562, 4.5406, 4.5576, 3507.4], [1798429500000, 4.557, 4.5665, 4.5095, 4.5168, 5507.3], [1798430400000, 4.5171, 4.5631, 4.4955, 4.561, 7679.0], [1798431300000, 4.5609, 4.561, 4.504, 4.531, 4468.9], [1798432200000, 4.5313, 4.5683, 4.5204, 4.5533, 6070.2], [1798433100000, 4.5535, 4.5604, 4.5271, 4.5312, 3353.8], [1798434000000, 4.531, 4.5414, 4.5051, 4.5244, 5050.2], [1798434900000, 4.5241, 4.5296, 4.4924, 4.4981, 6838.5], [1798435800000, 4.4994, 4.521, 4.45, 4.4684, 16059.2], [1798436700000, 4.4676, 4.499, 4.4597, 4.4859, 9160.7], [1798437600000, 4.4856, 4.547, 4.4802, 4.5406, 10764.3], [1798438500000, 4.5402, 4.5414, 4.5064, 4.5119, 6027.8], [1798439400000, 4.5115, 4.52, 4.4864, 4.5061, 4454.9], [1798440300000, 4.5061, 4.523, 4.4918, 4.4961, 4457.3], [1798441200000, 4.4962, 4.543, 4.4962, 4.515, 12121.4], [1798442100000, 4.515, 4.525, 4.5015, 4.5078, 6795.5], [1798443000000, 4.5099, 4.52, 4.48, 4.493, 3774.5], [1798443900000, 4.493, 4.4945, 4.441, 4.4503, 11758.1], [1798444800000, 4.4502, 4.4761, 4.4405, 4.475, 6895.3], [1798445700000, 4.4759, 4.492, 4.4208, 4.4702, 15470.7], [1798446600000, 4.4713, 4.4786, 4.4544, 4.4587, 6497.7], [1798447500000, 4.4572, 4.5278, 4.4459, 4.4926, 11707.5], [1798448400000, 4.4921, 4.5255, 4.4779, 4.5102, 9281.1], [1798449300000, 4.509, 4.555, 4.5026, 4.5416, 11547.0], [1798450200000, 4.5413, 4.5466, 4.496, 4.4965, 5496.7], [1798451100000, 4.496, 4.526, 4.4921, 4.5192, 2822.1], [1798452000000, 4.5196, 4.5384, 4.4964, 4.5176, 6180.2], [1798452900000, 4.518, 4.5189, 4.4895, 4.5026, 3828.6], [1798453800000, 4.5009, 4.5182, 4.487, 4.5175, 4291.8], [1798454700000, 4.518, 4.5395, 4.4971, 4.5029, 4044.2], [1798455600000, 4.5035, 4.5054, 4.465, 4.4769, 6934.5], [1798456500000, 4.4768, 4.5099, 4.4594, 4.5028, 5450.9], [1798457400000, 4.5029, 4.5442, 4.4879, 4.5346, 8244.6], [1798458300000, 4.5345, 4.5586, 4.5229, 4.547, 9477.8], [1798459200000, 4.5477, 4.5621, 4.4794, 4.5093, 12877.1], [1798460100000, 4.5094, 4.515, 4.4811, 4.483, 6790.5], [1798461000000, 4.483, 4.4999, 4.4573, 4.4817, 7111.7], [1798461900000, 4.4818, 4.5065, 4.4818, 4.4954, 6338.0], [1798462800000, 4.4954, 4.5067, 4.4896, 4.5042, 2758.2], [1798463700000, 4.5036, 4.508, 4.4882, 4.501, 3091.8], [1798464600000, 4.501, 4.5257, 4.4943, 4.5114, 6222.6], [1798465500000, 4.5122, 4.5528, 4.5006, 4.5417, 10959.9], [1798466400000, 4.541, 4.6179, 4.5191, 4.5909, 22035.3], [1798467300000, 4.5892, 4.5972, 4.5502, 4.5558, 8874.4], [1798468200000, 4.5556, 4.5834, 4.543, 4.5793, 5877.0], [1798469100000, 4.5793, 4.5844, 4.5322, 4.5445, 5309.6], [1798470000000, 4.5445, 4.6118, 4.5445, 4.6027, 9126.1], [1798470900000, 4.6025, 4.6025, 4.5526, 4.5694, 5912.9], [1798471800000, 4.5697, 4.5865, 4.5125, 4.5387, 7740.1], [1798472700000, 4.5364, 4.5747, 4.5302, 4.5517, 4689.2], [1798473600000, 4.5518, 4.565, 4.4803, 4.5521, 16613.0]]
PV_BREACH_OPEN = 1798461000000  # 2026-12-28 20:30 CST


def _kinds(c):
    return [k["kind"] for k in c]


def _offline():
    return mock.patch.object(S, "_t86_resolve_live_ltf_and_ticker", return_value=(None, None))


def _eval(x, bars, ts):
    with _offline(), mock.patch.object(S, "format_size_block", return_value="sizing mock"):
        return S.evaluate_ticket(dict(x), [list(b) for b in bars], 0, ts)


def _upto(bars, open_ms):
    return [b for b in bars if b[0] <= open_ms]


def test_pieverse_baseline_reproduces_bug_when_gate_off(monkeypatch):
    monkeypatch.setenv("HS_RS_BREACH_INVALIDATE_GATE", "0")
    ts = {}
    kinds = _kinds(_eval(PV_X, PV_BARS, ts))
    assert "stage_first_entry_hint" in kinds and "stage_fib_1.0" in kinds, kinds
    assert not ts.get("rs_breach_invalidated")


def test_pieverse_ihs_rs_breach_terminates_ticket_and_blocks_later_stages(monkeypatch):
    monkeypatch.delenv("HS_RS_BREACH_INVALIDATE_GATE", raising=False)
    ts = {}
    cands = _eval(PV_X, PV_BARS, ts)
    kinds = _kinds(cands)
    breach_close = PV_BREACH_OPEN + STEP
    for c in cands:
        assert S._cand_confirm_ms(c) < breach_close, (c["kind"], S._cand_confirm_ms(c))
    assert "stage_first_entry_hint" not in kinds, kinds
    assert "stage_fib_1.0" not in kinds, kinds
    assert ts["rs_breach_invalidated"] is True
    assert ts["rs_breach_bar_ms"] == PV_BREACH_OPEN
    assert ts["rs_breach_rs_price"] == 4.4594
    assert ts["rs_breach_extreme"] == 4.4573
    assert ts["rs_breach_version"] == {"rs_t": PV_X["rs_t"], "rs": 4.4594}
    assert ts["rs_breach_locks_head"] is False
    assert ts["closed"] is True and ts["closed_reason"] == S.RS_BREACH_TERMINAL_REASON
    assert _eval(PV_X, PV_BARS, ts) == []


def test_pieverse_before_breach_bar_not_terminated(monkeypatch):
    monkeypatch.delenv("HS_RS_BREACH_INVALIDATE_GATE", raising=False)
    ts = {}
    _eval(PV_X, _upto(PV_BARS, PV_BREACH_OPEN - STEP), ts)  # through 20:15
    assert not ts.get("rs_breach_invalidated")
    assert not ts.get("closed")


def test_intermediate_bar_breach_detected_not_only_latest_bar(monkeypatch):
    monkeypatch.delenv("HS_RS_BREACH_INVALIDATE_GATE", raising=False)
    bars = _upto(PV_BARS, 1798467300000)
    assert bars[-1][3] > 4.4594
    b = S.find_rs_breach_after_neck_break(PV_X, bars)
    assert b and b["bar_ms"] == PV_BREACH_OPEN


def test_equal_touch_of_rs_is_not_breach():
    bars = [list(b) for b in PV_BARS]
    for b in bars:
        if b[0] > PV_X["tb"] and b[3] < 4.4594:
            b[3] = 4.4594
    assert S.find_rs_breach_after_neck_break(PV_X, bars) is None


def test_break_bar_itself_is_not_after_neck_break():
    bars = [list(b) for b in PV_BARS if b[0] <= PV_X["tb"]]
    bars[-1][3] = 4.0
    assert S.find_rs_breach_after_neck_break(PV_X, bars) is None


PIV = 9.0


def _short_x():
    s = dict(PV_X)
    s.update(event_id="evt-short-mirror", signal_id="hs|okx|MIRROR|15m|x", side="short", pattern="hs")
    for k in ("y1", "y2", "stop", "entry", "tp1", "tp2", "rs"):
        s[k] = PIV - float(PV_X[k])
    s["rs_high"] = s["rs"]
    s.pop("rs_low", None)
    s["fib_ext"] = {k: PIV - v for k, v in PV_X["fib_ext"].items()}
    return s


def _short_bars():
    return [[b[0], PIV - b[1], PIV - b[3], PIV - b[2], PIV - b[4], b[5]] for b in PV_BARS]


def test_short_mirror_baseline_when_gate_off(monkeypatch):
    monkeypatch.setenv("HS_RS_BREACH_INVALIDATE_GATE", "0")
    kinds = _kinds(_eval(_short_x(), _short_bars(), {}))
    assert "stage_first_entry_hint" in kinds or "stage_fib_1.0" in kinds, kinds


def test_short_mirror_intermediate_high_above_rs_terminates(monkeypatch):
    monkeypatch.delenv("HS_RS_BREACH_INVALIDATE_GATE", raising=False)
    x = _short_x()
    bars = _short_bars()
    b = S.find_rs_breach_after_neck_break(x, bars)
    assert b and b["bar_ms"] == PV_BREACH_OPEN and b["side"] == "short"
    assert b["extreme"] == pytest.approx(PIV - 4.4573) and b["rs"] == pytest.approx(PIV - 4.4594)
    ts = {}
    cands = _eval(x, bars, ts)
    kinds = _kinds(cands)
    assert "stage_first_entry_hint" not in kinds and "stage_fib_1.0" not in kinds, kinds
    for c in cands:
        assert S._cand_confirm_ms(c) < PV_BREACH_OPEN + STEP
    assert ts["rs_breach_invalidated"] is True and ts["closed"] is True


def test_short_equal_high_touch_not_breach():
    x = _short_x()
    rs = PIV - 4.4594
    bars = _short_bars()
    for b in bars:
        if b[0] > x["tb"] and b[2] > rs:
            b[2] = rs
    assert S.find_rs_breach_after_neck_break(x, bars) is None


def test_same_head_new_right_shoulder_ticket_is_independent(monkeypatch):
    monkeypatch.delenv("HS_RS_BREACH_INVALIDATE_GATE", raising=False)
    old_state = {}
    _eval(PV_X, PV_BARS, old_state)
    assert old_state["closed"] is True
    shift = 8 * STEP
    new_x = dict(PV_X, event_id="evt-pieverse-new-rs",
                 signal_id="ihs-long|okx|PIEVERSE-USDT-SWAP|15m|2026-12-28 16:15|2026-12-28 21:15",
                 rs_t=PV_X["rs_t"] + shift, tb=PV_X["tb"] + shift, R_time="2026-12-28 21:15")
    new_x["rs"] = new_x["rs_low"] = 4.40
    state = {PV_X["event_id"]: old_state}
    new_state = dict(state.get(new_x["event_id"]) or {})
    _eval(new_x, PV_BARS, new_state)
    assert not new_state.get("rs_breach_invalidated")
    assert not new_state.get("closed")
    assert state[PV_X["event_id"]]["closed"] is True
    assert S.find_rs_breach_after_neck_break(new_x, PV_BARS) is None


def test_gate_switch_off_restores_previous_behaviour(monkeypatch):
    monkeypatch.delenv("HS_RS_BREACH_INVALIDATE_GATE", raising=False)
    ts = {}
    _eval(PV_X, PV_BARS, ts)
    assert ts["closed"] is True
    monkeypatch.setenv("HS_RS_BREACH_INVALIDATE_GATE", "0")
    kinds = _kinds(_eval(PV_X, PV_BARS, ts))
    assert "stage_first_entry_hint" in kinds and "stage_fib_1.0" in kinds, kinds
    assert ts.get("closed_reason") != S.RS_BREACH_TERMINAL_REASON


def test_gate_default_on_and_off_values(monkeypatch):
    monkeypatch.delenv("HS_RS_BREACH_INVALIDATE_GATE", raising=False)
    assert S.rs_breach_invalidate_gate_enabled()
    assert S.rs_breach_invalidate_gate_enabled({"HS_RS_BREACH_INVALIDATE_GATE": "1"})
    assert not S.rs_breach_invalidate_gate_enabled({"HS_RS_BREACH_INVALIDATE_GATE": "0"})
