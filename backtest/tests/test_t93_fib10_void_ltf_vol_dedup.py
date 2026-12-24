"""T-93: fib 1.0 missed-notice close, HTF/LTF division,
terminal closed state, sender-side dedup/ordering/mutex, dynamic chart_spec window,
LTF counter-attack volume vs right-shoulder avg, and early TP/breakeven guidance.
"""
from __future__ import annotations

import datetime as dt
import json
import sys
import tempfile
from pathlib import Path
from unittest import mock

import pytest

BT = Path(__file__).resolve().parents[1]
if str(BT) not in sys.path:
    sys.path.insert(0, str(BT))

import merge_stage_state as MSS
import stage_tracking_followup as STF

STEP15 = 900_000
STEP5 = 300_000


def _cst(h: int, m: int = 0, day: int = 20) -> int:
    return int(dt.datetime(2026, 12, day, h, m, tzinfo=STF.NRT.CST).timestamp() * 1000)


def _gram_short_ticket(**overrides) -> dict:
    tb = _cst(1, 15)
    base = dict(
        event_id="evt-gram-t93-short",
        signal_id="okx|GRAM-USDT-SWAP|15m|2026-12-20 00:00|可入场",
        exchange="okx",
        symbol="GRAM-USDT-SWAP",
        tf="15m",
        step=STEP15,
        side="short",
        pattern="hs",
        t1=_cst(22, 0, day=19),
        y1=0.7580,
        t2=_cst(0, 15),
        y2=0.75915,
        tb=tb,
        rs_t=_cst(0, 45),
        L_ms=_cst(21, 0, day=19),
        stop=0.768829,
        entry=0.75915,
        tp1=0.7455,
        tp2=0.738675,
        rs=0.7668,
        fib_ext={"1.0": 0.7542, "1.272": 0.7507728, "1.618": 0.7464, "2.0": 0.7416},
        source="main_scan",
        notification_id="notification-gram-t93",
        valid_until_shanghai="2026-12-20 08:00",
        chart_spec={
            "v": 1,
            "compact": True,
            "side": "short",
            "pattern": "hs",
            "tf": "15m",
            "tf_label": "15m",
            "n_bars": 300,
            "first_open_ms": None,
            "last_open_ms": _cst(2, 15),
            "idx_ms": {"L": _cst(21, 0, day=19), "H": _cst(23, 0, day=19), "R": _cst(0, 45)},
            "y1": 0.7580,
            "y2": 0.75915,
            "display": {
                "exchange": "okx",
                "symbol": "GRAM-USDT-SWAP",
                "side": "short",
                "pattern": "hs",
                "stop": 0.768829,
                "official_entry": 0.75915,
                "target_1h": 0.7455,
                "target_15h": 0.738675,
            },
        },
    )
    base.update(overrides)
    return base


def _mirror_price(p: float, piv: float = 1.50) -> float:
    return round(piv - p, 8)


def _mirror_bar(b: list, piv: float = 1.50) -> list:
    return [b[0], _mirror_price(b[1], piv), _mirror_price(b[3], piv), _mirror_price(b[2], piv), _mirror_price(b[4], piv), b[5]]


def _gram_long_ticket(piv: float = 1.50, **overrides) -> dict:
    s = _gram_short_ticket()
    base = dict(
        event_id="evt-gram-t93-long",
        signal_id="ihs-long|okx|GRAM-USDT-SWAP|15m|2026-12-20 00:00|可入场",
        exchange="okx",
        symbol="GRAM-USDT-SWAP",
        tf="15m",
        step=STEP15,
        side="long",
        pattern="ihs",
        t1=s["t1"],
        y1=_mirror_price(s["y1"], piv),
        t2=s["t2"],
        y2=_mirror_price(s["y2"], piv),
        tb=s["tb"],
        rs_t=s["rs_t"],
        L_ms=s["L_ms"],
        stop=_mirror_price(s["stop"], piv),
        entry=_mirror_price(s["entry"], piv),
        tp1=_mirror_price(s["tp1"], piv),
        tp2=_mirror_price(s["tp2"], piv),
        rs=_mirror_price(s["rs"], piv),
        rs_low=_mirror_price(s["rs"], piv),
        fib_ext={k: _mirror_price(v, piv) for k, v in s["fib_ext"].items()},
        source="main_scan",
        notification_id="notification-gram-t93-long",
        valid_until_shanghai="2026-12-20 08:00",
    )
    base.update(overrides)
    return base


def _gram_pre_bars() -> list[list]:
    # Right shoulder rising leg: 00:15 -> 00:45 (avg 15m vol = 28578 => 5m equiv = 9526)
    return [
        [_cst(0, 15), 0.7592, 0.7615, 0.7590, 0.7610, 28578.0],
        [_cst(0, 30), 0.7610, 0.7645, 0.7608, 0.7640, 28578.0],
        [_cst(0, 45), 0.7640, 0.7668, 0.7630, 0.7645, 28578.0],
        [_cst(1, 0), 0.7645, 0.7650, 0.7600, 0.7605, 25000.0],
    ]


# ---------------------------------------------------------------------------
# 1. 未入场先触及斐波那契 1.0 → 关票 + 仅 1 次极简已错失提示（HS & IHS 镜像）
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("side", ["short", "long"])
def test_gram_unentered_hits_fib10_before_valid_break_silent_void(side):
    bars_short = _gram_pre_bars() + [
        [_cst(1, 15), 0.7605, 0.7608, 0.7570, 0.7580, 30000.0],  # break bar
        [_cst(1, 30), 0.7580, 0.7582, 0.7450, 0.7460, 40000.0],  # hits core fib 1.0 / TP1 (0.7455)!
        [_cst(1, 45), 0.7540, 0.7545, 0.7494, 0.7510, 60000.0],  # hits fib 1.272!
        [_cst(2, 0), 0.7510, 0.7560, 0.7495, 0.7550, 45000.0],
        [_cst(2, 15), 0.7550, 0.7565, 0.7545, 0.7555, 20000.0],  # 3-close away from neck
        [_cst(3, 15), 0.7590, 0.7625, 0.7588, 0.7619, 30000.0],  # later rebound
        [_cst(4, 30), 0.7650, 0.7670, 0.7645, 0.7669, 35000.0],  # later RS break
    ]
    if side == "short":
        x = _gram_short_ticket()
        bars = bars_short
    else:
        x = _gram_long_ticket()
        bars = [_mirror_bar(b) for b in bars_short]

    ts = {}
    with mock.patch.object(STF, "format_size_block", return_value="仓位核算"):
        cands = STF.evaluate_ticket(x, bars, _cst(0, 0), ts)
    kinds = [c["kind"] for c in cands]
    assert kinds == ["missed_fib10_notice"], f"{side}: expected one missed notice, got {kinds}"
    text = cands[0].get("text") or ""
    assert "未入场先触 fib 1.0 已错失不追单" in text
    assert "杠杆" not in text and "开仓数量" not in text
    assert ts.get("closed") is True
    assert ts.get("closed_reason") == "missed_reached_fib10"
    assert ts.get("terminal_reason") == "missed_reached_fib10"
    assert ts.get("no_more_entry") is True
    assert ts.get("reached_fib10") is True

    # Subsequent evaluation stays silent
    with mock.patch.object(STF, "format_size_block", return_value="仓位核算"):
        cands2 = STF.evaluate_ticket(x, bars, _cst(0, 0), ts)
    assert cands2 == []


def test_unentered_after_three_close_left_hits_fib10_later_silent_void():
    x = _gram_short_ticket()
    # Round 1: 3-close away from neck, NOT yet reaching fib 1.0 (0.7542)
    bars1 = _gram_pre_bars() + [
        [_cst(1, 15), 0.7605, 0.7608, 0.7575, 0.7580, 30000.0],
        [_cst(1, 30), 0.7580, 0.7585, 0.7565, 0.7570, 28000.0],
        [_cst(1, 45), 0.7570, 0.7575, 0.7558, 0.7562, 26000.0],
        [_cst(2, 0), 0.7562, 0.7565, 0.7550, 0.7555, 25000.0],
    ]
    ts = {}
    with mock.patch.object(STF, "format_size_block", return_value="仓位核算"):
        c1 = STF.evaluate_ticket(x, bars1, _cst(0, 0), ts)
    assert any(c["kind"] == "stage_three_close_left" for c in c1)
    assert not ts.get("closed")
    assert not ts.get("first_entry_hinted")

    # Round 2: price reaches fib 1.0 while still unentered -> close + one missed notice
    bars2 = bars1 + [
        [_cst(2, 15), 0.7555, 0.7556, 0.7450, 0.7460, 35000.0],
    ]
    with mock.patch.object(STF, "format_size_block", return_value="仓位核算"):
        c2 = STF.evaluate_ticket(x, bars2, _cst(0, 0), ts)
    assert [c["kind"] for c in c2] == ["missed_fib10_notice"], [c["kind"] for c in c2]
    assert "已错失不追单" in (c2[0].get("text") or "")
    assert ts.get("closed") is True
    assert ts.get("closed_reason") == "missed_reached_fib10"


# ---------------------------------------------------------------------------
# 2. 已入场未到 TP1 触及 fib 1.0 → 给部分止盈 / 移保本 / 放量实体反攻落袋指引
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("side", ["short", "long"])
def test_entered_hits_fib10_emits_early_tp_and_breakeven_guidance(side):
    bars_short = _gram_pre_bars() + [
        [_cst(1, 15), 0.7605, 0.7608, 0.7585, 0.7590, 30000.0],
        [_cst(1, 30), 0.7590, 0.7592, 0.7555, 0.7560, 28000.0],
        [_cst(1, 45), 0.7560, 0.7562, 0.7530, 0.7540, 32000.0],  # touches fib 1.0 (0.7542)
    ]
    if side == "short":
        x = _gram_short_ticket()
        bars = bars_short
    else:
        x = _gram_long_ticket()
        bars = [_mirror_bar(b) for b in bars_short]

    ts = {"valid_break_confirmed": True, "valid_break_confirm_ms": _cst(1, 30), "first_entry_hinted": True}
    with mock.patch.object(STF, "format_size_block", return_value="仓位核算"):
        cands = STF.evaluate_ticket(x, bars, _cst(0, 0), ts)
    fib1 = [c for c in cands if c["kind"] == "stage_fib_1.0"]
    assert len(fib1) == 1
    txt = fib1[0]["text"]
    assert "部分止盈" in txt
    assert "移至保本" in txt
    assert "放量实体" in txt and "全平保利润" in txt
    assert "官方 TP1/TP2" in txt and "底线不动" in txt
    assert "保证金" not in txt


# ---------------------------------------------------------------------------
# 3. 主周期破站回线触发建议全平 → 立即置 closed=True，停止后续所有推送
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("side", ["short", "long"])
def test_htf_reclaim_early_exit_closes_ticket_and_stops_subsequent_pushes(side):
    bars_step1_short = _gram_pre_bars() + [
        [_cst(1, 15), 0.7605, 0.7608, 0.7585, 0.7590, 30000.0],
        [_cst(1, 30), 0.7590, 0.7591, 0.7575, 0.7585, 25000.0],
        [_cst(1, 45), 0.7585, 0.7590, 0.7575, 0.7582, 24000.0],
        [_cst(2, 0), 0.7582, 0.7588, 0.7575, 0.7580, 22000.0],
        # 03:15 15m closes at 0.7619 > reclaim line (~0.76005) -> HTF full_exit!
        [_cst(3, 15), 0.7585, 0.7622, 0.7580, 0.7619, 32000.0],
    ]
    bars_step2_short = bars_step1_short + [
        # Subsequent bars at 03:30..04:30 that previously spammed 6 extra notices
        [_cst(3, 30), 0.7619, 0.7635, 0.7615, 0.7626, 28000.0],
        [_cst(3, 45), 0.7626, 0.7666, 0.7620, 0.7653, 50000.0],
        [_cst(4, 0), 0.7653, 0.7673, 0.7610, 0.7616, 40000.0],
        [_cst(4, 30), 0.7616, 0.7669, 0.7615, 0.7669, 38000.0],
    ]
    ltf_short = [
        [_cst(3, 30), 0.7619, 0.7630, 0.7615, 0.7628, 12000.0],
        [_cst(3, 35), 0.7628, 0.7638, 0.7625, 0.7635, 13000.0],
        [_cst(3, 55), 0.7625, 0.7666, 0.7622, 0.7653, 51635.0],
    ]
    if side == "short":
        x = _gram_short_ticket(_ltf_bars=ltf_short)
        bars1, bars2 = bars_step1_short, bars_step2_short
    else:
        x = _gram_long_ticket(_ltf_bars=[_mirror_bar(b) for b in ltf_short])
        bars1 = [_mirror_bar(b) for b in bars_step1_short]
        bars2 = [_mirror_bar(b) for b in bars_step2_short]

    ts = {
        "valid_break_confirmed": True,
        "valid_break_confirm_ms": _cst(2, 15),
        "first_entry_hinted": True,
        "first_entry_close_ms": _cst(2, 15),
    }
    with mock.patch.object(STF, "format_size_block", return_value="仓位核算"):
        cands1 = STF.evaluate_ticket(x, bars1, _cst(0, 0), ts)

    kinds1 = [c["kind"] for c in cands1]
    assert "stage_reclaim_early_exit" in kinds1, kinds1
    # T-98（三栋 2026-12-20 17:00 t662s3242）：主周期破站回线只提醒已入场减仓/离场，不再置整票终态关闭
    assert not ts.get("closed"), f"{side}: HTF reclaim-line close must NOT mark ticket terminal closed"
    txt_exit = next(c["text"] for c in cands1 if c["kind"] == "stage_reclaim_early_exit")
    assert "空仓" in txt_exit and "右肩" in txt_exit

    # Ticket stays open so subsequent bars can track RS retest / RS break, and ONLY closes when RS is breached
    bars_rs_break_short = bars_step2_short + [
        # 04:45 15m closes at 0.7720 > RS 0.7689 -> truly breaks right shoulder -> terminal closed!
        [_cst(4, 45), 0.7669, 0.7730, 0.7665, 0.7720, 60000.0],
    ]
    bars_rs = bars_rs_break_short if side == "short" else [_mirror_bar(b) for b in bars_rs_break_short]
    with mock.patch.object(STF, "format_size_block", return_value="仓位核算"):
        STF.evaluate_ticket(x, bars_rs, _cst(0, 0), ts)
    assert ts.get("closed") is True, f"{side}: breaking right shoulder must mark ticket terminal closed"
    assert STF.evaluate_ticket(x, bars_rs, _cst(0, 0), ts) == []


# ---------------------------------------------------------------------------
# 4. 发送端幂等去重 (ticket_id, kind, bar_open_ms) + 同棒离场互斥 + 同轮排序串行
# ---------------------------------------------------------------------------
def test_sender_dedup_same_bar_exit_mutex_and_serial_ordering():
    x = _gram_short_ticket()
    c_fib = STF.build_stage_candidate(
        kind="stage_fib_1.0", x=x, stage="第一指引位（斐波那契1.0）", entry_hint="第一次入场",
        situation="fib1", body="fib1", confirm_close_ms=_cst(2, 15), extra_key="02:00",
    )
    c_entry = STF.build_stage_candidate(
        kind="stage_first_entry_hint", x=x, stage="提示第一次入场（轻仓，可亏15）", entry_hint="第一次入场",
        situation="entry", body="entry", confirm_close_ms=_cst(2, 30), extra_key="02:15",
    )
    c_exit_low = STF.build_stage_candidate(
        kind="stage_retest_success_exit", x=x, stage="建议离场", entry_hint="不再入场",
        situation="retest exit", body="retest exit", confirm_close_ms=_cst(4, 45), extra_key="1|03:15",
    )
    c_exit_high = STF.build_stage_candidate(
        kind="stage_rs_reclaim_exit", x=x, stage="建议离场", entry_hint="不再入场",
        situation="rs exit", body="rs exit", confirm_close_ms=_cst(4, 45), extra_key="rs_exit|04:30",
    )
    # Duplicate of c_exit_high with different extra_key on same bar
    c_exit_dup = STF.build_stage_candidate(
        kind="stage_rs_reclaim_exit", x=x, stage="建议离场", entry_hint="不再入场",
        situation="rs exit dup", body="rs exit dup", confirm_close_ms=_cst(4, 45), extra_key="alt_key|04:30",
    )

    ordered = STF.order_and_dedup_stage_candidates(
        [c_fib, c_exit_low, c_entry, c_exit_high, c_exit_dup],
        ticket_id=x["event_id"],
        step_ms=STEP15,
    )
    kinds = [c["kind"] for c in ordered]
    assert kinds == ["stage_first_entry_hint", "stage_fib_1.0", "stage_rs_reclaim_exit"], kinds

    # Persistent _emit dedup across different extra_key for same (ticket_id, kind, bar_open_ms)
    with tempfile.TemporaryDirectory() as td:
        tdp = Path(td)
        state = {"emitted": {}, "tickets": {}, "delivered_tickets": {}}
        report = {"run_at": "2026-12-20T04:46:00+08:00", "new_candidates": [], "recorded_only": [], "enqueued": [], "errors": []}
        wake_q = []
        with mock.patch.object(STF, "OUT_DIR", tdp):
            m1 = STF._emit(None, state, report, wake_q, dict(c_exit_high))
            m2 = STF._emit(None, state, report, wake_q, dict(c_exit_dup))
        assert m1 is not None
        assert m2 is None, "Duplicate (ticket_id, kind, bar_open_ms) must be suppressed by _emit"
        assert len(state.get("sent_dedup_keys") or {}) == 1

    # merge_stage_state preserves sent_dedup_keys and closed flags monotonically
    merged = MSS.merge(
        {"emitted": {}, "tickets": {"t1": {"closed": True, "closed_reason": "htf_reclaim_early_exit"}}, "sent_dedup_keys": {"k1": {"push": True}}},
        {"emitted": {}, "tickets": {"t1": {"first_entry_hinted": True}}, "sent_dedup_keys": {"k2": {"push": True}}},
    )
    assert merged["tickets"]["t1"]["closed"] is True
    assert merged["tickets"]["t1"]["closed_reason"] == "htf_reclaim_early_exit"
    assert set(merged["sent_dedup_keys"].keys()) == {"k1", "k2"}


# ---------------------------------------------------------------------------
# 5. chart_spec.last_open_ms 动态刷新到最新收盘 K 线且不改原锚点
# ---------------------------------------------------------------------------
def test_chart_spec_last_open_ms_dynamically_refreshes_without_altering_anchors():
    x = _gram_short_ticket()
    orig_idx = dict(x["chart_spec"]["idx_ms"])
    orig_stop = x["chart_spec"]["display"]["stop"]
    orig_tp1 = x["chart_spec"]["display"]["target_1h"]
    bars = _gram_pre_bars() + [
        [_cst(1, 15), 0.7605, 0.7608, 0.7585, 0.7590, 30000.0],
        [_cst(3, 30), 0.7610, 0.7625, 0.7605, 0.7620, 28000.0],
    ]
    c = STF.build_stage_candidate(
        kind="stage_reclaim_early_exit", x=x, stage="建议离场", entry_hint="禁加仓",
        situation="exit", body="exit", confirm_close_ms=_cst(3, 45), extra_key="03:30",
    )
    STF.attach_stage_chart_spec(x, [c], bars=bars)
    spec = c["chart_spec"]
    assert spec["last_open_ms"] >= _cst(3, 30), f"expected >= 03:30, got {spec['last_open_ms']}"
    assert spec["last_open_ms"] > _cst(2, 15)
    assert spec["idx_ms"] == orig_idx
    assert spec["y1"] == x["y1"] and spec["y2"] == x["y2"]
    assert spec["display"]["stop"] == orig_stop
    assert spec["display"]["target_1h"] == orig_tp1


# ---------------------------------------------------------------------------
# 6. 小周期反攻量能对比右肩均量（>=1.5x 且实体站稳 → 强放量反攻警示，严禁标回攻失败）
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("side", ["short", "long"])
def test_ltf_strong_vol_vs_rs_avg_never_labeled_rs_reject(side):
    # Right shoulder 5m avg volume = 9526
    ltf_rs_leg = [
        [_cst(0, 15) + i * STEP5, 0.7595, 0.7620, 0.7592, 0.7615, 9526.0]
        for i in range(9)
    ]
    # Post-break LTF sequence: 3 closes above neck -> then strong volume (5.42x) bullish bar near RS 0.7668
    ltf_attack_short = ltf_rs_leg + [
        [_cst(2, 30), 0.7595, 0.7612, 0.7594, 0.7610, 12800.0],
        [_cst(2, 35), 0.7610, 0.7625, 0.7608, 0.7622, 13200.0],
        [_cst(2, 40), 0.7622, 0.7636, 0.7620, 0.7635, 13500.0],  # 3-close LTF reclaim
        [_cst(2, 45), 0.7635, 0.7666, 0.7633, 0.7662, 51635.0],  # 5.42x RS avg vol, strong bullish body!
    ]
    bars_short = _gram_pre_bars() + [
        [_cst(1, 15), 0.7605, 0.7608, 0.7585, 0.7590, 30000.0],
        [_cst(1, 30), 0.7590, 0.7591, 0.7575, 0.7585, 25000.0],
        [_cst(1, 45), 0.7585, 0.7590, 0.7575, 0.7582, 24000.0],
        [_cst(2, 0), 0.7582, 0.7588, 0.7575, 0.7580, 22000.0],
    ]
    if side == "short":
        x = _gram_short_ticket(_ltf_bars=ltf_attack_short)
        bars = bars_short
    else:
        x = _gram_long_ticket(_ltf_bars=[_mirror_bar(b) for b in ltf_attack_short])
        bars = [_mirror_bar(b) for b in bars_short]

    ts = {
        "valid_break_confirmed": True,
        "valid_break_confirm_ms": _cst(2, 15),
        "first_entry_hinted": True,
        "first_entry_close_ms": _cst(2, 15),
    }
    with mock.patch.object(STF, "format_size_block", return_value="仓位核算"):
        cands = STF.evaluate_ticket(x, bars, _cst(0, 0), ts)
    kinds = [c["kind"] for c in cands]
    assert "stage_ltf_rs_strong_vol_warn" in kinds, kinds
    assert "stage_rs_reject_second_entry" not in kinds, f"{side}: must NEVER label 5.42x strong body as 回攻右肩失败"
    sv = next(c for c in cands if c["kind"] == "stage_ltf_rs_strong_vol_warn")
    assert "强放量反攻警示" in sv["text"]
    assert "5.42" in sv["text"]
    assert "严禁视为回攻右肩失败" in sv["text"]
    assert "stage_neck_reclaim_warn" not in kinds


def test_ltf_shrinking_vol_rejection_still_labels_rs_reject_with_vol_note():
    ltf_rs_leg = [
        [_cst(0, 15) + i * STEP5, 0.7595, 0.7620, 0.7592, 0.7615, 10000.0]
        for i in range(9)
    ]
    ltf_shrink = ltf_rs_leg + [
        [_cst(2, 30), 0.7595, 0.7612, 0.7594, 0.7610, 6000.0],
        [_cst(2, 35), 0.7610, 0.7625, 0.7608, 0.7622, 5500.0],
        [_cst(2, 40), 0.7622, 0.7636, 0.7620, 0.7635, 5200.0],
        # Shrinking volume (0.50x) + upper-wick bearish rejection near RS 0.7668
        [_cst(2, 45), 0.7640, 0.7666, 0.7620, 0.7625, 5000.0],
    ]
    bars = _gram_pre_bars() + [
        [_cst(1, 15), 0.7605, 0.7608, 0.7585, 0.7590, 30000.0],
        [_cst(1, 30), 0.7590, 0.7591, 0.7575, 0.7585, 25000.0],
        [_cst(1, 45), 0.7585, 0.7590, 0.7575, 0.7582, 24000.0],
        [_cst(2, 0), 0.7582, 0.7588, 0.7575, 0.7580, 22000.0],
    ]
    x = _gram_short_ticket(_ltf_bars=ltf_shrink)
    ts = {
        "valid_break_confirmed": True,
        "valid_break_confirm_ms": _cst(2, 15),
        "first_entry_hinted": True,
        "first_entry_close_ms": _cst(2, 15),
    }
    with mock.patch.object(STF, "format_size_block", return_value="仓位核算"):
        cands = STF.evaluate_ticket(x, bars, _cst(0, 0), ts)
    kinds = [c["kind"] for c in cands]
    assert "stage_rs_reject_second_entry" in kinds, kinds
    assert "stage_ltf_rs_strong_vol_warn" not in kinds
    rj = next(c for c in cands if c["kind"] == "stage_rs_reject_second_entry")
    assert "缩量受阻" in rj["text"] and "0.50" in rj["text"]
