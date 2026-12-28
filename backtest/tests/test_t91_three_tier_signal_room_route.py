"""T-91: Three-tier push routing, curated Signal Room gate, and shared canonical signal_id."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parent
for _p in (str(HERE), str(ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import first_break_prep as FBP  # noqa: E402
import notify_router as NR  # noqa: E402
import stage_tracking_followup as STF  # noqa: E402

TOKEN = "123456:TESTTOKEN_do_not_leak"
CHAT = "998877665"


def _env(**extra):
    env = {
        "TELEGRAM_BOT_TOKEN": TOKEN,
        "TELEGRAM_CHAT_ID": CHAT,
        "HS_TELEGRAM_ENABLED": "1",
    }
    env.update(extra)
    return env


def _bar(t, o, h, l, c, v=1000.0):
    return [int(t), float(o), float(h), float(l), float(c), float(v)]


def _qualified_payload(
    *,
    kind="valid_break_confirm",
    exchange="binance",
    symbol="SOLUSDT",
    side="short",
    pattern_score=68.0,
    rr=1.85,
    angle=1.5,
    valid_extreme_b=True,
    extreme_b_atr_mult=1.7,
    two_bar_vol_break=False,
    extra=None,
):
    is_long = side == "long"
    entry = 100.0
    stop = 95.0 if is_long else 105.0
    tp1 = 109.25 if is_long else 90.75
    sig = {
        "kind": kind,
        "exchange": exchange,
        "symbol": symbol,
        "tf": "15m",
        "timeframe": "15m",
        "side": side,
        "pattern": "ihs" if is_long else "hs",
        "status": "可入场",
        "H_time": "2026-12-28 18:00",
        "tb": 1766920000000,
        "R_time": "2026-12-28 19:15",
        "neck": entry,
        "official_entry": entry,
        "entry": entry,
        "stop": stop,
        "official_stop": stop,
        "tp1": tp1,
        "target_1h": tp1,
        "atr14": 2.0,
        "rs": 96.0 if is_long else 104.0,
        "ls_px": 96.5 if is_long else 103.5,
        "rr": rr,
        "rr_tp1": rr,
        "neck_standard_angle_deg": angle,
        "score100_pattern": pattern_score,
        "score100_volume": 65.0,
        "score100_display_line": f"形态 {pattern_score:.0f}/100 · 量能 65/100 · RSI 30/50 · MACD 30/50",
        "valid_extreme_b": valid_extreme_b,
        "extreme_b_atr_mult": extreme_b_atr_mult,
        "two_bar_vol_break": two_bar_vol_break,
        "notify_body": f"{'欧易' if exchange == 'okx' else '币安'} {symbol} 15m {'倒头肩做多' if is_long else '头肩顶做空'}",
    }
    if extra:
        sig.update(extra)
    return {
        "kind": kind,
        "exchange": exchange,
        "symbol": symbol,
        "text": sig["notify_body"],
        "signals": [sig],
    }


def _poster(message_id=888, date=1798460000):
    def post(url, *, data, headers, timeout=30.0):
        return 200, json.dumps({"ok": True, "result": {"message_id": message_id, "date": date}})
    return post


def test_first_break_prep_telegram_only_and_keeps_30_50_100_sizing():
    row = {
        "exchange": "okx",
        "symbol": "SOL-USDT-SWAP",
        "tf": "15m",
        "timeframe": "15m",
        "side": "short",
        "H_time": "2026-12-28 18:00",
        "tb": 1766920000000,
        "R_time": "2026-12-28 19:15",
        "neck": 100.0,
        "official_entry": 100.0,
        "entry": 100.0,
        "stop": 105.0,
        "target_1h": 90.0,
        "tp1": 90.0,
        "rr": 2.0,
        "atr14": 2.0,
        "score100_pattern": 72.0,
        "neck_standard_angle_deg": 1.0,
    }
    payload = FBP.build_prep_payload(row)
    d = NR.decide_channels(payload, env=_env())
    assert d["blocked"] is False
    assert d["send_telegram"] is True
    assert d["send_grok"] is False
    assert d["reason"] == "signal_room_first_break_silent"
    assert d["signal_room_eligible"] is False
    assert "first_break_silent_pool" in d["signal_room_block_reasons"]
    formatted = NR.format_notification(payload)
    assert "30U" in formatted["text"] and "50U" in formatted["text"] and "100U" in formatted["text"]


def test_weak_pattern_pieverse_44_blocked_from_signal_room_but_kept_on_telegram():
    p = _qualified_payload(
        exchange="okx",
        symbol="PIEVERSE-USDT-SWAP",
        side="long",
        pattern_score=44.0,
        angle=-1.0,
        valid_extreme_b=True,
        extreme_b_atr_mult=1.8,
    )
    d = NR.decide_channels(p, env=_env())
    assert d["blocked"] is False
    assert d["send_telegram"] is True
    assert d["send_grok"] is False
    assert d["signal_room_eligible"] is False
    assert any(r.startswith("weak_pattern_score:44") for r in d["signal_room_block_reasons"])

    p_text_only = _qualified_payload(
        exchange="okx",
        symbol="PIEVERSE-USDT-SWAP",
        side="long",
        pattern_score=44.0,
        angle=-1.0,
    )
    p_text_only["signals"][0].pop("score100_pattern", None)
    d2 = NR.decide_channels(p_text_only, env=_env())
    assert d2["send_telegram"] is True and d2["send_grok"] is False
    assert any(r.startswith("weak_pattern_score:44") for r in d2["signal_room_block_reasons"])

    p_rs = _qualified_payload(extra={"rs_unqualified": True, "pattern_cull_scope": "rs_only"})
    sr = NR.evaluate_signal_room_gate(p_rs, env=_env())
    assert sr["eligible"] is False
    assert sr["rs_only_block"] is True
    assert "rs_unqualified_current_only" in sr["block_reasons"]


@pytest.mark.parametrize("case,overrides,expect_reason", [
    ("rr_low", {"rr": 0.85, "rr_tp1": 0.85}, "rr_below_min"),
    ("rr_high", {"rr": 3.25, "rr_tp1": 3.25}, "rr_above_max"),
    ("f2_angle_short", {"neck_standard_angle_deg": 12.5}, "f2_angle_failed"),
    ("f2_flag", {"f2_passed": False}, "f2_angle_failed"),
    ("f1_flag", {"f1_passed": False}, "f1_rr_failed"),
    ("red_card_flag", {"red_card": True}, "red_card"),
    ("plan_b_red", {"htf_strict_blocked": True}, "red_card"),
    ("regime_red", {"htf_strict_gate": {"blocked": True, "reason_code": "red_card"}}, "red_card"),
])
def test_hard_risk_gate_blocks_signal_room_keeps_telegram(case, overrides, expect_reason):
    p = _qualified_payload(extra=overrides)
    d = NR.decide_channels(p, env=_env())
    assert d["blocked"] is False, case
    assert d["send_telegram"] is True, case
    assert d["send_grok"] is False, case
    assert any(r.startswith(expect_reason) for r in d["signal_room_block_reasons"]), (case, d)


def test_dual_channel_extreme_b_pullback_and_two_bar_vol_break_mirror():
    for side, angle in (("short", 1.5), ("long", -1.5)):
        p_b = _qualified_payload(side=side, angle=angle, valid_extreme_b=True, extreme_b_atr_mult=1.55, two_bar_vol_break=False)
        d_b = NR.decide_channels(p_b, env=_env())
        assert d_b["send_grok"] is True and d_b["signal_room_channel"] == "extreme_b_pullback"

    t0 = 1766920000000
    hist = [_bar(t0 - (22 - i) * 300_000, 100.0, 100.2, 99.8, 100.0, 1000.0) for i in range(22)]
    short_bars = hist + [
        _bar(t0, 99.9, 99.95, 99.0, 99.1, 2200.0),
        _bar(t0 + 300_000, 99.1, 99.15, 98.2, 98.3, 2400.0),
    ]
    p_short_fast = _qualified_payload(
        side="short", angle=1.0, valid_extreme_b=False, extreme_b_atr_mult=None,
        two_bar_vol_break=False, extra={"ltf_bars": short_bars},
    )
    d_sf = NR.decide_channels(p_short_fast, env=_env())
    assert d_sf["send_grok"] is True and d_sf["signal_room_channel"] == "two_bar_vol_break"

    long_bars = hist + [
        _bar(t0, 100.1, 101.0, 100.05, 100.9, 2200.0),
        _bar(t0 + 300_000, 100.9, 101.8, 100.85, 101.7, 2400.0),
    ]
    p_long_fast = _qualified_payload(
        side="long", angle=-1.0, valid_extreme_b=False, extreme_b_atr_mult=None,
        two_bar_vol_break=False, extra={"ltf_bars": long_bars},
    )
    d_lf = NR.decide_channels(p_long_fast, env=_env())
    assert d_lf["send_grok"] is True and d_lf["signal_room_channel"] == "two_bar_vol_break"

    p_none = _qualified_payload(
        side="short", angle=1.0, valid_extreme_b=False, extreme_b_atr_mult=0.8, two_bar_vol_break=False,
    )
    d_none = NR.decide_channels(p_none, env=_env())
    assert d_none["send_telegram"] is True
    assert d_none["send_grok"] is False
    assert "dual_channel_unmet" in d_none["signal_room_block_reasons"]


def test_cluster_cap_selects_top_2_by_pattern_quality_over_neck_proximity():
    cands = [
        _qualified_payload(symbol="AAAUSDT", pattern_score=62.0, extra={"neck_action": "neck_ok", "pattern_quality_tier": "中等"}),
        _qualified_payload(symbol="BBBUSDT", pattern_score=84.0, extra={"neck_action": "left", "pattern_quality_tier": "优质"}),
        _qualified_payload(symbol="CCCUSDT", pattern_score=76.0, extra={"neck_action": "left", "pattern_quality_tier": "中等"}),
        _qualified_payload(symbol="DDDUSDT", pattern_score=55.0, extra={"neck_action": "neck_ok", "pattern_quality_tier": "中等"}),
    ]
    ranked = NR.select_signal_room_cluster_leaders(cands, env=_env())
    decisions = {c["symbol"]: NR.decide_channels(c, env=_env()) for c in ranked}

    assert decisions["BBBUSDT"]["send_grok"] is True
    assert decisions["CCCUSDT"]["send_grok"] is True
    assert decisions["AAAUSDT"]["send_grok"] is False
    assert decisions["AAAUSDT"]["reason"] == "signal_room_cluster_cap"
    assert decisions["DDDUSDT"]["send_grok"] is False
    assert decisions["DDDUSDT"]["reason"] == "signal_room_cluster_cap"
    assert all(d["send_telegram"] is True for d in decisions.values())


@pytest.mark.parametrize("kind,extra", [
    ("adverse_in_position_alert", {}),
    ("stage_rs_stop_exit", {}),
    ("stage_tp1", {}),
    ("stage_rs_intrabar_pierce_alert", {}),
    ("valid_break_confirm", {"in_position": True}),
])
def test_in_position_alerts_always_pass_signal_room_gate(kind, extra):
    p = _qualified_payload(
        kind=kind,
        pattern_score=40.0,
        valid_extreme_b=False,
        extreme_b_atr_mult=0.2,
        two_bar_vol_break=False,
        extra=extra,
    )
    d = NR.decide_channels(p, env=_env())
    assert d["blocked"] is False
    assert d["send_telegram"] is True
    assert d["send_grok"] is True
    assert d["signal_room_eligible"] is True
    assert d["signal_room_channel"] == "in_position_alert"


def test_shared_canonical_signal_id_across_full_pipeline_and_ledger(tmp_path, monkeypatch):
    ledger_file = tmp_path / "state" / "review_ledger.jsonl"
    monkeypatch.setenv("HS_REVIEW_LEDGER_PATH", str(ledger_file))

    base_row = {
        "exchange": "binance",
        "symbol": "AVAXUSDT",
        "tf": "15m",
        "timeframe": "15m",
        "side": "short",
        "H_time": "2026-12-28 18:00",
        "tb": 1766920000000,
        "R_time": "2026-12-28 19:15",
        "neck": 20.0,
        "official_entry": 20.0,
        "entry": 20.0,
        "stop": 21.0,
        "target_1h": 18.0,
        "tp1": 18.0,
        "rr": 2.0,
        "atr14": 0.4,
        "rs": 20.8,
        "ls_px": 20.7,
        "score100_pattern": 74.0,
        "neck_standard_angle_deg": 1.0,
    }
    prep_payload = FBP.build_prep_payload(dict(base_row))
    d_prep = NR.decide_channels(prep_payload, env=_env())
    assert d_prep["send_telegram"] is True and d_prep["send_grok"] is False
    NR.send_telegram_for_payload(prep_payload, env=_env(), http_post=_poster(101), route=d_prep)

    ticket = dict(base_row, event_id="evt-avax-1", signal_id=prep_payload["signal_id"], row=dict(base_row))
    stage_payload = STF.build_stage_candidate(
        kind="stage_first_retest_entry",
        x=ticket,
        stage="首次回踩入场时机",
        entry_hint="首次回踩到位，按计划评估轻仓入场",
        situation="回踩到位",
        body="币安 AVAXUSDT 15m 首次回踩到位",
        confirm_close_ms=1766923600000,
        extra_key="retest1",
        push=True,
    )
    d_stage = NR.decide_channels(stage_payload, env=_env())
    assert d_stage["send_telegram"] is True and d_stage["send_grok"] is True
    NR.send_telegram_for_payload(stage_payload, env=_env(), http_post=_poster(102), route=d_stage)

    logs = []
    NR.log_route(d_prep, tg="sent", grok="suppressed", log=logs.append)
    assert f"signal_id={d_prep['signal_id']}" in logs[0]
    assert "block=first_break_silent_pool" in logs[0]
    assert TOKEN not in logs[0]

    assert prep_payload["signal_id"] == stage_payload["signal_id"] == d_prep["signal_id"] == d_stage["signal_id"]
    lines = [json.loads(ln) for ln in ledger_file.read_text(encoding="utf-8").splitlines()]
    assert len(lines) == 2
    assert lines[0]["signal_id"] == lines[1]["signal_id"] == d_prep["signal_id"]
    assert lines[0]["kind"] == "first_break_prep"
    assert lines[0]["tg_sent"] is True and lines[0]["grok_sent"] is False
    assert lines[0]["signal_room_eligible"] is False
    assert "first_break_silent_pool" in lines[0]["signal_room_block_reasons"]
    assert lines[1]["kind"] == "stage_first_retest_entry"
    assert lines[1]["tg_sent"] is True and lines[1]["grok_sent"] is True
    assert lines[1]["signal_room_eligible"] is True
    assert lines[1]["stage_signal_id"].startswith("stage_first_retest_entry|")


def test_rollback_switch_disables_curated_gate():
    weak_unmet = _qualified_payload(
        kind="first_break_prep",
        pattern_score=44.0,
        rr=3.5,
        valid_extreme_b=False,
        extreme_b_atr_mult=0.1,
        extra={"red_card": True, "first_break_prep": True},
    )
    d_on = NR.decide_channels(weak_unmet, env=_env(HS_SIGNAL_ROOM_CURATED_GATE="1"))
    assert d_on["send_telegram"] is True and d_on["send_grok"] is False

    d_off = NR.decide_channels(weak_unmet, env=_env(HS_SIGNAL_ROOM_CURATED_GATE="0"))
    assert d_off["curated_gate"] is False
    assert d_off["send_telegram"] is True
    assert d_off["send_grok"] is True
    assert d_off["reason"] == "binance_actionable"
