"""T-138: suppress invalid Grok webhook wakes at the scanner source.

Rules:
1. pending_valid_break tickets must not wake stage webhooks;
2. culled / hard-ruler tickets send no later webhook or delayed backfill;
3. qualified 15m / 1H / 4H stage webhooks stay intact (no timeframe blanket mute);
4. RS-only failure blocks only the current RS version, never the head;
5. live-position alerts and Telegram routing stay unchanged.

Notify-only. Frozen hard gates are not changed. Tests passing is not a profitability proof.
"""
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

import notify_guard as NG  # noqa: E402
import notify_router as NR  # noqa: E402
import pattern_cull_and_score100 as PCS  # noqa: E402
import stage_tracking_followup as STF  # noqa: E402
import same_hr_ls as SHLS  # noqa: E402
import scan_health as SH  # noqa: E402

RR = "\n盈亏比参考：盈亏比 1.98（入场参考 100 → 官方 TP1 90，官方止损 110）"
TG_ENV = {
    "TELEGRAM_BOT_TOKEN": "123456:TESTTOKEN_do_not_leak",
    "TELEGRAM_CHAT_ID": "998877665",
    "HS_TELEGRAM_ENABLED": "1",
    "HS_SIGNAL_ROOM_CURATED_GATE": "0",
}


def _env(**extra):
    env = dict(TG_ENV)
    env.update(extra)
    return env


def _stage_payload(kind="stage_ltf_preentry_window", *, tf="15m", pending=True, confirmed=False, **extra):
    p = {
        "kind": kind,
        "exchange": "binance",
        "symbol": "ETHUSDT",
        "tf": tf,
        "timeframe": tf,
        "text": f"ETHUSDT {tf} 阶段通知{RR}",
        "pending_valid_break": pending,
        "valid_break_confirmed": confirmed,
        "signals": [{
            "kind": kind,
            "exchange": "binance",
            "symbol": "ETHUSDT",
            "tf": tf,
            "timeframe": tf,
            "status": "阶段跟踪",
            "notify_body": f"ETHUSDT {tf} 阶段通知{RR}",
            "pending_valid_break": pending,
            "valid_break_confirmed": confirmed,
            "source_event_id": extra.pop("source_event_id", f"evt-t138-{tf}"),
        }],
    }
    p.update(extra)
    return p


@pytest.mark.parametrize("tf", ["15m", "1h", "4h"])
@pytest.mark.parametrize("kind", [
    "stage_ltf_preentry_window",
    "stage_ltf_preentry_cancel",
    "stage_first_entry_hint",
    "stage_ltf_neck_retest_start",
])
def test_pending_valid_break_stage_webhook_does_not_wake_grok(tf, kind):
    p = _stage_payload(kind, tf=tf, pending=True, confirmed=False)
    d = NR.decide_channels(p, env=_env())
    assert d["blocked"] is False
    assert d["send_telegram"] is True
    assert d["send_grok"] is False
    assert d["reason"] == "pending_valid_break"


@pytest.mark.parametrize("tf", ["15m", "1h", "4h"])
def test_confirmed_qualified_stage_webhook_still_wakes_grok(tf):
    p = _stage_payload("stage_first_entry_hint", tf=tf, pending=False, confirmed=True)
    d = NR.decide_channels(p, env=_env())
    assert d["blocked"] is False
    assert d["send_telegram"] is True
    assert d["send_grok"] is True


def test_pending_does_not_blanket_mute_15m_first_break_or_confirmed_15m():
    prep = {
        "kind": "first_break_prep",
        "exchange": "binance",
        "symbol": "ETHUSDT",
        "first_break_prep": True,
        "text": f"ETHUSDT 15m 首破预备{RR}",
        "signals": [{
            "kind": "first_break_prep",
            "exchange": "binance",
            "symbol": "ETHUSDT",
            "first_break_prep": True,
            "notify_body": f"ETHUSDT 15m 首破预备{RR}",
        }],
    }
    d_prep = NR.decide_channels(prep, env=_env(HS_SIGNAL_ROOM_CURATED_GATE="1"))
    assert d_prep["send_telegram"] is True
    # Existing silent-pool rule: prep stays Telegram-only; this change does not add a 15m mute.
    assert d_prep["send_grok"] is False

    confirmed_15m = _stage_payload("stage_three_close_left", tf="15m", pending=False, confirmed=True)
    d_ok = NR.decide_channels(confirmed_15m, env=_env())
    assert d_ok["send_grok"] is True


def test_culled_ticket_blocks_followup_webhook_and_telegram():
    p = _stage_payload(
        "stage_ltf_preentry_window",
        pending=False,
        confirmed=True,
        pattern_cull=True,
        pattern_cull_status="淘汰·头部跨度失衡",
    )
    p["signals"][0]["pattern_cull"] = True
    p["signals"][0]["status"] = "形态淘汰·纵横不对称"
    d = NR.decide_channels(p, env=_env())
    assert d["blocked"] is True
    assert d["send_telegram"] is False
    assert d["send_grok"] is False
    assert NG.apply_runtime_guard(json.loads(json.dumps(p)), log=lambda m: None)["blocked"] is True


def test_delayed_backfill_of_culled_ticket_is_not_woken(tmp_path, monkeypatch):
    cand = _stage_payload("stage_first_entry_hint", pending=False, confirmed=True)
    cand["is_backfill"] = True
    cand["pattern_cull"] = True
    cand["signals"][0]["pattern_cull"] = True
    cand["signals"][0]["culled_pattern"] = True
    path = tmp_path / "culled_backfill.json"
    path.write_text(json.dumps(cand, ensure_ascii=False), encoding="utf-8")
    posts = []
    entry = {
        "path": str(path),
        "push": True,
        "notification_id": "nid-culled-backfill",
        "source_event_id": "evt-t138-culled",
        "kind": "stage_first_entry_hint",
    }
    res = STF.wake_candidate("stage|stage_first_entry_hint|culled", entry, lambda payload: posts.append(payload) or (200, "bearer", "ok"))
    assert posts == []
    assert res.get("skipped") == "culled_pattern"
    assert entry.get("wake_attempted") is True
    assert STF.emitted_ticket_culled(entry) is True


def test_rs_only_unqualified_blocks_current_version_later_qualified_rs_still_routes():
    current = {
        "pattern_cull": True,
        "pattern_cull_reasons": ["图上右/头 0.180 超出 [0.25,1.5]", "右肩跨度不足"],
    }
    PCS.stamp_cull_scope(current)
    assert current["pattern_cull_scope"] == "rs_only"
    assert current["cull_locks_head"] is False
    assert current["cull_locks_symbol"] is False

    blocked = _stage_payload("stage_first_entry_hint", pending=False, confirmed=True)
    blocked["rs_unqualified"] = True
    blocked["pattern_cull_scope"] = "rs_only"
    blocked["signals"][0]["rs_unqualified"] = True
    blocked["signals"][0]["pattern_cull_scope"] = "rs_only"
    sr = NR.evaluate_signal_room_gate(blocked, env=_env(HS_SIGNAL_ROOM_CURATED_GATE="1"))
    assert sr["eligible"] is False
    assert "rs_unqualified_current_only" in sr["block_reasons"]

    later = _stage_payload("stage_first_entry_hint", pending=False, confirmed=True, source_event_id="evt-t138-later-rs")
    later["signals"][0]["source_event_id"] = "evt-t138-later-rs"
    later["H_time"] = "2026-12-29 11:30"
    later["R_time"] = "2026-12-29 18:00"
    d_later = NR.decide_channels(later, env=_env())
    assert d_later["blocked"] is False
    assert d_later["send_grok"] is True


def test_live_position_alert_still_wakes_grok_even_if_pending_flag_present():
    p = _stage_payload("stage_rs_reclaim_exit", pending=True, confirmed=False)
    p["has_live_position"] = True
    p["signals"][0]["has_live_position"] = True
    d = NR.decide_channels(p, env=_env())
    assert d["blocked"] is False
    assert d["send_grok"] is True


def test_telegram_full_route_unchanged_for_pending_stage_notice():
    p = _stage_payload("stage_ltf_preentry_window", pending=True, confirmed=False)
    d = NR.decide_channels(p, env=_env())
    assert d["send_telegram"] is True
    assert d["send_grok"] is False
    src = (HERE / "telegram_notifier.py").read_text(encoding="utf-8")
    assert "pending_valid_break" not in src


def test_evaluate_ticket_stamps_pending_before_valid_break():
    step = 900_000
    t0 = 1_797_600_000_000
    x = {
        "event_id": "evt-t138-eval",
        "signal_id": "sig-t138-eval",
        "exchange": "binance",
        "symbol": "ETHUSDT",
        "tf": "15m",
        "step": step,
        "t1": t0 - 10 * step,
        "y1": 100.0,
        "t2": t0 - 2 * step,
        "y2": 100.0,
        "tb": t0,
        "rs_t": t0 - 2 * step,
        "delivered_ms": t0,
        "neck": 100.0,
        "side": "short",
        "pattern": "hs",
        "stop": 110.0,
        "rs": 108.0,
        "entry": 100.0,
        "tp1": 90.0,
        "tp2": 85.0,
        "fib_ext": {"1.0": 90.0, "1.272": 87.28, "1.618": 83.82},
        "row": {"exchange": "binance", "symbol": "ETHUSDT", "stop": 110.0, "official_entry": 100.0, "target_1h": 90.0},
        "_ltf_bars": [],
    }
    bars = [
        [t0 - step, 100.5, 102.0, 100.2, 100.4, 1000.0],
        [t0, 99.6, 99.8, 99.0, 99.2, 1800.0],
    ]
    ts = {}
    cands = STF.evaluate_ticket(x, bars, t0 - step, ts)
    assert STF.ticket_awaiting_valid_break(ts) is True
    for c in cands:
        if str(c.get("kind") or "").startswith("stage_"):
            assert c.get("pending_valid_break") is True
            assert c.get("valid_break_confirmed") is False
            d = NR.decide_channels(c, env=_env())
            assert d["send_grok"] is False
            assert d["send_telegram"] is True


def test_frozen_hard_gates_and_scan_limits_untouched():
    assert float(SHLS.STOP_ATR) == 0.5
    assert float(SHLS.RR_MIN) == 1.0
    assert SH.SCAN_SEC_15M_MAX == 180.0
    assert SH.SCAN_SEC_HTF_MAX == 360.0
    src = (HERE / "symmetry_select_and_score100.py").read_text(encoding="utf-8")
    assert "SPAN_VS_HEAD_LO, SPAN_VS_HEAD_HI = 0.25, 1.50" in src
    assert "SPAN_LR_LO, SPAN_LR_HI = 0.50, 2.00" in src
