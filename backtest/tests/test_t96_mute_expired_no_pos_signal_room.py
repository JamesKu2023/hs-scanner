"""Expired stage follow-ups without a declared position stay Telegram-only."""
from __future__ import annotations

import copy
import json
import sys
import time
from datetime import datetime
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parent
for _p in (str(HERE), str(ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import expired_signal_room_filter as F  # noqa: E402
import notify_router as NR  # noqa: E402
import review_ledger as RL  # noqa: E402
import stage_tracking_followup as STF  # noqa: E402

DOT = "evt-dbacf676382bd242340e150d23311062d1eaa2c80487abfd0389bdf4317dc8be"
DOT_SID = "binance|DOTUSDT|4h|short|2026-12-20 20:00|1798430400000|1798185600000"
NOW = datetime(2026, 12, 29, 12, 0, 21, tzinfo=F.CST)


@pytest.fixture(autouse=True)
def isolated(monkeypatch):
    monkeypatch.delenv(F.ENV, raising=False)

    class FixedDateTime(datetime):
        @classmethod
        def now(cls, tz=None):
            return NOW.astimezone(tz) if tz else NOW.replace(tzinfo=None)

    monkeypatch.setattr(F, "datetime", FixedDateTime)


def env(**kw):
    e = {
        "TELEGRAM_BOT_TOKEN": "123456:TESTTOKEN",
        "TELEGRAM_CHAT_ID": "998877",
        "HS_TELEGRAM_ENABLED": "1",
        "HS_GROK_WEBHOOK_MODE": "dual_actionable_only",
    }
    e.update(kw)
    return e


def payload(kind="stage_ltf_neck_retest_start", *, exchange="binance", side="short", eid=DOT, **extra):
    symbol = "DOT-USDT-SWAP" if exchange == "okx" else "DOTUSDT"
    sig = {
        "kind": kind, "symbol": symbol, "exchange": exchange, "tf": "4h", "timeframe": "4h",
        "side": side, "pattern": "ihs" if side == "long" else "hs",
        "signal_id": f"{kind}|{DOT_SID}|test",
        "canonical_signal_id": DOT_SID,
        "source_event_id": eid,
        "status": "回踩可入",
        "score100_pattern": 70, "rr": 1.8, "rr_tp1": 1.8,
        "valid_extreme_b": True, "extreme_b_atr_mult": 1.8,
        "neck_standard_angle_deg": 1.0,
    }
    sig.update(extra)
    return {
        "kind": kind, "symbol": symbol, "exchange": exchange,
        "signal_id": DOT_SID, "canonical_signal_id": DOT_SID,
        "text": f"{symbol} 4h 阶段跟踪", "signals": [sig], "_push": True,
    }


def state(valid="2026-12-29 00:00", ticket=None, **delivered):
    d = {
        "event_id": DOT, "signal_id": DOT_SID, "exchange": "binance",
        "symbol": "DOTUSDT", "tf": "4h", "side": "short",
        "tb": 1798430400000, "step": 14400000,
    }
    if valid is not None:
        d["valid_until_shanghai"] = valid
    d.update(delivered)
    return {"delivered_tickets": {DOT: d}, "tickets": {DOT: dict(ticket or {})}, "emitted": {}}


def attached(kind="stage_ltf_neck_retest_start", st=None, **extra):
    p = payload(kind, **extra)
    return F.attach(p, {"source_event_id": p["signals"][0]["source_event_id"]}, st if st is not None else state())


def route(p, **kw):
    return NR.decide_channels(p, env=env(**kw), log=lambda *_: None)


@pytest.mark.parametrize("kind", [
    "stage_ltf_neck_retest_start", "stage_reclaim_early_exit", "stage_high_vol_up_warn",
    "stage_second_entry_hint", "stage_fib_1.0", "stage_tp1", "neckline_retest_failure",
    "missed_fib10_notice",
])
def test_expired_without_position_keeps_telegram_and_ledger(kind):
    p = attached(kind)
    logs = []
    d = NR.decide_channels(p, env=env(), log=logs.append)
    assert d["blocked"] is False
    assert d["send_telegram"] is True
    assert d["send_grok"] is False
    assert d["reason"] == F.REASON
    assert d["signal_room_block_reasons"] == [F.REASON]
    assert d["signal_id"] == DOT_SID
    record = json.loads(next(x for x in logs if x.startswith("[notify-filter] ")).split(" ", 1)[1])
    assert record["reason"] == F.REASON
    assert record["signal_id"] == DOT_SID
    assert record["has_declared_position"] is False
    ledger = RL.build_records(p, {"ok": True}, route=d)
    assert ledger
    blob = json.dumps(ledger, ensure_ascii=False)
    assert DOT_SID in blob and F.REASON in blob
    assert p["signals"][0]["canonical_signal_id"] == DOT_SID
    assert "valid_until_shanghai" not in p and "expired" not in p


@pytest.mark.parametrize("flag", F.POSITION_FLAGS)
@pytest.mark.parametrize("location", ["payload", "signal", "delivered", "delivered_row", "ticket"])
def test_explicit_position_preserves_expired_followup(flag, location):
    st = state()
    p = payload("stage_reclaim_early_exit")
    target = {
        "payload": p,
        "signal": p["signals"][0],
        "delivered": st["delivered_tickets"][DOT],
        "delivered_row": st["delivered_tickets"][DOT].setdefault("row", {}),
        "ticket": st["tickets"][DOT],
    }[location]
    target[flag] = True
    F.attach(p, {}, st)
    d = route(p)
    baseline = NR._decide_channels_base(copy.deepcopy(p), env=env(), log=lambda *_: None)
    assert d == baseline
    assert d["send_telegram"] is True
    assert d["send_grok"] is True


@pytest.mark.parametrize("kind", ["adverse_in_position_alert", "stage_reverse_handover"])
def test_dedicated_position_alert_and_new_reverse_handover_unchanged(kind):
    p = attached(kind)
    d = route(p)
    assert d == NR._decide_channels_base(copy.deepcopy(p), env=env(), log=lambda *_: None)
    assert d["send_grok"] is True


@pytest.mark.parametrize("kind", [
    "stage_first_entry_hint", "stage_ltf_preentry_window", "stage_first_retest_entry",
    "stage_second_entry_hint", "stage_ltf_neck_retest_start",
])
@pytest.mark.parametrize("side", ["short", "long"])
def test_followups_inside_original_window_keep_existing_route(kind, side):
    # Leaving the first entry price still permits a later valid pullback.
    st = state(valid="2026-12-29 16:00", ticket={"left_recorded": True, "ltf_preentry_window_open": False})
    p = attached(kind, st=st, side=side)
    d = route(p)
    assert d == NR._decide_channels_base(copy.deepcopy(p), env=env(), log=lambda *_: None)
    assert d["send_telegram"] and d["send_grok"]


@pytest.mark.parametrize("kind", ["signals", "ihs_long", "valid_break_confirm", "first_break_prep"])
def test_initial_signals_are_not_filtered(kind):
    p = payload(kind)
    if kind != "valid_break_confirm":
        p[F.CONTEXT] = {"valid_until": "2026-12-29 00:00"}
    assert F.evaluate(p, env=env()) is None


@pytest.mark.parametrize("exchange", ["binance", "okx"])
@pytest.mark.parametrize("kind", [
    "stage_ltf_neck_retest_start", "stage_high_vol_up_warn", "stage_second_entry_hint",
])
def test_dot_4h_reproduction_from_original_ticket(exchange, kind):
    # DOT 4H: first break 12-28 12:00, original validity ended 12-29 00:00 Beijing.
    st = state(ticket={
        "first_entry_hinted": True, "second_entry_hinted": True,
        "ltf_preentry_window_open": True,
        "t57b_stages": {"15": {"price": 0.5142}},
    })
    if exchange == "okx":
        st["delivered_tickets"][DOT].update(exchange="okx", symbol="DOT-USDT-SWAP")
    p = payload(kind, exchange=exchange)
    before = copy.deepcopy(st)
    F.attach(p, {}, st)
    assert st == before
    assert route(p, **{F.ENV: "0"})["send_grok"] is True
    d = route(p)
    assert d["send_telegram"] is True and d["send_grok"] is False
    assert d["signal_room_filter"]["tickets"][0]["original_valid_until"] == "2026-12-29 00:00"
    # Before midnight the same ticket was still within its original window.
    assert F.evaluate(p, env=env(), now=datetime(2026, 12, 28, 23, 59, 59, tzinfo=F.CST)) is None
    assert F.evaluate(p, env=env(), now=datetime(2026, 12, 29, 0, 0, tzinfo=F.CST)) is not None


@pytest.mark.parametrize("mode", ["dual_actionable_only", "binance_actionable_only", "all", "off"])
def test_switch_zero_restores_original_behavior(mode):
    p = attached()
    e = env(HS_GROK_WEBHOOK_MODE=mode, **{F.ENV: "0"})
    expected = NR._decide_channels_base(copy.deepcopy(p), env=e, log=lambda *_: None)
    assert NR.decide_channels(copy.deepcopy(p), env=e, log=lambda *_: None) == expected


def test_default_enabled_and_independent_of_curated_gate():
    assert F.enabled(env())
    assert route(attached())["reason"] == F.REASON
    assert route(attached(), HS_SIGNAL_ROOM_CURATED_GATE="0")["reason"] == F.REASON
    assert route(attached(), HS_GROK_WEBHOOK_MODE="all")["reason"] == F.REASON


@pytest.mark.parametrize("case", ["no_context", "unknown_ticket", "missing_all_times", "bad_time"])
def test_missing_or_malformed_window_preserves_existing_route(case):
    if case == "no_context":
        p = payload()
    elif case == "unknown_ticket":
        p = attached(st={})
    elif case == "missing_all_times":
        st = state(valid=None)
        st["delivered_tickets"][DOT].pop("tb")
        p = attached(st=st)
    else:
        st = state(valid="not-a-time")
        st["delivered_tickets"][DOT].pop("step")
        p = attached(st=st)
    d = route(p)
    assert d == NR._decide_channels_base(copy.deepcopy(p), env=env(), log=lambda *_: None)
    assert d["send_grok"]


@pytest.mark.parametrize("value", [False, None, "", "false", "0"])
def test_false_position_values_do_not_count_as_positions(value):
    p = attached(st=state(ticket={"has_live_position": value}))
    assert route(p)["reason"] == F.REASON


def test_nested_deadline_fallback_and_terminal_missed_entry():
    st = state(valid=None, row={"valid_until_shanghai": "2026-12-29 00:00"})
    assert route(attached(st=st))["reason"] == F.REASON

    fallback = state(valid=None)
    p = attached(st=fallback)
    assert p[F.CONTEXT]["deadline_source"] == "break_horizon"
    # Existing fallback is 26 bars after the break; DO NOT let it override an explicit deadline.
    assert route(p)["send_grok"] is True

    missed = state(valid="2026-12-30 00:00", ticket={"closed_reason": "missed_reached_fib10"})
    assert route(attached(st=missed))["reason"] == F.REASON
    missed["tickets"][DOT]["has_live_position"] = True
    assert route(attached(st=missed))["send_grok"] is True


def test_alias_and_legacy_signal_id_lookup():
    st = state()
    st["twin_ticket_aliases"] = {"evt-old": DOT}
    p = payload(eid="evt-old")
    F.attach(p, {}, st)
    assert route(p)["reason"] == F.REASON

    legacy = payload()
    legacy["signals"][0].pop("source_event_id")
    F.attach(legacy, {}, state())
    assert route(legacy)["reason"] == F.REASON


def test_cross_exchange_and_mixed_payloads_preserve_eligible_peers(tmp_path):
    st = state()
    peer_eid = "evt-peer"
    st["delivered_tickets"][peer_eid] = {
        "event_id": peer_eid, "valid_until_shanghai": "2026-12-29 00:00",
    }
    st["tickets"][peer_eid] = {"has_live_position": True}
    peer_path = tmp_path / "peer.json"
    peer_path.write_text(json.dumps(payload(exchange="okx", eid=peer_eid)), encoding="utf-8")
    st["emitted"]["peer"] = {"path": str(peer_path), "source_event_id": peer_eid}
    entry = {"source_event_id": DOT, "xex_merged_peer_wake_keys": ["peer"]}

    p = payload()
    F.attach(p, entry, st)
    assert route(p)["send_grok"] is True

    st["tickets"][peer_eid] = {}
    p = payload()
    F.attach(p, entry, st)
    assert route(p)["reason"] == F.REASON

    st["delivered_tickets"][peer_eid]["valid_until_shanghai"] = "2026-12-30 00:00"
    p = payload()
    F.attach(p, entry, st)
    assert route(p)["send_grok"] is True

    mixed = attached("stage_first_retest_entry")
    active = attached("stage_first_retest_entry", st=state(valid="2026-12-30 00:00"))
    mixed["signals"].append(active["signals"][0])
    assert F.evaluate(mixed, env=env()) is None


def test_expired_ticket_does_not_consume_cluster_slot():
    expired = attached("stage_first_retest_entry", score100_pattern=99)
    active1 = attached("stage_first_retest_entry", st=state(valid="2026-12-30 00:00"), symbol="SOLUSDT")
    active2 = attached("stage_first_retest_entry", st=state(valid="2026-12-30 00:00"), symbol="LINKUSDT")
    NR.select_signal_room_cluster_leaders([expired, active1, active2], max_per_cluster=2, env=env())
    assert active1["signal_room_cluster_selected"] is True
    assert active2["signal_room_cluster_selected"] is True
    assert "signal_room_cluster_selected" not in expired


@pytest.mark.parametrize("scenario", ["muted", "position", "active", "rollback"])
def test_transport_end_to_end_idempotency_and_telegram(monkeypatch, tmp_path, scenario):
    import notify_guard as NG
    import notify_idempotency as NI
    import scan_runner as SR

    st = state(valid="2026-12-30 00:00" if scenario == "active" else "2026-12-29 00:00")
    if scenario == "position":
        st["tickets"][DOT]["has_live_position"] = True
    if scenario == "rollback":
        monkeypatch.setenv(F.ENV, "0")
    p = attached(st=st)
    path = tmp_path / "candidate.json"
    path.write_text(json.dumps(p), encoding="utf-8")
    entry = {"path": str(path), "push": True, "notification_id": "notification-test", "source_event_id": DOT}

    for k, v in env().items():
        monkeypatch.setenv(k, v)
    telegram, grok, marked = [], [], []

    class Resp:
        status_code = 200
        text = "ok"

    monkeypatch.setattr(SR, "push_disabled", lambda: False)
    monkeypatch.setattr(SR, "webhook_key_or_none", lambda: "test-key")
    monkeypatch.setattr(SR, "WEBHOOK_URL", "https://example.invalid/hook")
    monkeypatch.setattr(SR, "remembered_auth_style", lambda: "bearer")
    monkeypatch.setattr(SR, "remember_auth_style", lambda *_: None)
    monkeypatch.setattr(SR, "decorate_payload", lambda p: p)
    monkeypatch.setattr(SR, "log", lambda *_a, **_k: None)
    monkeypatch.setattr(NG, "apply_runtime_guard", lambda *a, **k: {"blocked": False})
    monkeypatch.setattr(NG, "payload_cull_reason", lambda *a, **k: "")
    monkeypatch.setattr(NI, "sync_remote_ledger", lambda *a, **k: None)
    monkeypatch.setattr(NI, "payload_already_sent", lambda *a, **k: bool(marked))
    monkeypatch.setattr(NI, "mark_payload_sent", lambda p, *a, **k: marked.append(p.get("signal_id")))
    monkeypatch.setattr(SR, "_telegram_already_delivered", lambda p: False)
    monkeypatch.setattr(SR, "_mark_telegram_delivery", lambda p: None)
    monkeypatch.setattr(NR, "send_telegram_for_payload",
                        lambda p, **kw: telegram.append((copy.deepcopy(p), copy.deepcopy(kw.get("route")))) or {"ok": True})
    monkeypatch.setattr(SR.requests, "post", lambda *a, **kw: grok.append(kw.get("json")) or Resp())

    STF.wake_candidate("k", entry, SR._post_webhook_http)
    assert len(telegram) == 1
    assert telegram[0][1]["signal_id"] == DOT_SID
    assert telegram[0][0]["text"] == p["text"]
    if scenario == "muted":
        assert grok == []
        assert telegram[0][1]["reason"] == F.REASON
        assert marked == [DOT_SID]
    else:
        assert len(grok) == 1
    assert STF.wake_candidate("k", entry, SR._post_webhook_http).get("skipped") == "already_attempted"


@pytest.mark.parametrize("enabled", [True, False])
@pytest.mark.parametrize("position", [False, True])
def test_run_followup_enriches_new_and_legacy_queued_candidates(tmp_path, monkeypatch, enabled, position):
    from test_t103_single_stage_sender import _cand, _isolate_stage, _ticket, BASE, STEP

    if not enabled:
        monkeypatch.setenv(F.ENV, "0")
    st_path = _isolate_stage(tmp_path, monkeypatch)
    x = _ticket(DOT, "DOTUSDT")
    x["valid_until_shanghai"] = "2026-12-29 00:00"
    legacy = payload("stage_reclaim_early_exit")
    legacy.pop("_push")
    STF.OUT_DIR.mkdir(parents=True, exist_ok=True)
    legacy_path = STF.OUT_DIR / "legacy.json"
    legacy_path.write_text(json.dumps(legacy), encoding="utf-8")
    initial = {
        "emitted": {
            "legacy": {
                "at": "2026-12-29T11:59:00+08:00", "kind": legacy["kind"], "push": True,
                "notification_id": "notification-legacy", "path": str(legacy_path),
                "source_event_id": DOT,
            }
        },
        "tickets": {DOT: {"has_live_position": position}},
        "delivered_tickets": {},
    }
    st_path.write_text(json.dumps(initial), encoding="utf-8")
    monkeypatch.setattr(STF, "load_tracked", lambda now_ms: ([x], []))
    monkeypatch.setattr(STF, "fetch_bars", lambda ticket, now_ms: [[BASE, 100, 101, 99, 99.4, 1000]])
    # Keep the synthetic ticket within the existing tracking horizon.
    monkeypatch.setattr(STF.time, "time", lambda: (BASE + 2 * STEP) / 1000.0)
    x["delivered_ms"] = BASE
    monkeypatch.setattr(STF, "evaluate_ticket",
                        lambda ticket, bars, cut, ts: [_cand("stage_first_retest_entry", ticket, "new")])
    monkeypatch.setattr(STF, "t57b_apply", lambda ticket, bars, ts, cands: cands)
    import prebreak_watch_pool as PWP
    monkeypatch.setattr(PWP, "evaluate_pool", lambda **kw: {})

    posted = []
    decisions = []

    def post(p):
        posted.append(copy.deepcopy(p))
        decisions.append(route(p))
        return 200, "bearer", ""

    rep = STF.run_followup(enqueue=True, wake=True, post_fn=post,
                           first_valid_break_only=False, log=lambda *_: None)
    assert not rep["errors"], rep["errors"]
    assert len(posted) == 2
    saved = json.loads(st_path.read_text(encoding="utf-8"))
    for p, d in zip(posted, decisions):
        muted = enabled and not position
        assert (d["reason"] == F.REASON) is muted
        assert d["send_telegram"] is True
        if not enabled:
            assert F.CONTEXT not in p
    assert all(
        (e.get("signal_room_filter_reason") == F.REASON) is (enabled and not position)
        for e in saved["emitted"].values()
    )


def test_workflows_expose_rollback_switch():
    for name in ("stage-watch-fast.yml", "scan_chain.yml"):
        text = (ROOT / ".github" / "workflows" / name).read_text(encoding="utf-8")
        assert F.ENV + ":" in text
