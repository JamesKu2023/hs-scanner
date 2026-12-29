"""T-95: dual-channel production wiring (Bug A) and cross-exchange merge self-dedup (Bug B)."""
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

import notify_idempotency as NI  # noqa: E402
import notify_router as NR  # noqa: E402
import stage_tracking_followup as STF  # noqa: E402

STEP = 900_000
T0 = 1_798_498_800_000


def _env():
    return {"HS_TELEGRAM_ENABLED": "0", "HS_SIGNAL_ROOM_CURATED_GATE": "1"}


def _flat_bars(n, px, rng, start=T0 - 20 * STEP):
    out = []
    for i in range(n):
        out.append([start + i * STEP, px, px + rng / 2, px - rng / 2, px, 1000.0])
    return out


def _ticket(side):
    long_ = side == "long"
    neck = 100.0
    return {
        "event_id": f"evt-t95-{side}",
        "signal_id": ("ihs-long|" if long_ else "hs|") + f"binance|TESTUSDT|15m|{side}",
        "exchange": "binance",
        "symbol": "TESTUSDT",
        "tf": "15m",
        "step": STEP,
        "side": side,
        "pattern": "ihs" if long_ else "hs",
        "t1": T0 - 10 * STEP, "y1": neck,
        "t2": T0 - 4 * STEP, "y2": neck,
        "tb": T0,
        "rs_t": T0 - 3 * STEP,
        "entry": neck,
        "neck": neck,
        "stop": 99.0 if long_ else 101.0,
        "tp1": 102.1 if long_ else 97.9,
        "score100_pattern": 60.0,
        "_disable_ltf_extreme_fetch": True,
    }


def _post_break_bars(side, excursion, reclaim=False):
    """Pre-break flat bars (range 1.0) then post-break bars moving 'excursion' away from neck."""
    bars = _flat_bars(20, 100.0, 1.0)
    if side == "long":
        bars.append([T0, 100.0, 100.4, 99.9, 100.3, 1200.0])
        bars.append([T0 + STEP, 100.3, 100.0 + excursion, 100.2, 100.0 + excursion * 0.8, 1100.0])
        last_close = 99.8 if reclaim else 100.0 + excursion * 0.7
    else:
        bars.append([T0, 100.0, 100.1, 99.6, 99.7, 1200.0])
        bars.append([T0 + STEP, 99.7, 99.8, 100.0 - excursion, 100.0 - excursion * 0.8, 1100.0])
        last_close = 100.2 if reclaim else 100.0 - excursion * 0.7
    bars.append([T0 + 2 * STEP, last_close, last_close + 0.2, last_close - 0.2, last_close, 900.0])
    return bars


def _cand(x, kind, score):
    c = STF.build_stage_candidate(
        kind=kind, x=x, stage="小周期前置回踩窗口", entry_hint="尚未提示第一次入场", situation="大周期定骨架，小周期紧盯回踩，40/60 拆单仅作参考",
        body=f"{x['symbol']} test", confirm_close_ms=T0 + 3 * STEP, push=True,
    )
    for s in c["signals"]:
        s["score100_pattern"] = score
        s["rr_tp1"] = 2.0
        s["neck_standard_angle_deg"] = 0.2 if x["side"] == "long" else -0.2
    c["score100_pattern"] = score
    return c


@pytest.mark.parametrize("side", ["short", "long"])
@pytest.mark.parametrize("kind", ["stage_three_close_left", "stage_ltf_preentry_window"])
def test_score60_with_extreme_b_ge_1_5_atr_passes_signal_room(side, kind):
    x = _ticket(side)
    bars = _post_break_bars(side, excursion=3.0)
    c = _cand(x, kind, 60.0)
    STF.attach_dual_channel_facts(x, bars, {}, [c])
    sig = c["signals"][0]
    assert sig["extreme_b_atr_mult"] >= 1.5
    assert sig["valid_extreme_b"] is True
    assert sig["reclaimed_inside"] is False
    d = NR.decide_channels(c, env=_env())
    assert "dual_channel_unmet" not in d["signal_room_block_reasons"]
    assert d["signal_room_channel"] == "extreme_b_pullback"
    assert d["send_grok"] is True


@pytest.mark.parametrize("side", ["short", "long"])
def test_xlm_score49_still_blocked_even_with_2_5_atr_extreme(side):
    x = _ticket(side)
    bars = _post_break_bars(side, excursion=3.0)
    c = _cand(x, "stage_ltf_preentry_window", 49.0)
    STF.attach_dual_channel_facts(x, bars, {}, [c])
    assert c["signals"][0]["extreme_b_atr_mult"] >= 1.5
    d = NR.decide_channels(c, env=_env())
    assert d["send_grok"] is False
    assert any(r.startswith("weak_pattern_score:49") for r in d["signal_room_block_reasons"])


@pytest.mark.parametrize("side", ["short", "long"])
def test_score60_without_extreme_or_two_bar_is_dual_channel_unmet(side):
    x = _ticket(side)
    bars = _post_break_bars(side, excursion=0.6)
    c = _cand(x, "stage_ltf_preentry_window", 60.0)
    STF.attach_dual_channel_facts(x, bars, {}, [c])
    sig = c["signals"][0]
    assert sig["extreme_b_atr_mult"] < 1.5
    assert sig["two_bar_vol_break"] is False
    d = NR.decide_channels(c, env=_env())
    assert d["send_grok"] is False
    assert "dual_channel_unmet" in d["signal_room_block_reasons"]


@pytest.mark.parametrize("side", ["short", "long"])
def test_score60_two_bar_fast_lane_after_htf_first_close_passes(side, monkeypatch):
    x = _ticket(side)
    x["ltf_preentry_trigger"] = "htf_first_close"
    bars = _post_break_bars(side, excursion=0.6)
    ts = {"ltf_preentry_snapshot": {"trigger": "htf_first_close", "ltf_two_bar": True}}
    c = _cand(x, "stage_ltf_preentry_window", 60.0)
    c["signals"][0]["ltf_preentry_trigger"] = "htf_first_close"
    STF.attach_dual_channel_facts(x, bars, ts, [c])
    assert c["signals"][0]["two_bar_vol_break"] is True
    d = NR.decide_channels(c, env=_env())
    assert d["send_grok"] is True
    assert d["signal_room_channel"] == "two_bar_vol_break"


def test_persist_snapshot_records_ltf_two_bar_flag():
    import ltf_preentry_split as LPS
    ts = {}
    LPS.persist_snapshot(ts, {"trigger": "htf_first_close", "ltf_two_bar": {"trigger": "ltf_two_bar_body"}})
    assert ts["ltf_preentry_snapshot"]["ltf_two_bar"] is True
    ts2 = {}
    LPS.persist_snapshot(ts2, {"trigger": "htf_first_close", "ltf_two_bar": None})
    assert ts2["ltf_preentry_snapshot"]["ltf_two_bar"] is False


def test_route_log_appends_score_rr_batr_channel():
    lines = []
    NR.log_route(
        {"kind": "stage_ltf_preentry_window", "exchange": "binance", "signal_id": "s",
         "reason": "binance_actionable", "mode": "dual_actionable_only",
         "signal_room_pattern_score": 60.0, "signal_room_rr": 2.09,
         "signal_room_b_atr": 2.51, "signal_room_channel": "extreme_b_pullback"},
        tg="sent", grok="sent", log=lines.append,
    )
    line = lines[0]
    assert line.startswith("[notify-route] kind=stage_ltf_preentry_window")
    assert "tg=sent grok=sent" in line
    assert "score=60" in line and "rr=2.09" in line and "b_atr=2.51" in line
    assert "channel=extreme_b_pullback" in line


def test_direct_scan_payload_reads_independent_ltf_two_bar():
    payload = {
        "kind": "signals",
        "signals": [{
            "kind": "signals", "exchange": "binance", "symbol": "SOLUSDT", "tf": "15m",
            "side": "short", "status": "可入场", "H_time": "2026-12-28 18:00", "tb": 1766920000000,
            "neck": 100.0, "entry": 100.0, "stop": 105.0, "tp1": 90.75, "rr_tp1": 1.85,
            "neck_standard_angle_deg": 1.5, "score100_pattern": 68.0,
            "ltf_preentry_trigger": "htf_first_close",
            "ltf_preentry": {"trigger": "htf_first_close", "ltf_two_bar": {"trigger": "ltf_two_bar_body"}},
        }],
    }
    g = NR.evaluate_signal_room_gate(payload, env=_env())
    assert "dual_channel_unmet" not in g["block_reasons"]
    assert g["channel"] == "two_bar_vol_break"


# ---------------------------------------------------------------- Bug B
def _stage_cand(exchange, symbol, side="short"):
    return {
        "kind": "stage_ltf_preentry_window",
        "text": f"{exchange} {symbol} 4h DOT",
        "notification_id": f"notification-{exchange}-dot",
        "signals": [{
            "kind": "stage_ltf_preentry_window",
            "exchange": exchange, "symbol": symbol, "timeframe": "4h", "tf": "4h",
            "side": side, "signal_id": f"stage_ltf_preentry_window|hs|{exchange}|{symbol}|4h",
            "source_event_id": f"evt-dot-{exchange}",
            "H_time": "2026-12-28 04:00", "tb": 1766900000000,
            "bar_open_ms": 1766950000000,
            "entry": 2.0, "stop": 2.1, "tp1": 1.8,
            "text": f"{exchange} {symbol}",
        }],
    }


def _merge_state(tmp_path):
    bn = tmp_path / "bn.json"
    ok = tmp_path / "ok.json"
    bn.write_text(json.dumps(_stage_cand("binance", "DOTUSDT")), encoding="utf-8")
    ok.write_text(json.dumps(_stage_cand("okx", "DOT-USDT-SWAP")), encoding="utf-8")
    return {
        "emitted": {
            "k-bn": {"path": str(bn), "exchange": "binance", "symbol": "DOTUSDT", "tf": "4h",
                     "kind": "stage_ltf_preentry_window", "push": True, "notification_id": "notification-binance-dot"},
            "k-ok": {"path": str(ok), "exchange": "okx", "symbol": "DOT-USDT-SWAP", "tf": "4h",
                     "kind": "stage_ltf_preentry_window", "push": True, "notification_id": "notification-okx-dot"},
        },
        "delivered_tickets": {}, "tickets": {},
    }


@pytest.fixture
def ledger(tmp_path, monkeypatch):
    path = tmp_path / "notify_idempotency.json"
    monkeypatch.setenv("HS_NOTIFY_IDEMPOTENCY", "1")
    monkeypatch.setenv("HS_NOTIFY_IDEMPOTENCY_PATH", str(path))
    monkeypatch.setattr(NI, "sync_remote_ledger", lambda *a, **k: NI._empty())
    return path


def _entries(path):
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8")).get("entries") or {}


def test_merge_does_not_prewrite_xex_and_first_merged_notice_is_sent(tmp_path, ledger):
    state = _merge_state(tmp_path)
    keep = STF._merge_cross_exchange_wakes(state, ["k-bn", "k-ok"])
    assert len(keep) == 1
    primary = keep[0]
    assert not any(k.startswith("xex|") for k in _entries(ledger))
    cand = json.loads(Path(state["emitted"][primary]["path"]).read_text(encoding="utf-8"))
    assert NI.payload_already_sent(cand) is False
    sent = []

    def post(payload):
        sent.append(payload)
        NI.mark_payload_sent(payload)
        return 200, "bearer", "ok"

    res = STF.wake_candidate(primary, state["emitted"][primary], post)
    assert res["status"] == "accepted_not_delivered"
    assert len(sent) == 1
    ents = _entries(ledger)
    assert any(k.startswith("xex|") and "DOT" in k for k in ents)
    # Second identical merged trigger is deduplicated by the xex key.
    assert NI.payload_already_sent(cand) is True
    peer_key = "k-ok" if primary == "k-bn" else "k-bn"
    peer = json.loads(Path(state["emitted"][peer_key]["path"]).read_text(encoding="utf-8"))
    assert NI.payload_already_sent(peer) is True


def test_merge_failed_send_writes_no_placeholder_and_allows_retry(tmp_path, ledger):
    state = _merge_state(tmp_path)
    keep = STF._merge_cross_exchange_wakes(state, ["k-bn", "k-ok"])
    primary = keep[0]
    res = STF.wake_candidate(primary, state["emitted"][primary], lambda p: (500, "bearer", "fail"))
    assert res["status"] == "wake_failed"
    assert not any(k.startswith("xex|") for k in _entries(ledger))
    assert state["emitted"][primary].get("wake_attempted") is False
    sent = []

    def post(payload):
        sent.append(payload)
        NI.mark_payload_sent(payload)
        return 200, "telegram", "ok"

    res2 = STF.wake_candidate(primary, state["emitted"][primary], post)
    assert res2["status"] == "accepted_not_delivered"
    assert len(sent) == 1
    assert any(k.startswith("xex|") for k in _entries(ledger))


def test_merge_respects_peer_already_really_sent(tmp_path, ledger):
    state = _merge_state(tmp_path)
    peer = _stage_cand("okx", "DOT-USDT-SWAP")
    NI.mark_payload_sent(peer)
    keep = STF._merge_cross_exchange_wakes(state, ["k-bn", "k-ok"])
    primary = keep[0]
    cand = json.loads(Path(state["emitted"][primary]["path"]).read_text(encoding="utf-8"))
    assert NI.payload_already_sent(cand) is True
