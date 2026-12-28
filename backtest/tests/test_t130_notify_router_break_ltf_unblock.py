"""T-130: break / LTF pre-entry nodes must reach the main-chat webhook.

prebreak_watch_pool keeps pool status "观望" on tickets after the neck breaks,
so first_break_prep and stage_ltf_preentry_window were classified as
observation and suppressed from the Grok main-chat webhook
(tg=sent grok=suppressed reason=observation). This regression drives the real
pool evaluator, captures the payloads it emits, and routes them through
notify_router.decide_channels.

Pure observation (watch / forming / reverse incubating), missed_fib10_notice
and stage_ltf_preentry_cancel stay Telegram-only. Exchange scope of
dual_actionable_only and binance_actionable_only is unchanged.
Notify-only. Frozen gates untouched. Passing tests is not profitability proof.
"""
from __future__ import annotations

import copy
import json
import sys
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parent
for _p in (str(HERE), str(ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import notify_router as NR  # noqa: E402
import prebreak_watch_pool as PWP  # noqa: E402
import stage_tracking_followup as STF  # noqa: E402

CST = ZoneInfo("Asia/Shanghai")


def _ms(y, mo, d, h, m=0) -> int:
    return int(datetime(y, mo, d, h, m, tzinfo=CST).timestamp() * 1000)


def _bar(t, o, h, l, c, v=1000.0):
    return [int(t), float(o), float(h), float(l), float(c), float(v)]


def _firm_long(t, close=24.55, vol=2200.0):
    return _bar(t, 24.25, close + 0.05, 24.22, close, vol)


def _env(**extra):
    env = {
        "TELEGRAM_BOT_TOKEN": "123456:TESTTOKEN_do_not_leak",
        "TELEGRAM_CHAT_ID": "998877665",
        "HS_TELEGRAM_ENABLED": "1",
    }
    env.update(extra)
    return env


def _pool_item(exchange="okx"):
    symbol = "HYPE-USDT-SWAP" if exchange == "okx" else "HYPEUSDT"
    return {
        "exchange": exchange,
        "symbol": symbol,
        "tf": "1h",
        "timeframe": "1h",
        "side": "long",
        "pattern": "ihs",
        "status": "观望",
        "H_time": "2026-12-23 00:00",
        "h_ms": _ms(2026, 12, 23, 0, 0),
        "H_ms": _ms(2026, 12, 23, 0, 0),
        "rs_ms": _ms(2026, 12, 23, 2, 0),
        "R_ms": _ms(2026, 12, 23, 2, 0),
        "R_time": "2026-12-23 02:00",
        "neck": 24.20,
        "break_level": 24.20,
        "official_entry": 24.20,
        "entry": 24.20,
        "stop": 23.40,
        "target_1h": 25.60,
        "tp1": 25.60,
        "current": 24.10,
        "close": 24.10,
        "high": 24.18,
        "low": 24.02,
        "rr": 1.75,
        "neck_standard_angle_deg": 1.0,
    }


_T0415 = _ms(2026, 12, 23, 4, 15)
_T0430 = _ms(2026, 12, 23, 4, 30)
_HIST = [_bar(_T0415 - (22 - i) * 900_000, 24.10, 24.16, 24.06, 24.10, 1000.0) for i in range(22)]
_LTF_EARLY = _HIST + [_firm_long(_T0415, 24.52), _firm_long(_T0430, 24.58)]
_HTF_UNBROKEN = [_bar(_ms(2026, 12, 23, 3, 0), 24.05, 24.18, 24.00, 24.10, 5000.0)]


def _emit(tmp_path, monkeypatch, item, *, ltf, htf, now_ms):
    monkeypatch.setattr(STF, "STATE_PATH", tmp_path / "stage_tracking_followup_state.json")
    key = PWP.pool_key(item)
    state = {"emitted": {}, "tickets": {}, "delivered_tickets": {}, PWP.POOL_KEY: {key: copy.deepcopy(item)}}
    posts: list[dict] = []
    PWP.evaluate_pool(
        state=state,
        now_ms=now_ms,
        post_fn=lambda p: posts.append(p) or (200, "bearer", "ok"),
        injected={key: {"ltf_bars": ltf, "htf_bars": htf}},
    )
    return posts


def _early_bird(tmp_path, monkeypatch, exchange="okx"):
    posts = _emit(
        tmp_path, monkeypatch, _pool_item(exchange),
        ltf=_LTF_EARLY, htf=_HTF_UNBROKEN, now_ms=_ms(2026, 12, 23, 4, 31),
    )
    hits = [p for p in posts if p.get("kind") == "stage_ltf_preentry_window"]
    assert hits, f"pool must emit stage_ltf_preentry_window, got {[p.get('kind') for p in posts]}"
    return hits[0]


def _first_break(tmp_path, monkeypatch, exchange="okx"):
    htf = [_bar(_ms(2026, 12, 23, 4, 0), 24.10, 24.60, 24.05, 24.50, 5000.0)]
    ltf = _HIST + [_bar(_T0415, 24.10, 24.30, 24.05, 24.25), _bar(_T0430, 24.25, 24.55, 24.20, 24.50)]
    posts = _emit(
        tmp_path, monkeypatch, _pool_item(exchange),
        ltf=ltf, htf=htf, now_ms=_ms(2026, 12, 23, 5, 1),
    )
    hits = [p for p in posts if p.get("kind") == "first_break_prep"]
    assert hits, f"pool must emit first_break_prep, got {[p.get('kind') for p in posts]}"
    return hits[0]


def _missed(tmp_path, monkeypatch, exchange="okx"):
    ltf = _HIST + [_bar(_T0415, 24.10, 25.70, 24.05, 25.65)]
    posts = _emit(
        tmp_path, monkeypatch, _pool_item(exchange),
        ltf=ltf, htf=_HTF_UNBROKEN, now_ms=_ms(2026, 12, 23, 4, 31),
    )
    hits = [p for p in posts if p.get("kind") == "missed_fib10_notice"]
    assert hits, f"pool must emit missed_fib10_notice, got {[p.get('kind') for p in posts]}"
    return hits[0]


def _cancel(tmp_path, monkeypatch, exchange="okx"):
    item = _pool_item(exchange)
    item["early_bird_sent"] = True
    htf = [_bar(_ms(2026, 12, 23, 4, 0), 24.30, 24.35, 23.90, 24.00, 5000.0)]
    posts = _emit(
        tmp_path, monkeypatch, item,
        ltf=_LTF_EARLY, htf=htf, now_ms=_ms(2026, 12, 23, 5, 1),
    )
    hits = [p for p in posts if p.get("kind") == "stage_ltf_preentry_cancel"]
    assert hits, f"pool must emit stage_ltf_preentry_cancel, got {[p.get('kind') for p in posts]}"
    return hits[0]


def _merged(payload):
    p = copy.deepcopy(payload)
    peer = copy.deepcopy(p["signals"][0])
    if str(peer.get("exchange")) == "okx":
        peer["exchange"], peer["symbol"] = "binance", "HYPEUSDT"
    else:
        peer["exchange"], peer["symbol"] = "okx", "HYPE-USDT-SWAP"
    p["signals"].append(peer)
    p["cross_exchange_peers"] = [{"exchange": peer["exchange"], "symbol": peer["symbol"]}]
    return p


def _assert_pool_watch_status(payload):
    assert payload["signals"][0].get("status") == "观望", json.dumps(
        {k: payload["signals"][0].get(k) for k in ("kind", "status")}, ensure_ascii=False
    )


@pytest.mark.parametrize("exchange", ["binance", "okx"])
def test_pool_early_bird_two_bar_reaches_main_chat_and_first_break_is_silent_by_default(tmp_path, monkeypatch, exchange):
    # T-91: ltf_two_bar_body fast-lane passes curated Signal Room gate by default.
    eb = _early_bird(tmp_path / "eb", monkeypatch, exchange)
    _assert_pool_watch_status(eb)
    d_eb = NR.decide_channels(eb, env=_env())
    assert d_eb["blocked"] is False
    assert d_eb["send_telegram"] is True
    assert d_eb["send_grok"] is True
    assert d_eb["reason"] == ("okx_actionable" if exchange == "okx" else "binance_actionable")

    # T-91: first_break_prep stays silent in backend pool (Telegram ledger only) under default curated gate;
    # HS_SIGNAL_ROOM_CURATED_GATE=0 restores legacy dual_actionable_only behavior.
    fb = _first_break(tmp_path / "fb", monkeypatch, exchange)
    _assert_pool_watch_status(fb)
    d_fb_curated = NR.decide_channels(fb, env=_env())
    assert d_fb_curated["blocked"] is False
    assert d_fb_curated["send_telegram"] is True
    assert d_fb_curated["send_grok"] is False
    assert d_fb_curated["reason"] == "signal_room_first_break_silent"

    d_fb_legacy = NR.decide_channels(fb, env=_env(HS_SIGNAL_ROOM_CURATED_GATE="0"))
    assert d_fb_legacy["send_telegram"] is True
    assert d_fb_legacy["send_grok"] is True
    assert d_fb_legacy["reason"] == ("okx_actionable" if exchange == "okx" else "binance_actionable")


def test_pool_early_bird_merged_dual_exchange_reaches_main_chat(tmp_path, monkeypatch):
    payload = _merged(_early_bird(tmp_path, monkeypatch, "binance"))
    _assert_pool_watch_status(payload)
    d = NR.decide_channels(payload, env=_env())
    assert d["send_telegram"] is True
    assert d["send_grok"] is True
    assert d["reason"] == "binance_actionable"


@pytest.mark.parametrize("exchange", ["binance", "okx"])
@pytest.mark.parametrize("builder", [_missed, _cancel])
def test_pool_missed_and_cancel_stay_telegram_only(tmp_path, monkeypatch, exchange, builder):
    payload = builder(tmp_path, monkeypatch, exchange)
    _assert_pool_watch_status(payload)
    d = NR.decide_channels(payload, env=_env())
    assert d["blocked"] is False
    assert d["send_telegram"] is True
    assert d["send_grok"] is False
    assert d["reason"] == "observation"


@pytest.mark.parametrize("builder", [_first_break, _early_bird])
def test_binance_actionable_only_scope_unchanged_for_pool_nodes(tmp_path, monkeypatch, builder):
    env = _env(HS_GROK_WEBHOOK_MODE="binance_actionable_only", HS_SIGNAL_ROOM_CURATED_GATE="0")
    d_okx = NR.decide_channels(builder(tmp_path / "okx", monkeypatch, "okx"), env=env)
    assert d_okx["send_grok"] is False
    assert d_okx["reason"] == "okx_only"
    d_bn = NR.decide_channels(builder(tmp_path / "bn", monkeypatch, "binance"), env=env)
    assert d_bn["send_grok"] is True


def _stage_payload(kind, status="观望", **extra):
    sig = {
        "kind": kind,
        "exchange": "binance",
        "symbol": "BTCUSDT",
        "status": status,
        "notify_body": f"币安 BTCUSDT {kind}",
    }
    sig.update(extra)
    return {"kind": kind, "exchange": "binance", "symbol": "BTCUSDT", "text": sig["notify_body"], "signals": [sig]}


@pytest.mark.parametrize("kind", [
    "signals",
    "ihs_long",
    "valid_break_confirm",
    "stage_first_entry_hint",
    "stage_three_close_left",
    "stage_first_retest_entry",
    "stage_second_entry_hint",
    "stage_rebreak_third_entry",
    "stage_rs_reject_second_entry",
    "stage_rs_reject_third_entry",
    "stage_rs_intrabar_pierce_alert",
    "stage_rs_reclaim_exit",
    "stage_rs_stop_exit",
    "stage_tp1",
    "stage_fib_1.0",
    "stage_stop",
])
def test_break_followup_exit_kinds_with_leftover_watch_status_reach_main_chat(kind):
    d = NR.decide_channels(_stage_payload(kind), env=_env(HS_SIGNAL_ROOM_CURATED_GATE="0"))
    assert d["send_grok"] is True, d


@pytest.mark.parametrize("payload", [
    _stage_payload("watch", watch_only=True),
    _stage_payload("forming", status="forming", observe_only=True),
    _stage_payload("stage_reverse_incubating", status="反向孕育观察"),
    _stage_payload("watch", status="可入场"),
    _stage_payload("first_break_prep", watch_only=True),
    _stage_payload("stage_ltf_preentry_window", non_actionable=True),
    _stage_payload("valid_break_confirm", status="反向孕育观察"),
    _stage_payload("stage_three_close_left", already_realized_skip=True),
    _stage_payload("missed_fib10_notice"),
    _stage_payload("stage_ltf_preentry_cancel"),
])
def test_pure_observation_and_non_execution_notices_stay_telegram_only(payload):
    d = NR.decide_channels(payload, env=_env())
    assert d["send_telegram"] is True
    assert d["send_grok"] is False
    assert d["reason"] == "observation"


def test_workflow_runs_this_regression_and_frozen_boundaries_untouched():
    tests = (ROOT / ".github" / "workflows" / "tests.yml").read_text(encoding="utf-8")
    scan = (ROOT / ".github" / "workflows" / "scan.yml").read_text(encoding="utf-8")
    assert "tests/test_t130_notify_router_break_ltf_unblock.py" in tests
    assert 'HS_PUSH_DISABLED: "1"' in scan
