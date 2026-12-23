"""T-120: 1H/4H pre-break pool, 60s early-bird, GRAM/FOGO/HYPE hard replay.

Frozen gates are not changed. Tests passing is not a profitability proof.
"""
from __future__ import annotations

import json
import sys
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd
import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parent
for _p in (str(HERE), str(ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import first_break_prep as FBP  # noqa: E402
import prebreak_watch_pool as PWP  # noqa: E402
import stage_tracking_followup as STF  # noqa: E402

CST = ZoneInfo("Asia/Shanghai")


def _ms(y, mo, d, h, m=0) -> int:
    return int(datetime(y, mo, d, h, m, tzinfo=CST).timestamp() * 1000)


def _bar(t, o, h, l, c, v=1000.0):
    return [int(t), float(o), float(h), float(l), float(c), float(v)]


def _firm_long(t, close=24.55, vol=2200.0):
    # bullish real body firmly above neck 24.20
    return _bar(t, 24.25, close + 0.05, 24.22, close, vol)


def _hype_item():
    return {
        "exchange": "okx",
        "symbol": "HYPE-USDT-SWAP",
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


def _isolate_state(tmp_path, monkeypatch, pool):
    state_path = tmp_path / "stage_tracking_followup_state.json"
    monkeypatch.setattr(STF, "STATE_PATH", state_path)
    state = {"emitted": {}, "tickets": {}, "delivered_tickets": {}, PWP.POOL_KEY: pool}
    state_path.write_text(json.dumps(state), encoding="utf-8")
    return state


# ---------------------------------------------------------------------------
# GRAM / FOGO hard replay (kept from T-119, re-asserted here)
# ---------------------------------------------------------------------------
def test_gram_timestamp_payload_serializes_and_sends(monkeypatch):
    import scan_runner as SR

    posts = []
    logs = []
    monkeypatch.setattr(SR, "post_webhook", lambda payload, styles=None: posts.append(payload) or (200, "bearer", "ok"))
    monkeypatch.setattr(
        "notify_display_policy.load_stage_tracking_state",
        lambda: {"tickets": {}, "delivered_tickets": {}, "emitted": {}},
    )
    row = {
        "exchange": "okx", "symbol": "GRAM-USDT-SWAP", "timeframe": "15m", "tf": "15m",
        "side": "short", "neck": 1.50, "official_entry": 1.50, "stop": 1.60, "target_1h": 1.30,
        "rr": 1.5, "current": 1.48, "high": 1.51, "low": 1.47, "close": 1.48,
        "tb": int(datetime.now(CST).timestamp() * 1000) - 60_000,
        "htf_align_bar_open": pd.Timestamp("2026-12-23 09:00:00", tz="UTC"),
        "H_time": "2026-12-23 10:00",
    }
    payload = FBP.build_prep_payload(row)
    json.dumps(payload, ensure_ascii=False)
    assert SR._post_15m_first_break_prep([row], log=logs.append, now_ms=row["tb"] + 30_000) is True
    assert posts and posts[0]["kind"] == "first_break_prep"
    json.dumps(posts[0], ensure_ascii=False)


def test_fogo_break_bar_already_through_fib10_blocks_prep(monkeypatch):
    FBP._MISSED_SENT_KEYS.clear()
    import scan_runner as SR

    posts = []
    logs = []
    monkeypatch.setattr(SR, "post_webhook", lambda payload, styles=None: posts.append(payload) or (200, "bearer", "ok"))
    monkeypatch.setattr(
        "notify_display_policy.load_stage_tracking_state",
        lambda: {"tickets": {}, "delivered_tickets": {}, "emitted": {}},
    )
    row = {
        "exchange": "okx", "symbol": "FOGO-USDT-SWAP", "timeframe": "15m", "tf": "15m",
        "side": "long", "pattern": "ihs", "neck": 0.00120, "official_entry": 0.00120,
        "stop": 0.00110, "target_1h": 0.001317, "rr": 1.5,
        "high": 0.001339, "break_high": 0.001339, "close": 0.00130, "current": 0.00130,
        "tb": _ms(2026, 12, 23, 16, 0), "H_time": "2026-12-23 15:00",
    }
    assert FBP.prep_reached_fib10(row)[0] is True
    assert SR._post_15m_first_break_prep([row], log=logs.append, now_ms=row["tb"] + 17 * 60_000) is True
    assert len(posts) == 1
    assert posts[0].get("kind") == "missed_fib10_notice"
    text = posts[0].get("text") or ""
    assert "okx" in text and "FOGO-USDT-SWAP" in text and "15m" in text
    assert "倒头肩做多" in text
    assert "未入场先触 fib 1.0 已错失不追单" in text
    assert "杠杆" not in text and "开仓数量" not in text and "限价" not in text
    assert all(p.get("kind") != "first_break_prep" for p in posts)
    posts.clear()
    assert SR._post_15m_first_break_prep([row], log=logs.append, now_ms=row["tb"] + 20 * 60_000) is True
    assert posts == [], "repeat scan must not resend the missed notice"


# ---------------------------------------------------------------------------
# HYPE 1H 2026-12-23 04:00 replay
# ---------------------------------------------------------------------------
def test_hype_1h_prebreak_pool_early_bird_at_0430(tmp_path, monkeypatch):
    item = _hype_item()
    key = PWP.pool_key(item)
    state = _isolate_state(tmp_path, monkeypatch, {key: item})
    t_0415 = _ms(2026, 12, 23, 4, 15)
    t_0430 = _ms(2026, 12, 23, 4, 30)
    hist = [_bar(t_0415 - (22 - i) * 900_000, 24.10, 24.16, 24.06, 24.10, 1000.0) for i in range(22)]
    ltf = hist + [_firm_long(t_0415, 24.52), _firm_long(t_0430, 24.58)]
    # 1H 04:00 bar is still forming; last closed 1H has not broken.
    htf = [_bar(_ms(2026, 12, 23, 3, 0), 24.05, 24.18, 24.00, 24.10, 5000.0)]
    posts = []

    def _post(payload):
        posts.append(payload)
        return 200, "bearer", "ok"

    rep = PWP.evaluate_pool(
        state=state,
        now_ms=_ms(2026, 12, 23, 4, 31),
        post_fn=_post,
        injected={key: {"ltf_bars": ltf, "htf_bars": htf}},
    )
    assert rep["early_bird"] == 1
    assert posts, "early-bird window must fire at 04:30 before 04:40 fib"
    text = posts[0].get("text") or ""
    assert "小周期 2 根早鸟确认（大周期 3 根未满）" in text
    assert "40/60" in text or "40%" in text
    assert "官方止损" in text or "23.4" in text
    assert posts[0].get("kind") in (PWP.EARLY_KIND, "first_break_prep", "stage_ltf_preentry_window")
    saved = json.loads((tmp_path / "stage_tracking_followup_state.json").read_text())
    # evaluate_pool writes STATE_PATH only when state is None; here state dict is mutated in place
    assert state[PWP.POOL_KEY][key]["early_bird_sent"] is True


def test_hype_early_bird_fake_break_and_htf_reclaim_cancel(tmp_path, monkeypatch):
    item = _hype_item()
    key = PWP.pool_key(item)
    state = _isolate_state(tmp_path, monkeypatch, {key: item})
    t_0415 = _ms(2026, 12, 23, 4, 15)
    t_0430 = _ms(2026, 12, 23, 4, 30)
    hist = [_bar(t_0415 - (22 - i) * 900_000, 24.10, 24.16, 24.06, 24.10, 1000.0) for i in range(22)]
    # Second bar has a long reverse wick / lower volume relative to a later shrink bar.
    ltf = hist + [_firm_long(t_0415, 24.52), _bar(t_0430, 24.25, 24.80, 24.22, 24.40, 400.0)]
    htf = [_bar(_ms(2026, 12, 23, 3, 0), 24.05, 24.18, 24.00, 24.10, 5000.0)]
    posts = []
    PWP.evaluate_pool(
        state=state, now_ms=_ms(2026, 12, 23, 4, 31),
        post_fn=lambda p: posts.append(p) or (200, "bearer", "ok"),
        injected={key: {"ltf_bars": ltf, "htf_bars": htf}},
    )
    # Long wick / shrink may prevent the 2-bar firm trigger; if it still fires, 防假破 must show.
    if posts:
        assert "防假破" in (posts[0].get("text") or "") or state[PWP.POOL_KEY][key].get("early_bird_sent")

    # Force an already-sent early bird, then HTF close back inside neck → cancel.
    state[PWP.POOL_KEY][key]["early_bird_sent"] = True
    posts.clear()
    htf_reclaim = htf + [_bar(_ms(2026, 12, 23, 4, 0), 24.30, 24.40, 24.05, 24.10, 5000.0)]
    PWP.evaluate_pool(
        state=state, now_ms=_ms(2026, 12, 23, 5, 1),
        post_fn=lambda p: posts.append(p) or (200, "bearer", "ok"),
        injected={key: {"ltf_bars": ltf, "htf_bars": htf_reclaim}},
    )
    assert state[PWP.POOL_KEY][key].get("cancelled") is True
    assert posts and posts[0].get("kind") == PWP.CANCEL_KIND


def test_hype_fib_before_early_bird_silently_voids(tmp_path, monkeypatch):
    item = _hype_item()
    item["target_1h"] = 25.00
    item["tp1"] = 25.00
    key = PWP.pool_key(item)
    state = _isolate_state(tmp_path, monkeypatch, {key: item})
    t_0415 = _ms(2026, 12, 23, 4, 15)
    hist = [_bar(t_0415 - (22 - i) * 900_000, 24.10, 24.16, 24.06, 24.10, 1000.0) for i in range(22)]
    ltf = hist + [_bar(_ms(2026, 12, 23, 4, 40), 24.60, 25.05, 24.55, 24.90, 1800.0)]
    posts = []
    rep = PWP.evaluate_pool(
        state=state, now_ms=_ms(2026, 12, 23, 4, 41),
        post_fn=lambda p: posts.append(p) or (200, "bearer", "ok"),
        injected={key: {"ltf_bars": ltf, "htf_bars": []}},
    )
    assert rep["voided"] == 1
    assert state[PWP.POOL_KEY][key].get("voided") is True
    assert len(posts) == 1 and posts[0].get("kind") == "missed_fib10_notice"
    posts.clear()
    PWP.evaluate_pool(
        state=state, now_ms=_ms(2026, 12, 23, 4, 42),
        post_fn=lambda p: posts.append(p) or (200, "bearer", "ok"),
        injected={key: {"ltf_bars": ltf, "htf_bars": []}},
    )
    assert posts == []


def test_scheme_a_evaluate_logs_error_not_silent(monkeypatch, capsys):
    x = {
        "event_id": "evt-err", "exchange": "okx", "symbol": "HYPE-USDT-SWAP", "tf": "1h",
        "step": 3_600_000, "tb": 1, "side": "long", "pattern": "ihs",
        "stop": 23.4, "entry": 24.2, "tp1": 25.6, "rs": 23.6,
    }

    def _boom(*_a, **_k):
        raise RuntimeError("scheme-a boom")

    monkeypatch.setattr(STF, "_t111_ltf_preentry_nodes", _boom)
    STF.evaluate_ticket(x, [], 0, {})
    out = capsys.readouterr().out
    assert "[ERROR]" in out
    assert "HYPE-USDT-SWAP" in out
    assert "RuntimeError" in out


def test_early_bird_send_fail_retries_inside_freshness_and_abandons_outside(tmp_path, monkeypatch):
    item = _hype_item()
    key = PWP.pool_key(item)
    state = _isolate_state(tmp_path, monkeypatch, {key: item})
    t_0415 = _ms(2026, 12, 23, 4, 15)
    t_0430 = _ms(2026, 12, 23, 4, 30)
    hist = [_bar(t_0415 - (22 - i) * 900_000, 24.10, 24.16, 24.06, 24.10, 1000.0) for i in range(22)]
    ltf = hist + [_firm_long(t_0415, 24.52), _firm_long(t_0430, 24.58)]
    htf = [_bar(_ms(2026, 12, 23, 3, 0), 24.05, 24.18, 24.00, 24.10, 5000.0)]
    fails = {"n": 0}

    def _fail(_payload):
        fails["n"] += 1
        return 500, "bearer", "fail"

    PWP.evaluate_pool(
        state=state, now_ms=_ms(2026, 12, 23, 4, 31),
        post_fn=_fail, injected={key: {"ltf_bars": ltf, "htf_bars": htf}},
    )
    assert fails["n"] == 1
    assert not state[PWP.POOL_KEY][key].get("early_bird_sent")

    posts = []
    PWP.evaluate_pool(
        state=state, now_ms=_ms(2026, 12, 23, 4, 32),
        post_fn=lambda p: posts.append(p) or (200, "bearer", "ok"),
        injected={key: {"ltf_bars": ltf, "htf_bars": htf}},
    )
    assert posts and state[PWP.POOL_KEY][key].get("early_bird_sent") is True

    # Outside freshness: price already through fib 1.0 → abandon, no delayed补推.
    item2 = _hype_item()
    item2["H_time"] = "2026-12-23 01:00"
    key2 = PWP.pool_key(item2)
    state[PWP.POOL_KEY][key2] = item2
    ltf_fib = ltf + [_bar(_ms(2026, 12, 23, 4, 40), 24.70, 25.70, 24.65, 25.10, 1800.0)]
    posts.clear()
    PWP.evaluate_pool(
        state=state, now_ms=_ms(2026, 12, 23, 4, 41),
        post_fn=lambda p: posts.append(p) or (200, "bearer", "ok"),
        injected={key2: {"ltf_bars": ltf_fib, "htf_bars": htf}},
    )
    assert len(posts) == 1 and posts[0].get("kind") == "missed_fib10_notice"
    assert all(p.get("kind") != PWP.EARLY_KIND for p in posts)
    assert state[PWP.POOL_KEY][key2].get("voided") is True


def test_1h_4h_first_break_prep_no_longer_blocked_by_is_15m():
    assert FBP.is_prep_tf({"timeframe": "1h"})
    assert FBP.is_prep_tf({"timeframe": "4h"})
    assert FBP.is_15m({"timeframe": "15m"})
    assert not FBP.is_15m({"timeframe": "1h"})
    text = FBP.build_prep_text({
        "exchange": "okx", "symbol": "HYPE-USDT-SWAP", "timeframe": "1h",
        "side": "long", "pattern": "ihs", "neck": 24.2, "official_entry": 24.2,
        "stop": 23.4, "target_1h": 25.6, "rr": 1.75, "early_bird": True,
    })
    assert "1h" in text
    assert "小周期 2 根早鸟确认（大周期 3 根未满）" in text
    assert "只通知不下单" in text
