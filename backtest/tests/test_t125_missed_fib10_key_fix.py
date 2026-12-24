"""T-125: missed_fib10_notice must carry `_key` and never crash followup.

Live hs-stage-watch-fast (#694–#697, STRK 15m) crashed in run_followup with
``KeyError: '_key'`` at ``_emit`` because ``_missed_fib10_candidates`` omitted
the emit contract. This file covers the H&S short and IHS long "未入场先触
fib 1.0" pipeline, round-2 idempotency, small-TF tracking exclusion, and the
``_emit`` missing-``_key`` fallback.

Frozen gates (official SL, TP1, RR_MIN=1.0, angle/proportion) stay untouched.
"""
from __future__ import annotations

import datetime as dt
import json
import sys
from pathlib import Path
from unittest import mock

import pytest

BT = Path(__file__).resolve().parents[1]
ROOT = BT.parent
for _p in (str(BT), str(ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import notify_delivery as ND  # noqa: E402
import notify_router as NR  # noqa: E402
import stage_tracking_followup as STF  # noqa: E402

STEP15 = 900_000
STEP5 = 300_000
KIND = "missed_fib10_notice"


def _cst(h: int, m: int = 0, day: int = 20) -> int:
    return int(dt.datetime(2026, 12, day, h, m, tzinfo=STF.NRT.CST).timestamp() * 1000)


def _gram_short_ticket(**overrides) -> dict:
    tb = _cst(1, 15)
    base = dict(
        event_id="evt-strk-t125-short",
        signal_id="okx|STRK-USDT-SWAP|15m|2026-12-20 00:00|可入场",
        exchange="okx",
        symbol="STRK-USDT-SWAP",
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
        notification_id="notification-strk-t125",
        valid_until_shanghai="2026-12-20 08:00",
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
        event_id="evt-strk-t125-long",
        signal_id="ihs-long|okx|STRK-USDT-SWAP|15m|2026-12-20 00:00|可入场",
        exchange="okx",
        symbol="STRK-USDT-SWAP",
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
        notification_id="notification-strk-t125-long",
        valid_until_shanghai="2026-12-20 08:00",
    )
    base.update(overrides)
    return base


def _pre_bars() -> list[list]:
    return [
        [_cst(0, 15), 0.7592, 0.7615, 0.7590, 0.7610, 28578.0],
        [_cst(0, 30), 0.7610, 0.7645, 0.7608, 0.7640, 28578.0],
        [_cst(0, 45), 0.7640, 0.7668, 0.7630, 0.7645, 28578.0],
        [_cst(1, 0), 0.7645, 0.7650, 0.7600, 0.7605, 25000.0],
    ]


def _fib10_bars_short() -> list[list]:
    return _pre_bars() + [
        [_cst(1, 15), 0.7605, 0.7608, 0.7570, 0.7580, 30000.0],
        [_cst(1, 30), 0.7580, 0.7582, 0.7450, 0.7460, 40000.0],  # hits core fib 1.0 / TP1 (0.7455)
        [_cst(1, 45), 0.7540, 0.7545, 0.7494, 0.7510, 60000.0],
        [_cst(2, 0), 0.7510, 0.7560, 0.7495, 0.7550, 45000.0],
        [_cst(2, 15), 0.7550, 0.7565, 0.7545, 0.7555, 20000.0],
    ]


def _ltf_would_track_short() -> list[list]:
    # Bars that would start T-85 LTF tracking if the ticket were still open.
    return [
        [_cst(1, 30) + i * STEP5, 0.7570, 0.7580, 0.7560, 0.7572, 12000.0]
        for i in range(6)
    ]


def _ticket_and_bars(side: str):
    if side == "short":
        x = _gram_short_ticket(_ltf_bars=_ltf_would_track_short())
        bars = _fib10_bars_short()
    else:
        x = _gram_long_ticket(_ltf_bars=[_mirror_bar(b) for b in _ltf_would_track_short()])
        bars = [_mirror_bar(b) for b in _fib10_bars_short()]
    return x, bars


def _canonical_key(x: dict) -> str:
    return STF.stage_key(KIND, str(x.get("event_id") or ""), "")


def _report():
    return {"run_at": "now", "new_candidates": [], "recorded_only": [], "enqueued": [], "errors": []}


def _assert_contract(cand: dict, x: dict) -> None:
    key = _canonical_key(x)
    assert cand.get("_key") == key
    assert cand.get("kind") == KIND
    assert cand.get("notification_id")
    assert cand.get("bar_open_ms") == int(x["tb"])
    assert "night_signal" in cand
    assert cand.get("delivery_ack_required") is True
    assert cand.get("_push") is True
    sig = (cand.get("signals") or [None])[0]
    assert isinstance(sig, dict)
    assert sig.get("source_event_id") == str(x["event_id"])
    assert sig.get("confirm_close_ms") == int(x["tb"]) + int(x["step"])
    assert sig.get("bar_open_ms") == int(x["tb"])
    assert sig.get("event_id") == key
    assert "未入场先触 fib 1.0 已错失不追单" in (cand.get("text") or "")


def _assert_closed_not_in_ltf_pool(ts: dict) -> None:
    assert ts.get("closed") is True
    assert ts.get("closed_reason") == "missed_reached_fib10"
    assert ts.get("terminal_reason") == "missed_reached_fib10"
    assert ts.get("no_more_entry") is True
    assert ts.get("reached_fib10") is True
    assert ts.get("missed_fib10_notice_emitted") is True
    assert not ts.get("t85_start_episodes")
    assert not ts.get("t85_ltf_reclaim_emitted")
    assert not ts.get("first_entry_hinted")
    assert STF._is_ticket_closed(ts) is True


@pytest.mark.parametrize("side", ["short", "long"])
def test_missed_fib10_full_pipeline_short_and_long(side, tmp_path, monkeypatch):
    x, bars = _ticket_and_bars(side)
    ts: dict = {}
    with mock.patch.object(STF, "format_size_block", return_value="仓位核算"):
        cands = STF.evaluate_ticket(x, bars, _cst(0, 0), ts)
    kinds = [c["kind"] for c in cands]
    assert kinds == [KIND], f"{side}: expected one missed notice, got {kinds}"
    cand = cands[0]
    _assert_contract(cand, x)
    _assert_closed_not_in_ltf_pool(ts)

    monkeypatch.setattr(STF, "OUT_DIR", tmp_path / "candidates")
    store = ND.Store(tmp_path / "notify_runtime")
    state = {"emitted": {}, "sent_dedup_keys": {}}
    report = _report()
    wake: list[str] = []
    meta = STF._emit(store, state, report, wake, dict(cand))
    assert meta is not None
    key = _canonical_key(x)
    assert meta["key"] == key
    assert meta.get("notification_id")
    assert wake == [key]
    assert report["errors"] == []
    written = json.loads(Path(meta["path"]).read_text(encoding="utf-8"))
    assert written.get("kind") == KIND
    assert written.get("notification_id")
    assert written.get("bar_open_ms") == int(x["tb"])
    assert "_key" not in written

    posts: list[dict] = []

    def _post(payload):
        posts.append(payload)
        return 200, "accepted", "{}"

    entry = dict(state["emitted"][key])
    wake_res = STF.wake_candidate(key, entry, _post)
    assert wake_res.get("status") == "accepted_not_delivered"
    assert len(posts) == 1
    payload = posts[0]
    assert payload.get("kind") == KIND
    assert payload.get("notification_id")
    formatted = NR.format_notification(payload)
    assert "未入场先触 fib 1.0 已错失不追单" in formatted["text"]
    assert formatted.get("images") == []

    tg_calls = []

    def _http(url, *, data, headers, timeout=30.0):
        tg_calls.append({"url": url, "data": data})
        return 200, '{"ok":true}'

    tg = NR.send_telegram_for_payload(
        payload,
        env={
            "TELEGRAM_BOT_TOKEN": "123456:TESTTOKEN_do_not_leak",
            "TELEGRAM_CHAT_ID": "998877665",
            "HS_TELEGRAM_ENABLED": "1",
        },
        http_post=_http,
    )
    assert tg.get("ok") is True
    assert tg_calls, "telegram sender must format and post the missed notice"

    # Round 2: ticket stays closed, no second candidate, no duplicate emit/send.
    with mock.patch.object(STF, "format_size_block", return_value="仓位核算"):
        cands2 = STF.evaluate_ticket(x, bars, _cst(0, 0), ts)
    assert cands2 == []
    _assert_closed_not_in_ltf_pool(ts)
    meta2 = STF._emit(store, state, report, wake, dict(cand))
    assert meta2 is None
    wake_res2 = STF.wake_candidate(key, entry, _post)
    assert wake_res2.get("skipped") == "already_attempted"
    assert len(posts) == 1

    # Even with LTF bars that would otherwise start tracking, closed ticket is silent.
    with mock.patch.object(STF, "format_size_block", return_value="仓位核算"):
        cands3 = STF.evaluate_ticket(x, bars, _cst(0, 0), ts)
    ltf_kinds = [c["kind"] for c in cands3 if str(c.get("kind") or "").startswith("stage_ltf_")]
    assert ltf_kinds == []
    t85 = STF._t85_ltf_retest_nodes(x, bars, _cst(0, 0), ts, [])
    # T-85 itself is gated by valid-break + open ticket; missed fib10 never hinted entry.
    assert not ts.get("first_entry_hinted")
    if not ts.get("valid_break_confirmed"):
        assert t85 == []


def test_emit_missing_key_fallback_is_deterministic_and_deduped(tmp_path, monkeypatch):
    monkeypatch.setattr(STF, "OUT_DIR", tmp_path / "candidates")
    store = ND.Store(tmp_path / "notify_runtime")
    state = {"emitted": {}, "sent_dedup_keys": {}}
    report = _report()
    wake: list[str] = []
    cand = {
        "kind": KIND,
        "event_id": "evt-missing-key",
        "source_event_id": "evt-missing-key",
        "bar_open_ms": 1_798_101_000_000,
        "text": "okx STRK-USDT-SWAP 15m 未入场先触 fib 1.0 已错失不追单",
        "push": True,
        "_push": True,
        "signals": [{
            "kind": KIND,
            "source_event_id": "evt-missing-key",
            "event_id": "evt-missing-key",
            "signal_id": "missed_fib10_notice|evt-missing-key",
            "bar_open_ms": 1_798_101_000_000,
            "exchange": "okx",
            "symbol": "STRK-USDT-SWAP",
            "timeframe": "15m",
            "side": "long",
            "text": "okx STRK-USDT-SWAP 15m 未入场先触 fib 1.0 已错失不追单",
        }],
    }
    expected = STF._fallback_emit_key(cand)
    assert expected == STF.stage_key(KIND, "evt-missing-key", "1798101000000")
    meta = STF._emit(store, state, report, wake, dict(cand))
    assert meta is not None
    assert meta["key"] == expected
    assert expected in state["emitted"]
    assert report["errors"] == []
    meta2 = STF._emit(store, state, report, wake, dict(cand))
    assert meta2 is None
    assert list(state["emitted"]) == [expected]


def test_builder_sets_canonical_key_before_emit():
    x, bars = _ticket_and_bars("long")
    ts: dict = {}
    built = STF._missed_fib10_candidates(x, ts, bars)
    assert len(built) == 1
    _assert_contract(built[0], x)
    # Second build is idempotent at the ticket flag.
    assert STF._missed_fib10_candidates(x, ts, bars) == []


def test_frozen_redlines_untouched():
    scan_yml = (ROOT / ".github/workflows/scan.yml").read_text(encoding="utf-8")
    assert 'HS_PUSH_DISABLED: "1"' in scan_yml
    src = Path(STF.__file__).read_text(encoding="utf-8")
    assert 'key = cand.pop("_key", None) or _fallback_emit_key(cand)' in src
    assert 'stage_key("missed_fib10_notice", str(x.get("event_id") or ""), "")' in src
