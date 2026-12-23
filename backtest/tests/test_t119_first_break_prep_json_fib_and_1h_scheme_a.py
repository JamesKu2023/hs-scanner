"""T-119: first_break_prep JSON safety, fib-1.0 stale skip, and 1H scheme-A path.

Covers:
- pandas.Timestamp / datetime / numpy in first_break_prep payloads serialize
- send/build exceptions emit structured [WARN]/[ERROR] logs
- long/short first_break_prep is blocked after fib 1.0 (FOGO 0.001339 > 0.001317)
- 1H scheme A (12-23 12:05) 1H→15m window uses 2 LTF bars and is not gated by
  T-87 1H 3-close confirmation

Frozen gates are not changed. Tests passing is not a profitability proof.
"""
from __future__ import annotations

import json
import sys
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parent
for _p in (str(HERE), str(ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import first_break_prep as FBP  # noqa: E402
import ltf_preentry_split as LPS  # noqa: E402
import stage_tracking_followup as STF  # noqa: E402

CST = ZoneInfo("Asia/Shanghai")
TF_STEP = {"15m": 900_000, "1h": 3_600_000, "4h": 14_400_000}
LTF_STEP = {"15m": 300_000, "1h": 900_000, "4h": 3_600_000}
T0 = 1_797_600_000_000
PIVOT = 200.0
NECK = 100.0


def _ms(y, mo, d, h, m=0) -> int:
    return int(datetime(y, mo, d, h, m, tzinfo=CST).timestamp() * 1000)


def _bar(t, o, h, l, c, v=1000.0):
    return [int(t), float(o), float(h), float(l), float(c), float(v)]


def _flip_bar(b, pivot=PIVOT):
    return [b[0], pivot - b[1], pivot - b[3], pivot - b[2], pivot - b[4], b[5]]


def _prep_row(*, side="long", **extra):
    row = {
        "exchange": "okx",
        "symbol": "FOGO-USDT-SWAP" if side == "long" else "GRAM-USDT-SWAP",
        "timeframe": "15m",
        "tf": "15m",
        "side": side,
        "pattern": "ihs" if side == "long" else "hs",
        "neck": 0.00120 if side == "long" else 100.0,
        "official_entry": 0.00120 if side == "long" else 100.0,
        "stop": 0.00110 if side == "long" else 104.0,
        "target_1h": 0.001317 if side == "long" else 94.0,
        "rr": 1.5,
        "H_time": "2026-12-23 15:00",
        "tb": _ms(2026, 12, 23, 16, 0),
        "current": 0.00125 if side == "long" else 98.5,
        "high": 0.00126 if side == "long" else 99.2,
        "low": 0.00119 if side == "long" else 98.0,
        "close": 0.00125 if side == "long" else 98.5,
    }
    row.update(extra)
    return row


def _isolate_prep(monkeypatch):
    import scan_runner as SR

    posts = []
    logs = []
    monkeypatch.setattr(SR, "post_webhook", lambda payload, styles=None: posts.append(payload) or (200, "bearer", "ok"))
    monkeypatch.setattr(
        "notify_display_policy.load_stage_tracking_state",
        lambda: {"tickets": {}, "delivered_tickets": {}, "emitted": {}},
    )
    return SR, posts, logs


# ---------------------------------------------------------------------------
# 1. Timestamp / datetime / numpy JSON safety + structured error logs
# ---------------------------------------------------------------------------
def test_first_break_prep_payload_serializes_timestamp_datetime_numpy():
    row = _prep_row(
        side="short",
        symbol="GRAM-USDT-SWAP",
        htf_align_bar_open=pd.Timestamp("2026-12-23 09:00:00", tz="UTC"),
        htf_align_bar_close=datetime(2026, 12, 23, 10, 0, 0),
        score=np.float64(88.5),
        n=np.int64(3),
        chart_spec={
            "display": {"asof": pd.Timestamp("2026-12-23 16:00:00", tz="Asia/Shanghai")},
            "row": {"H_time": pd.Timestamp("2026-12-23 10:00:00")},
        },
        nested_list=[{"t": pd.Timestamp("2026-12-23 16:00:00")}],
    )
    payload = FBP.build_prep_payload(row)
    blob = json.dumps(payload, ensure_ascii=False)
    assert "Timestamp" not in blob
    loaded = json.loads(blob)
    sig = loaded["signals"][0]
    assert isinstance(sig["htf_align_bar_open"], str)
    assert "2026-12-23" in sig["htf_align_bar_open"]
    assert isinstance(sig["htf_align_bar_close"], str)
    assert sig["score"] == pytest.approx(88.5)
    assert sig["n"] == 3
    assert loaded["kind"] == "first_break_prep"


def test_scan_runner_sends_prep_when_payload_contains_timestamp(monkeypatch):
    SR, posts, logs = _isolate_prep(monkeypatch)
    row = _prep_row(
        side="short",
        symbol="GRAM-USDT-SWAP",
        htf_align_bar_open=pd.Timestamp("2026-12-23 09:00:00", tz="UTC"),
        current=98.5,
        high=99.2,
        low=98.0,
        close=98.5,
        target_1h=94.0,
    )
    assert SR._post_15m_first_break_prep([row], log=logs.append, now_ms=row["tb"] + 60_000) is True
    assert posts and posts[0].get("kind") == "first_break_prep"
    json.dumps(posts[0], ensure_ascii=False)
    assert not any("TypeError" in str(m) and "Timestamp" in str(m) for m in logs)


def test_first_break_prep_exception_logs_error_with_symbol_tf_traceback(monkeypatch):
    import scan_runner as SR

    logs = []
    row = _prep_row(side="short", symbol="GRAM-USDT-SWAP")

    def _boom(payload, styles=None):
        raise TypeError("Object of type Timestamp is not JSON serializable")

    monkeypatch.setattr(SR, "post_webhook", _boom)
    monkeypatch.setattr(
        "notify_display_policy.load_stage_tracking_state",
        lambda: {"tickets": {}, "delivered_tickets": {}, "emitted": {}},
    )
    ok = SR._post_15m_first_break_prep([row], log=logs.append, now_ms=row["tb"] + 60_000)
    assert ok is False
    blob = "\n".join(str(m) for m in logs)
    assert "[ERROR]" in blob
    assert "GRAM-USDT-SWAP" in blob
    assert "15m" in blob
    assert "TypeError" in blob
    assert "Traceback" in blob or "JSON serializable" in blob


# ---------------------------------------------------------------------------
# 2. FOGO-style fib 1.0 stale first_break_prep skip (long + short)
# ---------------------------------------------------------------------------
def test_fogo_long_break_bar_high_above_fib10_blocks_prep(monkeypatch):
    FBP._MISSED_SENT_KEYS.clear()
    SR, posts, logs = _isolate_prep(monkeypatch)
    row = _prep_row(
        side="long",
        high=0.001339,
        break_high=0.001339,
        close=0.00130,
        current=0.00130,
        target_1h=0.001317,
    )
    hit, why = FBP.prep_reached_fib10(row)
    assert hit is True
    assert "已兑现放弃" in why
    assert SR._post_15m_first_break_prep([row], log=logs.append, now_ms=row["tb"] + 60_000) is True
    assert len(posts) == 1
    assert posts[0].get("kind") == "missed_fib10_notice"
    text = posts[0].get("text") or ""
    assert "FOGO-USDT-SWAP" in text and "已错失不追单" in text
    assert "杠杆" not in text and "开仓数量" not in text
    assert all(p.get("kind") != "first_break_prep" for p in posts)
    posts.clear()
    assert SR._post_15m_first_break_prep([row], log=logs.append, now_ms=row["tb"] + 120_000) is True
    assert posts == []


def test_short_break_bar_low_below_fib10_blocks_prep(monkeypatch):
    FBP._MISSED_SENT_KEYS.clear()
    SR, posts, logs = _isolate_prep(monkeypatch)
    row = _prep_row(
        side="short",
        low=93.5,
        break_low=93.5,
        close=95.0,
        current=95.0,
        target_1h=94.0,
        tp1=94.0,
    )
    hit, why = FBP.prep_reached_fib10(row)
    assert hit is True
    assert SR._post_15m_first_break_prep([row], log=logs.append, now_ms=row["tb"] + 60_000) is True
    assert len(posts) == 1 and posts[0].get("kind") == "missed_fib10_notice"
    assert "已错失不追单" in (posts[0].get("text") or "")
    posts.clear()
    assert SR._post_15m_first_break_prep([row], log=logs.append, now_ms=row["tb"] + 90_000) is True
    assert posts == []


@pytest.mark.parametrize("alias", ["tp1", "fib_100", "fib_1.0"])
def test_fib_field_aliases_are_honoured(alias):
    row = _prep_row(side="long", high=0.001339, current=0.00130, close=0.00130)
    row.pop("target_1h", None)
    row[alias] = 0.001317
    hit, _why = FBP.prep_reached_fib10(row)
    assert hit is True


def test_untouched_fib10_still_sends_prep_both_sides(monkeypatch):
    SR, posts, logs = _isolate_prep(monkeypatch)
    long_row = _prep_row(side="long", high=0.00126, close=0.00125, current=0.00125, target_1h=0.001317)
    short_row = _prep_row(side="short", low=98.0, close=98.5, current=98.5, target_1h=94.0)
    assert FBP.prep_reached_fib10(long_row)[0] is False
    assert FBP.prep_reached_fib10(short_row)[0] is False
    assert SR._post_15m_first_break_prep([long_row], log=logs.append, now_ms=long_row["tb"] + 60_000) is True
    assert posts and posts[-1].get("kind") == "first_break_prep"
    posts.clear()
    assert SR._post_15m_first_break_prep([short_row], log=logs.append, now_ms=short_row["tb"] + 60_000) is True
    assert posts and posts[-1].get("kind") == "first_break_prep"


# ---------------------------------------------------------------------------
# 3. HYPE 1H scheme A: 1H→15m is live, needs 2 (not 3) 15m bars, not blocked
#    by T-87 1H 3-close confirmation.
# ---------------------------------------------------------------------------
def _htf_pre(tf, n=22, px=101.0):
    step = TF_STEP[tf]
    return [_bar(T0 - (n - i) * step, px, px + 0.4, px - 0.4, px, 1000.0) for i in range(n)]


def _ltf_hist(tf, n=22, px=101.0):
    step = LTF_STEP[tf]
    return [_bar(T0 - (n - i) * step, px, px + 0.2, px - 0.2, px, 1000.0) for i in range(n)]


def _firm_short(t, close=98.6, vol=2000.0):
    return _bar(t, 99.6, 99.7, close - 0.1, close, vol)


def _ticket_1h(side, **extra):
    step = TF_STEP["1h"]
    tk = dict(
        event_id=f"evt-t119-1h-{side}",
        signal_id=f"sig-t119-1h-{side}",
        exchange="okx",
        symbol="HYPE-USDT-SWAP",
        tf="1h",
        timeframe="1h",
        step=step,
        t1=T0 - 10 * step,
        y1=NECK,
        t2=T0 - 2 * step,
        y2=NECK,
        tb=T0,
        rs_t=T0 - 2 * step,
        delivered_ms=T0,
        neck=NECK,
        row={},
    )
    if side == "short":
        tk.update(side="short", pattern="hs", stop=110.0, rs=108.0, entry=NECK, tp1=90.0, tp2=85.0,
                  fib_ext={"1.0": 90.0, "1.272": 87.28, "1.618": 83.82})
        tk["row"] = {"exchange": "okx", "symbol": "HYPE-USDT-SWAP", "stop": 110.0,
                     "official_entry": NECK, "target_1h": 90.0, "side": "short"}
    else:
        tk.update(side="long", pattern="ihs", stop=PIVOT - 110.0, rs=PIVOT - 108.0,
                  rs_low=PIVOT - 108.0, entry=PIVOT - NECK, tp1=PIVOT - 90.0, tp2=PIVOT - 85.0,
                  y1=PIVOT - NECK, y2=PIVOT - NECK, neck=PIVOT - NECK,
                  fib_ext={"1.0": PIVOT - 90.0, "1.272": PIVOT - 87.28, "1.618": PIVOT - 83.82})
        tk["row"] = {"exchange": "okx", "symbol": "HYPE-USDT-SWAP", "stop": tk["stop"],
                     "official_entry": tk["entry"], "target_1h": tk["tp1"], "side": "long",
                     "pattern": "ihs"}
    tk.update(extra)
    return tk


def _eval_1h(side, htf_post, ltf=None, ts=None):
    x = _ticket_1h(side)
    bars = _htf_pre("1h") + [_bar(T0 + i * TF_STEP["1h"], *r) for i, r in enumerate(htf_post)]
    if ltf is not None:
        x["_ltf_bars"] = _ltf_hist("1h") + [_bar(T0 + i * LTF_STEP["1h"], *r) for i, r in enumerate(ltf)]
        x["_ltf_extreme_bars"] = x["_ltf_bars"]
        x["_now_ms"] = int(x["_ltf_bars"][-1][0]) + LTF_STEP["1h"]
    if side == "long":
        bars = [_flip_bar(b) for b in bars]
        if x.get("_ltf_bars"):
            x["_ltf_bars"] = [_flip_bar(b) for b in x["_ltf_bars"]]
            x["_ltf_extreme_bars"] = x["_ltf_bars"]
    ts = ts if ts is not None else {}
    cands = STF.evaluate_ticket(x, bars, 0, ts)
    return cands, ts, x


def test_scheme_a_maps_1h_to_15m_and_needs_two_ltf_bars():
    assert LPS.ltf_pair("1h")[0] == "15m"
    assert LPS.LTF_CONSECUTIVE_N == 2
    assert STF.T87_LTF_TIMING["1h"] == "15m"
    assert STF.EXTREME_LTF_MAP["1h"] == ("15m", 900_000)
    assert STF.T87_HTF_CONFIRM_N["1h"] == 3


@pytest.mark.parametrize("side", ["short", "long"])
def test_hype_1h_two_15m_firm_closes_open_scheme_a_without_waiting_1h_three(side):
    # Only the 1H break bar has closed. T-87 still needs 3×1H, so valid-break is false.
    if side == "short":
        htf_post = [(100.4, 100.6, 99.4, 99.7, 1200.0)]  # close still inside-ish / not 3 closes
        ltf = [
            (99.6, 99.7, 98.5, 98.6, 2000.0),
            (98.6, 98.7, 98.3, 98.4, 2100.0),
        ]
    else:
        htf_post = [(100.4, 100.6, 99.4, 99.7, 1200.0)]
        ltf = [
            (99.6, 99.7, 98.5, 98.6, 2000.0),
            (98.6, 98.7, 98.3, 98.4, 2100.0),
        ]
    # HTF close stays inside the neck so the window can only open via 15m two-bar trigger.
    htf_post = [(100.4, 100.6, 99.8, 100.2, 1200.0)]
    cands, ts, _x = _eval_1h(side, htf_post, ltf=ltf)
    kinds = [c.get("kind") for c in cands]
    assert LPS.KIND_WINDOW in kinds, kinds
    assert ts.get("ltf_preentry_window_open") is True
    assert ts.get("ltf_preentry_trigger") == "ltf_two_bar_body"
    assert ts.get("valid_break_confirmed") is not True
    assert "stage_first_entry_hint" not in kinds
    snap = ts.get("ltf_preentry_snapshot") or {}
    assert snap.get("ltf_tf") == "15m"
    win = [c for c in cands if c.get("kind") == LPS.KIND_WINDOW][0]
    assert win.get("_push", win.get("push", True)) is True


@pytest.mark.parametrize("side", ["short", "long"])
def test_hype_1h_one_15m_firm_close_does_not_open_window(side):
    htf_post = [(100.4, 100.6, 99.8, 100.2, 1200.0)]
    ltf = [(99.6, 99.7, 98.5, 98.6, 2000.0)]
    cands, ts, _x = _eval_1h(side, htf_post, ltf=ltf)
    assert LPS.KIND_WINDOW not in [c.get("kind") for c in cands]
    assert ts.get("ltf_preentry_window_open") is not True
    assert ts.get("valid_break_confirmed") is not True


def test_hype_1h_ticket_registers_into_stage_tracking_followup():
    tb = _ms(2026, 12, 23, 4, 0)
    row = {
        "exchange": "okx",
        "symbol": "HYPE-USDT-SWAP",
        "timeframe": "1h",
        "tf": "1h",
        "side": "long",
        "pattern": "ihs",
        "signal_id": "ihs-long|okx|HYPE-USDT-SWAP|1h|2026-12-23 00:00",
        "H_time": "2026-12-23 00:00",
        "break_bar_shanghai": "2026-12-23 04:00",
        "break_i": 80,
        "L": 60, "H": 70, "R": 76,
        "lt": 65, "rt": 78,
        "y1": 24.0, "y2": 24.2,
        "neck": 24.2,
        "break_level": 24.2,
        "official_entry": 24.2,
        "stop": 23.4,
        "target_1h": 25.6,
        "rs_low": 23.6,
        "status": "可入场",
    }
    tk = STF.ticket_from_signal_row(row, source="ihs_long_pending_valid_break")
    assert tk is not None
    assert tk["tf"] == "1h"
    assert tk["side"] == "long"
    assert int(tk["tb"]) == tb
    assert STF.STEP["1h"] == 3_600_000


def test_hype_1h_fib_before_third_15m_voids_after_two_bar_window_path():
    """HYPE-like path: two 15m closes, then fib 1.0 before a 3rd 15m / 3rd 1H.

    Scheme A opens on 2×15m. A later fib-1.0 tag cancels the unused window.
    T-87 1H 3-close is still unconfirmed, so first-entry never fires.
    """
    htf_post = [(100.4, 100.6, 99.8, 100.2, 1200.0)]
    ltf = [
        (99.6, 99.7, 98.5, 98.6, 2000.0),
        (98.6, 98.7, 98.3, 98.4, 2100.0),
        (98.4, 98.5, 89.8, 91.0, 1800.0),  # tags short fib 1.0 = 90
    ]
    cands, ts, _x = _eval_1h("short", htf_post, ltf=ltf)
    kinds = [c.get("kind") for c in cands]
    assert ts.get("valid_break_confirmed") is not True
    assert "stage_first_entry_hint" not in kinds
    # Window may have opened on the first two bars, then fib10 cancels it.
    assert ts.get("ltf_preentry_cancel_reason") == "fib10" or ts.get("reached_fib10") or ts.get("closed")
    assert ts.get("ltf_preentry_window_open") is not True


def test_1h_first_close_opens_scheme_a_window_without_three_1h_closes():
    htf_post = [(100.4, 100.5, 98.0, 98.6, 1800.0)]
    cands, ts, _x = _eval_1h("short", htf_post, ltf=None)
    kinds = [c.get("kind") for c in cands]
    assert LPS.KIND_WINDOW in kinds, kinds
    assert ts.get("valid_break_confirmed") is not True
    assert ts.get("ltf_preentry_trigger") == "htf_first_close"
