"""T-80 production fixes:
1. ihs_long_notify_path cycle cache adds missing 'atr' column (fixes 100% KeyError 'atr').
2. Stale historical replay guard on resume tracking (short & long):
   - suppresses hours-old entry hints, time floor, high-vol warnings from pushing;
   - allows stage_fib_1.618 within validity with explicit 【补发】 + actual touch/confirm time;
   - suppresses stage_fib_1.618 past validity.
3. First-entry quantification:
   - fixes IndexError when LTF 3-close complete_i indexes _ltf_bars longer than HTF bars;
   - guards score_first_entry against out-of-range complete_i;
   - quantification exceptions never block (ok=True, reference-only, no '拦截');
   - live-fetched 5m LTF bars on long mirror properly unmirror 5m neckline (no mirrored 2.51 vs 1.44).
"""
from __future__ import annotations

import json
import pickle
import sys
import tempfile
import time
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import entry_quant_confirm as EQ
import ihs_long_notify_path as IHS
import ltf_retest_confirm as LTF
import stage_tracking_followup as S


# ---------------------------------------------------------------------------
# Issue 1: ihs_long_notify_path cache path adds 'atr' column
# ---------------------------------------------------------------------------

def test_ihs_long_cache_adds_atr_and_detects_without_keyerror(tmp_path):
    n = 160
    ts0 = 1797500000000
    step = 900_000
    base = 100.0 + np.sin(np.linspace(0, 6, n)) * 2.0
    # Cached DataFrame from scan_15m has OHLCV + open_time, NO 'atr' column
    df_cached = pd.DataFrame({
        "open_time": [ts0 + i * step for i in range(n)],
        "open": base,
        "high": base + 0.5,
        "low": base - 0.5,
        "close": base + 0.1,
        "volume": np.full(n, 1000.0),
    })
    assert "atr" not in df_cached.columns

    cache_path = tmp_path / "_cycle_bars_cache.pkl"
    cache_path.write_bytes(pickle.dumps({
        "ts": time.time(),
        "bars": {("binance", "TESTUSDT", "15m"): df_cached},
    }))

    with (
        mock.patch.object(IHS, "OUT_DIR", tmp_path),
        mock.patch.object(IHS, "load_pools", return_value={"binance": ["TESTUSDT"], "okx": []}),
    ):
        sigs, stats = IHS.scan_pool(fetch_fn=None, log=lambda _m: None)
    assert stats["cache_hits"] == 1
    assert stats["scanned"] == 1
    assert stats["failed"] == 0


# ---------------------------------------------------------------------------
# Issue 2: stale historical replay guard + Fib 1.618 backfill (short & long)
# ---------------------------------------------------------------------------

def _make_ticket(side: str, t0: int, step: int = 900_000, valid_until: str = "2026-12-18 23:45") -> dict:
    if side == "long":
        return {
            "event_id": "ev-morpho-long",
            "signal_id": "ihs-long|binance|MORPHOUSDT|15m|2026-12-18 13:15|可入场",
            "exchange": "binance",
            "symbol": "MORPHOUSDT",
            "tf": "15m",
            "step": step,
            "side": "long",
            "pattern": "ihs",
            "source": "main_scan",
            "t1": t0 - 10 * step,
            "y1": 1.454,
            "t2": t0 - 4 * step,
            "y2": 1.449,
            "tb": t0,
            "rs_t": t0 - 2 * step,
            "stop": 1.4309,
            "entry": 1.443,
            "tp1": 1.466,
            "tp2": 1.4775,
            "rs": 1.434,
            "rs_low": 1.434,
            "head_low": 1.428,
            "valid_until_shanghai": valid_until,
            "delivered_ms": t0 + 60_000,
            "fib_ext": {"1.0": 1.455, "1.272": 1.460712, "1.618": 1.467978},
        }
    return {
        "event_id": "ev-morpho-short",
        "signal_id": "hs-short|binance|MORPHOUSDT|15m|2026-12-18 13:15|可入场",
        "exchange": "binance",
        "symbol": "MORPHOUSDT",
        "tf": "15m",
        "step": step,
        "side": "short",
        "pattern": "hs",
        "source": "main_scan",
        "t1": t0 - 10 * step,
        "y1": 1.446,
        "t2": t0 - 4 * step,
        "y2": 1.451,
        "tb": t0,
        "rs_t": t0 - 2 * step,
        "stop": 1.4691,
        "entry": 1.457,
        "tp1": 1.434,
        "tp2": 1.4225,
        "rs": 1.466,
        "rs_high": 1.466,
        "head_high": 1.472,
        "valid_until_shanghai": valid_until,
        "delivered_ms": t0 + 60_000,
        "fib_ext": {"1.0": 1.445, "1.272": 1.439288, "1.618": 1.432022},
    }


@pytest.mark.parametrize("side", ["short", "long"])
def test_stale_backfill_guard_suppresses_old_stages_and_tags_fib1618_both_sides(side):
    step = 900_000
    # 2026-12-18 17:15 CST in ms
    import datetime as dt
    t_break = int(dt.datetime(2026, 12, 18, 17, 15, tzinfo=S.NRT.CST).timestamp() * 1000)
    t_now = int(dt.datetime(2026, 12, 18, 21, 39, tzinfo=S.NRT.CST).timestamp() * 1000)
    t_1740 = int(dt.datetime(2026, 12, 18, 17, 40, tzinfo=S.NRT.CST).timestamp() * 1000)
    t_1945 = int(dt.datetime(2026, 12, 18, 19, 45, tzinfo=S.NRT.CST).timestamp() * 1000)
    t_2015 = int(dt.datetime(2026, 12, 18, 20, 15, tzinfo=S.NRT.CST).timestamp() * 1000)

    x = _make_ticket(side, t_break, step=step, valid_until="2026-12-18 23:45")
    cands = [
        S.build_stage_candidate(
            kind="stage_first_entry_hint", x=x, stage="提示第一次入场（轻仓，可亏15）",
            entry_hint="第一次入场", situation="连续3根", body="first entry body",
            confirm_close_ms=t_1740, extra_key="17:35", push=True,
        ),
        S.build_stage_candidate(
            kind="stage_time_floor_exit", x=x, stage="建议离场（时间托底）",
            entry_hint="第一次入场", situation="时间托底", body="time floor body",
            confirm_close_ms=t_1945, extra_key="19:30", push=True,
        ),
        S.build_stage_candidate(
            kind="stage_high_vol_up_warn", x=x, stage="量能偏高的上升警示",
            entry_hint="第一次入场", situation="放量警示", body="hv warn body",
            confirm_close_ms=t_1945, extra_key="19:30", push=True,
        ),
        S.build_stage_candidate(
            kind="stage_fib_1.618", x=x, stage="第三指引位（斐波那契1.618）",
            entry_hint="第一次入场", situation="已到斐波那契1.618指引位",
            body="fib 1.618 body", confirm_close_ms=t_2015, extra_key="20:00", push=True,
        ),
    ]

    guarded = S.apply_stale_backfill_guard(cands, x, now_ms=t_now)
    by_kind = {c["kind"]: c for c in guarded}

    # Stale entry / time floor / high-vol warning must NOT push
    for k in ("stage_first_entry_hint", "stage_time_floor_exit", "stage_high_vol_up_warn"):
        assert by_kind[k]["_push"] is False, f"{side} {k} should be suppressed"
        assert by_kind[k].get("stale_suppressed") is True

    # Stale Fib 1.618 within validity MUST push with explicit backfill label & actual touch time
    fib = by_kind["stage_fib_1.618"]
    assert fib["_push"] is True, f"{side} fib 1.618 within validity should push as backfill"
    assert fib.get("is_backfill") is True
    assert "【补发】" in fib["text"]
    assert "12-18 20:00" in fib["text"]
    assert "12-18 20:15" in fib["text"]
    assert fib["signals"][0]["is_backfill"] is True

    # Past validity: even Fib 1.618 must NOT push
    t_expired = int(dt.datetime(2026, 12, 18, 23, 50, tzinfo=S.NRT.CST).timestamp() * 1000)
    guarded_exp = S.apply_stale_backfill_guard(cands, x, now_ms=t_expired)
    fib_exp = next(c for c in guarded_exp if c["kind"] == "stage_fib_1.618")
    assert fib_exp["_push"] is False
    assert fib_exp.get("stale_reason") == "expired_backfill"

    # Fresh events (within 45m) must push normally without 【补发】
    t_fresh = t_2015 + 10 * 60 * 1000
    fresh_fib = S.apply_stale_backfill_guard([cands[3]], x, now_ms=t_fresh)[0]
    assert fresh_fib["_push"] is True
    assert not fresh_fib.get("is_backfill")
    assert "【补发】" not in fresh_fib["text"]


# ---------------------------------------------------------------------------
# Issue 3: first-entry quant IndexError, non-blocking degrade, 5m neck unmirror
# ---------------------------------------------------------------------------

def test_score_first_entry_out_of_range_no_indexerror():
    bars = [[1797500000000 + i * 900_000, 10.0, 10.2, 9.8, 9.9, 100.0] for i in range(10)]
    res = EQ.score_first_entry(htf_bars=bars, complete_i=50, neck=10.0)
    assert res["ok"] is False
    assert res.get("block_reason") == "样本不足"


def test_first_entry_quant_gate_uses_ltf_bars_when_is_ltf_no_indexerror():
    step15 = 900_000
    step5 = 300_000
    t0 = 1797585300000
    # 15m bars: only 15 bars
    htf_bars = [[t0 - (5 - i) * step15, 1.45, 1.46, 1.44, 1.445, 100.0] for i in range(15)]
    # 5m bars: 60 bars, with complete_i = 55 (> len(htf_bars) = 15!)
    ltf_bars = [[t0 - (30 - i) * step5, 1.45, 1.455, 1.435, 1.440, 120.0] for i in range(60)]
    three = {
        "complete_i": 55,
        "complete_bar": "12-18 17:35",
        "complete_close_ms": ltf_bars[55][0] + step5,
        "close": 1.440,
        "neck": 1.448,
        "entry": 1.443,
        "is_ltf": True,
        "tf_used": "5m",
        "_ltf_bars": ltf_bars,
    }
    x = {
        "exchange": "binance",
        "symbol": "MORPHOUSDT",
        "tf": "15m",
        "stop": 1.46,
        "entry": 1.443,
        "tp1": 1.42,
        "_first_quant_force": True,
        "_ltf_prefetched": {"5m": ltf_bars},
    }
    res = S._first_entry_quant_gate(x, htf_bars, three)
    assert "IndexError" not in str(res.get("reason_text", ""))
    assert "拦截" not in str(res.get("reason_text", ""))


def test_first_entry_quant_gate_exception_never_blocks():
    bars = [[1797500000000 + i * 900_000, 10.0, 10.2, 9.8, 9.9, 100.0] for i in range(10)]
    three = {
        "complete_i": 5,
        "complete_close_ms": bars[5][0] + 900_000,
        "neck": 10.0,
        "entry": 9.9,
    }
    x = {"exchange": "binance", "symbol": "TESTUSDT", "tf": "15m", "stop": 10.5, "_first_quant_force": True}
    with mock.patch.object(LTF, "confirm_first_entry", side_effect=RuntimeError("boom")):
        res = S._first_entry_quant_gate(x, bars, three)
    assert res["ok"] is True
    assert res.get("reference_only") is True
    assert "不拦截" in res["reason_text"]
    assert "（拦截）" not in res["reason_text"]


def test_long_mirror_unmirrors_live_fetched_5m_neckline():
    """Live-fetched 5m LTF bars on long side must have their interpolated 5m neckline unmirrored."""
    step15 = 900_000
    step5 = 300_000
    import datetime as dt
    t_break = int(dt.datetime(2026, 12, 18, 17, 15, tzinfo=S.NRT.CST).timestamp() * 1000)
    x = _make_ticket("long", t_break, step=step15)
    x["_ltf_extreme_force"] = True
    # 15m bars around break
    bars_15m = [
        [t_break - 3 * step15, 1.440, 1.445, 1.434, 1.442, 100.0],
        [t_break - 2 * step15, 1.442, 1.444, 1.434, 1.441, 100.0],
        [t_break - 1 * step15, 1.441, 1.443, 1.436, 1.442, 100.0],
        [t_break,              1.442, 1.447, 1.440, 1.445, 150.0],
        [t_break + 1 * step15, 1.445, 1.448, 1.442, 1.446, 140.0],
    ]
    # Live-fetched 5m bars: 3 consecutive closes above sloping neckline (~1.44567 -> 1.44511)
    bars_5m = [
        [t_break - 2 * step5, 1.438, 1.441, 1.434, 1.440, 50.0],
        [t_break - 1 * step5, 1.440, 1.442, 1.438, 1.441, 50.0],
        [t_break,             1.441, 1.448, 1.440, 1.447, 60.0],
        [t_break + 1 * step5, 1.447, 1.449, 1.445, 1.448, 60.0],
        [t_break + 2 * step5, 1.448, 1.450, 1.446, 1.447, 60.0],
    ]
    with mock.patch.object(LTF, "fetch_ltf_bars", return_value=bars_5m):
        cands = S.evaluate_ihs_long_ticket(x, bars_15m, cut_ms=t_break - 10 * step15, ticket_state={})
    first = [c for c in cands if c["kind"] in ("stage_first_entry_hint", "stage_three_close_left")]
    assert first, f"expected first entry / three close candidate, got {[c['kind'] for c in cands]}"
    txt = first[0]["text"]
    # Real 5m neckline is ~1.442-1.444, NOT mirrored ~2.5!
    assert "外延颈 2." not in txt, f"5m neckline remained mirrored in long text: {txt}"
    assert "外延颈 1.44" in txt, f"expected unmirrored ~1.44 neckline in long text: {txt}"
