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


def _cst(h, m):
    import datetime as dt
    return int(dt.datetime(2026, 12, 18, h, m, tzinfo=S.NRT.CST).timestamp() * 1000)


def _stale_cands(x):
    spec = [
        ("stage_first_entry_hint", "提示第一次入场（轻仓，可亏15）", _cst(17, 40), "17:35"),
        ("stage_three_close_left", "第一次入场条件成立但已离开颈线，不追", _cst(17, 40), "17:35"),
        ("stage_neck_reclaim_warn", "回攻颈线成功", _cst(18, 15), "18:00"),
        ("stage_second_entry_hint", "回攻颈线失败（提示第二次入场，加仓，可亏30）", _cst(18, 30), "18:15"),
        ("stage_rs_reject_second_entry", "回攻颈线成功（继续跟踪）", _cst(18, 45), "18:30"),
        ("stage_rs_reclaim_exit", "建议离场（反攻右肩失败/止损）", _cst(20, 30), "20:15"),
        ("stage_time_floor_exit", "建议离场（时间托底）", _cst(19, 45), "19:30"),
        ("stage_fib_1.0", "第一指引位（斐波那契1.0）", _cst(19, 0), "18:45"),
        ("stage_fib_1.272", "第二指引位（斐波那契1.272）", _cst(19, 15), "19:00"),
        ("stage_fib_1.618", "第三指引位（斐波那契1.618）", _cst(20, 15), "20:00"),
        ("stage_high_vol_up_warn", "量能偏高的上升警示", _cst(19, 45), "19:30"),
    ]
    out = []
    for kind, stage, cms, key in spec:
        out.append(S.build_stage_candidate(
            kind=kind, x=x, stage=stage, entry_hint="第一次入场（轻仓，可亏15）",
            situation="测试", body=f"{kind} body", confirm_close_ms=cms, extra_key=key, push=True,
        ))
    return out


@pytest.mark.parametrize("side", ["short", "long"])
def test_delayed_required_stage_notices_within_validity_are_backfilled_not_withheld(side):
    step = 900_000
    x = _make_ticket(side, _cst(17, 15), step=step, valid_until="2026-12-18 23:45")
    if side == "long":
        bars = [[_cst(21, 30), 1.462, 1.466, 1.460, 1.464, 100.0]]
    else:
        bars = [[_cst(21, 30), 1.438, 1.440, 1.434, 1.436, 100.0]]
    guarded = S.apply_stale_backfill_guard(_stale_cands(x), x, now_ms=_cst(21, 39), bars=bars)
    by_kind = {c["kind"]: c for c in guarded}
    required = [
        "stage_first_entry_hint", "stage_three_close_left", "stage_neck_reclaim_warn",
        "stage_second_entry_hint", "stage_rs_reject_second_entry", "stage_rs_reclaim_exit",
        "stage_time_floor_exit", "stage_fib_1.0", "stage_fib_1.272", "stage_fib_1.618",
    ]
    for k in required:
        c = by_kind[k]
        assert c["_push"] is True, f"{side} {k}: delayed required notice must still push"
        assert not c.get("stale_suppressed"), f"{side} {k}"
        assert c.get("is_backfill") is True, f"{side} {k}"
        first = c["text"].splitlines()[0]
        assert first.startswith("概要：【补发】"), f"{side} {k}: {first}"
        assert "实际触发棒" in c["text"] and "确认时间" in c["text"], f"{side} {k}"
        assert ("不追多" in c["text"]) if side == "long" else ("不追空" in c["text"]), c["text"]
        assert c["signals"][0]["is_backfill"] is True
    fib = by_kind["stage_fib_1.618"]
    assert fib["actual_trigger_bar"] == "12-18 20:00" and fib["actual_confirm_bar"] == "12-18 20:15"
    # Only the stale general volume warning stays record-only.
    hv = by_kind["stage_high_vol_up_warn"]
    assert hv["_push"] is False and hv.get("stale_reason") == "stale_volume_warning_record_only"

    # Past validity: recorded only.
    guarded_exp = S.apply_stale_backfill_guard(_stale_cands(x), x, now_ms=_cst(23, 50), bars=bars)
    assert all(c["_push"] is False for c in guarded_exp)

    # Fresh events: unchanged, no 【补发】.
    fresh = S.apply_stale_backfill_guard(_stale_cands(x)[:1], x, now_ms=_cst(17, 50), bars=bars)[0]
    assert fresh["_push"] is True and not fresh.get("is_backfill") and "【补发】" not in fresh["text"]

    # Candidates already record-only stay record-only.
    ro = _stale_cands(x)[0]
    ro["_push"] = False
    assert S.apply_stale_backfill_guard([ro], x, now_ms=_cst(21, 39), bars=bars)[0]["_push"] is False


@pytest.mark.parametrize("side", ["short", "long"])
def test_run_followup_delayed_required_notices_pushed_once_both_sides(side):
    step = 900_000
    x = _make_ticket(side, _cst(17, 15), step=step, valid_until="2026-12-18 23:45")
    cands = [c for c in _stale_cands(x) if c["kind"] != "stage_high_vol_up_warn"]
    bars = [[_cst(21, 30), 1.45, 1.46, 1.44, 1.45, 100.0]]
    with tempfile.TemporaryDirectory() as td:
        tdp = Path(td)
        st_path = tdp / "state.json"
        st_path.write_text(json.dumps({"emitted": {}, "tickets": {}, "delivered_tickets": {}}))
        with (
            mock.patch.object(S, "STATE_PATH", st_path),
            mock.patch.object(S, "OUT_DIR", tdp / "out"),
            mock.patch.object(S, "ensure_cutover", return_value={"cutover_start_ms": _cst(0, 0) if False else _cst(17, 15) - 20 * step, "cutover_start_shanghai": "x"}),
            mock.patch.object(S, "load_tracked", return_value=([x], [])),
            mock.patch.object(S, "fetch_bars", return_value=bars),
            mock.patch.object(S, "evaluate_ticket", side_effect=lambda *a, **k: [dict(c, signals=[dict(s) for s in c["signals"]]) for c in cands]),
            mock.patch.object(S, "time") as mtime,
        ):
            mtime.time.return_value = _cst(21, 39) / 1000.0
            rep1 = S.run_followup(enqueue=False, dry_report_only=True, wake=False, log=lambda m: None)
            pushed1 = [m["kind"] for m in rep1["new_candidates"] if m.get("push")]
            for k in ("stage_first_entry_hint", "stage_neck_reclaim_warn", "stage_time_floor_exit",
                      "stage_fib_1.0", "stage_fib_1.272", "stage_fib_1.618", "stage_rs_reclaim_exit"):
                assert k in pushed1, f"{side}: {k} missing from pushed {pushed1} errors={rep1['errors']}"
            rep2 = S.run_followup(enqueue=False, dry_report_only=True, wake=False, log=lambda m: None)
            assert rep2["new_candidates"] == [], f"{side}: already emitted events must not repeat: {rep2['new_candidates']}"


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
        # T-87（三栋 2026-12-19 16:11）：首次轻仓入场须本周期 15m 连续 3 根收盘站稳，补足第 3 根
        [t_break + 2 * step15, 1.446, 1.448, 1.443, 1.4465, 140.0],
        [t_break + 3 * step15, 1.4465, 1.448, 1.444, 1.4468, 140.0],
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
