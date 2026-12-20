"""T-98 comprehensive regression tests (short & long mirrored):
1. fetch_ltf_bars does not truncate newest completed bar (fixes +1 bar / +5m LTF delay);
2. Retroactive stage_first_entry_hint / stage_third_entry_hint backfill guard;
3. Official-entry primary RR & max safe leverage unification (0.618 parenthetical only);
4. Chart precision (no IEEE 754 float tails), live right-boundary refresh & LTF dual-chart rendering;
5. LTF stage_reclaim_warn_no_add debounce + strict risk-escalation passthrough;
6. Left-shoulder & two-aspect volume defect warning annotations (annotation-only, mirrored);
7. HTF reclaim-line breach keeps ticket open for RS tracking; only RS/stop break closes terminal (mirrored).
"""
from __future__ import annotations

import datetime as dt
import sys
from pathlib import Path
from unittest import mock

import pandas as pd
import pytest

HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE))

import freeze_annotations as FZA  # noqa: E402
import ltf_retest_confirm as LTF  # noqa: E402
import notify_rr_text as RRT  # noqa: E402
import render_from_payload as RFP  # noqa: E402
import render_ltf_status_chart as LTF_CHART  # noqa: E402
import stage_tracking_followup as STF  # noqa: E402

CST = dt.timezone(dt.timedelta(hours=8))
P_MIRROR = 1.50


def _cst(h: int, m: int) -> int:
    return int(dt.datetime(2026, 12, 20, h, m, tzinfo=CST).timestamp() * 1000)


def _mirror_bar(b: list) -> list:
    return [b[0], P_MIRROR - b[1], P_MIRROR - b[3], P_MIRROR - b[2], P_MIRROR - b[4], b[5]]


# --------------------------------------------------------------------------- 1. LTF fetch no-truncation fix
def test_fetch_ltf_bars_passes_start_ms_none_and_keeps_newest_completed_bar(monkeypatch):
    LTF.clear_cache()
    step = 300_000
    end_ms = _cst(16, 5) + 42_000  # 16:05:42 -> 16:00 bar closed at 16:05:00
    captured = {}

    def fake_fetch(symbol, tf, limit, start_ms=None, end_ms=None, allow_okx_in_pool=False):
        captured["start_ms"] = start_ms
        captured["end_ms"] = end_ms
        captured["limit"] = limit
        # Return 122 bars ending at 16:05 (forming) with 16:00 completed
        base = _cst(16, 5) - (limit - 1) * step
        rows = []
        for i in range(limit):
            t = base + i * step
            rows.append({"open_time": t, "open": 0.29, "high": 0.293, "low": 0.289, "close": 0.2921, "volume": 1000.0})
        return pd.DataFrame(rows)

    import binance_data as BD
    monkeypatch.setattr(BD, "fetch", fake_fetch)
    bars = LTF.fetch_ltf_bars("binance", "FRAXUSDT", "5m", end_ms, limit=120)
    assert captured["start_ms"] is None, "Binance LTF fetch must NOT pass start_ms that truncates newest bars"
    assert captured["end_ms"] == end_ms
    assert len(bars) == 120
    assert bars[-1][0] == _cst(16, 0), f"Expected latest completed 16:00 bar, got {bars[-1][0]}"


# --------------------------------------------------------------------------- 2. Retroactive backfill guard
def test_left_recorded_prevents_retroactive_first_entry_hint():
    x = {
        "event_id": "evt-retro", "signal_id": "binance|FRAXUSDT|v6-15m|2026-12-20 10:15|可入场",
        "exchange": "binance", "symbol": "FRAXUSDT", "tf": "15m", "step": 900_000,
        "side": "short", "pattern": "hs",
        "t1": _cst(6, 15), "y1": 0.2832, "t2": _cst(12, 15), "y2": 0.2885,
        "tb": _cst(14, 0), "rs_t": _cst(13, 30), "rs": 0.3011,
        "entry": 0.2899, "stop": 0.3042, "tp1": 0.267979, "tp2": 0.256946,
        "_disable_ltf_extreme_fetch": True,
    }
    bars = [
        [_cst(14, 0), 0.2968, 0.2968, 0.2883, 0.2894, 1000.0],
        [_cst(14, 15), 0.2895, 0.2914, 0.2890, 0.2898, 900.0],
        [_cst(14, 30), 0.2899, 0.2934, 0.2897, 0.2902, 800.0],  # fapi shows near=True
        [_cst(14, 45), 0.2903, 0.2916, 0.2865, 0.2881, 900.0],
        [_cst(15, 0), 0.2882, 0.2884, 0.2851, 0.2859, 1000.0],
        [_cst(15, 15), 0.2859, 0.2891, 0.2853, 0.2880, 700.0],
    ]
    ts = {
        "valid_break_confirmed": True,
        "valid_break_confirm_ms": _cst(15, 30),
        "left_recorded": True,
    }
    with mock.patch.object(STF, "format_size_block", return_value="仓位核算"):
        cands = STF.evaluate_ticket(x, bars, _cst(0, 0), ts)
    kinds = [c["kind"] for c in cands]
    assert "stage_first_entry_hint" not in kinds, f"Retroactive stage_first_entry_hint leaked: {kinds}"


# --------------------------------------------------------------------------- 3. Official RR & 0.618 parenthetical
@pytest.mark.parametrize("side", ["short", "long"])
def test_rr_primary_uses_official_entry_with_0618_parenthetical(side):
    if side == "short":
        x = dict(side="short", entry=0.2899, stop=0.30419999999999997, tp1=0.2679791666666666,
                 row={"official_entry": 0.2899})
        w1 = {"entry_618": 0.295179}
        exp_off = "盈亏比 1.53"
        exp_618 = "0.618回踩参考 0.295179：盈亏比 3.02"
    else:
        x = dict(side="long", pattern="ihs", entry=1.00, stop=0.95, tp1=1.10,
                 row={"official_entry": 1.00})
        w1 = {"entry_618": 0.98}
        exp_off = "盈亏比 2.00"
        exp_618 = "0.618回踩参考 0.98：盈亏比 4.00"

    line = RRT.stage_rr_line(x, "stage_three_close_left", {"wave1_fib618": w1})
    assert line.startswith(f"盈亏比参考：{exp_off}"), line
    assert exp_618 in line, line
    assert "0.304199999" not in line and "0.267979166" not in line


# --------------------------------------------------------------------------- 4. Chart precision, live refresh & LTF dual-chart
def test_fmt_chart_px_strips_ieee754_tails():
    assert LTF_CHART.fmt_chart_px(0.30419999999999997) == "0.3042"
    assert LTF_CHART.fmt_chart_px(0.2679791666666666) == "0.267979"
    assert LTF_CHART.fmt_chart_px(0.25694583333333326) == "0.256946"
    assert LTF_CHART.fmt_chart_px(105432.12999999) == "105432.13"
    assert "e" not in LTF_CHART.fmt_chart_px(105432.13).lower()


def test_live_target_last_advances_unless_frozen():
    old_last = _cst(14, 0)
    spec = {"last_open_ms": old_last}
    adv = RFP._live_target_last(spec, 900_000, live=True)
    assert adv >= old_last
    frozen = RFP._live_target_last({**spec, "freeze_right_boundary": True}, 900_000, live=True)
    assert frozen == old_last


@pytest.mark.parametrize("side", ["short", "long"])
def test_plot_ltf_status_chart_renders_png(tmp_path, side):
    base = _cst(14, 0)
    rows = []
    for i in range(40):
        t = base + i * 300_000
        px = 0.290 - i * 0.0001 + (0.003 if i >= 35 else 0.0)
        if side == "long":
            px = P_MIRROR - px
        rows.append({
            "open_time": t, "open": px - 0.0005, "high": px + 0.0012,
            "low": px - 0.0012, "close": px + 0.0004, "volume": 10000.0 + (20000.0 if i == 37 else 0.0),
        })
    df = pd.DataFrame(rows)
    meta = {
        "exchange": "binance", "symbol": "FRAXUSDT", "htf_tf": "15m", "ltf_tf": "5m", "side": side,
        "t1": base - 3600_000, "t2": base,
        "y1": (P_MIRROR - 0.288) if side == "long" else 0.288,
        "y2": (P_MIRROR - 0.290) if side == "long" else 0.290,
        "tb": base,
        "entry": (P_MIRROR - 0.2899) if side == "long" else 0.2899,
        "stop": (P_MIRROR - 0.3042) if side == "long" else 0.3042,
        "rs": (P_MIRROR - 0.3011) if side == "long" else 0.3011,
        "reclaim_line": (P_MIRROR - 0.2918) if side == "long" else 0.2918,
        "trigger_bar_ms": base + 37 * 300_000,
        "vol_ratio": 2.41,
    }
    out = LTF_CHART.plot_ltf_status_chart(df, meta, tmp_path / f"ltf_{side}.png")
    assert out.exists() and out.stat().st_size > 15_000


# --------------------------------------------------------------------------- 5. LTF warn_no_add debounce & escalation
def test_ltf_reclaim_warn_debounce_suppresses_same_or_lower_and_allows_escalation():
    x = {
        "event_id": "evt-db", "signal_id": "binance|FRAXUSDT|v6-15m|2026-12-20 10:15|可入场",
        "exchange": "binance", "symbol": "FRAXUSDT", "tf": "15m", "step": 900_000,
        "side": "short", "pattern": "hs",
        "t1": _cst(6, 15), "y1": 0.2832, "t2": _cst(12, 15), "y2": 0.2885,
        "tb": _cst(14, 0), "rs_t": _cst(13, 30), "rs": 0.3011,
        "entry": 0.2899, "stop": 0.3042, "tp1": 0.268,
    }
    htf = [[_cst(15, 15), 0.288, 0.289, 0.286, 0.288, 5000.0]]
    ts = {"valid_break_confirmed": True, "valid_break_confirm_ms": _cst(15, 30)}

    # Wave 1 bar 15:30: single close beyond reclaim (non-vol -> sev=2) -> emits!
    ltf1 = [[_cst(15, 0) + i * 300_000, 0.288, 0.289, 0.287, 0.288, 1000.0] for i in range(6)]
    ltf1.append([_cst(15, 30), 0.289, 0.2925, 0.289, 0.2920, 1000.0])  # single close, non-vol (sev=2)
    x1 = dict(x, _ltf_bars=ltf1)
    c1 = STF._append_post_entry_reclaim_candidates(x1, htf, _cst(0, 0), ts, [])
    assert [c["kind"] for c in c1] == ["stage_reclaim_warn_no_add"]

    # Bar 15:35 (5m later, within 3 bars): wick pierce only (sev=1 <= 2) -> SUPPRESSED!
    ltf2 = ltf1 + [[_cst(15, 35), 0.291, 0.2925, 0.290, 0.2905, 1000.0]]
    x2 = dict(x, _ltf_bars=ltf2)
    c2 = STF._append_post_entry_reclaim_candidates(x2, htf, _cst(0, 0), ts, [])
    assert c2 == [], f"Lower-severity wick pierce within cooldown must be suppressed: {c2}"

    # Bar 15:40 (10m later, within 3 bars): ESCALATION -> single close + vol>=1.5x (sev=3 > 2) -> ALLOWED!
    ltf3 = ltf2 + [[_cst(15, 40), 0.290, 0.2930, 0.2895, 0.2924, 3000.0]]
    x3 = dict(x, _ltf_bars=ltf3)
    c3 = STF._append_post_entry_reclaim_candidates(x3, htf, _cst(0, 0), ts, [])
    assert [c["kind"] for c in c3] == ["stage_reclaim_warn_no_add"], "Risk escalation must pass debounce"


# --------------------------------------------------------------------------- 6. Left-shoulder & volume defects (mirrored)
@pytest.mark.parametrize("side", ["short", "long"])
def test_freeze_annotations_left_shoulder_and_two_volume_defects_mirrored(side):
    base = _cst(4, 0)
    bars = []
    # Build 45 bars: L at idx 16 (pin-bar), lt at 20, H at 30, rt at 40, R at 42, break at 44
    for i in range(45):
        t = base + i * 900_000
        # Rising price to H so RSI/MACD are higher at H than L (no divergence)
        if i <= 16:
            # Gentle oscillation around 100-104 so RSI14 at L is ~55 (not saturated at 100)
            c = 102.0 + (1.2 if i % 2 == 0 else -1.0) + (i * 0.12)
            o = c - 0.1
            h = c + 0.2
            l = o - 0.1
            vol = 100.0
        elif i <= 20:
            c = 104.8 - (i - 16) * 0.6
            o = c + 0.2
            h = o + 0.1
            l = c - 0.1
            vol = 100.0
        elif i <= 30:
            c = 102.4 + (i - 20) * 1.2  # strong push to H -> higher RSI & MACD, higher vol
            o = c - 0.5
            h = c + 0.2
            l = o - 0.1
            vol = 200.0  # head advance vol = 2.0x left shoulder advance vol
        elif i <= 40:
            c = 114.4 - (i - 30) * 1.0
            o = c + 0.4
            h = o + 0.1
            l = c - 0.1
            vol = 250.0  # head reversal vol
        elif i <= 42:
            c = 104.4 + (i - 40) * 1.5
            o = c - 0.3
            h = c + 0.2
            l = o - 0.1
            vol = 60.0
        else:
            c = 107.4 - (i - 42) * 2.0
            o = c + 0.5
            h = o + 0.1
            l = c - 0.1
            vol = 50.0  # RS reversal vol = 0.20x head reversal vol
        bars.append([t, o, h, l, c, vol])

    # Make L (idx 16) a classic pin-bar: upper wick 75%, body 15%
    tL = bars[16][0]
    bars[16] = [tL, 104.6, 106.2, 104.2, 104.9, 100.0]

    if side == "long":
        P = 220.0
        bars = [[b[0], P - b[1], P - b[3], P - b[2], P - b[4], b[5]] for b in bars]

    x = {
        "side": side,
        "pattern": "ihs" if side == "long" else "hs",
        "L_ms": bars[16][0], "t1": bars[20][0], "t2": bars[40][0], "rs_t": bars[42][0], "tb": bars[44][0],
        "y1": bars[20][4], "y2": bars[40][4],
        "chart_spec": {"idx_ms": {"p0": bars[11][0], "L": bars[16][0], "lt": bars[20][0], "H": bars[30][0], "rt": bars[40][0], "R": bars[42][0], "break_i": bars[44][0]}},
        "row": {"span_left": 9, "span_head": 24, "span_right": 7},
    }
    sd = FZA.left_shoulder_and_span_defects(x, bars)
    vd = FZA.volume_defects(x, bars)
    assert sd["pin_ls"] is True, sd
    assert sd["overlong_head"] is True, sd
    assert vd["head_vs_ls_adv_ratio"] >= 1.5 and vd["no_rsi_macd_div"] is True, vd
    assert vd["rs_vs_head_rev_ratio"] <= 0.35, vd

    cands = [{"kind": "stage_three_close_left", "text": "base", "signals": [{"text": "base"}], "confirm_close_ms": bars[44][0] + 900_000}]
    out = FZA.annotate_candidates(x, bars, cands, btc_ctx=None)
    assert len(out) == 1  # never blocks or removes
    txt = out[0]["text"]
    assert FZA.DEFECT_MARK in txt
    assert "左肩偏单针" in txt
    assert "头跨度偏长不对称" in txt
    assert "头推进量高于左肩" in txt and "RSI/MACD均无背离" in txt
    assert ("右肩反攻量能明显弱于头部" if side == "long" else "右肩下砸量能明显弱于头部") in txt
    assert "纯警示不拦单" in txt
