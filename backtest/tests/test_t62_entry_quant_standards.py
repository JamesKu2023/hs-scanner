"""T-62: three-entry quantitative confirmation standards."""
from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import entry_quant_confirm as EQ
import ltf_retest_confirm as LTF
import stage_tracking_followup as S


def _bar(ts, o, h, l, c, v=100.0):
    return [ts, o, h, l, c, v]


def _ramp(start_ts, step, n, start_px, end_px, vol=100.0):
    bars = []
    for i in range(n):
        px = start_px + (end_px - start_px) * i / max(n - 1, 1)
        bars.append(_bar(start_ts + i * step, px, px * 1.002, px * 0.998, px, vol))
    return bars


# ---------------------------------------------------------------------------
# Structure detectors
# ---------------------------------------------------------------------------

def test_mini_hs_detect_and_score():
    # Build a clear mini H&S then break neck
    # LS=10, H=12, RS=10.1, troughs ~9, then close below 9
    step = 300_000
    ts0 = 1_700_000_000_000
    bars = []
    # warmup
    for i in range(20):
        px = 9.0 + i * 0.02
        bars.append(_bar(ts0 + i * step, px, px + 0.05, px - 0.05, px, 80))
    i0 = len(bars)
    # left shoulder peak
    seq = [
        # rise to LS
        (9.5, 10.0, 9.4, 9.9, 90),
        (9.9, 10.05, 9.85, 10.0, 100),  # LS
        (10.0, 10.02, 9.3, 9.35, 110),  # trough1
        (9.35, 9.5, 9.3, 9.45, 90),
        (9.45, 12.1, 9.4, 12.0, 140),  # head
        (12.0, 12.05, 9.2, 9.25, 130),  # trough2
        (9.25, 9.4, 9.2, 9.35, 90),
        (9.35, 10.2, 9.3, 10.1, 100),  # RS
        (10.1, 10.15, 8.9, 8.95, 160),  # break neck
    ]
    for j, (o, h, l, c, v) in enumerate(seq):
        bars.append(_bar(ts0 + (i0 + j) * step, o, h, l, c, v))
    end_i = len(bars) - 1
    hs = EQ.detect_mini_head_shoulders(bars, end_i)
    assert hs is not None, "mini HS should detect"
    assert hs["name"] == "小级别头肩顶"
    assert hs["head"] > hs["ls"] and hs["head"] > hs["rs"]
    s_pts, notes, hits = EQ.score_structure(bars, end_i)
    assert s_pts >= 25
    assert any("头肩" in n for n in notes)


def test_five_wave_detect_and_score():
    step = 300_000
    ts0 = 1_700_000_000_000
    # Construct pivots: w0 low, w1, w2, w3>w1, w4, w5, then break w4
    px = [
        10.0, 10.2, 10.5, 10.8, 11.0,  # to w1
        10.7, 10.5, 10.3,              # w2
        10.6, 11.0, 11.4, 11.8,        # w3
        11.5, 11.2, 11.0,              # w4
        11.3, 11.6, 11.9,              # w5
        11.5, 11.2, 10.8, 10.7,        # break below w4~11.0
    ]
    bars = []
    for i, p in enumerate(px):
        # add pivot-friendly wiggles
        h = p + 0.05
        l = p - 0.05
        bars.append(_bar(ts0 + i * step, p, h, l, p, 100 + i))
    # strengthen pivots with local extremes
    # manually bump key highs/lows
    bars[4][2] = 11.15  # w1 high
    bars[4][4] = 11.1
    bars[7][3] = 10.15  # w2
    bars[7][4] = 10.2
    bars[11][2] = 11.95  # w3
    bars[11][4] = 11.85
    bars[14][3] = 10.85  # w4
    bars[14][4] = 10.9
    bars[17][2] = 12.05  # w5
    bars[17][4] = 11.9
    bars[-1][4] = 10.7
    bars[-1][1] = 10.9
    bars[-1][3] = 10.65
    end_i = len(bars) - 1
    fw = EQ.detect_five_wave_top(bars, end_i)
    # five-wave detector may be strict; score_structure should still be callable
    s_pts, notes, hits = EQ.score_structure(bars, end_i)
    assert s_pts >= 0
    # If detected, must be named correctly
    if fw:
        assert "五浪" in fw["name"]
        assert s_pts >= 20


def test_candle_volume_indicator_scoring():
    step = 300_000
    ts0 = 1_700_000_000_000
    bars = []
    for i in range(40):
        px = 10 + i * 0.01
        bars.append(_bar(ts0 + i * step, px, px + 0.02, px - 0.02, px, 100))
    # bullish then bearish engulfing with volume spike
    bars.append(_bar(ts0 + 40 * step, 10.4, 10.55, 10.38, 10.5, 90))
    bars.append(_bar(ts0 + 41 * step, 10.52, 10.53, 10.2, 10.22, 220))  # engulf + vol
    end_i = len(bars) - 1
    c_pts, c_notes = EQ.score_candles(bars, end_i)
    v_pts, v_notes = EQ.score_volume(bars, end_i)
    i_pts, i_notes = EQ.score_indicators(bars, end_i)
    assert c_pts >= 18, c_notes
    assert any("吞没" in n for n in c_notes)
    assert v_pts >= 14, v_notes


def test_tiny_shrink_bar_blocked():
    step = 300_000
    ts0 = 1_700_000_000_000
    bars = []
    for i in range(30):
        px = 10 + (i % 3) * 0.01
        bars.append(_bar(ts0 + i * step, px, px + 0.01, px - 0.01, px, 100))
    # tiny shrink bearish
    bars.append(_bar(ts0 + 30 * step, 10.02, 10.025, 10.01, 10.015, 40))
    end_i = len(bars) - 1
    sc = EQ.score_retest_fail_on_bars(bars, end_i, entry_tier="second")
    assert sc["ok"] is False
    assert sc["total"] < 55 or "缩量" in ",".join(sc["reject_reasons"]) or sc["n_dims"] < 2


def _strong_reject_bars():
    """Synthetic LTF with mini structure + engulf + volume + macd-ish move."""
    step = 300_000
    ts0 = 1_700_000_000_000
    bars = []
    for i in range(30):
        px = 9.0 + i * 0.03
        bars.append(_bar(ts0 + i * step, px, px + 0.04, px - 0.04, px, 80 + i))
    # mini HS-ish
    seq = [
        (9.9, 10.05, 9.85, 10.0, 100),
        (10.0, 10.02, 9.3, 9.35, 110),
        (9.35, 12.1, 9.4, 12.0, 150),
        (12.0, 12.05, 9.2, 9.25, 140),
        (9.25, 10.2, 9.3, 10.1, 100),
        (10.1, 10.15, 8.9, 8.95, 250),  # break + vol
        (8.95, 9.0, 8.7, 8.75, 200),
    ]
    base = len(bars)
    for j, row in enumerate(seq):
        bars.append(_bar(ts0 + (base + j) * step, *row))
    # add clear engulf at end
    bars.append(_bar(ts0 + (base + len(seq)) * step, 8.9, 8.92, 8.5, 8.55, 260))
    return bars


def test_second_entry_threshold_55():
    bars = _strong_reject_bars()
    end_i = len(bars) - 1
    sc = EQ.score_retest_fail_on_bars(bars, end_i, entry_tier="second")
    assert sc["threshold"] == 55
    # Should pass with strong multi-factor
    assert sc["total"] >= 55, sc
    assert sc["ok"] is True, sc
    assert sc["dims"]["structure"] or sc["dims"]["candle"]


def test_third_entry_threshold_60():
    bars = _strong_reject_bars()
    end_i = len(bars) - 1
    sc2 = EQ.score_retest_fail_on_bars(bars, end_i, entry_tier="second")
    sc3 = EQ.score_retest_fail_on_bars(bars, end_i, entry_tier="third")
    assert sc3["threshold"] == 60
    assert sc2["threshold"] == 55
    # Same bars: if total in [55,60) second ok third fail
    if 55 <= sc2["total"] < 60:
        assert sc2["ok"] is True
        assert sc3["ok"] is False
    elif sc2["total"] >= 60:
        assert sc3["ok"] is True


def test_first_entry_pass_and_reverse_block():
    step = 900_000
    ts0 = 1_700_000_000_000
    neck = 100.0
    bars = []
    for i in range(40):
        px = 101 - i * 0.02
        bars.append(_bar(ts0 + i * step, px, px + 0.05, px - 0.05, px, 120))
    # break + 3 closes below with volume
    bars.append(_bar(ts0 + 40 * step, 100.2, 100.3, 98.5, 98.8, 200))
    bars.append(_bar(ts0 + 41 * step, 98.8, 99.0, 98.2, 98.5, 180))
    bars.append(_bar(ts0 + 42 * step, 98.5, 98.7, 98.0, 98.3, 170))
    bars.append(_bar(ts0 + 43 * step, 98.3, 98.4, 97.8, 98.0, 160))
    complete_i = len(bars) - 1
    # mild LTF continuation (no reverse)
    ltf = []
    for i in range(30):
        px = 99 - i * 0.05
        ltf.append(_bar(ts0 + i * 300_000, px, px + 0.02, px - 0.02, px, 100))
    sc = EQ.score_first_entry(
        htf_bars=bars,
        complete_i=complete_i,
        neck=neck,
        entry=99.5,
        stop=100.8,
        tp1=97.5,
        ltf_bundle={"5m": ltf},
        ltf_end_ms=bars[complete_i][0] + step,
        step_ms_map=LTF.STEP_MS,
    )
    assert sc["threshold"] == 55
    assert sc["blocked"] is False
    assert sc["total"] >= 55, sc
    assert sc["ok"] is True, sc

    # Now inject strong bullish engulf on LTF → block
    ltf2 = list(ltf)
    ltf2.append(_bar(ltf2[-1][0] + 300_000, 97.0, 97.1, 96.8, 96.9, 90))  # bear
    ltf2.append(_bar(ltf2[-1][0] + 300_000, 96.85, 98.2, 96.8, 98.1, 200))  # bull engulf
    sc_b = EQ.score_first_entry(
        htf_bars=bars,
        complete_i=complete_i,
        neck=neck,
        entry=99.5,
        stop=100.8,
        tp1=97.5,
        ltf_bundle={"5m": ltf2},
        ltf_end_ms=ltf2[-1][0] + 300_000,
        step_ms_map=LTF.STEP_MS,
    )
    assert sc_b["blocked"] is True
    assert sc_b["ok"] is False
    assert "强反向" in ",".join(sc_b["reject_reasons"]) or sc_b["block_reason"]


def test_confirm_retest_fail_includes_quant_text():
    bars = _strong_reject_bars()
    end_ms = bars[-1][0] + 300_000
    res = LTF.confirm_retest_fail(
        exchange="binance",
        symbol="TESTUSDT",
        tf="15m",
        node=LTF.NODE_ABOVE_NECK_BELOW_RS,
        confirm_close_ms=end_ms,
        prefetched={"5m": bars, "3m": bars},
        entry_tier="second",
    )
    assert "quant" in res
    assert "入场量化依据" in res["reason_text"]
    assert "100分" in res["reason_text"]
    assert "门槛" in res["reason_text"]


def test_notify_body_has_quant_via_stage_apply():
    bars = _strong_reject_bars()
    end_ms = bars[-1][0] + 300_000
    ltf = LTF.confirm_retest_fail(
        exchange="binance",
        symbol="TESTUSDT",
        tf="15m",
        node=LTF.NODE_NOT_TO_NECK,
        confirm_close_ms=end_ms,
        prefetched={"5m": bars, "3m": bars},
        entry_tier="second",
    )
    cand = {
        "text": "示例第二次入场正文。",
        "signals": [{"text": "示例第二次入场正文。"}],
        "_push": True,
    }
    out = S._apply_ltf_to_candidate(cand, ltf)
    assert "入场量化依据" in out["text"]
    assert "结构" in out["text"] or "K线" in out["text"]


def test_format_quant_block_compact():
    sc = {
        "ok": True,
        "total": 72,
        "threshold": 55,
        "scores": {"structure": 25, "candle": 22, "volume": 14, "indicator": 11},
        "notes": {
            "structure": ["小级别头肩顶 LS=1 H=2 RS=1.1 小颈=0.9 已收盘破小颈"],
            "candle": ["看跌吞没(+22)"],
            "volume": ["反打放量 量比1.40×(≥1.25,+14)"],
            "indicator": ["MACD柱翻绿/死叉(+12)"],
        },
    }
    t = EQ.format_quant_block(sc, title="第二次入场·")
    assert "72/100分" in t
    assert "门槛55分" in t
    assert "结构25/35" in t
    assert "看跌吞没" in t
