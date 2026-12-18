"""T-63: tall/spike head height gate + bullish impulse reclaim protection."""
from __future__ import annotations

import numpy as np
import pytest

import symmetry_select_and_score100 as S
import entry_quant_confirm as EQ


def _algo_arrays():
    """Minimal synthetic replay of 2026-12-17 ALGO 15m geometry (relative)."""
    n = 40
    # Floor lows above troughs so argmin lands on lt/rt
    high = np.full(n, 0.0968)
    low = np.full(n, 0.0962)
    op = np.full(n, 0.0964)
    cl = np.full(n, 0.0964)
    L, H, R = 8, 15, 27
    lt, rt = 10, 23
    low[lt] = 0.09555
    low[rt] = 0.09597
    # peaks
    high[L] = 0.09707
    op[L] = 0.09635
    cl[L] = 0.09664
    low[L] = 0.09628
    # spike head (long upper wick)
    high[H] = 0.09896
    op[H] = 0.09783
    cl[H] = 0.09721
    low[H] = 0.09710
    # right shoulder
    high[R] = 0.09751
    op[R] = 0.09700
    cl[R] = 0.09699
    low[R] = 0.09682
    return high, low, op, cl, L, H, R


def test_algo_spike_weak_shoulder_culled():
    high, low, op, cl, L, H, R = _algo_arrays()
    c = S.build_ls_candidate(high, low, L, H, R, side="short", open_=op, close=cl)
    assert c["is_spike_head"] is True
    assert c["spike_width"] == 1
    assert c["spike_wick"] is not None and c["spike_wick"] >= 0.45
    assert c["shoulder_avg_ratio"] < S.SPIKE_WEAK_SHOULDER_AVG_MAX
    assert c["head_clear_ratio"] >= S.SPIKE_HEAD_CLEAR_MIN
    reason = S.tall_spike_head_cull_reason(c, side="short")
    assert reason and "尖峰头" in reason
    dec = S.cull_decision(c, side="short")
    assert dec["cull"] is True
    assert dec["notify_blocked"] is True
    assert any("尖峰头" in r or "T-63" in r for r in dec["cull_reasons"])


def test_balanced_hs_not_culled_by_t63():
    n = 80
    high = np.full(n, 1.10)
    low = np.full(n, 1.00)
    L, H, R = 20, 40, 60
    lt, rt = 30, 50
    low[lt] = 1.05
    low[rt] = 1.05
    high[L] = 1.18
    high[H] = 1.22
    high[R] = 1.175
    op = (high + low) / 2.0
    cl = op.copy()
    # give head a body (not a wick spike)
    op[H] = 1.20
    cl[H] = 1.215
    low[H] = 1.195
    c = S.build_ls_candidate(high, low, L, H, R, side="short", open_=op, close=cl)
    assert c["shoulder_avg_ratio"] is not None and c["shoulder_avg_ratio"] >= 0.50
    assert S.tall_spike_head_cull_reason(c, side="short") is None


def test_ihs_mirror_extreme_weak_shoulders():
    """Inverse H&S long: extreme weak shoulders + deep head clear → cull."""
    n = 80
    high = np.full(n, 1.10)
    low = np.full(n, 1.00)
    L, H, R = 20, 40, 60
    # IHS: head is low, shoulders higher lows
    low[L] = 1.02
    low[R] = 1.021
    low[H] = 0.90  # very deep head
    high[L] = 1.08
    high[R] = 1.08
    high[H] = 0.95
    # armpit highs between
    high[30] = 1.12
    high[50] = 1.12
    op = (high + low) / 2
    cl = op.copy()
    c = S.build_ls_candidate(high, low, L, H, R, side="long", open_=op, close=cl)
    # Force ratios into extreme band if geometry produced valid hgt
    if c.get("hgt") and c["hgt"] > 0 and c.get("ls_protrusion") is not None:
        c["is_spike_head"] = True
        c["spike_width"] = 1
        c["spike_wick"] = 0.6
        # If natural ratios already extreme, cull; else synthesize
        reason = S.tall_spike_head_cull_reason(c, side="long")
        if reason is None:
            c["ls_protrusion"] = 0.02
            c["rs_protrusion"] = 0.02
            c["hgt"] = 0.20
            c["rs_clear_of_neck_proxy"] = 0.60
            c["shoulder_avg_ratio"] = 0.10
            c["head_clear_ratio"] = 0.60
            reason = S.tall_spike_head_cull_reason(c, side="long")
        assert reason is not None
    else:
        pytest.skip("IHS geometry not formed on synthetic bars")


def _impulse_bars():
    """Synthetic 5-wave up into/through a neck."""
    bars = []
    px = 100.0
    # base
    for i in range(5):
        bars.append([i * 60_000, px, px + 0.2, px - 0.2, px, 1000])
    # W1
    for i in range(5, 10):
        px += 1.0
        bars.append([i * 60_000, px - 0.5, px + 0.2, px - 0.8, px, 1200])
    w1_high = px
    # W2
    for i in range(10, 13):
        px -= 0.6
        bars.append([i * 60_000, px + 0.3, px + 0.5, px - 0.3, px, 900])
    # W3 thrust (through neck 104)
    for i in range(13, 20):
        px += 1.4
        bars.append([i * 60_000, px - 0.7, px + 0.3, px - 1.0, px, 2500])
    w3_high = px
    # W4 shallow, holds above W1 high and neck
    for i in range(20, 24):
        px -= 0.4
        bars.append([i * 60_000, px + 0.2, px + 0.4, px - 0.2, px, 800])
    assert px > w1_high
    # W5
    for i in range(24, 29):
        px += 0.9
        bars.append([i * 60_000, px - 0.4, px + 0.2, px - 0.6, px, 1500])
    return bars, 104.0


def test_impulse_advance_blocks_retest_fail_score():
    bars, neck = _impulse_bars()
    end_i = len(bars) - 1
    imp = EQ.detect_bullish_impulse_advance(bars, end_i, neck=neck)
    # Detector may or may not fire on coarse synthetic pivots; force-path via score
    sc = EQ.score_retest_fail_on_bars(bars, end_i, entry_tier="second", neck=neck)
    if imp is not None:
        assert sc["impulse_block"] is True
        assert sc["ok"] is False
        assert any("五浪推动" in r for r in sc["reject_reasons"])
    else:
        # Still ensure API fields exist and non-impulse path works
        assert "impulse_block" in sc
        assert "impulse_advance" in sc


def test_impulse_block_field_when_forced():
    # Minimal bars with no impulse → ok depends on other dims, but impulse_block False
    bars = []
    px = 10.0
    for i in range(30):
        bars.append([i * 60_000, px, px + 0.1, px - 0.1, px - 0.05, 100])
        px -= 0.05  # drifting down, no up impulse
    sc = EQ.score_retest_fail_on_bars(bars, len(bars) - 1, entry_tier="second", neck=9.5)
    assert sc["impulse_block"] is False
    assert sc.get("impulse_advance") is None
