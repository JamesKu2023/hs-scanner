"""T-64: IHS long vs HS short mirror rules + TRX 15m regression + 5-stage notify fields."""
from __future__ import annotations

import numpy as np
import pytest

import ihs_notify_gate as IG
import neck_slope_priority as NSP
import symmetry_select_and_score100 as S100
import pattern_cull_and_score100 as PCS
import break_sizing_notify as BSN
import scan_runner as SR
import notify_status_line as NSL


def test_ihs_angle_band_strict_mirror_of_short():
    # Short: [-6.0, +9.0]; Long mirror: [-9.0, +6.0]
    assert NSP.NECK_STANDARD_ANGLE_BAND == (-6.0, 9.0)
    assert IG.NECK_STANDARD_ANGLE_BAND == (-9.0, 6.0)
    assert IG.standard_angle_in_band(-9.0) is True
    assert IG.standard_angle_in_band(-7.5) is True
    assert IG.standard_angle_in_band(-5.4) is True
    assert IG.standard_angle_in_band(6.0) is True
    assert IG.standard_angle_in_band(6.1) is False
    assert IG.standard_angle_in_band(8.5) is False
    assert IG.standard_angle_in_band(-9.1) is False


def test_score_angle_strict_mirror_short_vs_long():
    # Short vs Long: score_angle(theta, side="short") == score_angle(-theta, side="long")
    for th in (-9.5, -9.0, -8.5, -8.0, -6.1, -6.0, -5.4, -5.1, -5.0, -4.0, -2.0, 0.0, 2.0, 4.0, 5.0, 5.4, 6.0, 6.1, 8.5, 9.0, 9.5):
        assert S100.score_angle(th, side="short") == S100.score_angle(-th, side="long"), f"mismatch at {th}"
    # Specifically TRX 15m angles (-5.4 / -5.1) for IHS long must score 3/5 (not 1/5)
    assert S100.score_angle(-5.4, side="long") == 3.0
    assert S100.score_angle(-5.1, side="long") == 3.0
    assert S100.score_angle(-8.5, side="long") == 1.0
    assert S100.score_angle(5.5, side="long") == 1.0
    assert S100.score_angle(-3.0, side="long") == 5.0
    assert S100.score_angle(7.0, side="long") == 0.0


def test_ihs_prefer_with_primary_sticky_passes_open_for_t63_spike():
    """T-64: IHS long path must pass open_ so T-63 wick-based spike-head gate works identically to short."""
    n = 40
    high = np.full(n, 0.1010)
    low = np.full(n, 0.1004)
    op = np.full(n, 0.1006)
    cl = np.full(n, 0.1006)
    L, H, R = 8, 15, 27
    lt, rt = 10, 23
    # Mirror of ALGO spike head: neckline peaks around 0.1014 / 0.1010
    high[lt] = 0.10145
    high[rt] = 0.10103
    low[L] = 0.09993
    op[L], cl[L], high[L] = 0.10065, 0.10036, 0.10072
    # Downward spike head with long lower wick (>= 0.45)
    low[H] = 0.09804
    op[H], cl[H], high[H] = 0.09917, 0.09979, 0.09990
    low[R] = 0.09949
    op[R], cl[R], high[R] = 0.10000, 0.10001, 0.10018

    res = PCS.prefer_with_primary_sticky(
        high, low, [L], L, H, R, side="long", close=cl, open_=op, break_i=31,
    )
    pref = res["preferred"]
    assert pref["spike_wick"] is not None and pref["spike_wick"] >= 0.45
    assert pref["is_spike_head"] is True
    assert res["cull"] is True
    assert res["notify_blocked"] is True
    assert any("尖峰头" in r or "T-63" in r for r in res["cull_reasons"])


def test_trx_15m_real_geometry_regression():
    """Replay 2026-12-17 TRX 15m IHS geometry: passes hard gates on boundary (lr=2.0), angle scores 3/5."""
    c = {
        "L": 758, "H": 780, "R": 789, "lt": 764, "rt": 788,
        "y1": 0.28045, "y2": 0.27983,
        "ls_px": 0.27883, "head_px": 0.27743, "rs_px": 0.27880,
        "hgt": 0.002607,
        "ls_protrusion": 0.28045 - 0.27883,
        "rs_protrusion": 0.27983 - 0.27880,
        "protrusion_ratio": (0.27983 - 0.27880) / (0.28045 - 0.27883),
        "shoulder_bal": abs(0.27883 - 0.27880) / 0.002607,
        "head_rel": 1.02,
        "ls_clears_right_neck": True,
        "ls_vs_right_neck": 0.27983 - 0.27883,
        "span_left": 14, "span_head": 24, "span_right": 7,
        "span_lh": 14 / 24, "span_rh": 7 / 24, "span_lr": 14 / 7,
        "is_spike_head": False,
    }
    dec = S100.cull_decision(c, side="long")
    assert dec["cull"] is False
    assert c["span_lr"] == pytest.approx(2.0)
    # Borderline: if left were 15 (lr=2.14 > 2.0), it MUST cull
    c_over = dict(c, span_left=15, span_lr=15 / 7, span_lh=15 / 24)
    dec_over = S100.cull_decision(c_over, side="long")
    assert dec_over["cull"] is True
    # Mirrored angle score for -5.4° is 3/5
    assert S100.score_angle(-5.4, side="long") == 3.0


def test_apply_notify_presentation_long_direction_and_preserves_sizing():
    sizing = (
        "三档综合加仓核算（按目标总可亏 15/30/50 USDT，okx TRX-USDT-SWAP 做多）\n"
        "锁定安全杠杆：50×"
    )
    sig = {
        "side": "long",
        "pattern": "ihs",
        "exchange": "okx",
        "symbol": "TRX-USDT-SWAP",
        "status": "可入场",
        "official_entry": 0.279684,
        "current": 0.28066,
        "stop": 0.278557,
        "target_1h": 0.282278,
        "notify_title": "【做多·倒头肩】欧易 TRX-USDT-SWAP 15m 可入场",
        "notify_line": "base line\n" + sizing,
        "notify_body": "base body\n" + sizing,
        "t57_sizing_text": sizing,
        "t57_cumulative_sizing": True,
    }
    out = SR.apply_notify_presentation(sig, delivery_delay="missed_slot_catchup")
    assert "不要市价追多" in out["notify_body"]
    assert "不要市价追空" not in out["notify_body"]
    assert "漏扫延迟，不是准时信号" in out["notify_body"]
    assert "三档综合加仓核算" in out["notify_body"]
    assert "锁定安全杠杆：50×" in out["notify_body"]


def test_break_sizing_attach_backfills_missing_notify_body():
    sizing = "三档综合加仓核算（测试块）\n锁定安全杠杆：20×"
    sig = {
        "signal_id": "ihs-long|okx|TRX-USDT-SWAP|15m|2026-12-17 18:45|可入场",
        "side": "long",
        "exchange": "okx",
        "symbol": "TRX-USDT-SWAP",
        "official_entry": 0.279684,
        "stop": 0.278557,
        "notify_line": "line\n" + sizing,
        "notify_body": "漏扫延迟，不是准时信号",
        "t57_sizing_text": sizing,
    }
    ok = BSN.attach_to_signal(sig)
    assert ok is True
    assert "三档综合加仓核算" in sig["notify_body"]
    assert sig["notify_line"].count("三档综合加仓核算") == 1


def test_five_step_status_headers_cover_all_stages():
    stages = [
        ("第一次通知（跌破颈线）", "暂未入场（破位后未回踩颈线，未回踩不追多）", "仍在有效期内"),
        ("提示第一次入场（轻仓，可亏15）", "连续3根收盘在颈线上方且量化过门，可按15U轻仓档参考", "已触发首次入场条件"),
        ("回攻颈线失败（提示第二次入场，加仓，可亏30）", "回攻颈线失败且低周期反转共振过门，可按30U档参考", "已触发二次入场条件"),
        ("回攻颈线成功（持仓风险警告）", "不追仓，严守官方止损或观察是否反攻右肩失败", "连续3根收盘跌回颈线下方"),
        ("提示第三次入场（反攻右肩失败，二次加仓可亏50）", "反攻右肩失败且低周期共振过门，可按50U档参考", "已触发三次入场条件"),
    ]
    for st, eh, sit in stages:
        hdr = NSL.status_header(stage=st, entry_hint=eh, situation=sit)
        lines = [ln for ln in hdr.splitlines() if ln.strip()]
        assert len(lines) == 3, f"expected 3 header lines: {hdr}"
        assert lines[0].startswith("阶段：")
        assert lines[1].startswith("入场提示：")
        assert lines[2].startswith("当前：")
        assert "持仓未知" not in hdr
