"""2026-12-04 标准夹角上沿 +6.0°、头跨度硬门、五浪认肩情形甲/乙；2026-12-05 t443u 纠正情形乙。

依据（以此刻文件为准）：
  /workspace/trading/coordination/20261204_neck_angle_first_wave_ls_span_gate_spec.md
  /workspace/trading/coordination/20261205_case_yi_notify_gate_correction.md
  三栋约 20:03 确认夹角上沿与头跨度硬门；约 20:14（t432u）更正：五浪认肩分两种情形，不可一概而论。
  三栋 t443u（2026-12-05 12:49）：情形乙已确认第五浪高点且未超三浪时，该高点即右肩，不得再因
  「浪高之后还没有已确认、够深度的回调低点」挡破颈通知；第五浪高点尚未形成时仍不得提前按情形乙放行。

本文件不写「第一浪套必须因是第一浪而被挡」。情形乙用第一浪当左肩是正确认法。
经验调整，未验证；测试通过不是盈利验证。BLESS 已送达通知 notification-99a479edd8f748f5b23ec2d5380bd607
不追改、不补发。
"""
from __future__ import annotations

import json
import sys
from copy import deepcopy
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

HERE = Path(__file__).resolve().parents[1]
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import scan_v6 as S6  # noqa: E402  (sets research path)
import scan_15m as SC  # noqa: E402
import scan_runner as SR  # noqa: E402
import neck_slope_priority as NSP  # noqa: E402
import five_wave_notify_gate as FWG  # noqa: E402
import hs_shoulder_v3_core as V  # noqa: E402
from hs_backtest import add_indicators, to_shanghai  # noqa: E402

FIX = Path(__file__).resolve().parent / "fixtures"
BLESS_15M = FIX / "binance_BLESSUSDT_15m_snapshot_20261204.csv"
BLESS_1H = FIX / "binance_BLESSUSDT_1h_snapshot_20261204.csv"


def _load(path):
    df = pd.read_csv(path)
    df["dt"] = pd.to_datetime(df["open_time"], unit="ms", utc=True)
    return add_indicators(df)


def _row(**kw):
    base = dict(symbol="TESTUSDT", status="可入场", tier="v6")
    base.update(kw)
    return base


def _bless_row():
    df = _load(BLESS_15M)
    df1 = _load(BLESS_1H)
    cap = []
    orig = NSP.may_enter_neck_break_notify_review

    def spy(r, band=None):
        cap.append(r)
        return orig(r, band)

    NSP.may_enter_neck_break_notify_review = spy
    try:
        now = df["dt"].iloc[-1] + pd.Timedelta(minutes=15)
        out = SC.live_v6("BLESSUSDT", df, df1, now)
    finally:
        NSP.may_enter_neck_break_notify_review = orig
    return df, cap, out


def _synth(points):
    xs = [p[0] for p in points]
    ys = [p[1] for p in points]
    n = xs[-1] + 1
    c = np.interp(np.arange(n), xs, ys)
    o = np.r_[c[0], c[:-1]]
    df = pd.DataFrame({
        "dt": pd.date_range("2026-11-01", periods=n, freq="15min", tz="UTC"),
        "open": o, "high": np.maximum(o, c) + 0.05, "low": np.minimum(o, c) - 0.05,
        "close": c, "volume": 1000.0,
    })
    return add_indicators(df)


# 合成五浪路径（只测浪点判定，不是样本、不回锁阈值）
YI_PATH = [(0, 95), (20, 90), (40, 100), (55, 94), (75, 108), (90, 100), (105, 104), (120, 101), (128, 103)]
JIA_PATH = [(0, 95), (20, 90), (40, 100), (55, 94), (75, 104), (90, 99), (105, 111), (120, 103), (128, 106)]


def _waves(df, p0=20, end=None):
    high = df["high"].to_numpy(float)
    low = df["low"].to_numpy(float)
    unit = V.unit_series(df["atr"].to_numpy(float))
    return FWG.five_wave_points(high, low, unit, p0, end=end)


def _audit(case, row_ls_wave, row_blocks=(), H=None, w3=None):
    return {
        "evaluated": True,
        "wave_case": case,
        "row_ls_wave": row_ls_wave,
        "waves": {"w3": w3},
        "indices": {"H": H},
        "passes": True,
    }


# ------------------------------------------------------------------ 1/2 BLESS
def test_bless_program_set_not_vetoed_for_first_wave_ls_but_blocked_by_angle_and_span():
    df, cap, out = _bless_row()
    assert len(cap) == 1
    r = cap[0]
    assert (r["L"], r["H"], r["R"], r["lt"], r["rt"], r["break_i"]) == (723, 761, 789, 732, 775, 795)
    assert to_shanghai(df["dt"].iloc[723]) == "2026-12-04 00:30"
    assert to_shanghai(df["dt"].iloc[761]) == "2026-12-04 10:00"
    assert to_shanghai(df["dt"].iloc[789]) == "2026-12-04 17:00"
    assert r["neck_standard_angle_deg"] == 8.0
    assert r["v6_spans"] == {"ls": 15, "head": 43, "rs": 20}
    a = r[FWG.AUDIT_KEY]
    # 2026-12-04 约 20:50 浪点口径（回调取窗口内最深合格 swing low、创新高须重判）：
    # p0 717 → 第一浪 723（00:30）→ 第三浪 744（05:45）→ 第三浪回调最深低点 757（09:00）
    # → 第五浪 761（10:00）> 第三浪 744 → 情形甲。
    w = a["waves"]
    assert (w["p0"], w["w1"], w["w3"], w["w3_pullback_low"], w["w5"]) == (717, 723, 744, 757, 761)
    assert a["wave_case"] == FWG.CASE_JIA
    assert a["row_ls_wave"] == "第一浪"
    # 程序套自身的硬门：夹角 +8.0° 与头跨度 43 > 2×20，独立成立
    assert a["row_blocks"] == ["夹角超出 [-6.0°, +6.0°]", "头跨度超过左右较大者的 2 倍"]
    # 情形甲第三浪左肩套（左肩 744 / 头 761 / 右肩 789）也不合格，不改写本行
    j = a["jia_structure"]
    assert (j["L"], j["H"], j["R"]) == (744, 761, 789)
    assert j["passes"] is False
    assert a.get("rewrite_to_jia") is False
    assert FWG.ORIGINAL_KEY not in r
    assert NSP.may_enter_neck_break_notify_review(r) is False
    assert out == []
    # runner 复核用的是序列化后的 signals.json（去掉 L/H/R/lt/rt）
    ser = {k: v for k, v in r.items() if k not in ("L", "H", "R", "lt", "rt", "y1", "y2") and not k.startswith("_")}
    ser = json.loads(json.dumps(ser, default=str))
    assert NSP.may_enter_neck_break_notify_review(ser) is False
    assert SR.notify_eligible(ser, SR.ACTIONABLE) is False


def test_bless_green_compact_jia_set_not_notifiable_head_not_high_and_steep_down_angle():
    df = _load(BLESS_15M)
    high = df["high"].to_numpy(float)
    low = df["low"].to_numpy(float)
    L, H, R = 744, 761, 789  # 第三浪 05:45 / 头部 10:00 / 五浪之后反弹 17:00
    assert to_shanghai(df["dt"].iloc[L]) == "2026-12-04 05:45"
    assert round(float(high[L]), 6) == 0.013575
    assert round(float(high[H]), 6) == 0.013709
    # 头不够高：现有几何 head − max(LS, RS) ≥ 0.2×形态高度 不合格
    assert S6.geo_head(high, low, L, H, R) is None
    lt = L + int(np.argmin(low[L:H + 1]))
    rt = H + int(np.argmin(low[H:R + 1]))
    assert (lt, rt) == (757, 775)
    hgt = float(high[H] - S6.neck_at(lt, low[lt], rt, low[rt], H))
    assert float(high[H] - max(high[L], high[R])) < 0.2 * hgt
    assert round(float(high[H] - high[L]), 6) == 0.000134
    # 夹角过陡下倾：左谷 09:00 或 07:00，标准夹角约 -11.3° / -11.7° < -6.0°
    ang_757 = NSP.rounded_standard_neck_angle_deg(757, low[757], 775, low[775], high[H])
    ang_749 = NSP.rounded_standard_neck_angle_deg(749, low[749], 775, low[775], high[H])
    assert ang_757 == -11.3
    assert ang_749 == -11.7
    assert NSP.standard_angle_in_priority_band(ang_757) is False
    assert NSP.standard_angle_in_priority_band(ang_749) is False


def test_bless_green_mark_on_forming_1945_2000_rebound_is_not_right_shoulder():
    # 夹具最后一根已收盘 15m 为 19:15；19:45–20:00 反弹不在已收盘数据内，不能成为端点。
    df = _load(BLESS_15M)
    assert to_shanghai(df["dt"].iloc[-1]) == "2026-12-04 19:15"
    _, cap, _ = _bless_row()
    a = cap[0][FWG.AUDIT_KEY]
    for key in ("w1", "w3", "w5", "w5_completion_low"):
        idx = a["waves"].get(key)
        assert idx is None or idx <= len(df) - 1


# ------------------------------------------------------------------ 3 boundaries
def test_angle_upper_bound_plus_6_0_inclusive_and_plus_6_1_outside():
    assert NSP.NECK_STANDARD_ANGLE_BAND == (-6.0, 6.0)
    assert NSP.NECK_STANDARD_ANGLE_P == 8 and NSP.NECK_STANDARD_ANGLE_Q == 0.20 and NSP.NECK_STANDARD_ANGLE_A == 2.60
    assert NSP.S2_NOTIFY_GATE_ENABLED is False
    assert NSP.may_enter_neck_break_notify_review(_row(neck_standard_angle_deg=6.0)) is True
    assert NSP.may_enter_neck_break_notify_review(_row(neck_standard_angle_deg=-6.0)) is True
    assert NSP.may_enter_neck_break_notify_review(_row(neck_standard_angle_deg=6.1)) is False
    # 四舍五入到 0.1°
    assert NSP.may_enter_neck_break_notify_review(_row(neck_standard_angle_deg=6.04)) is True
    assert NSP.may_enter_neck_break_notify_review(_row(neck_standard_angle_deg=6.05)) is False


@pytest.mark.parametrize("spans,ok", [
    ({"ls": 10, "head": 20, "rs": 8}, True),     # 等于 2 倍
    ({"ls": 8, "head": 20, "rs": 10}, True),
    ({"ls": 10, "head": 21, "rs": 8}, False),    # 超过 2 倍
    ({"ls": 15, "head": 43, "rs": 20}, False),   # BLESS 43/20 = 2.15
    ({"ls": 35, "head": 48, "rs": 17}, True),    # PIPPIN 大浪
])
def test_head_span_gate_two_times_inclusive(spans, ok):
    assert FWG.head_span_gate(spans)["passes"] is ok
    assert NSP.may_enter_neck_break_notify_review(_row(neck_standard_angle_deg=1.0, v6_spans=spans)) is ok


def test_missing_spans_or_angle_do_not_invent_a_veto():
    assert NSP.may_enter_neck_break_notify_review(_row()) is True
    assert NSP.may_enter_neck_break_notify_review(_row(v6_spans=None)) is True
    assert NSP.may_enter_neck_break_notify_review(_row(v6_spans={"ls": 1})) is True


# ------------------------------------------------------------------ 4 five-wave cases
def test_synthetic_case_yi_completed_wave5_below_wave3():
    w = _waves(_synth(YI_PATH))
    assert w["case"] == FWG.CASE_YI
    assert (w["w1"], w["w3"], w["w5"]) == (41, 76, 106)
    assert w["w5_completed"] is True


def test_synthetic_case_jia_completed_wave5_above_wave3():
    w = _waves(_synth(JIA_PATH))
    assert w["case"] == FWG.CASE_JIA
    assert (w["w1"], w["w3"], w["w5"]) == (41, 76, 106)


def test_case_yi_does_not_wait_for_post_wave5_pullback_once_high_confirmed():
    """三栋 t443u：已确认五浪高点且未超三浪 → 情形乙，不再等浪高后的确认回调低点。"""
    df = _synth(YI_PATH)
    # end=107：第三浪回调已确认，但第五浪高点 106 右侧确认不足 → 五浪高点尚未形成
    early = _waves(df, end=107)
    assert early["w5"] is None
    assert early["case"] == FWG.CASE_INCOMPLETE
    # end=108：五浪高点 106 已确认且未超三浪 → 情形乙（即使完成回调尚未确认）
    mid = _waves(df, end=108)
    assert mid["w5"] == 106
    assert mid["w5_completed"] is False
    assert mid["case"] == FWG.CASE_YI
    # end=123：完成回调低点 120 右侧确认齐 → 仍是情形乙，且 w5_completed
    done = _waves(df, end=123)
    assert done["case"] == FWG.CASE_YI
    assert done["w5_completed"] is True


def _case_row(df, p0, L, H, R, t, spans, theta=0.0):
    row = _row(status="可入场", L=L, H=H, R=R, break_i=t, v6_ls_start=p0,
               v6_spans=spans, neck_standard_angle_deg=theta)
    FWG.attach(row, df)
    return row


def test_case_yi_allows_first_wave_ls_when_other_hard_gates_pass():
    df = _synth(YI_PATH)
    row = _case_row(df, 20, L=41, H=76, R=106, t=120, spans={"ls": 10, "head": 15, "rs": 10}, theta=1.0)
    a = row[FWG.AUDIT_KEY]
    assert a["wave_case"] == FWG.CASE_YI
    assert a["row_ls_wave"] == "第一浪"
    assert a["blocks"] == []
    assert NSP.may_enter_neck_break_notify_review(row) is True


def test_case_yi_first_wave_ls_still_blocked_by_angle_or_span():
    df = _synth(YI_PATH)
    bad_angle = _case_row(df, 20, L=41, H=76, R=106, t=120, spans={"ls": 10, "head": 15, "rs": 10}, theta=8.0)
    assert bad_angle[FWG.AUDIT_KEY]["wave_case"] == FWG.CASE_YI
    assert bad_angle[FWG.AUDIT_KEY]["wave_blocks"] == []
    assert NSP.may_enter_neck_break_notify_review(bad_angle) is False
    bad_span = _case_row(df, 20, L=41, H=76, R=106, t=120, spans={"ls": 10, "head": 25, "rs": 10}, theta=1.0)
    assert bad_span[FWG.AUDIT_KEY]["wave_blocks"] == []
    assert NSP.may_enter_neck_break_notify_review(bad_span) is False


def test_case_jia_first_wave_ls_is_not_the_notify_left_shoulder():
    df = _synth(JIA_PATH)
    row = _case_row(df, 20, L=41, H=106, R=120, t=126, spans={"ls": 10, "head": 15, "rs": 10}, theta=1.0)
    a = row[FWG.AUDIT_KEY]
    assert a["wave_case"] == FWG.CASE_JIA
    assert a["row_ls_wave"] == "第一浪"
    assert a["jia_structure"] is not None
    assert a["jia_structure"]["L"] == 76  # 第三浪高点
    # 合成第三浪左肩套不合格（重画颈线未被收盘跌破等），不通知，也不改用另一种浪型
    assert a["jia_structure"]["passes"] is False
    assert a["notify_structure"] is None
    assert NSP.may_enter_neck_break_notify_review(row) is False


def test_case_jia_third_wave_ls_row_is_not_blocked_by_wave_rule():
    df = _synth(JIA_PATH)
    row = _case_row(df, 20, L=76, H=106, R=120, t=126, spans={"ls": 10, "head": 15, "rs": 10}, theta=1.0)
    a = row[FWG.AUDIT_KEY]
    assert a["wave_case"] == FWG.CASE_JIA
    assert a["row_ls_wave"] == "第三浪"
    assert a["wave_blocks"] == []
    assert NSP.may_enter_neck_break_notify_review(row) is True


def test_incomplete_wave5_does_not_prematurely_notify_case_yi():
    """第五浪高点尚未形成时，仍不得提前按情形乙把第一浪左肩/第三浪头部放行通知。"""
    df = _synth(YI_PATH).iloc[:108].reset_index(drop=True)  # end 索引 107：无已确认 w5
    # R 暂用尚未确认为五浪高点的棒；门禁按浪点 case=未完成挡住
    row = _case_row(df, 20, L=41, H=76, R=100, t=105, spans={"ls": 10, "head": 15, "rs": 10}, theta=1.0)
    a = row[FWG.AUDIT_KEY]
    assert a["waves"]["w5"] is None
    assert a["wave_case"] == FWG.CASE_INCOMPLETE
    assert a["row_ls_wave"] == "第一浪"
    assert any("五浪未完成" in b for b in a["wave_blocks"])
    assert NSP.may_enter_neck_break_notify_review(row) is False


def test_case_yi_with_uncompleted_pullback_still_allows_notify_when_hard_gates_pass():
    """已确认五浪高点（未超三浪）但完成回调未确认：情形乙，夹角/跨度过门则放行。"""
    df = _synth(YI_PATH).iloc[:109].reset_index(drop=True)  # end=108：w5 已确认，未完成回调
    row = _case_row(df, 20, L=41, H=76, R=106, t=107, spans={"ls": 10, "head": 15, "rs": 10}, theta=1.0)
    a = row[FWG.AUDIT_KEY]
    assert a["wave_case"] == FWG.CASE_YI
    assert a["waves"]["w5"] == 106
    assert a["waves"]["w5_completed"] is False
    assert a["row_ls_wave"] == "第一浪"
    assert a["wave_blocks"] == []
    assert NSP.may_enter_neck_break_notify_review(row) is True


def test_forming_candle_cannot_define_wave_endpoints():
    df = _synth(YI_PATH)
    closed_end = 107  # 第五浪高点尚未右侧确认
    before = _waves(df, end=closed_end)
    forming = df.iloc[[-1]].copy()
    forming["high"] = 130.0
    forming["low"] = 80.0
    forming["dt"] = forming["dt"] + pd.Timedelta(minutes=15)
    extended = pd.concat([df, forming], ignore_index=True)
    # 只看到已收盘部分时，结论与追加的形成中棒无关
    after = _waves(extended, end=closed_end)
    assert before == after
    assert after["w5"] is None
    assert after["case"] == FWG.CASE_INCOMPLETE


def test_wave_audit_survives_serialization_for_runner_recheck():
    df = _synth(JIA_PATH)
    row = _case_row(df, 20, L=41, H=106, R=120, t=126, spans={"ls": 10, "head": 15, "rs": 10}, theta=1.0)
    ser = {k: v for k, v in row.items() if k not in ("L", "H", "R", "lt", "rt", "y1", "y2") and not k.startswith("_")}
    ser = json.loads(json.dumps(ser, default=str))
    assert NSP.may_enter_neck_break_notify_review(ser) is False


# ------------------------------------------------------------------ 2026-12-04 约 20:50 补版
DEEPEST_PATH = [(0, 95), (20, 90), (40, 100), (50, 95), (56, 97), (66, 93), (80, 106),
                (95, 99), (110, 104), (125, 96), (133, 99)]
REJUDGE_PATH = [(0, 95), (20, 90), (40, 100), (55, 94), (75, 108), (90, 99), (105, 104),
                (120, 100), (135, 111), (150, 102), (158, 105)]
JIA_OK_PATH = [(0, 95), (20, 90), (40, 100), (55, 94), (75, 105), (90, 99), (110, 111),
               (125, 99.2), (140, 106), (152, 95)]


def _first_qualified_swing_low(df, p, end=None):
    """对照用：窗口内第一个合格 swing low（上一版口径）。"""
    high = df["high"].to_numpy(float)
    low = df["low"].to_numpy(float)
    unit = V.unit_series(df["atr"].to_numpy(float))
    sl = FWG._swing_lows(low)
    end = len(df) - 1 if end is None else end
    stop = end
    for j in range(p + 1, end + 1):
        if high[j] > high[p]:
            stop = j - 1
            break
    for q in range(p + 1, stop + 1):
        if sl[q] and q + V.SW_RIGHT <= end and high[p] - low[q] >= 1.5 * unit[p]:
            return q
    return None


def test_pullback_low_is_deepest_qualified_swing_low_not_first():
    df = _synth(DEEPEST_PATH)
    w = _waves(df, 20)
    first = _first_qualified_swing_low(df, w["w1"])
    assert first == 51
    assert w["w1_pullback_low"] == 67  # 更深的第二个合格 swing low
    low = df["low"].to_numpy(float)
    assert low[67] < low[51]


def test_completed_wave5_then_new_high_above_wave3_is_rejudged_to_jia():
    df = _synth(REJUDGE_PATH)
    early = _waves(df, 20, end=130)
    assert early["case"] == FWG.CASE_YI
    assert early["w5"] == 106 and early["w5_completed"] is True
    late = _waves(df, 20)
    assert late["rejudged"] is True
    assert [h["w5"] for h in late["w5_history"]] == [106, 136]
    assert late["w5"] == 136
    assert late["case"] == FWG.CASE_JIA
    # 新五浪尚未完成时，不锁回旧的情形乙
    mid = _waves(df, 20, end=145)
    assert mid["rejudged"] is True
    assert mid["case"] == FWG.CASE_INCOMPLETE


def _jia_ok_row(status="已破位·等回踩", cut=150):
    df = _synth(JIA_OK_PATH).iloc[: cut + 1].reset_index(drop=True)
    high = df["high"].to_numpy(float)
    low = df["low"].to_numpy(float)
    row = _row(symbol="SYNJIA", status=status, L=41, H=111, R=141, break_i=149, v6_ls_start=20)
    lt = 41 + int(np.argmin(low[41:112]))
    rt = 111 + int(np.argmin(low[111:142]))
    row.update(lt=lt, rt=rt, y1=float(low[lt]), y2=float(low[rt]))
    row["v6_spans"] = S6.prop_score(high, low, 41, 111, 141, 149).get("v6_spans")
    NSP.attach_scoreboard(row, df)
    return df, row


def test_case_jia_qualified_third_wave_set_rewrites_notify_row_and_enters_review():
    df, row = _jia_ok_row()
    a = row[FWG.AUDIT_KEY]
    assert a["wave_case"] == FWG.CASE_JIA
    assert a["row_ls_wave"] == "第一浪"
    assert a["jia_structure"]["passes"] is True
    assert a["jia_rewrite"]["applied"] is True
    orig = row[FWG.ORIGINAL_KEY]
    assert orig["L"] == 41  # 原第一浪左肩
    # 通知行改写为第三浪套：左肩 76（第三浪）、头 111（第五浪）、右肩 141
    assert (row["L"], row["H"], row["R"]) == (76, 111, 141)
    assert (row["lt"], row["rt"]) == (90, 125)
    low = df["low"].to_numpy(float)
    assert row["y1"] == float(low[90]) and row["y2"] == float(low[125])
    # 重画颈线与由这套肩点算出的官方入场/止损/止盈
    lv = a["jia_rewrite"]["levels"]
    assert row["neck"] == pytest.approx(lv["neck"])
    assert row["break_level"] == pytest.approx(lv["break_level"])
    assert row["stop"] == pytest.approx(lv["stop"])
    assert row["target_1h"] == pytest.approx(lv["target_1h"])
    assert row["target_15h"] == pytest.approx(lv["target_15h"])
    assert row["official_entry"] == pytest.approx(row["break_level"])  # 等回踩：限价 = 重画颈线破位价
    assert row["neck_standard_angle_deg"] == 0.4
    assert row["v6_spans"] == {"ls": 34, "head": 35, "rs": 24}
    assert NSP.may_enter_neck_break_notify_review(row) is True
    # 再次附加审计不来回改写（保留原上涨段 p0）
    NSP.attach_scoreboard(row, df)
    assert row["L"] == 76
    assert row[FWG.AUDIT_KEY]["wave_case"] == FWG.CASE_JIA
    assert NSP.may_enter_neck_break_notify_review(row) is True


def test_case_jia_unqualified_third_wave_set_does_not_fall_back_to_first_wave_ls():
    df = _synth(JIA_PATH)
    row = _case_row(df, 20, L=41, H=106, R=120, t=126, spans={"ls": 10, "head": 15, "rs": 10}, theta=1.0)
    a = row[FWG.AUDIT_KEY]
    assert a["wave_case"] == FWG.CASE_JIA
    assert a["jia_structure"]["passes"] is False
    assert a.get("rewrite_to_jia") is False
    assert row["L"] == 41  # 未改写
    assert FWG.ORIGINAL_KEY not in row
    assert NSP.may_enter_neck_break_notify_review(row) is False


def _capture_live(fn):
    cap = []
    orig = NSP.may_enter_neck_break_notify_review

    def spy(r, band=None):
        cap.append(r)
        return orig(r, band)

    NSP.may_enter_neck_break_notify_review = spy
    try:
        out = fn()
    finally:
        NSP.may_enter_neck_break_notify_review = orig
    return cap, out



def test_okx_aave_1h_case_yi_not_blocked_as_incomplete_wave5():
    """验收（三栋 t443u）：欧易 AAVE-USDT-SWAP 1H，12-04 23:00 破颈不得再因「五浪未完成」挡住。

    端点：左肩 00:00 高 93.11、头 06:00 高 94.58、右肩 14:00 高 90.58；
    23:00 收盘 86.86 跌破当时颈线约 87.77。夹角/头跨度/RR 已过门。
    """
    path = FIX / "okx_AAVE-USDT-SWAP_1h_through_20261204_2300.csv"
    df = _load(path)
    assert to_shanghai(df["dt"].iloc[-1]) == "2026-12-04 23:00"
    assert round(float(df["close"].iloc[-1]), 2) == 86.86
    evs = [e for e in __import__("scan_htf", fromlist=["detect"]).detect(df) if e.get("kind") == "entry"]
    assert len(evs) == 1
    e = evs[0]
    assert (to_shanghai(df["dt"].iloc[e["L"]]),
            to_shanghai(df["dt"].iloc[e["H"]]),
            to_shanghai(df["dt"].iloc[e["R"]])) == (
        "2026-12-04 00:00", "2026-12-04 06:00", "2026-12-04 14:00")
    assert round(float(df["high"].iloc[e["L"]]), 2) == 93.11
    assert round(float(df["high"].iloc[e["H"]]), 2) == 94.58
    assert round(float(df["high"].iloc[e["R"]]), 2) == 90.58
    cap = []
    orig = NSP.may_enter_neck_break_notify_review

    def spy(r, band=None):
        cap.append(r)
        return True

    NSP.may_enter_neck_break_notify_review = spy
    try:
        rows = __import__("scan_htf", fromlist=["live_rows"]).live_rows(
            "AAVE-USDT-SWAP", "1h", df, None, nested=False, events=evs)
    finally:
        NSP.may_enter_neck_break_notify_review = orig
    assert len(cap) == 1
    r = cap[0]
    assert r["neck_standard_angle_deg"] == -2.7
    assert r["v6_spans"] == {"ls": 6, "head": 11, "rs": 10}
    assert round(float(r["break_level"]), 2) == 87.77
    assert round(float(r["stop"]), 2) == 91.42
    assert round(float(r["target_1h"]), 2) == 81.64
    a = r[FWG.AUDIT_KEY]
    assert a["wave_case"] == FWG.CASE_YI
    assert a["row_ls_wave"] == "第一浪"
    assert a["waves"]["w5"] is not None
    assert a["waves"]["w5_completed"] is False  # 浪高后回调未按旧口径「完成」，但不得挡
    assert not any("五浪未完成" in b for b in a["blocks"])
    assert a["passes"] is True
    assert orig(r) is True
    assert rows  # spy 放行后应有行；生产切载后由 may_enter 真值决定

def test_irys_expected_not_notified_by_head_span_gate():
    """回归预期变化（2026-12-04 约 20:50 接受）：IRYS 15m 因头跨度硬门不再通知。"""
    import test_break_vol_lam as TB
    d15, d1 = TB.load_irys()
    formal = TB.slice_closed(d15, "2026-11-27 18:30")
    d1s = TB.slice_htf(d1, formal)
    evs = TB.head_events(formal, d1s)
    assert len(evs) == 1  # 识别仍有事件
    now = formal["dt"].iloc[-1] + pd.Timedelta(minutes=15)
    cap, out = _capture_live(lambda: SC.live_v6("IRYSUSDT", formal, d1s, now, events=evs))
    assert out == []
    assert len(cap) == 1
    r = cap[0]
    assert r["v6_spans"] == {"ls": 13, "head": 29, "rs": 12}
    a = r[FWG.AUDIT_KEY]
    assert a["row_blocks"] == ["头跨度超过左右较大者的 2 倍"]
    assert NSP.may_enter_neck_break_notify_review(r) is False


def test_near_expected_not_notified_by_case_jia_with_unqualified_third_wave_set():
    """回归预期变化（2026-12-04 约 20:50 接受）：NEAR 15m 因情形甲且第三浪套不合格不再通知。"""
    import test_v6 as TV
    d15, d1 = TV.load("NEARUSDT")
    now = d15["dt"].iloc[-1] + pd.Timedelta(minutes=15)
    cap, out = _capture_live(lambda: SC.live_v6("NEARUSDT", d15, d1, now))
    assert out == []
    assert len(cap) == 1
    a = cap[0][FWG.AUDIT_KEY]
    assert a["wave_case"] == FWG.CASE_JIA
    assert a["row_ls_wave"] == "第一浪"
    assert a["row_blocks"] == []  # 本行夹角、跨度本身合格
    assert a["jia_structure"]["passes"] is False
    assert a.get("rewrite_to_jia") is False
    assert NSP.may_enter_neck_break_notify_review(cap[0]) is False
