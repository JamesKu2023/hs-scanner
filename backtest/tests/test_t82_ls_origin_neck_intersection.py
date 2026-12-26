"""T-82: 左肩起点统一为颈线向左首次相交 K 线 + 预备池 same_hr_ls_structures 索引对齐。

覆盖：
1. align_prep_row_to_df 同步对齐 same_hr_ls_structures（复现 301 -> 600 窗口错位）；
2. chart_spec 拒绝 / 重算超界 p0，ensure_chart_score100 不受错位 p0 污染；
3. 画图跨度与左肩量能统一使用 neck_left_intersection（做空 + 倒头肩做多镜像）；
4. 无交点兜底（p0=None，标注「左肩起点未与颈线相交」）与未破颈右端标「未破颈」。
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

BT = Path(__file__).resolve().parents[1]
if str(BT) not in sys.path:
    sys.path.insert(0, str(BT))

import symmetry_select_and_score100 as S100
import volume_advance_observe as VAO
import volume_score_annotate as VSA
import chart_payload_spec as CPS
import first_break_prep as FBP

T0 = 1797400000000
H1 = 3_600_000


def _short_df(n=600, L=563, lt=567, rt=589, H=582, R=594, cross=553, no_cross=False, brk=None):
    """Head-and-shoulders top. Flat-ish neck around 0.72. Left of L the lows stay above
    the neck until bar `cross`, whose low touches it. Legacy up-wave start sits near L-1."""
    lt_y, rt_y = 0.7192, 0.7250
    idx = np.arange(n)
    neck = lt_y + (rt_y - lt_y) * (idx - lt) / (rt - lt)
    high = neck + 0.012
    low = neck + 0.004
    close = neck + 0.008
    # rally into LS: lows above neck between cross+1 and L
    # touch bar
    if not no_cross:
        low[cross] = neck[cross] - 0.001
    else:
        low[:] = np.where(idx < L, neck + 0.004, low)
    # left shoulder peak
    high[L] = 0.7419
    # local micro low just before L (legacy p0 candidate)
    low[L - 1] = neck[L - 1] + 0.003
    high[lt] = lt_y
    low[lt] = lt_y - 0.004
    high[H] = 0.7560
    high[rt] = rt_y
    low[rt] = rt_y - 0.004
    high[R] = 0.7500
    if brk is not None:
        close[brk:] = neck[brk:] - 0.003
        low[brk:] = neck[brk:] - 0.005
    op = close.copy()
    return pd.DataFrame({
        "open_time": [T0 + i * H1 for i in range(n)],
        "dt": pd.to_datetime([T0 + i * H1 for i in range(n)], unit="ms", utc=True),
        "open": op, "high": high, "low": low, "close": close,
        "volume": np.full(n, 1000.0),
    })


def _row(df, **kw):
    base = dict(L=563, H=582, R=594, lt=567, rt=589, y1=0.7192, y2=0.7250, side="short",
                exchange="okx", symbol="GRAM-USDT-SWAP", timeframe="1h")
    base.update(kw)
    return base


def _bj(df, i):
    return (pd.Timestamp(int(df["open_time"].iloc[i]), unit="ms", tz="UTC")
            .tz_convert("Asia/Shanghai").strftime("%Y-%m-%d %H:%M"))


# ------------------------------------------------------------------ 3. unified neck origin
def test_short_chart_span_and_ls_volume_use_neck_left_intersection():
    df = _short_df(brk=598)
    row = _row(df, p0=262)  # stale / misaligned stored p0 (GRAM 305 bug)
    neck_i, _ = S100.neck_left_intersection(df.high.values, df.low.values, 563, 567, 0.7192, 589, 0.7250, side="short")
    assert neck_i == 553
    adv = VSA.preferred_adv(VSA.volumes_for_row(df, row))
    assert adv["p0"] == neck_i
    assert adv["time_span"]["span_left"] == 567 - 553 == 14
    assert adv["ls"]["start"] == 553 and adv["ls"]["end"] == 563
    assert adv["vl"] == float(df.volume.values[553:564].sum())


def test_long_ihs_mirror_uses_neck_left_intersection():
    df = _short_df(brk=598)
    # mirror prices around 1.5 -> inverse H&S long
    m = df.copy()
    for c in ("open", "close"):
        m[c] = 1.5 - df[c]
    m["high"] = 1.5 - df["low"]
    m["low"] = 1.5 - df["high"]
    row = _row(m, side="long", pattern="ihs", y1=1.5 - 0.7192, y2=1.5 - 0.7250, p0=262)
    neck_i, _ = S100.neck_left_intersection(m.high.values, m.low.values, 563, 567, 1.5 - 0.7192, 589, 1.5 - 0.7250, side="long")
    assert neck_i == 553
    adv = VSA.preferred_adv(VSA.volumes_for_row(m, row))
    assert adv["p0"] == 553
    assert adv["time_span"]["span_left"] == 14
    assert adv["ls"]["start"] == 553


def test_stale_p0_inside_bounds_is_still_replaced_by_neck_origin():
    df = _short_df(brk=598)
    row = _row(df, p0=560)  # valid bounds but legacy up-wave start
    adv = VSA.preferred_adv(VSA.volumes_for_row(df, row))
    assert adv["p0"] == 553


# ------------------------------------------------------------------ 4. fallbacks
def test_no_intersection_leaves_p0_none_and_labels_note():
    df = _short_df(no_cross=True, brk=598)
    row = _row(df, p0=262)
    neck_i, meta = S100.neck_left_intersection(df.high.values, df.low.values, 563, 567, 0.7192, 589, 0.7250, side="short")
    assert neck_i is None and meta["neck_left_no_intersect"]
    adv = VSA.preferred_adv(VSA.volumes_for_row(df, row))
    assert adv["p0"] is None
    assert adv["ls"]["missing"]
    span = adv["time_span"]
    assert span["span_left"] is None
    assert "左肩起点未与颈线相交" in span["label"]
    assert span["p0"] != 0


def test_unbroken_right_end_labelled_unbroken():
    df = _short_df(brk=None)
    row = _row(df)
    adv = VSA.preferred_adv(VSA.volumes_for_row(df, row))
    assert adv["break_i"] is None
    span = adv["time_span"]
    assert span["ratio"] == "14:22:未破颈"
    assert "未破颈" in span["label"]
    assert span["right_unbroken"] is True


def test_broken_right_end_keeps_first_close_break():
    df = _short_df(brk=598)
    adv = VSA.preferred_adv(VSA.volumes_for_row(df, _row(df)))
    assert adv["break_i"] == 598
    assert adv["time_span"]["ratio"] == "14:22:9"


# ------------------------------------------------------------------ 2. chart_spec p0 validation
def _spec_with_p0(df, p0, break_i=None):
    row = _row(df)
    if p0 is not None:
        row["p0"] = p0
    if break_i is not None:
        row["break_i"] = break_i
    return CPS.build_compact_spec(df, row, "1h", side="short")


def test_build_compact_spec_does_not_write_misaligned_p0_or_break():
    df = _short_df(brk=598)
    spec = _spec_with_p0(df, 262, break_i=332)
    # 错位 p0 不写入；chart_spec 只写颈线向左首次相交起点 553。
    assert spec["idx_ms"].get("p0") == int(df.open_time.iloc[553])
    assert "break_i" not in spec["idx_ms"]
    spec_wave = _row(df)
    spec_wave["notify_structure_gate"] = {"waves": {"p0": 500}}
    built = CPS.build_compact_spec(df, spec_wave, "1h", side="short")
    assert built["idx_ms"].get("p0") == int(df.open_time.iloc[553])
    spec_ok = _spec_with_p0(df, 553, break_i=598)
    assert spec_ok["idx_ms"]["p0"] == int(df.open_time.iloc[553])
    assert spec_ok["idx_ms"]["break_i"] == int(df.open_time.iloc[598])


def test_resolve_indices_rejects_out_of_bounds_p0_and_early_break():
    df = _short_df(brk=598)
    spec = _spec_with_p0(df, 553, break_i=598)
    spec["idx_ms"]["p0"] = int(df.open_time.iloc[262])
    spec["idx_ms"]["break_i"] = int(df.open_time.iloc[332])
    row = CPS.resolve_indices(spec, df)
    assert row.get("p0") is None
    assert row.get("chart_spec_p0_rejected") is True
    assert row.get("break_i") is None
    adv = VSA.preferred_adv(VSA.volumes_for_row(df, row))
    assert adv["p0"] == 553
    assert adv["time_span"]["span_left"] == 14


def test_p0_bounds_rule():
    assert VAO.p0_in_bounds(553, 563, 567, 589)
    assert not VAO.p0_in_bounds(262, 563, 567, 589)
    assert not VAO.p0_in_bounds(563, 563, 567, 589)
    assert not VAO.p0_in_bounds(-1, 563, 567, 589)
    # cap = max(3*22, 120) = 120
    assert VAO.p0_in_bounds(563 - 120, 563, 567, 589)
    assert not VAO.p0_in_bounds(563 - 121, 563, 567, 589)


def test_ensure_chart_score100_not_polluted_by_misaligned_p0():
    df = _short_df(brk=598)
    clean = _row(df)
    bad = _row(df, p0=262, volume_advance={"p0": 262, "break_i": 332})
    CPS.ensure_chart_score100(clean, df, side="short")
    CPS.ensure_chart_score100(bad, df, side="short")
    assert clean.get("score100_pattern") is not None
    assert bad.get("score100_pattern") == clean.get("score100_pattern")
    assert bad.get("score100_volume") == clean.get("score100_volume")


# ------------------------------------------------------------------ 1. prep alignment
def test_align_prep_row_shifts_same_hr_ls_structures_301_to_600():
    df = _short_df(brk=598)
    shift = 600 - 301  # 299
    old = dict(L=563 - shift, H=582 - shift, R=594 - shift, lt=567 - shift, rt=589 - shift)
    row = _row(df, **old)
    row["L_time"], row["H_time"], row["R_time"] = _bj(df, 563), _bj(df, 582), _bj(df, 594)
    row["lt_time"], row["rt_time"] = _bj(df, 567), _bj(df, 589)
    st = dict(old, y1=0.7192, y2=0.7250, structure_id="s1", preferred_ref=True,
              L_time=_bj(df, 563), H_time=_bj(df, 582), R_time=_bj(df, 594),
              lt_time=_bj(df, 567), rt_time=_bj(df, 589),
              pattern_quality_observations=dict(old))
    st_no_time = dict(old, y1=0.7192, y2=0.7250, structure_id="s2")
    row["same_hr_ls_structures"] = [st, st_no_time]
    FBP.align_prep_row_to_df(row, df)
    assert (row["L"], row["H"], row["R"], row["lt"], row["rt"]) == (563, 582, 594, 567, 589)
    for s in row["same_hr_ls_structures"]:
        assert (s["L"], s["H"], s["R"], s["lt"], s["rt"]) == (563, 582, 594, 567, 589)
    obs = row["same_hr_ls_structures"][0]["pattern_quality_observations"]
    assert (obs["L"], obs["H"], obs["R"]) == (563, 582, 594)
    for adv in VSA.volumes_for_row(df, row):
        assert adv["L"] == 563
        assert adv["p0"] == 553
        assert adv["time_span"]["span_left"] == 14


def test_align_prep_row_via_chart_spec_also_aligns_structures():
    df = _short_df(brk=598)
    shift = 299
    old = dict(L=563 - shift, H=582 - shift, R=594 - shift, lt=567 - shift, rt=589 - shift)
    spec = CPS.build_compact_spec(df, _row(df), "1h", side="short")
    row = _row(df, **old)
    row["chart_spec"] = spec
    row["same_hr_ls_structures"] = [dict(old, y1=0.7192, y2=0.7250, preferred_ref=True,
                                         L_time=_bj(df, 563), H_time=_bj(df, 582), R_time=_bj(df, 594),
                                         lt_time=_bj(df, 567), rt_time=_bj(df, 589))]
    FBP.align_prep_row_to_df(row, df)
    assert row["L"] == 563
    s = row["same_hr_ls_structures"][0]
    assert (s["L"], s["H"], s["R"], s["lt"], s["rt"]) == (563, 582, 594, 567, 589)
    adv = VSA.preferred_adv(VSA.volumes_for_row(df, row))
    assert adv["p0"] == 553 and adv["time_span"]["span_left"] == 14
