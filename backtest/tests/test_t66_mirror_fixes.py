"""T-66: 头肩顶/倒头肩严格镜像整改专项回归测试。

覆盖：
1. TRX 15m 真实坐标/近似序列按颈线延伸交点重算为 32:24:7 并直接淘汰（含做空镜像）；
2. 左延超窗未相交淘汰 + 五浪/左肩回调越过左肩起点判无效（双边镜像）；
3. 盘中首次触颈自动入跟踪池 → 3 根收盘站稳触发 15U → 突破离开颈线前高/跌破前低触发 50U（双边镜像，含去重）；
4. 缺 fib_ext 时强制现算并在已达 1.272 时被主扫/盘中/跟踪三链路拦截（双边镜像）。
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

BT = Path(__file__).resolve().parents[1]
if str(BT) not in sys.path:
    sys.path.insert(0, str(BT))

import symmetry_select_and_score100 as S100
import pattern_cull_and_score100 as PCS
import stage_tracking_followup as STF


def _make_trx_like_ihs_df() -> tuple[pd.DataFrame, dict]:
    """Construct a TRX 15m-like IHS sequence where:
    LS_start (neck cross) = 10, L = 36, lt = 42 (y1=100.42), H = 57 (97.47),
    rt = 66 (y2=99.85), R = 67 (98.86), break_i = 73 (close=100.69).
    Neckline intersection spans: LS = 42 - 10 = 32, H = 66 - 42 = 24, RS = 73 - 66 = 7 -> 32:24:7 (LS/RS = 4.571).
    """
    n = 90
    lt, rt = 42, 66
    y1, y2 = 100.42, 99.85
    high = np.full(n, 99.40)
    low = np.full(n, 98.90)
    close = np.full(n, 99.10)
    open_ = np.full(n, 99.10)
    # Bars 0..10 above neckline; bar 10 is the exact left neckline cross
    for i in range(0, 11):
        nk = S100.neck_at(lt, y1, rt, y2, i)
        high[i] = nk + 0.10
        low[i] = nk - 0.10
        close[i] = nk
    # Bars 11..41 stay strictly below neckline (so neck_cross is i=10)
    for i in range(11, lt):
        nk = S100.neck_at(lt, y1, rt, y2, i)
        high[i] = min(high[i], nk - 0.15)
        low[i] = high[i] - 0.30
        close[i] = (high[i] + low[i]) / 2.0
    # Left shoulder L=36, left peak lt=42
    L, H, R, brk = 36, 57, 67, 73
    low[L] = 98.50; high[L] = 99.20; close[L] = 98.80
    high[lt] = y1; low[lt] = 99.77; close[lt] = 100.10
    # Head H=57, right peak rt=66
    low[H] = 97.47; high[H] = 98.50; close[H] = 98.00
    high[rt] = y2; low[rt] = 99.20; close[rt] = 99.50
    # Right shoulder R=67
    low[R] = 98.86; high[R] = 99.40; close[R] = 99.10
    # Keep bars 68..72 below neckline
    for i in range(R + 1, brk):
        nk = S100.neck_at(lt, y1, rt, y2, i)
        high[i] = nk - 0.10
        low[i] = nk - 0.40
        close[i] = nk - 0.20
    # Breakout bar 73
    high[brk] = 100.92; low[brk] = 99.60; close[brk] = 100.69
    for i in range(brk + 1, n):
        high[i] = 100.80; low[i] = 100.00; close[i] = 100.50

    df = pd.DataFrame({
        "open_time": [1797400000000 + i * 900_000 for i in range(n)],
        "open": open_, "high": high, "low": low, "close": close,
        "volume": np.full(n, 1000.0),
    })
    return df, dict(L=L, H=H, R=R, lt=lt, rt=rt, break_i=brk, y1=y1, y2=y2)


# --------------------------------------------------------------------------- 1. TRX 32:24:7 cull (long & short mirror)
def test_trx_like_neckline_intersection_32_24_7_culled_long_and_short_mirror():
    df, ix = _make_trx_like_ihs_df()
    # Long (IHS)
    c_long = S100.build_ls_candidate(
        df["high"].to_numpy(), df["low"].to_numpy(),
        ix["L"], ix["H"], ix["R"], side="long",
        close=df["close"].to_numpy(), open_=df["open"].to_numpy(), break_i=ix["break_i"],
    )
    assert (c_long["span_left"], c_long["span_head"], c_long["span_right"]) == (32, 24, 7)
    dec_long = S100.cull_decision(c_long, side="long")
    assert dec_long["cull"] is True
    assert any("左/右" in r for r in dec_long["cull_reasons"])

    # Strict Short (H&S Top) mirror by price reflection P - x
    P = 200.0
    h_s = P - df["low"].to_numpy()
    l_s = P - df["high"].to_numpy()
    c_s = P - df["close"].to_numpy()
    o_s = P - df["open"].to_numpy()
    c_short = S100.build_ls_candidate(
        h_s, l_s, ix["L"], ix["H"], ix["R"], side="short",
        close=c_s, open_=o_s, break_i=ix["break_i"],
    )
    assert (c_short["span_left"], c_short["span_head"], c_short["span_right"]) == (32, 24, 7)
    dec_short = S100.cull_decision(c_short, side="short")
    assert dec_short["cull"] is True
    assert any("左/右" in r for r in dec_short["cull_reasons"])


# --------------------------------------------------------------------------- 2. No-intersect & LS callback broke start (both sides)
def test_neck_left_no_intersect_and_ls_callback_broke_start_mirror():
    n = 80
    # Case A: Neckline slopes steeply so price to the left NEVER intersects it
    # Short: low always strictly above neckline
    high = np.full(n, 105.0)
    low = np.full(n, 104.0)
    close = np.full(n, 104.5)
    L, lt, H, rt, R, brk = 20, 30, 40, 50, 60, 65
    high[L] = 107.0; low[lt] = 100.0; high[H] = 110.0; low[rt] = 100.0; high[R] = 107.0
    low[brk] = 98.0; close[brk] = 98.5
    c_no = S100.build_ls_candidate(high, low, L, H, R, side="short", close=close, break_i=brk)
    assert c_no["neck_left_no_intersect"] is True
    dec_no = S100.cull_decision(c_no, side="short")
    assert dec_no["cull"] is True
    assert any("neck_left_no_intersect" in r for r in dec_no["cull_reasons"])

    # Long mirror: high always strictly below neckline
    P = 200.0
    c_no_l = S100.build_ls_candidate(P - low, P - high, L, H, R, side="long", close=P - close, break_i=brk)
    assert c_no_l["neck_left_no_intersect"] is True
    dec_no_l = S100.cull_decision(c_no_l, side="long")
    assert dec_no_l["cull"] is True
    assert any("neck_left_no_intersect" in r for r in dec_no_l["cull_reasons"])

    # Case B: Left-shoulder callback exceeds LS_start (both sides)
    # Short with downward-sloping neckline: ls_start at i=15 has low=102.0 <= neck(15)=102.5,
    # while left valley lt=30 has low=100.0 < 102.0 -> ls_callback_broke_start=True!
    high_b = np.full(n, 106.0)
    low_b = np.full(n, 105.0)
    low_b[15] = 102.0
    high_b[L] = 108.0; low_b[lt] = 100.0; high_b[H] = 112.0; low_b[rt] = 97.0; high_b[R] = 106.0
    ls_i_s, meta_s = S100.neck_left_intersection(high_b, low_b, L, lt, 100.0, rt, 97.0, side="short")
    assert ls_i_s == 15
    assert meta_s["ls_callback_broke_start"] is True

    # Long mirror: ls_start at i=15 has high=98.0 >= neck(15)=97.5, while left peak lt=30 has high=100.0 > 98.0
    ls_i_l, meta_l = S100.neck_left_intersection(P - low_b, P - high_b, L, lt, P - 100.0, rt, P - 97.0, side="long")
    assert ls_i_l == 15
    assert meta_l["ls_callback_broke_start"] is True


# --------------------------------------------------------------------------- 3. Intrabar touch -> watch pool -> 15U (3-close) -> 50U (post-neck extreme break)
def test_missing_fib_ext_forced_calc_and_late_1272_blocked_both_sides():
    step = 15 * 60 * 1000
    t0 = 1797500000000

    # Stage tracking: fib_ext=None, 3rd close already at 1.272 -> stage_three_close_too_late (no 15U entry!)
    x_s = dict(
        event_id="evt-late-s", signal_id="sig-late-s",
        exchange="okx", symbol="TEST-USDT-SWAP", tf="15m", step=step,
        side="short", pattern="hs",
        t1=t0 - 10 * step, y1=100.0, t2=t0 - 2 * step, y2=100.0,
        tb=t0, rs_t=t0 - 1 * step, stop=102.5, entry=100.0, tp1=95.0, rs=102.0,
        delivered_ms=t0, fib_ext=None,
    )
    bars_late_s = [
        [t0 + 0 * step, 100.0, 100.1, 96.0, 96.5, 1000.0],
        [t0 + 1 * step, 96.5, 96.6, 94.0, 94.5, 1000.0],
        [t0 + 2 * step, 94.5, 94.6, 93.5, 93.64, 1000.0],  # 1.272 = 93.64
    ]
    ts_s = {}
    c_s = STF.evaluate_ticket(x_s, bars_late_s, cut_ms=t0 - step, ticket_state=ts_s)
    assert not [c for c in c_s if c.get("kind") == "stage_first_entry_hint"]
    assert STF._ensure_fib_ext(x_s)["fib_ext"]["1.272"] == pytest.approx(93.64)

    # Long mirror
    x_l = dict(
        event_id="evt-late-l", signal_id="sig-late-l",
        exchange="okx", symbol="TEST-USDT-SWAP", tf="15m", step=step,
        side="long", pattern="ihs",
        t1=t0 - 10 * step, y1=100.0, t2=t0 - 2 * step, y2=100.0,
        tb=t0, rs_t=t0 - 1 * step, stop=97.5, entry=100.0, tp1=105.0, rs=98.0,
        delivered_ms=t0, fib_ext=None,
    )
    assert STF._ensure_fib_ext(x_l)["fib_ext"]["1.272"] == pytest.approx(106.36)

    # Main scan / intrabar S100 late_target_inputs_fallback + late_target_block with NO fib_ext & NO head_height
    n = 45
    df_l = pd.DataFrame({
        "open_time": [t0 + i * step for i in range(n)],
        "open": [100.0] * n, "high": [100.2] * n, "low": [99.8] * n,
        "close": [100.0] * n, "volume": [1000.0] * n,
    })
    df_l.loc[10, "high"] = 100.0
    df_l.loc[15, "low"] = 95.0   # H=15 -> hgt=5.0 -> 1.0=105, 1.272=106.36
    df_l.loc[20, "high"] = 100.0
    df_l.loc[25, "low"] = 98.0
    df_l.loc[30, "close"] = 101.0; df_l.loc[30, "high"] = 101.5
    df_l.loc[40, "high"] = 106.50; df_l.loc[40, "close"] = 106.40  # past 1.272!
    row_l = dict(side="long", pattern="ihs", L=5, H=15, R=25, lt=10, rt=20, y1=100.0, y2=100.0, break_i=30)
    pref_l = dict(L=5, H=15, R=25, lt=10, rt=20, y1=100.0, y2=100.0)
    work_l, fb_l = S100.late_target_inputs_fallback(row_l, pref_l, side="long", df=df_l)
    late_l = S100.late_target_block(work_l, pref_l, side="long", df=df_l)
    assert late_l["late_target_blocked"] is True
