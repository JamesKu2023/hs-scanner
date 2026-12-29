#!/workspace/venv/bin/python
"""1H / 4H head-and-shoulders top scan (notify only, never places orders).

Pivot picker: 三栋-approved v3 PRICE-ONLY shoulder picker (research/hs_shoulder_v3_core.py),
with the 2026-11-12 fix: the pullback after the left shoulder is measured on CLOSES, not on
long lower wicks (XRP 11-12 case: a wick-only dip made a swing 3 bars before the head look like
an LS). Volume / RSI / MACD are NEVER hard gates here; they are reported as confirmation info.

Rules (unvalidated; 1H/4H backtests were negative -> tier "htf", suggested risk 0.5%):
- LS: swing high on the rising leg into H, 4..80 bars before H, close-based pullback >= 1.5u
  (u = 96-bar median ATR14), the deepest such pullback wins; leg / cobbled filter as v3.
- RS: confirmed swing high after H (<= 80 bars), rebound >= 1.5u, head-to-right-trough >= 1.5u;
  time symmetry (R-H)/(H-L) in [1/3, 3]; L->R span 12..80 bars.
- Price geometry (head-height based): head highest in [L,R]; |RS-LS| <= 0.5*Hgt; head excess
  over the higher shoulder >= 0.2*Hgt; troughs >= 3 bars apart. Neckline slope is NOT a filter
  (neck_s2 / angle are shown only).
- Break: bearish bar that CLOSES below the neckline break level within 24 bars after RS.
  Entry = that close (next bar open); stop = RS high + 0.5 ATR; TP1 1.0H (close 60%, then
  break-even), TP2 1.5H; R:R >= RR_MIN at entry. Higher-TF trend (4H for 1H, 1D for 4H) is info only.
- 已破位·等回踩: a bearish close below the break level exists, but R:R at that close is < RR_MIN
  (or entry <= TP1). If R:R computed at the break level (limit entry = brk) is still >= RR_MIN
  and stop > brk > t1, emit once per head on the first such bar. Pushed via webhook; hang a
  limit short at brk, same stop/TP/validity as entry. Not a market chase.
- 观望: L/H/R valid at the last closed bar, not yet broken, estimated R:R at the break level >= RR_MIN.
  Kept in signals.json / logs for tracking; the runner does not webhook 观望 (2026-11-12, 三栋:
  only push after a closed bearish bar has already broken the neckline). An expired break
  (outside fresh_bars / validity window) is not emitted as 可入场 or 已破位·等回踩.

Writes scan_out/htf/<tf>/signals.json and charts. Usage: scan_htf.py --tf 1h,4h
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import sys
import time
from pathlib import Path

# Candidate snapshot: prefer local backtest+research, then production.
_HERE = Path(__file__).resolve().parent
_PROD_BT = Path("/workspace/trading/backtest")
_PROD_RS = Path("/workspace/trading/research")
_CAND_RS = _HERE.parent / "research"
_path_order = [_HERE, _CAND_RS, _PROD_BT, _PROD_RS] if _HERE.parent.name != "trading" else [_HERE, _HERE.parent / "research"]
for _p in reversed(_path_order):
    _s = str(_p)
    if _s in sys.path:
        sys.path.remove(_s)
    sys.path.insert(0, _s)

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
# Candidate snapshot: prefer local copies, then production helpers. Never write production.
_PROD_BT = Path("/workspace/trading/backtest")
_PROD_RS = Path("/workspace/trading/research")
_CAND_RS = HERE.parent / "research"
_path_order = [HERE, _CAND_RS, _PROD_BT, _PROD_RS] if HERE.parent.name != "trading" else [HERE, HERE.parent / "research"]
for _p in reversed(_path_order):
    _s = str(_p)
    if _s in sys.path:
        sys.path.remove(_s)
    sys.path.insert(0, _s)

ROOT = HERE.parent

from hs_backtest import add_indicators, neck_at, to_shanghai  # noqa: E402
from hs_backtest_v2_3lines import (  # noqa: E402
    BREAK_LOOKAHEAD, MAX_SPAN, MIN_SPAN, MIN_TROUGH_GAP, _ts, htf_bullish_at, levels_at,
)
import hs_shoulder_v3_core as V  # noqa: E402
import scan_v6 as S6  # noqa: E402
import same_hr_ls as SHLS  # noqa: E402
import okx_market  # noqa: E402
import scan_15m as SC  # noqa: E402
import neck_slope_priority as NSP  # noqa: E402
import volume_advance_observe as VAO  # noqa: E402
import binance_data  # noqa: E402

TIER_HTF = "htf"
STATUS_ENTRY = "可入场"
STATUS_WATCH = "观望"
STATUS_RETEST = "已破位·等回踩"
HTF_RISK_PCT = 0.5
RR_MIN = SHLS.RR_MIN
K_U = 1.5
STOP_ATR = 0.5
MMR = 0.005            # maintenance-margin allowance in the leverage cap
LEV_HARD_MAX = 50
OUT_ROOT = HERE / "scan_out" / "htf"

TF_CFG = {
    "1h": dict(bar=pd.Timedelta(hours=1), label="1H", cn="1小时", bin="1h", okx="1H", limit=600,
               up_bin="4h", up_okx="4H", up_limit=300, up_delta=pd.Timedelta(hours=4), up_cn="4H",
               fresh_bars=2, valid_bars=3),
    "4h": dict(bar=pd.Timedelta(hours=4), label="4H", cn="4小时", bin="4h", okx="4H", limit=500,
               up_bin="1d", up_okx="1Dutc", up_limit=200, up_delta=pd.Timedelta(days=1), up_cn="日线",
               fresh_bars=1, valid_bars=2),
}


# ---------------------------------------------------------------- pivots (price only)
def next_greater(high: np.ndarray) -> np.ndarray:
    n = len(high); out = np.full(n, n - 1, dtype=int); st: list[int] = []
    for i in range(n):
        while st and high[i] > high[st[-1]]:
            out[st.pop()] = i
        st.append(i)
    return out


def ls_pullback_close(high, close, nge, p, H) -> float:
    """Independent pullback after a left-shoulder candidate, on CLOSES (not wicks).

    From LS bar p to the first bar that trades above high[p] (capped at H)."""
    e = min(int(nge[p]), H)
    return float(high[p] - np.min(close[p:e + 1]))


def ls_candidates(high, low, close, sw, nge, H, u, k=K_U):
    a = max(0, H - V.MAX_SIDE)
    above = np.nonzero(high[a:H] > high[H])[0]
    a2 = a + int(above[-1]) + 1 if len(above) else a
    A = a2 + int(np.argmin(low[a2:H + 1]))
    out = []
    for p in range(max(V.SW_LEFT, A + 1), H - V.MIN_SEP + 1):
        if not sw[p] or high[p] >= high[H]:
            continue
        d = ls_pullback_close(high, close, nge, p, H)
        if d >= k * u:
            out.append((p, d))
    return out


# 2026-12-05 t450u MYX 大形态：肩高差上沿 0.5→0.65（对称过门但 |RS-LS| 略超 0.5·hgt）。
# 不改 SYM / MAX_SPAN / 夹角 / RR / 止损止盈 / 头跨度。
SHOULDER_HEIGHT_BAL_MAX = 0.65


def price_geometry(high, low, atrv, L, H, R):
    if not (MIN_SPAN <= R - L <= MAX_SPAN) or not np.isfinite(atrv[R]) or atrv[R] <= 0:
        return None
    if float(np.max(high[L:R + 1])) > high[H] + 1e-15:
        return None
    if (H > L and float(np.max(high[L:H])) >= high[H] - 1e-15) or (
        R > H and float(np.max(high[H + 1:R + 1])) >= high[H] - 1e-15
    ):
        return None
    lt = L + int(np.argmin(low[L:H + 1])); rt = H + int(np.argmin(low[H:R + 1]))
    if rt - lt < MIN_TROUGH_GAP:
        return None
    y1, y2 = float(low[lt]), float(low[rt])
    hgt = float(high[H] - neck_at(lt, y1, rt, y2, H))
    if hgt <= 0:
        return None
    if abs(high[R] - high[L]) > SHOULDER_HEIGHT_BAL_MAX * hgt:
        return None
    if high[H] - max(high[L], high[R]) < 0.2 * hgt:
        return None
    return lt, y1, rt, y2, hgt


def detect(df: pd.DataFrame, k: float = K_U, trace: dict | None = None) -> list[dict]:
    """Walk every head bar by bar (no look-ahead). Returns events:
    {"kind": "entry"|"forming"|"retest", "t", "L", "H", "R", "lt", "y1", "rt", "y2", "hgt", ...}.
    One entry per (head, RS) first qualifying break; one retest per (head, RS). After a
    neckline break, the same RS stays locked; a later reclaim plus a new independent RS
    may emit again. 'forming' = first bar a head/RS suite is ready.
    trace (optional dict, 2026-11-12 nested H&S): filled with every price-valid outer pattern
    {(H, R): {L, H, R, lt, y1, rt, y2, hgt, t0}} where t0 = first bar it was identifiable
    (regardless of R:R). Does not change the returned events."""
    n = len(df)
    if n < 60:
        return []
    high, low, opn, close = (df[c].to_numpy(dtype=float) for c in ("high", "low", "open", "close"))
    atrv = df["atr"].to_numpy(dtype=float)
    sw = V.swing_highs(high); uu = V.unit_series(atrv); nge = next_greater(high)
    events: list[dict] = []
    for H in np.nonzero(sw)[0]:
        H = int(H); u = uu[H]
        if H < 20 or not (np.isfinite(u) and u > 0):
            continue
        # 2026-11-14 三栋: v6 认肩 (scan_v6 / research hs_v6_core). LS = deepest independent
        # pullback on the rising leg; RS = highest bar of the post-head rebound segment.
        P6 = S6.C6.pick_ls(high, low, sw, nge, H, u, k)
        if P6 is None:
            continue
        L = P6["L"]
        W6 = S6.C6.RightWalker(high, low, H, u, k)
        forming_done = False; broken = False; retest_done = False
        broken_R = None; broken_neck = None; awaiting_reclaim = False
        broken_geom = None
        for t in range(H + 1, min(n - 1, H + V.MAX_SIDE + BREAK_LOOKAHEAD) + 1):
            if high[t] >= high[H] - 1e-15:
                break
            if awaiting_reclaim:
                reclaim_nk = broken_neck
                if broken_geom is not None:
                    reclaim_nk = S6.neck_level_at(broken_geom[0], broken_geom[1], broken_geom[2], broken_geom[3], t)
                if reclaim_nk is not None and float(close[t]) >= float(reclaim_nk) - 1e-15:
                    W6.release_locked_rs(t)
                    awaiting_reclaim = False
                    broken = False
                    forming_done = False
                    retest_done = False
                else:
                    W6.update(t)
                continue
            R = W6.rs(); W6.update(t)
            if R is None or R >= t or R - H > V.MAX_SIDE:
                continue
            if not (R + 1 <= t <= R + BREAK_LOOKAHEAD) or high[R:t + 1].max() > high[R]:
                continue
            # 2026-12-05 t450u: if pick_ls LS fails symmetry/geometry on this R, evaluate
            # other independent qualified LS (same_hr_ls / local_leg). Promote a passing
            # set so a far-LS symmetry miss cannot discard a nearer valid structure.
            work_L = L
            g = None
            if V.SYM_LO <= (R - H) / (H - L) <= V.SYM_HI:
                g = price_geometry(high, low, atrv, L, H, R)
            if g is None:
                for cand in SHLS.iter_qualified_ls(high, low, sw, nge, H, u, k, include_local_leg=True):
                    Lc = int(cand["L"])
                    if Lc == int(L):
                        continue
                    if not (V.SYM_LO <= (R - H) / (H - Lc) <= V.SYM_HI):
                        continue
                    gc = price_geometry(high, low, atrv, Lc, H, R)
                    if gc is None:
                        continue
                    work_L, g = Lc, gc
                    break
            if g is None or not np.isfinite(atrv[t]):
                continue
            lt, y1, rt, y2, hgt = g
            if R > rt and float(np.max(high[rt + 1:t + 1])) > high[R] + 1e-15:
                continue
            if trace is not None and (H, R) not in trace:
                trace[(H, R)] = dict(L=work_L, H=H, R=R, lt=lt, y1=y1, rt=rt, y2=y2, hgt=hgt, t0=t)
            nk, brk = S6.v6_break_level(lt, y1, rt, y2, t, atrv[t])
            stop = float(high[R] + STOP_ATR * atrv[t])
            t1, t2 = float(nk - hgt), float(nk - 1.5 * hgt)
            # Same H+same R, other qualified left shoulders (annotation).
            same_raw = SHLS.collect_same_hr_ls(
                high, low, sw, nge, H, u, k, work_L, R, t,
                geo_fn=lambda LL, HH, RR, _h=high, _l=low, _a=atrv: price_geometry(_h, _l, _a, LL, HH, RR),
                atrv=atrv, stop_atr=STOP_ATR, rr_min=RR_MIN,
            )
            base = dict(L=work_L, H=H, R=R, lt=lt, y1=y1, rt=rt, y2=y2, hgt=hgt, neck=float(nk), t=t,
                        stop=stop, t1=t1, t2=t2, brk=float(brk), same_hr_ls_raw=same_raw,
                        pick_ls_L=int(L), ls_promoted=bool(int(work_L) != int(L)))
            primary_break = close[t] < opn[t] and close[t] < brk
            alt_hit = SHLS.companion_break_trigger(close[t], opn[t], same_raw, work_L)  # HS-P1-1
            if primary_break or alt_hit is not None:
                if broken_R is not None and int(R) == int(broken_R):
                    continue
                if primary_break:
                    broken = True
                    broken_R = int(R)
                    broken_neck = float(brk)
                    broken_geom = (int(lt), float(y1), int(rt), float(y2))
                    awaiting_reclaim = True
                    entry = float(close[t])
                    rr = (entry - t1) / (stop - entry) if stop > entry else 0.0
                    if stop > entry > t1 and t2 > 0 and rr >= RR_MIN:  # targets must be real prices
                        events.append(dict(base, kind="entry", entry=entry, rr=float(rr)))
                        continue
                    # Deep/low-RR close: do not drop silently. If a limit at the break level
                    # still has R:R >= RR_MIN, emit one retest event and keep looking for a later entry.
                    if (not retest_done) and stop > brk > t1 and t2 > 0:
                        rr_brk = (brk - t1) / (stop - brk)
                        if rr_brk >= RR_MIN:
                            events.append(dict(base, kind="retest", entry=float(brk), rr=float(rr_brk)))
                            retest_done = True
                    continue  # A-style: keep looking at later bars of the window
                # Only a companion neck (independently R:R-ok) broke; primary fields stay pick_ls.
                broken = True
                broken_R = int(R)
                broken_neck = float(alt_hit.get("break_level") or alt_hit.get("neck") or brk)
                broken_geom = (
                    int(alt_hit.get("lt", lt)), float(alt_hit.get("y1", y1)),
                    int(alt_hit.get("rt", rt)), float(alt_hit.get("y2", y2)),
                )
                awaiting_reclaim = True
                a_stop, a_brk, a_t1, a_t2 = alt_hit["stop"], alt_hit["break_level"], alt_hit["t1"], alt_hit["t2"]
                entry = float(close[t])
                rr = (entry - a_t1) / (a_stop - entry) if a_stop and a_stop > entry else 0.0
                if a_stop and a_stop > entry > a_t1 and a_t2 > 0 and rr >= RR_MIN:
                    events.append(dict(base, kind="entry", entry=entry, rr=float(rr),
                                       same_hr_ls_trigger_L=int(alt_hit["L"])))
                    continue
                if (not retest_done) and a_stop and a_stop > a_brk > a_t1 and a_t2 > 0:
                    rr_brk = (a_brk - a_t1) / (a_stop - a_brk)
                    if rr_brk >= RR_MIN:
                        events.append(dict(base, kind="retest", entry=float(a_brk), rr=float(rr_brk),
                                           same_hr_ls_trigger_L=int(alt_hit["L"])))
                        retest_done = True
                continue
            if broken or (forming_done and t != n - 1):
                continue  # keep the first ready bar (history) and the last closed bar (live)
            if close[t] >= brk and stop > brk > t1 and t2 > 0:
                rr_est = (brk - t1) / (stop - brk)
                if rr_est >= RR_MIN:
                    events.append(dict(base, kind="forming", entry=float(brk), rr=float(rr_est),
                                       first=not forming_done))
                    forming_done = True
    return events


def _pr2_signal_rr(row: dict):
    """RR to TP1 at the signal's own entry: official entry for broken rows, break level for 观望.

    Never the current-price R:R (row["rr"] on 可入场 rows is measured at the current price).
    """
    try:
        stop = float(row.get("stop"))
        t1 = float(row.get("target_1h"))
        ref = row.get("official_entry")
        if ref is None:
            ref = row.get("suggest_entry")
        if ref is None:
            ref = row.get("break_level")
        ref = float(ref)
    except (TypeError, ValueError):
        return None
    if SHLS._side_is_long(row):
        risk = ref - stop
        return (t1 - ref) / risk if risk > 0 else None
    risk = stop - ref
    return (ref - t1) / risk if risk > 0 else None


def _pr2_block_reason(row: dict, df) -> str:
    """PR-2 P0 gates for 1H/4H rows. "" = passes.

    F1: RR_tp1 >= HS_RR_TP1_MAX (default 3.0) blocked; HS_RR_TP1_MAX=0 disables.
    F2: short [-6.0, +9.0] / long [-9.0, +6.0] inclusive; missing angle Fail-Closed;
        HS_HTF_ANGLE_HARD_GATE=0 disables.
    Official stop, RR_MIN and angle bands are unchanged.
    """
    rr = _pr2_signal_rr(row)
    if not SHLS.rr_tp1_within_max(rr):
        return f"rr_tp1_ge_max rr={float(rr):.3f} max={SHLS.rr_tp1_max()}"
    side = "long" if SHLS._side_is_long(row) else "short"
    why = SHLS.angle_hard_gate_reason(row, df, side=side)
    return f"angle_gate {why}" if why else ""


# ---------------------------------------------------------------- rows
def leverage_cap(entry: float, stop: float) -> int | None:
    """Max integer leverage so liquidation distance (≈1/lev − MMR) >= 2 × stop distance."""
    if not (entry and stop and stop > entry):
        return None
    d = (stop - entry) / entry
    lev = int(math.floor(1.0 / (2.0 * d + MMR)))
    return max(1, min(LEV_HARD_MAX, lev))


def make_row(symbol: str, tf: str, df: pd.DataFrame, ev: dict, df_up: pd.DataFrame | None,
             cfg: dict | None = None) -> dict:
    cfg = cfg or TF_CFG[tf]; bar = cfg["bar"]
    t = ev["t"]; times = df["dt"]; close = df["close"].to_numpy(dtype=float)
    cur = float(close[-1]); last_close_ts = _ts(times.iloc[-1]) + bar
    is_entry = ev["kind"] == "entry"
    is_retest = ev["kind"] == "retest"
    is_broken = is_entry or is_retest
    entry = float(ev["entry"]) if is_broken else None
    entry_time = _ts(times.iloc[t]) + bar
    ref = entry if is_broken else float(ev["brk"])
    stop, t1, t2 = ev["stop"], ev["t1"], ev["t2"]
    rr_now = (cur - t1) / (stop - cur) if (is_entry and stop > cur > t1) else ev["rr"]
    valid_until = _ts(times.iloc[t]) + bar * (1 + cfg["valid_bars"])
    try:
        up_bull = bool(htf_bullish_at(df_up, last_close_ts, cfg["up_delta"])) if df_up is not None else None
    except Exception:
        up_bull = None
    conf = SC.pivot_confirmation(df, ev["L"], ev["H"], ev["R"])
    lev = leverage_cap(entry if is_broken else ref, stop)
    if is_entry:
        status = STATUS_ENTRY
    elif is_retest:
        status = STATUS_RETEST
    else:
        status = STATUS_WATCH
    row = {
        "symbol": symbol, "status": status,
        "tier": TIER_HTF, "timeframe": tf, "timeframe_cn": cfg["cn"], "validated": False,
        "suggested_risk_pct": HTF_RISK_PCT,
        "L": ev["L"], "H": ev["H"], "R": ev["R"],
        "lt": ev["lt"], "y1": ev["y1"], "rt": ev["rt"], "y2": ev["y2"],
        "L_time": to_shanghai(times.iloc[ev["L"]]), "H_time": to_shanghai(times.iloc[ev["H"]]),
        "R_time": to_shanghai(times.iloc[ev["R"]]),
        "break_bar_shanghai": to_shanghai(times.iloc[t]) if is_broken else None,
        "neck": ev["neck"], "break_level": ev["brk"], "head_height": ev["hgt"],
        "suggest_entry": entry if is_broken else None,
        "official_entry": entry, "official_entry_time": to_shanghai(entry_time) if is_broken else None,
        "stop": stop, "target_1h": t1, "target_15h": t2, "current": cur, "rr": float(rr_now),
        "dist_stop_pct": 100.0 * (stop - (entry or ref)) / (entry or ref),
        "dist_t1_pct": 100.0 * ((entry or ref) - t1) / (entry or ref),
        "leverage_cap": lev,
        "leverage_note": (f"杠杆≤{lev}x（强平距离≥2×止损距离）" if lev else None),
        "valid_until_shanghai": to_shanghai(valid_until) if is_broken else None,
        "htf_trend_bullish": up_bull,
        "htf_trend_note": (None if up_bull is None else
                           (f"{cfg['up_cn']}明显偏多（逆势，仅提示，不过滤）" if up_bull else f"{cfg['up_cn']}未明显偏多")),
        "confirm_text": SC.confirmation_text(conf),
        "exits": "TP1=1.0H 平60%后止损移到保本；TP2=1.5H 平余仓",
        "note": (
            f"{cfg['label']} 收盘跌破颈线，按收盘价/下一根开盘入场；有效至 {to_shanghai(valid_until)}（北京时间），过期不追。"
            if is_entry else
            f"{cfg['label']} 已收盘跌破颈线，但按收盘价追的盈亏比不足 {RR_MIN:.1f}；在 {SC.fmt_px(ev['brk'])} 附近挂限价空单等回踩，有效至 {to_shanghai(valid_until)}，过期撤单。"
            if is_retest else
            f"{cfg['label']} 头肩已成型、尚未破位：等 {cfg['label']} 阴线收盘跌破 {SC.fmt_px(ev['brk'])} 再进，不要提前空。"
        ) + " 未验证（1H/4H 回测为负），建议风险 0.5%，单独记账，不计入15m熔断。",
    }
    SC.attach_neck_slope(row, df)
    S6.decorate(row, df, int(t), tf, SC.pivot_confirmation)  # 2026-11-14 v6 tier label + 比例分 + 确认 x/3
    row["note"] = row["note"].replace("未验证（1H/4H 回测为负）", f"{row['tier_cn']}（1H/4H 回测为负）")
    SC.attach_shoulder_prop(row, df)
    SHLS.finalize_row(row, df, ev, to_shanghai)
    S6.attach_pattern_quality(row, df, ev)
    # t516 review2：attach 之前写入破位棒下标；否则 wave_eval_asof 会落到 frame_last_bar
    row["_ev_t"] = int(t)
    if is_broken:
        row["break_i"] = int(t)
    NSP.attach_scoreboard(row, df, df_htf=df_up, htf_ts=last_close_ts, htf_bar_delta=cfg["up_delta"], require_htf=True)
    VAO.attach_to_row(row, df)
    import notify_score_and_alt_stop as NSAS
    NSAS.attach_score_and_alt_stop(row, df, df_htf=df_up, htf_ts=last_close_ts, htf_bar_delta=cfg["up_delta"])
    # 2026-12-08 四层打分上图 + 段内红绿（只标注；在 NSAS 之后、通知门判定之前/之后均不改门）
    try:
        import four_layer_score_chart as FL
        FL.attach_four_layer(row, df, df_htf=df_up, htf_ts=last_close_ts, htf_bar_delta=cfg["up_delta"])
        FL.attach_notify_line(row)
    except Exception as e:  # annotation only; never break the scan
        print(f"  four-layer annotation skipped: {type(e).__name__} {e}", flush=True)
    # PR-3: M1-M4a/b + N1 pure shadow labels (record only; HS_HARD_M_GATES default 0).
    try:
        import shadow_m_gates as SMG
        SMG.attach(row, df, side="short")
    except Exception as e:  # noqa: BLE001
        print(f"  shadow m-gates skipped: {type(e).__name__} {e}", flush=True)
    return row


def live_rows(symbol: str, tf: str, df: pd.DataFrame, df_up: pd.DataFrame | None,
              events: list[dict] | None = None, nested: bool = True,
              max_break_age_bars: int | None = None) -> list[dict]:
    """Rows actionable at the last closed bar.

    max_break_age_bars: if set, treat this many latest bars as the emission
    window (used only for missed-slot catchup, equal to 1+valid_bars). The
    default incremental path still uses TF_CFG fresh_bars. Validity numbers
    themselves are not rewritten; per-signal valid_until_shanghai still applies
    at the delivery layer.
    """
    n = len(df)
    if n < 60:
        return []
    trace: dict = {}
    if events is None:
        events = detect(df, trace=trace)
    high, low, close = (df[c].to_numpy(dtype=float) for c in ("high", "low", "close"))
    cur = float(close[-1])
    if max_break_age_bars is None:
        fresh = TF_CFG[tf]["fresh_bars"]
        oldest = n - 1 - fresh
    else:
        oldest = n - int(max_break_age_bars)
    out = []
    for ev in events:
        if ev["kind"] in ("entry", "retest"):
            if ev["t"] < oldest:
                continue
            if ev["kind"] == "entry":
                if not (ev["stop"] > cur > ev["t1"]):
                    continue
                if ev["t"] + 1 < n and (high[ev["t"] + 1:].max() >= ev["stop"] or low[ev["t"] + 1:].min() <= ev["t1"]):
                    continue
                if (cur - ev["t1"]) / (ev["stop"] - cur) < RR_MIN:
                    continue
            else:
                # Retest: drop only if stop or TP1 traded at/after the break bar.
                # Do not drop just because price already tagged the break level (limit would have filled)
                # or because the current-price R:R is below RR_MIN (R:R is measured at brk).
                if high[ev["t"]:].max() >= ev["stop"] or low[ev["t"]:].min() <= ev["t1"]:
                    continue
            row = dict(make_row(symbol, tf, df, ev, df_up), _ev_t=int(ev["t"]))
            # s2 priority band: post-break rows do not enter neck-break notify review if outside.
            if row.get("status") in NSP.NECK_BREAK_NOTIFY_STATUSES and not NSP.may_enter_neck_break_notify_review(row):
                continue
            if row.get("status") in NSP.NECK_BREAK_NOTIFY_STATUSES:
                try:
                    import htf_strict_gate as HSG
                    last_close_ts = (_ts(df["dt"].iloc[-1]) + TF_CFG[tf]["bar"]) if ("dt" in df.columns and len(df)) else None
                    HSG.attach_htf_strict_gate(
                        row, side="short", tf=tf, asof_ts=last_close_ts, df_direct=df_up,
                        direct_bar_delta=TF_CFG[tf]["up_delta"], allow_fetch=True,
                    )
                    if HSG.htf_strict_notify_blocked(row) or not NSP.may_enter_neck_break_notify_review(row):
                        continue
                    try:
                        import ltf_preentry_split as LPS
                        LPS.attach_to_row(row)
                    except Exception:
                        pass
                except Exception as e:  # noqa: BLE001
                    print(f"  htf strict gate skipped: {type(e).__name__} {e}", flush=True)
                    try:
                        import htf_strict_gate as _HSG
                        if _HSG.resolve_strict_mode() == "enforce":
                            continue
                    except Exception:
                        continue
            out.append(row)
        elif ev["kind"] == "forming" and ev["t"] == n - 1:
            out.append(dict(make_row(symbol, tf, df, ev, df_up), _ev_t=int(ev["t"])))
    # Prefer a market entry over a retest over a still-forming watch, same head.
    entry_heads = {r["H"] for r in out if r["status"] == STATUS_ENTRY}
    retest_heads = {r["H"] for r in out if r["status"] == STATUS_RETEST}
    kept = []
    for r in out:
        if r["status"] == STATUS_ENTRY:
            kept.append(r)
        elif r["status"] == STATUS_RETEST and r["H"] not in entry_heads:
            kept.append(r)
        elif r["status"] == STATUS_WATCH and r["H"] not in entry_heads and r["H"] not in retest_heads:
            kept.append(r)
        elif r["status"] not in (STATUS_ENTRY, STATUS_RETEST, STATUS_WATCH):
            kept.append(r)
    out = kept
    if nested:
        # 2026-11-12 嵌套头肩: annotate outer/inner roles + add nested inner signals (never breaks the scan)
        try:
            import nested_hs
            outers = sorted(trace.values(), key=lambda o: (o["t0"], o["H"])) if trace else \
                nested_hs.outer_patterns(df)[1]
            out += nested_hs.live_nested(symbol, tf, df, df_up, out, events, outers)
        except Exception as e:  # noqa: BLE001
            print(f"  nested skipped {tf} {symbol}: {type(e).__name__} {e}", flush=True)
    filtered = []
    for r in out:
        S6.attach_pattern_quality(r, df)
        try:
            import pattern_cull_and_score100 as PCS
            htf_ts = (_ts(df["dt"].iloc[-1]) + TF_CFG[tf]["bar"]) if ("dt" in df.columns and len(df)) else None
            PCS.attach_cull_and_score100(r, df, df_htf=df_up, htf_ts=htf_ts)
            if r.get("notify_blocked_by_cull") or r.get("pattern_cull") is True or r.get("culled_pattern") is True:
                print(
                    f"  cull {tf} {symbol} preferred_L={r.get('sym_preferred_L_time')} reasons={r.get('pattern_cull_reasons')}",
                    flush=True,
                )
                continue
        except Exception as e:  # noqa: BLE001
            print(f"  htf pattern cull/score100 skipped {tf} {symbol}: {type(e).__name__} {e}", flush=True)
            continue
        # PR-2 P0: F1 RR_tp1 < 3.0 (measured at the signal entry / break level;
        # the current-price R:R is not used) + F2 bilateral inclusive angle hard gate, Fail-Closed.
        _why = _pr2_block_reason(r, df)
        if _why:
            print(f"  pr2-gate {tf} {symbol} {r.get('status')} blocked reason={_why}", flush=True)
            continue
        # PR-3: optional hard M gates; inert unless HS_HARD_M_GATES=1 (default 0).
        try:
            import shadow_m_gates as SMG
            if SMG.hard_blocked(r):
                print(f"  shadow-m hard gate {tf} {symbol} blocked reasons={r.get('shadow_m_hard_reasons')}", flush=True)
                continue
        except Exception:  # noqa: BLE001
            pass
        filtered.append(r)
    try:
        import reverse_relay as _RR
        _tickets, _states = _RR.load_stage_tracking_readonly()
        for r in filtered:
            r.setdefault("side", "short")
            r.setdefault("tf", r.get("timeframe") or tf)
            _RR.attach_reverse_relay_to_row(r, active_tickets=_tickets, ticket_states=_states)
        # 观望反向形态：旧票 fib 1.0 后标注反向孕育观察，不得被旧票压制。
        for r in filtered:
            if r.get("reverse_relay_label") == _RR.LABEL_INCUBATING:
                continue
            if str(r.get("status") or "") == STATUS_WATCH:
                _RR.attach_reverse_relay_to_row(r, active_tickets=_tickets, ticket_states=_states)
        _RR.persist_reverse_incubating([r for r in filtered if r.get("reverse_incubating")])
    except Exception:
        pass
    return filtered


# ---------------------------------------------------------------- IO
def fetch_frames(exchange: str, sym: str, tfs: list[str], cache: dict) -> dict:
    def get(interval_bin, interval_okx, limit):
        key = (exchange, sym, interval_bin)
        if key not in cache:
            if exchange == SC.EXCHANGE_BINANCE:
                cache[key] = SC.fetch_klines(sym, interval_bin, limit)
            else:
                cache[key] = SC.fetch_okx(sym, interval_bin, limit)
        return cache[key]
    out = {}
    for tf in tfs:
        c = TF_CFG[tf]
        out[tf] = (get(c["bin"], c["okx"], c["limit"]), get(c["up_bin"], c["up_okx"], c["up_limit"]))
    return out


def chart_path(r: dict) -> Path:
    prefix = "okx_" if r.get("exchange") == SC.EXCHANGE_OKX else ""
    if r["status"] == STATUS_ENTRY:
        suffix = ""
    elif r["status"] == STATUS_RETEST:
        suffix = "_retest"
    else:
        suffix = "_watch"
    if r.get("nested_signal"):
        suffix = "_nested" + suffix
    return OUT_ROOT / r["timeframe"] / f"{prefix}{r['symbol']}{suffix}.png"


def title_extra(r: dict) -> str:
    if r.get("nested_signal"):
        return "嵌套小头肩·未验证·风险0.5%"
    if r.get("nested_role") == "outer":
        return "含嵌套小头肩·未验证·风险0.5%"
    return "未验证·风险0.5%"


def htf_row_needs_chart_png(r: dict) -> bool:
    """Internal 观望 rows stay in signals.json and are never webhooked, so skip the PNG."""
    return r.get("status") != STATUS_WATCH



HTF_CYCLE_BARS_CACHE_PATH = HERE / "scan_out" / "_htf_cycle_bars_cache.pkl"


def _save_htf_cycle_bars_cache(bars_cache: dict) -> None:
    """Persist this cycle's fetched 1h/4h/1d DataFrames so ihs_long_notify_path skips duplicate HTTP."""
    if not bars_cache:
        return
    try:
        import os, pickle
        HTF_CYCLE_BARS_CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
        tmp = HTF_CYCLE_BARS_CACHE_PATH.with_suffix(".pkl.tmp")
        with open(tmp, "wb") as f:
            pickle.dump({"ts": time.time(), "bars": bars_cache}, f, protocol=pickle.HIGHEST_PROTOCOL)
        os.replace(tmp, HTF_CYCLE_BARS_CACHE_PATH)
    except Exception as e:  # noqa: BLE001
        print(f"  htf_cycle_bars_cache save skip: {type(e).__name__}: {e}", flush=True)


def scan(tfs: list[str], catchup_valid_window: bool = False) -> int:
    t0 = time.monotonic()
    pool = json.loads((ROOT / "core_pool.json").read_text())
    bsyms = [s["symbol"] if isinstance(s, dict) else s for s in pool["symbols"]]
    try:  # T-76：剔除已交割/结算/非 TRADING 的币安合约
        import contract_trading_filter as CTF
        bsyms = CTF.filter_symbols("binance", bsyms)
    except Exception as e:  # noqa: BLE001
        print(f"  contract trading filter skipped: {type(e).__name__} {e}", flush=True)
    try:
        osyms = okx_market.load_okx_pool(log=lambda m: print(m, flush=True)) or []
        try:  # T-76：剔除非 live 的欧易永续
            import contract_trading_filter as CTF
            osyms = CTF.filter_symbols("okx", osyms)
        except Exception:  # noqa: BLE001
            pass
        okx_err = ""
    except Exception as e:
        osyms, okx_err = [], f"{type(e).__name__}: {e}"
    for tf in tfs:
        d = OUT_ROOT / tf; d.mkdir(parents=True, exist_ok=True)
        for p in d.glob("*.png"):
            p.unlink(missing_ok=True)
    rows = {tf: [] for tf in tfs}; newest = {tf: None for tf in tfs}
    stats = {"binance_ok": 0, "okx_ok": 0, "fail": 0}
    htf_bars_cache: dict = {}
    okx_consec = 0
    try:
        import htf_strict_gate as HSG
        HSG.reset_round_cache()
    except Exception as e:  # noqa: BLE001
        print(f"  htf strict round cache skip: {type(e).__name__}: {e}", flush=True)
    for exchange, syms in ((SC.EXCHANGE_BINANCE, bsyms), (SC.EXCHANGE_OKX, osyms)):
        try:
            import htf_strict_gate as HSG
            HSG.prefetch_btc_background(exchange, allow_fetch=True)
        except Exception as e:  # noqa: BLE001
            print(f"  htf strict BTC prefetch skip {exchange}: {type(e).__name__}: {e}", flush=True)
        workers = 6 if exchange == SC.EXCHANGE_BINANCE else 4
        fetched = []
        if workers <= 1 or len(syms) <= 1:
            for sym in syms:
                cache: dict = {}
                try:
                    fr = fetch_frames(exchange, sym, tfs, cache)
                    fetched.append((sym, fr, cache, None))
                except Exception as e:
                    fetched.append((sym, None, None, e))
        else:
            from concurrent.futures import ThreadPoolExecutor

            def _fetch_one(sym: str):
                cache: dict = {}
                try:
                    fr = fetch_frames(exchange, sym, tfs, cache)
                    return sym, fr, cache, None
                except Exception as e:  # noqa: BLE001
                    return sym, None, None, e

            with ThreadPoolExecutor(max_workers=workers) as pool:
                fetched = list(pool.map(_fetch_one, syms))
        for sym, fr, cache, err in fetched:
            if exchange == SC.EXCHANGE_OKX and okx_consec >= SC.OKX_MAX_CONSEC_FAIL:
                okx_err = okx_err or "too many consecutive OKX failures"
                break
            if err is not None:
                stats["fail"] += 1
                if exchange == SC.EXCHANGE_OKX:
                    okx_consec += 1
                print(f"  FAIL {exchange}:{sym} fetch: {type(err).__name__} {err}", flush=True)
                continue
            for _ck, _cdf in (cache or {}).items():
                if _cdf is not None and len(_cdf):
                    htf_bars_cache[_ck] = _cdf
            if exchange == SC.EXCHANGE_OKX:
                okx_consec = 0
            stats["binance_ok" if exchange == SC.EXCHANGE_BINANCE else "okx_ok"] += 1
            for tf in tfs:
                df, dup = fr[tf]
                try:
                    if df is None or len(df) < 120:
                        continue
                    dfi = add_indicators(df)
                    dupi = add_indicators(dup) if dup is not None and len(dup) else None
                    last = _ts(dfi["dt"].iloc[-1])
                    newest[tf] = last if newest[tf] is None else max(newest[tf], last)
                    max_age = (1 + int(TF_CFG[tf]["valid_bars"])) if catchup_valid_window else None
                    found = live_rows(sym, tf, dfi, dupi, max_break_age_bars=max_age)
                    for r in found:
                        r["exchange"] = exchange
                        r["exchange_cn"] = SC.EXCHANGE_CN[exchange]
                        r["coin"] = okx_market.coin_key(sym, exchange)
                        if r.get("htf_supports_short") is False:
                            try:
                                import htf_short_support as _HSS
                                _HSS.maybe_log_htf_gate_block(
                                    r, side="short", df_htf=dupi,
                                    htf_ts=last + TF_CFG[tf]["bar"],
                                )
                            except Exception:
                                pass
                        cp = chart_path(r)
                        # T-47 候选：1H/4H 出图行补上候选分数板与高周期 A/B/C（高周期分别为 4H / 日线，用本扫描已取的 dupi）。
                        # 只改出图用的副本：signals.json 行、note、通知门、淘汰判定都不变。异常时照原样出图。
                        plot_r = r
                        try:
                            import htf_board_fill_candidate as HBF
                            _pr = dict(r)
                            _pr.setdefault("exchange", exchange)
                            _pr.setdefault("symbol", sym)
                            HBF.fill_row_before_score(_pr, df_up=dupi, htf_ts=last + TF_CFG[tf]["bar"], allow_fetch=False)
                            plot_r = HBF.attach_board_for_chart(_pr, dfi, side="short", allow_fetch=False)
                        except Exception as e:  # noqa: BLE001
                            print(f"  htf score board skipped {tf} {exchange}:{sym}: {type(e).__name__} {e}", flush=True)
                            plot_r = r
                        # T-76：把出图副本上已算出的 100 分评分（只展示字段）同步回信号行，供 webhook / chart_spec 携带。
                        # 只拷 score100_* 展示键；不拷 pattern_cull / notify_blocked_by_cull 等淘汰判定，通知门、淘汰判定不变。
                        if isinstance(plot_r, dict) and plot_r is not r:
                            for _k, _v in plot_r.items():
                                if _k.startswith("score100") and _k not in r:
                                    r[_k] = _v
                            if r.get("score100") is None and "score100_total" in r:
                                r["score100"] = r.get("score100_total")
                        # Internal unpushed 观望 stays in signals.json; PNG is unused by webhook / hub backup.
                        if htf_row_needs_chart_png(r):
                            SC.plot_setup(dfi, plot_r, cp, title_extra=title_extra(r), tf_label=TF_CFG[tf]["label"])
                            # T-45/T-46 2026-12-17：出图副本上算出的 K 线形态标注同步回信号行，供通知文案展示（只展示）
                            if isinstance(plot_r, dict) and plot_r is not r and plot_r.get("candle_pattern_labels") \
                                    and not r.get("candle_pattern_labels"):
                                r["candle_pattern_labels"] = plot_r.get("candle_pattern_labels")
                        if not r.get("candle_pattern_labels"):
                            try:
                                import candle_pattern_labels as _CPL
                                _CPL.annotate_row_candle_patterns(r, dfi)
                            except Exception as e:  # noqa: BLE001
                                print(f"  htf candle labels skipped {tf} {exchange}:{sym}: {type(e).__name__} {e}", flush=True)
                        r["chart"] = str(cp)
                        r["data_source"] = binance_data.source_of(sym, exchange)
                        try:
                            r["chart_spec"] = SC.chart_spec(dfi, r, tf, title_extra=title_extra(r),
                                                            tf_label=TF_CFG[tf]["label"])
                        except Exception as e:  # noqa: BLE001
                            print(f"  chart_spec {tf} {exchange}:{sym}: {type(e).__name__} {e}", flush=True)
                        rows[tf].append(r)
                    if found:
                        print(f"  {tf} {exchange[:3]} {sym}: " + ", ".join(r["status"] for r in found), flush=True)
                except Exception as e:
                    stats["fail"] += 1
                    print(f"  FAIL {tf} {exchange}:{sym} scan: {type(e).__name__} {e}", flush=True)

    _save_htf_cycle_bars_cache(htf_bars_cache)
    _prebreak_ingest_from_htf_frames(htf_bars_cache)
    now = pd.Timestamp.now(tz="UTC")
    for tf in tfs:
        rs = rows[tf]
        SC.tag_same_coin(rs)
        rank = {STATUS_ENTRY: 0, STATUS_RETEST: 1, STATUS_WATCH: 2}
        rs.sort(key=lambda r: (rank.get(r["status"], 9), 0 if r["exchange"] == SC.EXCHANGE_BINANCE else 1))
        last_bar = newest[tf]
        meta = {
            "asof_utc": now.strftime("%Y-%m-%dT%H:%M:%SZ"),
            "asof_shanghai": now.tz_convert("Asia/Shanghai").strftime("%Y-%m-%d %H:%M"),
            "timeframe": tf,
            "last_bar_shanghai": last_bar.tz_convert("Asia/Shanghai").strftime("%Y-%m-%d %H:%M") if last_bar is not None else "",
            "exchanges": [SC.EXCHANGE_BINANCE] + ([SC.EXCHANGE_OKX] if osyms else []),
            "okx_ok": bool(osyms) and not okx_err, "okx_error": okx_err,
            "binance_scanned": stats["binance_ok"], "okx_scanned": stats["okx_ok"],
            "fail": stats["fail"],
            "n_entry": sum(1 for r in rs if r["status"] == STATUS_ENTRY and not r.get("nested_signal")),
            "n_retest": sum(1 for r in rs if r["status"] == STATUS_RETEST and not r.get("nested_signal")),
            "n_watch": sum(1 for r in rs if r["status"] == STATUS_WATCH and not r.get("nested_signal")),
            "n_nested": sum(1 for r in rs if r.get("nested_signal")),
            "rule": f"scan_htf.py: v3 价格认肩（左肩回调按收盘价）+ 收盘破颈线 + R:R≥{RR_MIN:.1f}；量/RSI/MACD 只做确认信息",
            "scan_seconds_total": round(time.monotonic() - t0, 1),
            "binance_data": binance_data.summary(),
        }
        ser = [{k: v for k, v in r.items() if k not in ("L", "H", "R", "lt", "rt", "y1", "y2")
                and not k.startswith("_")} for r in rs]
        out = OUT_ROOT / tf / "signals.json"
        out.write_text(json.dumps({**meta, "n": len(ser), "signals": ser}, ensure_ascii=False, indent=2, default=str),
                       encoding="utf-8")
        print(f"wrote {out} tf={tf} entries={meta['n_entry']} retests={meta['n_retest']} watches={meta['n_watch']} "
              f"scan_s={meta['scan_seconds_total']}", flush=True)
    return 0



def _prebreak_ingest_from_htf_frames(htf_bars_cache: dict) -> None:
    """T-85: ingest 1H/4H frames already fetched by this HTF scan into the prebreak watch pool.

    Same state file, pool, mark format and rules as scan_15m._prebreak_hoisted_ingest, so the
    next 15m-only round finds ingest_unchanged=True and skips the repeated detection.
    Frames are the ones scan_15m would read: 1H fetched here, 4H from the shared kline cache.
    One load and at most one atomic write. Any failure is logged only; scan_15m keeps its fallback.
    Engineering timing only: detection rules and frozen gates untouched.
    """
    if not htf_bars_cache:
        return
    try:
        import prebreak_watch_pool as PWP
        import stage_tracking_followup as STF
        import kline_cache as KC
    except Exception as e:  # noqa: BLE001
        print(f"  [ERROR] prebreak htf ingest import: {type(e).__name__}: {e}", flush=True)
        return
    try:
        st = STF._load_stage_state({"emitted": {}, "tickets": {}, "delivered_tickets": {}})
        pool = PWP.load_pool(st)
    except Exception as e:  # noqa: BLE001
        print(f"  [ERROR] prebreak htf ingest preload: {type(e).__name__}: {e}", flush=True)
        return
    syms: list[tuple[str, str]] = []
    seen = set()
    for key in htf_bars_cache:
        if not isinstance(key, tuple) or len(key) < 3:
            continue
        pair = (key[0], key[1])
        if pair not in seen:
            seen.add(pair)
            syms.append(pair)
    ingested = skipped = failed = 0
    changed = False
    for exchange, sym in syms:
        df1 = htf_bars_cache.get((exchange, sym, "1h"))
        # scan_15m ingests only symbols whose 1H frame has >= 80 bars; mirror that.
        # A 4H-only HTF round has no 1H frame here: ingest its 4H only, leave 1H to scan_15m.
        if df1 is not None and len(df1) < 80:
            continue
        if df1 is None and (exchange, sym, "4h") not in htf_bars_cache:
            continue
        snap = dict(pool)
        marks_snap = copy.deepcopy(st.get(PWP.INGEST_MARKS_KEY))
        try:
            if df1 is not None:
                if PWP.ingest_unchanged(st, exchange=exchange, symbol=sym, tf="1h", df=df1):
                    skipped += 1
                else:
                    PWP.ingest_frame(pool, exchange=exchange, symbol=sym, tf="1h", df=df1)
                    PWP.record_ingest_mark(st, exchange=exchange, symbol=sym, tf="1h", df=df1)
                    ingested += 1
                    changed = True
            try:
                df4 = KC.load_cached(exchange, sym, "4h")
            except Exception:  # noqa: BLE001
                df4 = None
            if df4 is not None and len(df4):
                if PWP.ingest_unchanged(st, exchange=exchange, symbol=sym, tf="4h", df=df4):
                    skipped += 1
                else:
                    PWP.ingest_frame(pool, exchange=exchange, symbol=sym, tf="4h", df=df4)
                    PWP.record_ingest_mark(st, exchange=exchange, symbol=sym, tf="4h", df=df4)
                    ingested += 1
                    changed = True
        except Exception as e:  # noqa: BLE001
            failed += 1
            pool.clear()
            pool.update(snap)
            if marks_snap is None:
                st.pop(PWP.INGEST_MARKS_KEY, None)
            else:
                st[PWP.INGEST_MARKS_KEY] = marks_snap
            print(f"  [ERROR] prebreak htf ingest {exchange}:{sym}: {type(e).__name__} {e}", flush=True)
    try:
        if changed:
            PWP.save_pool(st, pool)
            if SC._stage_state_differs_from_disk(STF, st):
                STF._atomic_write(STF.STATE_PATH, st)
    except Exception as e:  # noqa: BLE001
        print(f"  [ERROR] prebreak htf ingest flush: {type(e).__name__}: {e}", flush=True)
    print(f"prebreak htf ingest symbols={len(syms)} ingested={ingested} unchanged={skipped} failed={failed}", flush=True)

def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tf", default="1h", help="comma list: 1h,4h")
    ap.add_argument("--catchup-valid-window", action="store_true",
                    help="missed-slot catchup: emit still-valid breaks inside 1+valid_bars, not only fresh_bars")
    a = ap.parse_args()
    tfs = [x.strip().lower() for x in a.tf.split(",") if x.strip()]
    bad = [x for x in tfs if x not in TF_CFG]
    if bad:
        print(f"unknown tf {bad}", file=sys.stderr)
        return 2
    return scan(tfs, catchup_valid_window=a.catchup_valid_window)


if __name__ == "__main__":
    raise SystemExit(main())
