#!/usr/bin/env python3
"""Scan the core pool for 15m H&S short setups (A+C rules). Draw annotated charts.

Dependencies: requests, pandas, numpy, scipy, matplotlib
Reads: /workspace/trading/core_pool.json (Binance USDT-M)
       /workspace/trading/okx_pool.json  (OKX USDT-SWAP top 100, rebuilt daily by okx_market.py)
Rules: /workspace/trading/hs_15m_breakout_quality.md (locked A+C parameters)
Writes: /workspace/trading/backtest/scan_out/signals.json
        /workspace/trading/backtest/scan_out/scan.md
        /workspace/trading/backtest/scan_out/<SYMBOL>.png             (Binance)
        /workspace/trading/backtest/scan_out/okx_<instId>.png         (OKX)
        /workspace/trading/backtest/scan_out/_demo_NEARUSDT.png  (historical annotation check)

Idempotent: each run wipes previous signal charts in scan_out/ and rewrites JSON/MD.
Does not place orders.

Usage:
    python3 scan_15m.py
"""
from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.collections import LineCollection, PolyCollection
from matplotlib.patches import FancyArrowPatch
import numpy as np
import pandas as pd
import requests

import cjk_font as CJK  # noqa: E402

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
# Read-only production pool; never write it from this candidate copy.
_TRADING_ROOT = Path("/workspace/trading")

from hs_backtest import add_indicators, macd_break_ok, neck_at, to_shanghai  # noqa: E402
from hs_backtest_v2_3lines import (  # noqa: E402
    BREAK_LOOKAHEAD, _ts, htf_bullish_at, levels_at,
)
from hs_opt_strategy import LAM, measured_ok, scan_line  # noqa: E402
from hs_15m_ac_forward import find_watch  # noqa: E402
from hs_nearmiss import SUGGESTED_RISK_PCT, scan_nearmiss  # noqa: E402
import okx_market  # noqa: E402
import binance_data  # noqa: E402
import neck_slope_priority as NSP  # noqa: E402
import same_hr_ls as SHLS  # noqa: E402
import volume_advance_observe as VAO  # noqa: E402

# 档位：正式（已过样本外的 A+C，含「可入场」「观望」）与观察（near-miss，未验证）。
TIER_FORMAL = "formal"
TIER_WATCH = "watch"
STATUS_OBSERVE = "观察"
STATUS_RETEST = "已破位·等回踩"
FORMAL_RISK_PCT = 1.0

EXCHANGE_BINANCE = "binance"
EXCHANGE_OKX = "okx"
EXCHANGE_CN = {EXCHANGE_BINANCE: "币安", EXCHANGE_OKX: "欧易"}

# t505 隔离：优先读本候选 pools/core_pool.json，绝不写生产池
POOL_PATH = (ROOT / "pools" / "core_pool.json") if (ROOT / "pools" / "core_pool.json").exists() or ("candidates" in HERE.parts) else (
    (_TRADING_ROOT / "core_pool.json") if not (ROOT / "core_pool.json").exists() else (ROOT / "core_pool.json")
)
OUT_DIR = HERE / "scan_out"
FAPI = "https://fapi.binance.com/fapi/v1/klines"
UA = {"User-Agent": "hs-scan-15m/1.0"}
BAR_15 = pd.Timedelta(minutes=15)
BAR_1H = pd.Timedelta(hours=1)
RR_MIN = SHLS.RR_MIN
# "刚破位"：官方入场之后最多再看 24 根已收盘 15m（6 小时）
ENTRY_FRESH_BARS = 24
KLINE_LIMIT_15M = 800
KLINE_LIMIT_1H = 300
V6_15M = True  # 2026-11-14 三栋: 15m uses ONLY the v6 三栋认肩 rule (scan_v6.py); old formal/observe stopped
NESTED_15M = True  # 2026-11-12: also look for nested (inner) H&S inside every right shoulder

FONT = CJK.ensure_cjk_font()

SESSION = requests.Session()
SESSION.headers.update(UA)


def now_utc() -> pd.Timestamp:
    return pd.Timestamp.now(tz="UTC")


def fetch_klines(symbol: str, interval: str, limit: int) -> pd.DataFrame:
    """Binance klines: fapi first, www fapi, then OKX same-name perp (binance_data.py).

    Full-market scans reuse the incremental closed-bar cache. Live verification sets
    kline_cache.live_mode() and always pulls a fresh window.
    """
    try:
        import kline_cache as KC
        df = KC.fetch_binance_closed(symbol, interval, limit)
    except Exception as e:
        try:
            import kline_cache as KC
            KC.note_error(f"scan_15m.fetch_klines {symbol} {interval}", e)
        except Exception:
            print(f"  kline_cache error scan_15m.fetch_klines {symbol} {interval}: {type(e).__name__}: {e}", flush=True)
        df = binance_data.fetch(symbol, interval, limit)
    if df is None or not len(df):
        return pd.DataFrame()
    df = df.copy()
    now_ms = int(now_utc().timestamp() * 1000)
    if "close_time" in df.columns:
        df = df[df["close_time"] < now_ms].copy()
    df["dt"] = pd.to_datetime(df["open_time"], unit="ms", utc=True)
    return df.reset_index(drop=True)


def fmt_px(x) -> str:
    if x is None or (isinstance(x, float) and not np.isfinite(x)):
        return "—"
    ax = abs(float(x))
    if ax >= 1000:
        return f"{float(x):,.2f}"
    if ax >= 1:
        return f"{float(x):.4f}"
    return f"{float(x):.6f}"


def fmt_rr(x) -> str:
    if x is None or (isinstance(x, float) and not np.isfinite(x)):
        return "—"
    return f"{float(x):.2f}"


def troughs(df: pd.DataFrame, L: int, Hh: int, R: int):
    low = df["low"].to_numpy()
    lt = L + int(np.argmin(low[L:Hh + 1]))
    rt = Hh + int(np.argmin(low[Hh:R + 1]))
    return lt, float(low[lt]), rt, float(low[rt])


# Neckline class band below is display-only (平 / 上翘 / 下斜 wording).
# s2 = (RS trough − LS trough) / (head high − neckline at the head).
# Class band: 下斜 s2 < -0.10, 平 −0.10..+0.10 inclusive, 上翘 s2 > +0.10.
# The notify-entry priority band is the single constant in neck_slope_priority.py;
# do not scatter that band here, and do not use neck_angle_deg as a gate.
NECK_S2_FLAT = 0.10


def neck_class_cn(s2) -> str | None:
    if s2 is None:
        return None
    try:
        v = float(s2)
    except (TypeError, ValueError):
        return None
    if not np.isfinite(v):
        return None
    if v < -NECK_S2_FLAT:
        return "下斜"
    if v > NECK_S2_FLAT:
        return "上翘"
    return "平"


def neck_s2(lt, y1, rt, y2, head_idx, head_high) -> float | None:
    """(RS trough − LS trough) / (head − neckline at head). None if height is not positive."""
    try:
        hgt = float(head_high) - float(neck_at(lt, y1, rt, y2, int(head_idx)))
        if not np.isfinite(hgt) or hgt <= 0:
            return None
        s2 = (float(y2) - float(y1)) / hgt
        return float(s2) if np.isfinite(s2) else None
    except Exception:
        return None


def attach_neck_slope(row: dict, df15: pd.DataFrame | None = None, head_high=None) -> dict:
    """Fill neck_s2 / neck_class_cn on the row. Never changes prices, stops, or targets."""
    s2 = None
    try:
        Hh = int(row["H"])
        if head_high is None and df15 is not None and 0 <= Hh < len(df15):
            head_high = float(df15["high"].iloc[Hh])
        s2 = neck_s2(row["lt"], row["y1"], row["rt"], row["y2"], Hh, head_high)
    except Exception:
        s2 = None
    row["neck_s2"] = None if s2 is None else round(float(s2), 4)
    row["neck_class_cn"] = neck_class_cn(s2)
    # Standard angle is the notify gate / scoreboard lead; s2 remains comparison only.
    NSP.attach_standard_angle(row, df15, head_high=head_high)
    return row


def neck_info_text(s2, cls, ang) -> str:
    s2s = "—" if s2 is None or not np.isfinite(s2) else f"{float(s2):+.2f}"
    clss = cls or "—"
    if ang is None or not (isinstance(ang, (int, float)) and np.isfinite(ang)):
        angs = "—"
    else:
        angs = f"{float(ang):+.0f}°"
    return f"颈线 s2={s2s}（{clss}）｜图上约 {angs}"


def neck_visual_angle_deg(ax, lt, y1, rt, y2) -> float | None:
    """Visual neckline angle in degrees as drawn on this axes (gallery transData method)."""
    try:
        p1 = ax.transData.transform((float(lt), float(y1)))
        p2 = ax.transData.transform((float(rt), float(y2)))
        ang = math.degrees(math.atan2(p2[1] - p1[1], p2[0] - p1[0]))
        return float(ang) if np.isfinite(ang) else None
    except Exception:
        return None



# Shoulder/head proportions are display-only (not a filter, not used for sizing or exits).
# Time spans reuse hs_v4_prop_core.prop_metrics, in bar counts:
#   head span = LS trough → RS trough (rt - lt)
#   LS span   = pre-LS trough p0 (lowest in [L-(H-L), L], the rise start / previous trough) → LS trough
#   RS span   = RS trough → first post-RS bar at/below the neckline (the following trough),
#               or R+1 when that trough is not yet in the window (same fallback as v4_check t=R+1).
# Height is the peak minus the neckline at that bar (相对颈线), then divided by head height.
# Bands: time 0.25–1.50 (BANDS s_lo/s_hi); height 0.30–1.00 (三栋: 0.3–1.0 左右).
PROP_T_LO, PROP_T_HI = 0.25, 1.50
PROP_H_LO, PROP_H_HI = 0.30, 1.00


def _finite_float(x):
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return v if np.isfinite(v) else None


def _prop_pre_trough(low, L, H, high=None) -> int:
    """LS rally origin. 2026-11-14 (三栋 LINK 批注, v6 量法): walk left from LS tracking the
    lowest low and stop at the first counter-rally larger than half of the LS rally; window
    is at most H-L bars before LS. Without highs, falls back to the window's lowest low."""
    L, H = int(L), int(H)
    a0 = max(0, L - (H - L))
    if high is None:
        return a0 + int(np.argmin(low[a0:L + 1]))
    m, mp = float(low[L]), L
    for i in range(L - 1, a0 - 1, -1):
        if float(low[i]) < m:
            m, mp = float(low[i]), i
        elif float(high[i]) - m >= 0.5 * (float(high[L]) - m):
            break
    return mp


def _prop_post_trough(low, lt, y1, rt, y2, R, H, L) -> int:
    """Index of the RS following trough, or R+1 if it is not yet visible."""
    n = len(low)
    fallback = min(n - 1, int(R) + 1) if n else int(R)
    width = max(1, int(H) - int(L))
    end = min(n - 1, int(R) + width)
    for i in range(int(R) + 1, end + 1):
        try:
            nk = float(neck_at(lt, y1, rt, y2, i))
        except Exception:
            continue
        if not np.isfinite(nk):
            continue
        if float(low[i]) <= nk:
            return i
    return fallback


def shoulder_prop_metrics(high, low, L, H, R, lt, rt, y1, y2) -> dict:
    """Return time/height ratios. Missing pieces become None. Never raises."""
    out = dict(prop_ls_time=None, prop_rs_time=None, prop_ls_height=None, prop_rs_height=None)
    try:
        L, H, R, lt, rt = int(L), int(H), int(R), int(lt), int(rt)
        n = min(len(high), len(low))
        if not (0 <= min(L, H, R, lt, rt) and max(L, H, R, lt, rt) < n):
            return out
        # 2026-11-14 (三栋 LINK 批注, v6 量法, display only): each wave is measured leg to leg.
        # span: LS = rally origin p0 -> left trough lt; head = lt -> rt; RS = rt -> the fall
        # back to the neckline p3. Height = wave amplitude (rise+fall)/2, not height above
        # the neckline (which made shoulders look tiny when the neck sits near shoulder level).
        span_h = max(1, rt - lt)
        p0 = _prop_pre_trough(low, L, H, high)
        p3 = _prop_post_trough(low, lt, y1, rt, y2, R, H, L)
        span_l = max(1, lt - p0)
        span_r = max(1, p3 - rt)
        sl, sr = float(span_l / span_h), float(span_r / span_h)
        if np.isfinite(sl):
            out["prop_ls_time"] = sl
        if np.isfinite(sr):
            out["prop_rs_time"] = sr
        p3c = min(int(p3), n - 1)
        r_end = float(np.min(low[R:p3c + 1])) if p3c > R else float(low[rt])
        a_h = (2 * float(high[H]) - float(low[lt]) - float(low[rt])) / 2
        if np.isfinite(a_h) and a_h > 0:
            a_l = (2 * float(high[L]) - float(low[p0]) - float(low[lt])) / 2
            a_r = (2 * float(high[R]) - float(low[rt]) - r_end) / 2
            if np.isfinite(a_l) and a_l > 0:
                out["prop_ls_height"] = float(a_l / a_h)
            if np.isfinite(a_r) and a_r > 0:
                out["prop_rs_height"] = float(a_r / a_h)
    except Exception:
        pass
    return out


def _prop_issues(ls_t, rs_t, ls_h, rs_h):
    issues = []
    for label, val, lo, hi in (
        ("左肩跨度", ls_t, PROP_T_LO, PROP_T_HI),
        ("右肩跨度", rs_t, PROP_T_LO, PROP_T_HI),
        ("左肩高度", ls_h, PROP_H_LO, PROP_H_HI),
        ("右肩高度", rs_h, PROP_H_LO, PROP_H_HI),
    ):
        v = _finite_float(val)
        if v is None:
            continue
        if v < lo:
            issues.append((label, "lo"))
        elif v > hi:
            issues.append((label, "hi"))
    return issues


def prop_class_cn(ls_t, rs_t, ls_h, rs_h) -> str | None:
    issues = _prop_issues(ls_t, rs_t, ls_h, rs_h)
    measured = [v for v in (ls_t, rs_t, ls_h, rs_h) if _finite_float(v) is not None]
    if not measured:
        return None
    if not issues:
        return "比例协调"
    if all(k == "lo" for _, k in issues):
        return "比例偏小"
    return "比例失调"


def _fmt_mult(x) -> str:
    v = _finite_float(x)
    if v is None:
        return "—"
    return f"{v:.1f}×头"


def prop_info_text(ls_t, rs_t, ls_h, rs_h, cls=None) -> str:
    issues = _prop_issues(ls_t, rs_t, ls_h, rs_h)
    body = (
        f"左肩跨度{_fmt_mult(ls_t)}、右肩{_fmt_mult(rs_t)}；"
        f"左肩高度{_fmt_mult(ls_h)}、右肩{_fmt_mult(rs_h)}"
    )
    if not measured_any(ls_t, rs_t, ls_h, rs_h):
        return "肩头比例 —"
    if not issues:
        tail = "比例协调"
    elif all(k == "lo" for _, k in issues):
        tail = "、".join(n for n, _ in issues) + "偏小"
    else:
        tail = "、".join(n for n, _ in issues) + "失调"
    return f"{body}，{tail}"


def measured_any(*vals) -> bool:
    return any(_finite_float(v) is not None for v in vals)


def v6_pivot_note(row: dict, df15, high, low) -> str | None:
    """Display only (2026-11-14, 三栋 LINK 批注): where the research v6 picker
    (research/hs_v6_core.py) would put LS/RS for this head. Never changes the signal,
    entry, stop or targets. Returns None if v6 agrees or cannot be computed."""
    try:
        if df15 is None or "atr" not in df15.columns:
            return None
        rp = str(ROOT / "research")
        if rp not in sys.path:
            sys.path.append(rp)
        import hs_shoulder_v3_core as _V
        import hs_v6_core as _C6
        H, L0, R0 = int(row["H"]), int(row["L"]), int(row["R"])
        n = min(len(high), len(low))
        t = n - 1
        et = row.get("official_entry_time")
        if et:
            ts = pd.Timestamp(et)
            ts = ts.tz_localize("Asia/Shanghai") if ts.tzinfo is None else ts
            i0 = int(df15["dt"].searchsorted(ts.tz_convert("UTC"), side="left"))
            if 0 < i0 <= n:
                t = i0 - 1
        u = float(_V.unit_series(df15["atr"].to_numpy(dtype=float))[H])
        if not (np.isfinite(u) and u > 0):
            return None
        hi = np.asarray(high, dtype=float); lo = np.asarray(low, dtype=float)
        sw = _V.swing_highs(hi)
        nge = np.full(len(hi), len(hi) - 1, dtype=int); st = []
        for i in range(len(hi)):
            while st and hi[i] > hi[st[-1]]:
                nge[st.pop()] = i
            st.append(i)
        P = _C6.pick_ls(hi, lo, sw, nge, H, u)
        W = _C6.RightWalker(hi, lo, H, u)
        for j in range(H + 1, t):
            if hi[j] > hi[H]:
                break
            W.update(j)
        R6 = W.rs()
        tt = df15["dt"]
        parts = []
        if P is not None and P["L"] != L0:
            parts.append(f"左肩 {to_shanghai(tt.iloc[P['L']])[5:]} {fmt_px(hi[P['L']])}")
        if R6 is not None and R6 != R0 and R6 < t:
            parts.append(f"右肩 {to_shanghai(tt.iloc[R6])[5:]} {fmt_px(hi[R6])}")
        if not parts:
            return None
        return "v6认肩参考：" + "、".join(parts) + "（与规则选点不同，只作参考，入场止损按规则）"
    except Exception:
        return None


def attach_shoulder_prop(row: dict, df15: pd.DataFrame | None = None,
                         high=None, low=None) -> dict:
    """Fill prop_* fields on the row. Never changes prices, stops, or targets."""
    empty = dict(prop_ls_time=None, prop_rs_time=None, prop_ls_height=None,
                 prop_rs_height=None, prop_class_cn=None, prop_text="肩头比例 —")
    try:
        if high is None and df15 is not None and "high" in df15.columns:
            high = df15["high"].to_numpy()
        if low is None and df15 is not None and "low" in df15.columns:
            low = df15["low"].to_numpy()
        if high is None or low is None:
            row.update(empty)
            attach_chart_refs(row, df15, high=high, low=low)
            return row
        m = shoulder_prop_metrics(high, low, row["L"], row["H"], row["R"],
                                  row["lt"], row["rt"], row["y1"], row["y2"])
        def rnd(x):
            return None if x is None else round(float(x), 4)
        ls_t, rs_t = rnd(m["prop_ls_time"]), rnd(m["prop_rs_time"])
        ls_h, rs_h = rnd(m["prop_ls_height"]), rnd(m["prop_rs_height"])
        cls = prop_class_cn(ls_t, rs_t, ls_h, rs_h)
        row["prop_ls_time"] = ls_t
        row["prop_rs_time"] = rs_t
        row["prop_ls_height"] = ls_h
        row["prop_rs_height"] = rs_h
        row["prop_class_cn"] = cls
        row["prop_text"] = prop_info_text(ls_t, rs_t, ls_h, rs_h, cls)
        if row.get("v6") and row.get("prop_score_text"):
            # v6 rows: the v6 proportion score (leg-to-leg, at the break) + confirmation x/3
            row["prop_text"] = f"{row['prop_score_text']}；{row.get('confirm_x3_text') or ''}".rstrip("；")
            row["prop_v6_note"] = None
        else:
            note = v6_pivot_note(row, df15, high, low)
            row["prop_v6_note"] = note
            if note:
                row["prop_text"] = row["prop_text"] + "；" + note
    except Exception:
        row.update(empty)
    attach_chart_refs(row, df15, high=high, low=low)
    return row


# Fibonacci trend-extension + dual neckline are display-only (not a filter, not used
# for sizing or exits). Definition matches research/tp/tp_sim.py / results_tp_mgmt.md:
#   A=head high, B=right-trough low (lowest low between H and RS), C=RS high;
#   fib_k = C - k*(A-B), k in {1.0, 1.272, 1.618, 2.0}.
FIB_EXT_RATIOS = (("1.0", 1.0), ("1.272", 1.272), ("1.618", 1.618), ("2.0", 2.0))


def _finite_px(v):
    try:
        x = float(v)
        return x if np.isfinite(x) else None
    except (TypeError, ValueError):
        return None


def fib_ext_prices(head_high, trough_low, rs_high) -> dict | None:
    """Wu-Lang fib extension: RS_high - k*(H_high - right_trough_low). Display only."""
    try:
        a, b, c = float(head_high), float(trough_low), float(rs_high)
        span = a - b
        if not (np.isfinite(span) and np.isfinite(c) and span > 0):
            return None
        out = {}
        for name, k in FIB_EXT_RATIOS:
            px = c - k * span
            if not np.isfinite(px):
                return None
            out[name] = float(px)
        return out
    except (TypeError, ValueError):
        return None


def fib_info_text(ext: dict | None) -> str:
    if not ext:
        return "斐波那契扩展（只作参考）：—"
    parts = [f"{k}={fmt_px(ext[k])}" for k, _ in FIB_EXT_RATIOS if k in ext]
    return "斐波那契扩展（只作参考）：" + "｜".join(parts)


def attach_fib_ext(row: dict, df15: pd.DataFrame | None = None,
                   high=None, low=None) -> dict:
    """Fill fib_ext / fib_text. Never changes prices, stops, targets, or status."""
    ext = None
    try:
        if high is None and df15 is not None and "high" in getattr(df15, "columns", []):
            high = df15["high"].to_numpy()
        if low is None and df15 is not None and "low" in getattr(df15, "columns", []):
            low = df15["low"].to_numpy()
        Hh, R = int(row["H"]), int(row["R"])
        head_high = float(high[Hh]) if high is not None else None
        rs_high = float(high[R]) if high is not None else None
        y2 = row.get("y2")
        if y2 is None and low is not None:
            rt = row.get("rt")
            y2 = float(low[int(rt)]) if rt is not None else float(np.min(low[Hh:R + 1]))
        ext = fib_ext_prices(head_high, y2, rs_high)
    except Exception:
        ext = None
    row["fib_ext"] = ext
    row["fib_text"] = fib_info_text(ext)
    return row


def sloped_neck_now(row: dict) -> float | None:
    """Sloped neckline level already on the row (neck, else break_level, else neck at rt)."""
    for key in ("neck", "break_level"):
        v = _finite_px(row.get(key))
        if v is not None:
            return v
    try:
        return float(neck_at(row["lt"], row["y1"], row["rt"], row["y2"], int(row["rt"])))
    except Exception:
        return None


def attach_dual_neck(row: dict) -> dict:
    """Fill dual_neck_* fields. Meaningful only when neck_class_cn is 上翘/下斜.

    Horizontal line = the trough price will hit first on the way down:
      up-slope (y2>y1): horiz=y1 (lower); sloped breaks first, so tier1=sloped, tier2=y1.
      down-slope (y2<y1): horiz=y2 (higher) breaks first, so tier1=y2, tier2=sloped.
    Near-flat (the NECK_S2_FLAT band / class 平): tiers coincide, text says so.
    """
    try:
        y1, y2 = _finite_px(row.get("y1")), _finite_px(row.get("y2"))
        sloped = sloped_neck_now(row)
        cls = row.get("neck_class_cn")
        if cls is None and row.get("neck_s2") is not None:
            cls = neck_class_cn(row.get("neck_s2"))
        if y1 is None or y2 is None or sloped is None:
            row["dual_neck_tier1"] = None
            row["dual_neck_tier2"] = None
            row["dual_neck_text"] = "双颈线（只作参考）：—"
            return row
        if cls not in ("上翘", "下斜"):
            row["dual_neck_tier1"] = sloped
            row["dual_neck_tier2"] = sloped
            row["dual_neck_text"] = "双颈线（只作参考）：颈线近乎水平，双颈线基本重合"
            return row
        if cls == "上翘":
            t1, t2 = sloped, y1
            t1n, t2n = "斜颈线", "水平颈线"
            slope_word = "上翘"
        else:
            t1, t2 = y2, sloped
            t1n, t2n = "水平颈线", "斜颈线"
            slope_word = "下翘"
        ang = row.get("neck_angle_deg")
        if isinstance(ang, (int, float)) and np.isfinite(ang):
            slope_part = f"颈线{slope_word}约{float(ang):+.0f}°"
        else:
            slope_part = f"颈线{slope_word}"
        row["dual_neck_tier1"] = float(t1)
        row["dual_neck_tier2"] = float(t2)
        row["dual_neck_text"] = (
            f"双颈线（只作参考）：{slope_part}，"
            f"第一档 {t1n} {fmt_px(t1)} 先轻仓，"
            f"第二档 {t2n} {fmt_px(t2)} 破了再加仓，止损不变"
        )
        return row
    except Exception:
        row["dual_neck_tier1"] = None
        row["dual_neck_tier2"] = None
        row["dual_neck_text"] = "双颈线（只作参考）：—"
        return row


def attach_chart_refs(row: dict, df15: pd.DataFrame | None = None,
                      high=None, low=None) -> dict:
    """Fibonacci extensions + dual neckline. Display only; never changes trade fields."""
    attach_fib_ext(row, df15, high=high, low=low)
    attach_dual_neck(row)
    return row


def collect_ac_signals(symbol, df15, df1, recs=None):
    if recs is None:
        recs = scan_line(symbol, df15, BAR_15, df1, BAR_1H)
    out = []
    for rec in recs:
        sig = rec.get("sig_breakout")
        if sig is None or not rec.get("q_breakout"):
            continue
        if not measured_ok(sig):
            continue
        out.append(sig)
    return out


def live_entries(symbol, df15, df1, sigs, now: pd.Timestamp,
                 status: str = "可入场", extras: list[dict] | None = None) -> list[dict]:
    """Live gate shared by formal (可入场) and near-miss (观察) signals.

    Same freshness / price-between-stop-and-T1 / R:R>=RR_MIN / 1H veto for both tiers.
    """
    if not len(df15):
        return []
    h15 = df15["high"].to_numpy()
    l15 = df15["low"].to_numpy()
    c15 = df15["close"].to_numpy()
    t15 = df15["dt"]
    last_ts = _ts(t15.iloc[-1])
    cur = float(c15[-1])
    found = []
    for k, sig in enumerate(sigs):
        et = _ts(sig.entry_time)
        # freshness: official entry not older than ENTRY_FRESH_BARS, or still the last bar
        age_bars = (last_ts - et) / BAR_15
        if age_bars > ENTRY_FRESH_BARS:
            continue
        if not (sig.stop > cur > sig.target):
            continue
        i0 = int(df15["dt"].searchsorted(et, side="left"))
        if i0 < len(df15):
            if float(np.max(h15[i0:])) >= sig.stop:
                continue
            if float(np.min(l15[i0:])) <= sig.target:
                continue
        rr_now = (cur - sig.target) / (sig.stop - cur) if sig.stop > cur else 0.0
        if rr_now < RR_MIN:
            continue
        if htf_bullish_at(df1, now, BAR_1H):
            continue
        lt, y1, rt, y2 = troughs(df15, sig.L, sig.H, sig.R)
        suggest = float(sig.entry_px) if age_bars <= 0 else cur
        row = {
            "symbol": symbol,
            "status": status,
            "tier": TIER_WATCH if status == STATUS_OBSERVE else TIER_FORMAL,
            "suggested_risk_pct": SUGGESTED_RISK_PCT if status == STATUS_OBSERVE else FORMAL_RISK_PCT,
            "L": int(sig.L), "H": int(sig.H), "R": int(sig.R),
            "lt": lt, "y1": y1, "rt": rt, "y2": y2,
            "L_time": to_shanghai(df15["dt"].iloc[sig.L]),
            "H_time": to_shanghai(df15["dt"].iloc[sig.H]),
            "R_time": to_shanghai(df15["dt"].iloc[sig.R]),
            "neck": float(sig.neck),
            "suggest_entry": suggest,
            "official_entry": float(sig.entry_px),
            "official_entry_time": to_shanghai(et),
            "stop": float(sig.stop),
            "target_1h": float(sig.target),
            "target_15h": float(sig.target15),
            "current": cur,
            "rr": float(rr_now),
            "dist_stop_pct": 100.0 * (sig.stop - cur) / cur,
            "dist_t1_pct": 100.0 * (cur - sig.target) / cur,
            "note": (
                "破位下一根已开盘/刚收盘，官方入场价可用。"
                if age_bars <= 1 else
                "官方入场已过若干根，价格仍夹在止损与 1.0H 之间，结构未死。"
            ),
        }
        if extras is not None:
            row.update(extras[k])
            if status == STATUS_OBSERVE:
                row["note"] = (
                    f"观察档（未验证）：差一条——{extras[k].get('missed_text', '')}。建议风险 0.5%，自行判断。"
                    + row["note"]
                )
        attach_neck_slope(row, df15)
        attach_shoulder_prop(row, df15)
        found.append(row)
    return found


def live_observe(symbol, df15, df1, recs, now: pd.Timestamp) -> list[dict]:
    """Near-miss『观察』rows (hs_nearmiss_meta.json). Not validated; suggested risk 0.5%."""
    nm = scan_nearmiss(symbol, df15, BAR_15, df1, BAR_1H, recs=recs)
    if not nm:
        return []
    sigs = [w["sig"] for w in nm]
    extras = [{
        "missed_condition": w["miss"],
        "missed_condition_cn": w["miss_cn"],
        "missed_value": round(float(w["value"]), 4),
        "missed_by": None if w["miss_amount"] is None else round(float(w["miss_amount"]), 4),
        "missed_text": w["miss_text"],
    } for w in nm]
    return live_entries(symbol, df15, df1, sigs, now, status=STATUS_OBSERVE, extras=extras)


def _break_level_of(sig, df15) -> float | None:
    """Neckline break level at the official break bar (limit price for a retest)."""
    try:
        lt, y1, rt, y2 = troughs(df15, sig.L, sig.H, sig.R)
        atrv = df15["atr"].to_numpy(dtype=float)
        t = int(sig.break_i)
        if t < 0 or t >= len(atrv) or not np.isfinite(atrv[t]):
            return None
        _, _, _, _, brk, _, _ = levels_at(lt, y1, rt, y2, t, atrv[t])
        return float(brk)
    except Exception:
        return None


def collect_lowrr_breakouts(recs) -> list:
    """Formal A+C breaks that exist but fail measured R:R at the next-bar open (silent-drop case)."""
    out = []
    for rec in recs or []:
        sig = rec.get("sig_breakout")
        if sig is None or not rec.get("q_breakout"):
            continue
        if measured_ok(sig):
            continue
        out.append(sig)
    return out


def live_retest(symbol, df15, df1, sigs, now: pd.Timestamp,
                extras: list[dict] | None = None, *,
                tier: str = TIER_FORMAL, suggested_risk_pct: float = FORMAL_RISK_PCT,
                break_levels: list[float] | None = None) -> list[dict]:
    """Post-break row when close/next-open R:R < RR_MIN but R:R at the break level is still >= RR_MIN.

    Limit entry = break level. Same freshness window and stop/T1 invalidation as live_entries.
    Does not require current-price R:R >= RR_MIN, and does not drop if price already tagged brk
    (that would have filled the limit). Tier/risk stay those of the underlying pattern.
    """
    if not len(df15):
        return []
    h15 = df15["high"].to_numpy()
    l15 = df15["low"].to_numpy()
    c15 = df15["close"].to_numpy()
    t15 = df15["dt"]
    last_ts = _ts(t15.iloc[-1])
    cur = float(c15[-1])
    found = []
    for k, sig in enumerate(sigs):
        et = _ts(sig.entry_time)
        age_bars = (last_ts - et) / BAR_15
        if age_bars > ENTRY_FRESH_BARS:
            continue
        brk = break_levels[k] if break_levels is not None else _break_level_of(sig, df15)
        if brk is None:
            continue
        stop, t1, t2 = float(sig.stop), float(sig.target), float(sig.target15)
        if not (stop > brk > t1 and t2 > 0):
            continue
        rr_brk = (brk - t1) / (stop - brk)
        if rr_brk < RR_MIN:
            continue
        i0 = int(getattr(sig, "break_i", -1))
        if i0 < 0:
            i0 = int(df15["dt"].searchsorted(et, side="left"))
        if i0 < len(df15):
            if float(np.max(h15[i0:])) >= stop or float(np.min(l15[i0:])) <= t1:
                continue
        if htf_bullish_at(df1, now, BAR_1H):
            continue
        lt, y1, rt, y2 = troughs(df15, sig.L, sig.H, sig.R)
        valid_until = et + ENTRY_FRESH_BARS * BAR_15
        try:
            break_sh = to_shanghai(_ts(t15.iloc[int(sig.break_i)]))
        except Exception:
            break_sh = None
        row = {
            "symbol": symbol,
            "status": STATUS_RETEST,
            "tier": tier,
            "suggested_risk_pct": suggested_risk_pct,
            "L": int(sig.L), "H": int(sig.H), "R": int(sig.R),
            "lt": lt, "y1": y1, "rt": rt, "y2": y2,
            "L_time": to_shanghai(df15["dt"].iloc[sig.L]),
            "H_time": to_shanghai(df15["dt"].iloc[sig.H]),
            "R_time": to_shanghai(df15["dt"].iloc[sig.R]),
            "neck": float(sig.neck),
            "break_level": float(brk),
            "break_bar_shanghai": break_sh,
            "suggest_entry": float(brk),
            "official_entry": float(brk),
            "official_entry_time": to_shanghai(et),
            "stop": stop,
            "target_1h": t1,
            "target_15h": t2,
            "current": cur,
            "rr": float(rr_brk),
            "dist_stop_pct": 100.0 * (stop - brk) / brk,
            "dist_t1_pct": 100.0 * (brk - t1) / brk,
            "valid_until_shanghai": to_shanghai(valid_until),
            "note": (
                f"15m 已收盘跌破颈线，但按收盘价追的盈亏比不足 {RR_MIN:.1f}；在 {fmt_px(brk)} 附近挂限价空单等回踩，"
                f"有效至 {to_shanghai(valid_until)}，过期撤单。"
            ),
        }
        if extras is not None:
            row.update(extras[k])
            if tier == TIER_WATCH:
                row["note"] = (
                    f"观察档（未验证）：差一条——{extras[k].get('missed_text', '')}。"
                    f"建议风险 0.5%，自行判断。" + row["note"]
                )
        attach_neck_slope(row, df15)
        attach_shoulder_prop(row, df15)
        found.append(row)
    return found


def live_observe_retest(symbol, df15, df1, recs, now: pd.Timestamp) -> list[dict]:
    """Near-miss breaks that fail measured R:R: same retest row, observe tier / 0.5% risk."""
    nm = scan_nearmiss(symbol, df15, BAR_15, df1, BAR_1H, recs=recs, rr_mode="low")
    if not nm:
        return []
    sigs = [w["sig"] for w in nm]
    extras = [{
        "missed_condition": w["miss"],
        "missed_condition_cn": w["miss_cn"],
        "missed_value": round(float(w["value"]), 4),
        "missed_by": None if w["miss_amount"] is None else round(float(w["miss_amount"]), 4),
        "missed_text": w["miss_text"],
    } for w in nm]
    return live_retest(symbol, df15, df1, sigs, now, extras=extras,
                       tier=TIER_WATCH, suggested_risk_pct=SUGGESTED_RISK_PCT)


def merge_tiers(entries: list[dict], observes: list[dict]) -> list[dict]:
    """Formal keeps priority: drop an 观察/观察回踩 row if the same symbol already has a formal row."""
    formal_syms = {r["symbol"] for r in entries}
    return [r for r in observes if r["symbol"] not in formal_syms]


def watch_to_row(w: dict, df15: pd.DataFrame) -> dict:
    lt, y1, rt, y2 = troughs(df15, w["L"], w["H"], w["R"])
    atr_r = float(df15["atr"].to_numpy()[w["R"]])
    stop_est = float(w["rs_high"]) + 0.5 * atr_r if np.isfinite(atr_r) else None
    cur = float(w["current"])
    rr = None
    if stop_est is not None and stop_est > cur > w["target"]:
        rr = (cur - w["target"]) / (stop_est - cur)
    row = {
        "symbol": w["symbol"],
        "status": "观望",
        "tier": TIER_FORMAL,
        "suggested_risk_pct": FORMAL_RISK_PCT,
        "L": int(w["L"]), "H": int(w["H"]), "R": int(w["R"]),
        "lt": lt, "y1": y1, "rt": rt, "y2": y2,
        "L_time": w["L_time"], "H_time": w["H_time"], "R_time": w["R_time"],
        "neck": float(w["neck"]),
        "suggest_entry": None,
        "official_entry": None,
        "official_entry_time": None,
        "stop": stop_est,
        "target_1h": float(w["target"]),
        "target_15h": float(w["target15"]),
        "current": cur,
        "rr": rr,
        "dist_stop_pct": None if stop_est is None else 100.0 * (stop_est - cur) / cur,
        "dist_t1_pct": 100.0 * (cur - w["target"]) / cur if w["target"] else None,
        "note": f"右肩已确认，距破位等待窗结束还剩 {w['bars_left']} 根 15m。等待有效跌破后下一根开盘，不要提前空。",
    }
    attach_neck_slope(row, df15)
    return attach_shoulder_prop(row, df15)


# ---------------------------------------------------------------------------
# Chart-only indicator confirmation (cosmetic). Does NOT affect signal selection,
# the webhook payload, or the journal. 2026-11-12, per 三栋: shoulders/head are
# defined by PRICE only (the scanner's own LS/H/RS); RSI / MACD hist / volume are
# read AT those pivots to confirm or show divergence -- never to find pivots.
MOM_WIN = 2          # indicator value = max within +/-2 bars of the price pivot (indicators lag a little)


def pivot_confirmation(df15: pd.DataFrame, L: int, Hh: int, R: int) -> dict:
    """Indicator readings at the scanner's own LS / H / RS pivots.

    rsi / hist: max of RSI14 / MACD hist(12,26,9) within +/-MOM_WIN bars of the pivot.
    vol: 3-bar mean volume around the pivot (same vol_part the scanner uses).
    Divergence at head vs LS (head price is higher by construction): RSI / hist / vol lower than at LS.
    vol_stepdown: LS > H > RS.  Values may be None when data is missing. Never raises.
    """
    n = len(df15)
    out = {"pivots": {}, "div": {"rsi": None, "hist": None, "vol": None}, "vol_stepdown": None}
    try:
        def col(name):
            return df15[name].to_numpy(dtype=float) if name in df15 else np.full(n, np.nan)
        rsi, mh, vol, hi = col("rsi"), col("macd_hist"), col("volume"), col("high")

        def pk(arr, p):
            seg = arr[max(0, p - MOM_WIN): min(n, p + MOM_WIN + 1)]
            seg = seg[np.isfinite(seg)]
            return float(seg.max()) if len(seg) else None

        def vp(p):
            seg = vol[max(0, p - 1): min(n, p + 2)]
            seg = seg[np.isfinite(seg)]
            return float(seg.mean()) if len(seg) else None

        for k, p in (("LS", L), ("H", Hh), ("RS", R)):
            p = int(p)
            ok = 0 <= p < n
            out["pivots"][k] = {"i": p, "price": float(hi[p]) if ok else None,
                                "rsi": pk(rsi, p) if ok else None, "hist": pk(mh, p) if ok else None,
                                "vol": vp(p) if ok else None}
        P = out["pivots"]
        for key in ("rsi", "hist", "vol"):
            a, b = P["LS"][key], P["H"][key]
            if a is not None and b is not None:
                out["div"][key] = bool(b < a)
        vl, vh, vr = P["LS"]["vol"], P["H"]["vol"], P["RS"]["vol"]
        if None not in (vl, vh, vr):
            out["vol_stepdown"] = bool(vl > vh > vr)
    except Exception as e:  # cosmetic only
        print(f"  pivot confirmation skipped: {type(e).__name__} {e}", flush=True)
    return out


def confirmation_text(conf: dict) -> str:
    """One-line Chinese summary, e.g. '头部背离(对左肩): RSI是 柱是 量否 | 量能递减 LS>H>RS: 否'."""
    def yn(v):
        return "?" if v is None else ("是" if v else "否")
    d = conf.get("div", {})
    return (f"头部背离(对左肩): RSI{yn(d.get('rsi'))} 柱{yn(d.get('hist'))} 量{yn(d.get('vol'))}"
            f" | 量能递减 LS>H>RS: {yn(conf.get('vol_stepdown'))}")


def _confirm_yn(v) -> str:
    return "?" if v is None else ("是" if v else "否")


def _fmt_confirm_vol(v) -> str:
    """Display helper for confirmation 3-bar mean volume. Not a new volume definition."""
    if v is None:
        return "—"
    try:
        x = float(v)
    except (TypeError, ValueError):
        return "—"
    if not np.isfinite(x):
        return "—"
    if abs(x) >= 1000:
        return f"{x:,.0f}"
    return f"{x:.4f}"


def _fmt_confirm_rsi(v) -> str:
    if v is None or not (isinstance(v, (int, float)) and np.isfinite(v)):
        return "—"
    return f"{float(v):.1f}"


def _fmt_confirm_macd(v) -> str:
    """Same significant-digit style as existing MACD pivot markers ({:.3g})."""
    if v is None or not (isinstance(v, (int, float)) and np.isfinite(v)):
        return "—"
    return f"{float(v):.3g}"


def volume_panel_eval_text(conf: dict, df=None, row=None, last_closed=None) -> str:
    """Volume-panel evaluation: primary advance-segment + V_HD plus contrast.

    Contrast (对照，峰位 3 根均量) still uses pivot_confirmation 3-bar means and
    the existing div['vol'] / vol_stepdown flags. Those calculations are not
    replaced. Primary 口径 is the inclusive up-wave / neck-valley sums, with
    head-decline V_HD listed separately and not merged into VH or VR.
    Display only; never a notify gate. Wording follows the 2026-12-01 20:28
    revised spec (no 「右肩对头量能背离」; head-decline vs RS is not 背离).
    """
    return VAO.volume_panel_text(conf, df=df, row=row, last_closed=last_closed)


def rsi_panel_eval_text(conf: dict) -> str:
    """RSI-panel evaluation. Head vs LS uses existing div['rsi']; RS is decay/danger, not 背离."""
    import volume_score_annotate as VSA
    return VSA.rsi_macd_panel_verdicts(conf, "rsi")["text"]


def macd_panel_eval_text(conf: dict) -> str:
    """MACD-panel evaluation. Head vs LS uses existing div['hist']; RS is decay/danger, not 背离."""
    import volume_score_annotate as VSA
    return VSA.rsi_macd_panel_verdicts(conf, "hist")["text"]


def neckline_side_text(row: dict) -> str:
    """Neckline-side label: tilt word from existing neck_class_cn, degree is standard angle.

    Does not use s2 or the old visual '图上约' angle as the degree shown.
    """
    cls = (row or {}).get("neck_class_cn") or "—"
    std = None
    try:
        std = NSP.rounded_standard_angle_from_row(row)
    except Exception:
        std = (row or {}).get("neck_standard_angle_deg")
    if std is None or not (isinstance(std, (int, float)) and np.isfinite(std)):
        degs = "—"
    else:
        degs = f"{float(std):+.1f}°"
    return f"{cls} {degs}"


def _draw_momentum(ax, ax_rsi, ax_mh, df15, idx, row, h):
    """Draw RSI / MACD-hist panels; annotate values only at the scanner's LS/H/RS. Never raises."""
    try:
        n = len(df15)
        rsi = df15["rsi"].to_numpy(dtype=float) if "rsi" in df15 else np.full(n, np.nan)
        mh = df15["macd_hist"].to_numpy(dtype=float) if "macd_hist" in df15 else np.full(n, np.nan)
        ax_rsi.plot(idx, rsi[idx], color="#6a4c93", lw=1.0)
        for lv, ls in ((70, ":"), (50, "-"), (30, ":")):
            ax_rsi.axhline(lv, color="grey", lw=0.6, ls=ls)
        ax_rsi.set_ylabel("RSI14", fontsize=8)
        ax_rsi.grid(True, alpha=0.2)
        mhi = np.nan_to_num(mh[idx])
        ax_mh.bar(idx, mhi, color=np.where(mhi >= 0, "#2a9d8f", "#c1121f"), width=0.8)
        ax_mh.axhline(0, color="grey", lw=0.6)
        if "macd" in df15.columns:
            ax_mh.plot(idx, df15["macd"].to_numpy(dtype=float)[idx],
                       color="#1d3557", lw=1.0, label="DIF")
        if "macd_sig" in df15.columns:
            ax_mh.plot(idx, df15["macd_sig"].to_numpy(dtype=float)[idx],
                       color="#e76f51", lw=1.0, label="DEA")
        ax_mh.set_ylabel("MACD", fontproperties=FONT, fontsize=8)
        ax_mh.grid(True, alpha=0.2)
        finite_hist = [float(v) for v in mhi if np.isfinite(v)]
        if finite_hist:
            lo_h, hi_h = min(finite_hist), max(finite_hist)
            pad_h = max((hi_h - lo_h) * 0.22, 1e-9)
            ax_mh.set_ylim(lo_h - pad_h, hi_h + pad_h)
        if "macd" in df15.columns or "macd_sig" in df15.columns:
            ax_mh.legend(fontsize=7, loc="upper left")
        conf = pivot_confirmation(df15, int(row["L"]), int(row["H"]), int(row["R"]))
        cols = {"LS": "#457b9d", "H": "#e9c46a", "RS": "#e76f51"}
        for k, pv in conf["pivots"].items():
            p = pv["i"]
            if not (idx[0] <= p <= idx[-1]):
                continue
            if pv["rsi"] is not None:
                ax_rsi.scatter([p], [pv["rsi"]], s=22, color=cols[k], zorder=5, edgecolors="k", linewidths=0.3)
                ax_rsi.annotate(f"{k} {pv['rsi']:.1f}", (p, pv["rsi"]), xytext=(0, 5), textcoords="offset points",
                                ha="center", fontsize=7, color="k")
            if pv["hist"] is not None:
                ax_mh.scatter([p], [pv["hist"]], s=22, color=cols[k], zorder=5, edgecolors="k", linewidths=0.3)
                try:
                    import chart_payload_spec as CPS
                    CPS.annotate_macd_pivot(ax_mh, p, pv["hist"], k, gid=f"hs_macd_pivot:{k}")
                except Exception:
                    yoff = 11 if float(pv["hist"]) >= 0 else -13
                    ax_mh.annotate(
                        f"{k} {pv['hist']:.3g}", (p, pv["hist"]), xytext=(0, yoff),
                        textcoords="offset points", ha="center",
                        va=("bottom" if float(pv["hist"]) >= 0 else "top"),
                        fontsize=7, color="k",
                        bbox=dict(boxstyle="round,pad=0.12", facecolor="white", edgecolor="none", alpha=0.88),
                    )
        # LS->H: existing confirmation (red if head indicator < LS, else grey). Not a new formula.
        # H->RS: shallow alignment only, not a new divergence rule.
        P = conf["pivots"]
        for axx, key in ((ax_rsi, "rsi"), (ax_mh, "hist")):
            a, b = P["LS"][key], P["H"][key]
            iL, iH, iR = P["LS"]["i"], P["H"]["i"], P["RS"]["i"]
            if a is not None and b is not None and idx[0] <= iL and iH <= idx[-1]:
                ln = axx.plot([iL, iH], [a, b], color="#c1121f" if b < a else "grey",
                              lw=0.9, ls="--", zorder=4)[0]
                ln.set_gid(f"hs_div_ls_h:{key}")
            c = P["RS"][key]
            if b is not None and c is not None and idx[0] <= iH and iR <= idx[-1]:
                ln = axx.plot([iH, iR], [b, c], color="#6c757d", lw=0.8, ls=":", zorder=3)[0]
                ln.set_gid(f"hs_align_h_rs:{key}")
        # Short disclaimer on the indicator panel; do not put a long
        # "RSI背离√" / "头部背离..." sentence on the price panel.
        ax_rsi.text(
            0.01, 0.06, READONLY_INDICATOR_NOTE,
            transform=ax_rsi.transAxes, fontproperties=FONT, fontsize=7.5, color="#333",
            zorder=6,
        )
        ax_rsi.texts[-1].set_gid("hs_readonly_indicator_note")
        # Panel evaluations (same confirmation 口径). Drawing only; not a hard gate.
        rsi_lab = rsi_panel_eval_text(conf)
        rsi_div = (conf.get("div") or {}).get("rsi")
        ax_rsi.text(
            0.99, 0.94, rsi_lab,
            transform=ax_rsi.transAxes, fontproperties=FONT, fontsize=7.0,
            color=("#c1121f" if rsi_div else "#333"),
            ha="right", va="top", zorder=6,
        )
        ax_rsi.texts[-1].set_gid("hs_rsi_panel_eval")
        macd_lab = macd_panel_eval_text(conf)
        macd_div = (conf.get("div") or {}).get("hist")
        ax_mh.text(
            0.99, 0.94, macd_lab,
            transform=ax_mh.transAxes, fontproperties=FONT, fontsize=7.0,
            color=("#c1121f" if macd_div else "#333"),
            ha="right", va="top", zorder=6,
        )
        ax_mh.texts[-1].set_gid("hs_macd_panel_eval")
        return conf
    except Exception as e:  # cosmetic only: never block an alert
        print(f"  momentum panel skipped: {type(e).__name__} {e}", flush=True)
        return None


BB_N, BB_K = 20, 2.0   # Bollinger(20,2) on close -- chart reference only (三栋: 中轨是参考)
VOL_MA_N = 20


def bollinger(df15: pd.DataFrame, n: int = BB_N, k: float = BB_K):
    """(mid, upper, lower) arrays; NaN where not enough data. Never raises."""
    c = pd.Series(df15["close"].to_numpy(dtype=float)) if "close" in df15 else pd.Series(np.full(len(df15), np.nan))
    mid = c.rolling(n, min_periods=n).mean()
    sd = c.rolling(n, min_periods=n).std(ddof=0)
    return mid.to_numpy(), (mid + k * sd).to_numpy(), (mid - k * sd).to_numpy()


def _draw_bollinger(ax, df15, idx):
    """Bollinger mid (solid) + bands (light) on the price panel. Drawing only; never raises."""
    try:
        mid, up, lo = bollinger(df15)
        ax.fill_between(idx, lo[idx], up[idx], color="#8d99ae", alpha=0.08, lw=0, zorder=0)
        ax.plot(idx, up[idx], color="#8d99ae", lw=0.7, ls="--", alpha=0.7, zorder=1)
        ax.plot(idx, lo[idx], color="#8d99ae", lw=0.7, ls="--", alpha=0.7, zorder=1)
        ax.plot(idx, mid[idx], color="#f4a261", lw=1.1, zorder=1, label="布林中轨 BB20")
    except Exception as e:  # cosmetic only
        print(f"  bollinger skipped: {type(e).__name__} {e}", flush=True)



def _break_bar_index(df15, row):
    """Resolve the official break-bar index for volume annotation. Drawing only."""
    if row.get("break_i") is not None:
        try:
            i = int(row["break_i"])
            if 0 <= i < len(df15):
                return i
        except (TypeError, ValueError):
            pass
    sh = row.get("break_bar_shanghai")
    if sh and "dt" in df15.columns:
        for i in range(len(df15)):
            try:
                if to_shanghai(df15["dt"].iloc[i]) == sh:
                    return i
            except Exception:
                continue
    return None


def break_vol_panel_text(row=None, vr=None, lam=None) -> str:
    """Volume-panel / notify wording for break-bar volume vs 1.5× MA20."""
    import scan_v6 as _S6
    if lam is None:
        lam = (row or {}).get("vol_ratio_lam") or LAM
    if vr is None and row is not None:
        vr = row.get("vol_ratio")
    if row and row.get("break_vol_text"):
        # Reuse the canonical sentence; panel can be slightly shorter.
        short = row.get("break_vol_short")
        v = row.get("vol_ratio") if vr is None else vr
        if v is not None and short is not None:
            if short:
                return f"破位量比 {float(v):.2f}（未达 {float(lam):.1f} 倍 20 周期均量，破位量能不足）"
            return f"破位量比 {float(v):.2f}（已达到 {float(lam):.1f} 倍 20 周期均量）"
        return str(row["break_vol_text"])
    ann = _S6.break_vol_annotation(vr, lam=lam)
    if ann["break_vol_short"]:
        return f"破位量比 {ann['vol_ratio']:.2f}（未达 {ann['vol_ratio_lam']:.1f} 倍 20 周期均量，破位量能不足）"
    return f"破位量比 {ann['vol_ratio']:.2f}（已达到 {ann['vol_ratio_lam']:.1f} 倍 20 周期均量）"


def _draw_volume(ax_vol, df15, idx, row, adv=None):
    """Volume bars + light segment bands + staggered short labels. Drawing only."""
    try:
        import volume_score_annotate as VSA
        n = len(df15)
        v = df15["volume"].to_numpy(dtype=float) if "volume" in df15 else np.full(n, np.nan)
        o = df15["open"].to_numpy(dtype=float); c = df15["close"].to_numpy(dtype=float)
        vi = np.nan_to_num(v[idx])
        ax_vol.bar(idx, vi, color=np.where(c[idx] >= o[idx], "#2a9d8f", "#c1121f"), width=0.8, alpha=0.75, zorder=2)
        vmax = float(np.nanmax(vi)) if np.isfinite(vi).any() else 1.0
        segs = _volume_segments(adv)
        # Stagger short adjacent labels so they do not overlap.
        frac_cycle = [0.92, 0.70, 0.50, 0.86, 0.64, 0.44, 0.78]
        for i, seg in enumerate(segs):
            ia, ib = seg["start"], seg["end"]
            if ib < idx[0] or ia > idx[-1]:
                continue
            ax_vol.axvspan(ia - 0.5, ib + 0.5, color=seg["color"], alpha=0.13, zorder=0)
            mid = (ia + ib) / 2
            vol_s = VSA.fmt_wan(seg.get("volume")) if seg.get("volume") is not None else ""
            lab = f"{seg['label']}  {vol_s}".strip()
            yf = frac_cycle[i % len(frac_cycle)]
            txt = ax_vol.text(
                mid, vmax * yf, lab, ha="center", va="top",
                color=seg["color"], fontproperties=FONT, fontsize=7.5, zorder=5,
                bbox=dict(boxstyle="round,pad=0.12", facecolor="white", edgecolor="none", alpha=0.8),
            )
            txt.set_gid(f"hs_vol_band_label:{seg['key']}")
        # Keep a short T-5 break-vol mark (annotation only, never a veto).
        try:
            t_brk = _break_bar_index(df15, row)
            if t_brk is not None and idx[0] <= t_brk <= idx[-1]:
                vr = row.get("vol_ratio")
                short = break_vol_panel_text(row, vr=vr) if (vr is not None or row.get("break_vol_text")) else None
                if short:
                    y = float(v[t_brk]) if np.isfinite(v[t_brk]) else 0.0
                    an = ax_vol.annotate(
                        short, (t_brk, y),
                        xytext=(0, 8), textcoords="offset points",
                        ha="center", va="bottom", fontsize=6.5,
                        fontproperties=FONT, color=("#c1121f" if "不足" in short else "#1d3557"),
                        zorder=6,
                    )
                    an.set_gid("hs_break_vol_label")
        except Exception:
            pass
        ax_vol.set_ylabel("成交量", fontproperties=FONT, fontsize=8)
        ax_vol.set_ylim(0, vmax * 1.22 if vmax else 1)
        ax_vol.grid(True, alpha=0.2)
        ax_vol.yaxis.set_major_formatter(
            plt.FuncFormatter(lambda val, _p: f"{val/1e4:.0f}万" if val else "0")
        )
        for lab in ax_vol.get_yticklabels():
            lab.set_fontproperties(FONT)
    except Exception as e:  # cosmetic only
        print(f"  volume panel skipped: {type(e).__name__} {e}", flush=True)


def _draw_ratio_rows(ax_ratio, adv, conf):
    """Five comparison rows under the volume area, wording from spec section 4."""
    try:
        import volume_score_annotate as VSA
        ax_ratio.set_ylim(0, 1)
        ax_ratio.set_yticks([])
        ax_ratio.tick_params(left=False, labelleft=False)
        for sp in ax_ratio.spines.values():
            sp.set_visible(False)
        if not adv:
            ax_ratio.text(0.01, 0.5, "量能几比几  未核到", transform=ax_ratio.transAxes,
                          fontproperties=FONT, fontsize=8, color="#555", va="center")
            return
        comps = adv.get("comparisons") or VSA.five_comparisons(adv)
        rows = [comps["row1"], comps["row2"], comps["row3"], comps["row4"], comps["row5"]]
        colors = {
            VSA.BONUS_HEAD_LT_LS: "#2a9d8f",
            VSA.PENALTY_HEAD_GE_LS: "#c1121f",
            VSA.PENALTY_RS_NOT_BELOW_HEAD: "#c1121f",
            VSA.BONUS_RD_GT_HD: "#2a9d8f",
            VSA.NO_BONUS_RD: "#6c757d",
            VSA.PENALTY_REB_GE_RS: "#c1121f",
            VSA.BONUS_DN_MORE: "#2a9d8f",
            VSA.WARN_CONTINUE_REB: "#c1121f",
            VSA.UNFINISHED_OR_MISSING: "#6c757d",
            VSA.UNFINISHED_FIRST: "#6c757d",
            VSA.UNFINISHED_DOWN: "#6c757d",
            VSA.UNFINISHED_REBOUND: "#6c757d",
            VSA.MISSING: "#6c757d",
        }
        title = ax_ratio.text(
            0.0, 0.97, "量能几比几（只标注，不是通知门，未验证）",
            transform=ax_ratio.transAxes, fontproperties=FONT, fontsize=7.5,
            color="#555", ha="left", va="top",
        )
        title.set_gid("hs_ratio_title")
        for i, r in enumerate(rows):
            y = 0.78 - i * 0.145
            col = colors.get(r.get("verdict"), "#222")
            txt = ax_ratio.text(
                0.0, y, r["text"], transform=ax_ratio.transAxes,
                fontproperties=FONT, fontsize=7.6, color=col, va="center", ha="left",
            )
            txt.set_gid(f"hs_ratio_row:{i+1}")
        if conf:
            cl = VSA.contrast_one_line(conf)
            ct = ax_ratio.text(
                1.0, 0.02, cl, transform=ax_ratio.transAxes,
                fontproperties=FONT, fontsize=6.6, color="#666", va="bottom", ha="right",
            )
            ct.set_gid("hs_vol_contrast_3bar")
        ax_ratio.texts[0].set_gid("hs_ratio_rows")
        title.set_gid("hs_ratio_title")
        # Dedicated gid for tests looking up the volume-panel evaluation text.
        ev = ax_ratio.text(
            0.0, -0.02, comps["text"], transform=ax_ratio.transAxes,
            fontproperties=FONT, fontsize=1, color="none", va="top", ha="left",
        )
        ev.set_gid("hs_vol_panel_eval")
    except Exception as e:
        print(f"  ratio rows skipped: {type(e).__name__} {e}", flush=True)


def _draw_horizontal_neck(ax, row, right):
    """Dashed horizontal neckline at the first-hit trough. Drawing only; never raises."""
    try:
        y1, y2 = _finite_px(row.get("y1")), _finite_px(row.get("y2"))
        if y1 is None or y2 is None:
            return
        if y2 > y1:
            horiz, x0 = y1, int(row["lt"])
        else:
            horiz, x0 = y2, int(row.get("rt", row["lt"]))
        ax.plot([x0, right], [horiz, horiz], color="#3a86ff", ls="--", lw=1.15,
                zorder=4, label="水平颈线")
    except Exception as e:
        print(f"  horizontal neck skipped: {type(e).__name__} {e}", flush=True)


def _draw_fib_ext(ax, row, left, right, R):
    """Full-width horizontal fib extension lines on the price panel. Reference only."""
    del R  # kept in the signature for call-site compatibility
    try:
        ext = row.get("fib_ext")
        if not ext:
            return
        y0, y1_ = ax.get_ylim()
        lo_lim = y0 - 0.8 * (y1_ - y0)
        color = "#6d597a"
        for name, _k in FIB_EXT_RATIOS:
            px = ext.get(name)
            if px is None or not np.isfinite(float(px)) or float(px) < lo_lim:
                continue
            px = float(px)
            ln = ax.plot([left, right], [px, px], color=color, ls="--", lw=0.9, zorder=1)[0]
            ln.set_gid(f"hs_fib_ext:{name}")
            an = ax.annotate(
                f"Fib {name} {fmt_px(px)}", (right, px),
                xytext=(-2, 2), textcoords="offset points",
                ha="right", va="bottom", fontsize=7, color=color,
                fontproperties=FONT, zorder=6,
            )
            an.set_gid(f"hs_fib_ext_label:{name}")
    except Exception as e:
        print(f"  fib ext skipped: {type(e).__name__} {e}", flush=True)


def _draw_neckline_tilt_label(ax, row, right):
    """Write 上翘/下斜/平 and the standard-angle degrees beside the neckline. Drawing only."""
    try:
        if row.get("neck_s2") is None and row.get("neck_class_cn") is None:
            return
        NSP.attach_standard_angle(row)
        lab = neckline_side_text(row)
        lt, y1, rt, y2 = int(row["lt"]), float(row["y1"]), int(row["rt"]), float(row["y2"])
        right = int(right)
        if right > rt:
            x = rt + max(1, int(round(0.18 * (right - rt))))
            x = min(x, right)
        else:
            x = rt
        y = float(neck_at(lt, y1, rt, y2, x))
        an = ax.annotate(
            lab, (x, y), xytext=(6, 8), textcoords="offset points",
            ha="left", va="bottom", fontsize=8, color="#1d3557",
            fontproperties=FONT, zorder=7,
        )
        an.set_gid("hs_neckline_tilt_label")
    except Exception as e:
        print(f"  neckline tilt label skipped: {type(e).__name__} {e}", flush=True)



CHART_IDX_KEYS = ("L", "H", "R", "lt", "rt")


def _json_safe(v):
    return json.loads(json.dumps(v, ensure_ascii=False, default=str))


def chart_spec(df: pd.DataFrame, row: dict, tf: str = "15m", title_extra: str = "", tf_label: str = "15m") -> dict:
    """Everything render_from_payload.py needs to redraw this chart on another host.

    Bar indices are stored as bar open times (UTC ms) so a re-fetched frame can be re-aligned.
    """
    if "open_time" in df.columns:
        ot = df["open_time"].to_numpy(dtype="int64")
    else:
        ot = (pd.to_datetime(df["dt"], utc=True).astype("int64") // 1_000_000).to_numpy()

    def t(i):
        return int(ot[int(i)])

    spec = {
        "v": 1, "tf": tf, "tf_label": tf_label, "title_extra": title_extra,
        "n_bars": int(len(df)), "first_open_ms": t(0), "last_open_ms": t(len(df) - 1),
        "idx_ms": {k: t(row[k]) for k in CHART_IDX_KEYS if k in row and row[k] is not None},
        "y1": float(row["y1"]), "y2": float(row["y2"]),
    }
    if row.get("break_i") is not None:
        try:
            spec["idx_ms"]["break_i"] = t(row["break_i"])
        except Exception:
            pass
    other = row.get("_nested_other")
    if other:
        spec["other_idx_ms"] = {k: t(other[k]) for k in CHART_IDX_KEYS}
        spec["other_y"] = [float(other["y1"]), float(other["y2"])]
    spec["row"] = _json_safe({k: v for k, v in row.items()
                              if k not in CHART_IDX_KEYS + ("y1", "y2", "chart", "chart_spec", "break_i")
                              and not k.startswith("_")})
    return spec



# ---------------------------------------------------------------------------
# Chart annotation (filed 2026-11-27): drawing only. Does not pick peaks,
# change neck anchors, or alter notify / quality / LAM gates.
# ---------------------------------------------------------------------------

READONLY_INDICATOR_NOTE = "只读指标，不定肩"
HS_POLYLINE_KEYS = ("L", "lt", "H", "rt", "R")
HS_PREFERRED_SET_NOTE = "更对称的参考套"
# Long phrases that must not stand in for divergence graphics on the price panel.
HS_PRICE_PANEL_FORBIDDEN_PHRASES = (
    "RSI背离√",
    "MACD柱背离√",
    "确认(只读指标,不定肩):",
    "头部背离(对左肩):",
)



def strip_divergence_prose(text: str) -> str:
    """Drop long confirmation/divergence sentences from chart copy only.

    Payload fields such as confirm_x3_text / prop_text on the row are left intact.
    """
    if not text:
        return ""
    out_lines = []
    for line in str(text).splitlines():
        parts, buf = [], ""
        for ch in line:
            buf += ch
            if ch in "；;":
                parts.append(buf)
                buf = ""
        if buf:
            parts.append(buf)
        kept = []
        for part in parts:
            if any(phrase in part for phrase in HS_PRICE_PANEL_FORBIDDEN_PHRASES):
                continue
            if "确认" in part and "/3" in part and ("RSI背离" in part or "MACD柱背离" in part):
                continue
            kept.append(part)
        line2 = "".join(kept).strip(" ；;")
        if line2:
            out_lines.append(line2)
    return "\n".join(out_lines)


def hs_polyline_vertices(row, high=None, low=None):
    """Return (xs, ys) in order L→lt→H→rt→R from the given v6 points.

    Peak y uses high[L/H/R] when provided. Trough y is the structure's y1/y2
    neck anchors, never recomputed to fit a later self-drawn peak.
    This function does not re-pick any pivot. `low` is unused (API symmetry).
    """
    del low  # anchors come from y1/y2, not a fresh low-window search
    for k in HS_POLYLINE_KEYS:
        if row.get(k) is None:
            raise KeyError(f"hs_polyline_vertices missing v6 point {k}")
    L, lt, Hh, rt, R = (int(row[k]) for k in HS_POLYLINE_KEYS)
    xs = [L, lt, Hh, rt, R]

    def _peak(i, stored_keys=()):
        if high is not None and 0 <= i < len(high) and np.isfinite(high[i]):
            return float(high[i])
        for key in stored_keys:
            v = row.get(key)
            if v is not None and np.isfinite(float(v)):
                return float(v)
        raise ValueError(f"no peak price for index {i}")

    yL = _peak(L, ("ls_high",))
    yH = _peak(Hh, ("head_high", "H_high"))
    yR = _peak(R, ("rs_high",))
    y1 = float(row["y1"])
    y2 = float(row["y2"])
    return xs, [yL, y1, yH, y2, yR]


def hs_trough_points(row):
    """The two callback lows (lt, y1) and (rt, y2) used as neck anchors."""
    return ((int(row["lt"]), float(row["y1"])), (int(row["rt"]), float(row["y2"])))


def hs_neck_vertices(row, right):
    """Neckline through this set's lt/y1 and rt/y2, extended to `right`."""
    lt, y1, rt, y2 = int(row["lt"]), float(row["y1"]), int(row["rt"]), float(row["y2"])
    xs = [int(lt), int(rt), int(right)]
    ys = [float(neck_at(lt, y1, rt, y2, x)) for x in xs]
    return xs, ys


def _hs_set_from_row(row, *, wave_label=None, preferred_ref=True, structure_id=None):
    s = {
        "L": int(row["L"]), "lt": int(row["lt"]), "H": int(row["H"]),
        "rt": int(row["rt"]), "R": int(row["R"]),
        "y1": float(row["y1"]), "y2": float(row["y2"]),
        "wave_label": wave_label if wave_label is not None else (row.get("wave_label") or ""),
        "preferred_ref": bool(preferred_ref),
        "structure_id": structure_id if structure_id is not None else row.get("structure_id"),
    }
    for key in ("ls_high", "head_high", "H_high", "rs_high"):
        if row.get(key) is not None:
            s[key] = float(row[key])
    return s


def hs_chart_structure_sets(row):
    """One drawing set per qualified left shoulder on the same H+R.

    Multiple same_hr_ls structures are never merged into a single polyline.
    The more-symmetric reference set is the one already marked preferred_ref
    (or same_hr_ls_preferred_structure_id); this function only reads those flags.
    """
    structs = list(row.get("same_hr_ls_structures") or [])
    valid = []
    for raw in structs:
        try:
            if all(raw.get(k) is not None for k in (*HS_POLYLINE_KEYS, "y1", "y2")):
                valid.append(raw)
        except Exception:
            continue
    if len(valid) >= 2:
        pref_id = row.get("same_hr_ls_preferred_structure_id")
        any_pref = any(bool(s.get("preferred_ref")) for s in valid)
        out = []
        for raw in valid:
            preferred = bool(raw.get("preferred_ref"))
            if not any_pref and pref_id and raw.get("structure_id") == pref_id:
                preferred = True
            out.append(_hs_set_from_row(
                raw, wave_label=raw.get("wave_label") or "",
                preferred_ref=preferred, structure_id=raw.get("structure_id"),
            ))
        if out and not any(s["preferred_ref"] for s in out):
            out[0]["preferred_ref"] = True
        return out
    if len(valid) == 1:
        raw = valid[0]
        return [_hs_set_from_row(
            raw, wave_label=raw.get("wave_label") or "单套",
            preferred_ref=True, structure_id=raw.get("structure_id"),
        )]
    return [_hs_set_from_row(row, wave_label="单套", preferred_ref=True)]


def _hs_set_caption(s, base, *, include_pref=False):
    parts = [base]
    wave = (s.get("wave_label") or "").strip()
    if wave and wave != "单套":
        parts.append(f"·{wave}")
    if include_pref and s.get("preferred_ref"):
        parts.append(f"（{HS_PREFERRED_SET_NOTE}）")
    return "".join(parts)


def _polyline_style(preferred: bool, *, nested_small: bool = False):
    if nested_small:
        return dict(color=NESTED_COLOR, lw=1.5, ls="-", zorder=5)
    if preferred:
        return dict(color="#e63946", lw=1.7, ls="-", zorder=5)
    return dict(color="#9d4edd", lw=1.25, ls="-", zorder=4, alpha=0.9)


def _neckline_style(preferred: bool, *, nested_small: bool = False, label=None):
    if nested_small:
        return dict(color=NESTED_COLOR, lw=1.6, ls="-", zorder=4, label=label)
    if preferred:
        return dict(color="#1d3557", lw=1.6, ls="-", zorder=4, label=label)
    return dict(color="#5c6b73", lw=1.15, ls="--", zorder=3, label=label)


def _draw_hs_structure_overlay(ax, s, high, right, *, preferred, nested_small=False,
                               show_labels=True, multi=False,
                               polyline_label=None, neck_label=None, gid_kind=None):
    """Polyline through L→lt→H→rt→R, trough dots, and neckline. Drawing only."""
    xs, ys = hs_polyline_vertices(s, high=high)
    plabel = None
    if show_labels:
        plabel = polyline_label or _hs_set_caption(
            s, "头肩折线（经两回调低点）", include_pref=bool(multi and preferred),
        )
    sty = _polyline_style(preferred, nested_small=nested_small)
    ln = ax.plot(xs, ys, label=plabel, **sty)[0]
    if gid_kind:
        gid = f"hs_polyline:{gid_kind}"
    elif nested_small:
        gid = "hs_polyline:inner"
    else:
        gid = "hs_polyline:preferred" if preferred else "hs_polyline:companion"
    ln.set_gid(gid)
    txs = [int(s["lt"]), int(s["rt"])]
    tys = [float(s["y1"]), float(s["y2"])]
    sc = ax.scatter(txs, tys, s=36, color="#1d3557", zorder=6, edgecolors="w", linewidths=0.5)
    if gid_kind:
        sc.set_gid(f"hs_trough_dots:{gid_kind}")
    elif nested_small:
        sc.set_gid("hs_trough_dots:inner")
    else:
        sc.set_gid("hs_trough_dots:preferred" if preferred else "hs_trough_dots:companion")
    nxs, nys = hs_neck_vertices(s, right)
    nlabel = None
    if show_labels:
        if neck_label is not None:
            nlabel = neck_label
        elif nested_small:
            nlabel = "小颈线 (inner)"
        elif preferred and not multi:
            nlabel = "Neckline"
        else:
            nlabel = _hs_set_caption(
                s, "颈线（两低点并向右延伸）", include_pref=bool(multi and preferred),
            )
    nsty = _neckline_style(preferred, nested_small=nested_small, label=nlabel)
    nln = ax.plot(nxs, nys, **nsty)[0]
    if gid_kind:
        nln.set_gid(f"hs_neckline:{gid_kind}")
    elif nested_small:
        nln.set_gid("hs_neckline:inner")
    else:
        nln.set_gid("hs_neckline:preferred" if preferred else "hs_neckline:companion")
    return xs, ys


def _draw_chart_contrast_peaks(ax, row):
    """Optional demo-only shallow circles. Never used as the right shoulder."""
    items = row.get("_chart_contrast_peaks") or []
    for item in items:
        if not item or len(item) < 3:
            continue
        ix, px, lab = int(item[0]), float(item[1]), str(item[2])
        sc = ax.scatter([ix], [px], s=42, facecolors="none", edgecolors="#6c757d",
                        linewidths=1.1, zorder=7)
        sc.set_gid("hs_contrast_peak")
        an = ax.annotate(
            lab, (ix, px), xytext=(8, 12), textcoords="offset points",
            ha="left", color="#6c757d", fontsize=8, fontproperties=FONT, zorder=8,
        )
        an.set_gid("hs_contrast_peak_label")


def official_entry_rr(row: dict) -> float | None:
    """Official R:R from official entry / stop / TP1. Display only; does not change row['rr'] or gates."""
    try:
        entry = float(row.get("official_entry"))
        stop = float(row.get("stop"))
        t1 = float(row.get("target_1h") if row.get("target_1h") is not None else row.get("tp1"))
    except (TypeError, ValueError):
        return None
    if stop > entry > t1:
        rr = (entry - t1) / (stop - entry)
        return float(rr) if np.isfinite(rr) else None
    return None


def _decision_bar_text(row: dict, tf_label: str = "15m") -> str:
    """Top-left decision bar: angle, RR, five-wave annotate, volume ratio, score100.

    盈亏比 prefers the official-entry RR (entry/stop/TP1), not the fixture or
    current-price scan rr. The row['rr'] field itself is not rewritten.
    """
    exch = EXCHANGE_CN.get(row.get("exchange") or "", "")
    sym = row.get("symbol") or ""
    try:
        std = NSP.rounded_standard_angle_from_row(row)
    except Exception:
        std = row.get("neck_standard_angle_deg")
    if std is None or not (isinstance(std, (int, float)) and np.isfinite(std)):
        ang = "夹角 —"
    else:
        ang = f"夹角 {float(std):+.1f}°"
    rr = official_entry_rr(row)
    if rr is None:
        rr = row.get("rr") if row.get("rr") is not None else row.get("chart_display_rr")
    try:
        rr_s = f"盈亏比 {float(rr):.2f}" if rr is not None and np.isfinite(float(rr)) else "盈亏比 —"
    except (TypeError, ValueError):
        rr_s = "盈亏比 —"
    try:
        import chart_payload_spec as CPS
        wave_s = CPS.wave_annotate_text(row)
        vol_s = CPS.volume_ratio_brief(row)
        score_s = CPS.chart_score_line(row)
    except Exception:
        wave_s = f"五浪 {row.get('wave_case') or '未判定'}"
        vol_s = "量能几比几 未核到"
        score_s = "形态 —/100 · 量能 —/100 · RSI —/50 · MACD —/50"
    name = f"{exch + ' ' if exch else ''}{sym}  {tf_label}".strip()
    try:
        import chart_payload_spec as CPS
        return CPS.wrap_decision_bar(
            f"{name}    {ang}    {rr_s}    {wave_s}    {vol_s}    纸面 · 未验证\n"
            f"{score_s}"
        )
    except Exception:
        return (
            f"{name}    {ang}    {rr_s}    {wave_s}    纸面 · 未验证\n"
            f"{vol_s}\n"
            f"{score_s}"
        )


def _neck_right_label(row: dict) -> str:
    try:
        std = NSP.rounded_standard_angle_from_row(row)
    except Exception:
        std = row.get("neck_standard_angle_deg")
    if std is None or not (isinstance(std, (int, float)) and np.isfinite(std)):
        return "颈线"
    return f"颈线 {float(std):+.1f}°"


def _add_leg_arrow(ax, x0, y0, x1, y1, color, up: bool, gid=None):
    dx, dy = x1 - x0, y1 - y0
    xa, ya = x0 + 0.28 * dx, y0 + 0.28 * dy
    xb, yb = x0 + 0.72 * dx, y0 + 0.72 * dy
    span = abs(y1 - y0) or 1e-9
    off = 0.18 * span * (1 if up else -1)
    style = "Simple,tail_width=1.2,head_width=6,head_length=7"
    arr = FancyArrowPatch(
        (xa, ya + off), (xb, yb + off),
        arrowstyle=style, color=color, lw=1.4,
        mutation_scale=1, zorder=8, shrinkA=0, shrinkB=0,
    )
    if gid:
        arr.set_gid(gid)
    ax.add_patch(arr)
    return arr


def _hline_right(ax, y, color, text, xmax, xmin, gid=None):
    if y is None or not np.isfinite(y):
        return
    ax.hlines(y, xmin, xmax, colors=color, linestyles="--", lw=1.05, zorder=1)
    lab = ax.text(
        xmax + 0.6, y, text, color=color, fontproperties=FONT, fontsize=8,
        va="center", ha="left", zorder=7, clip_on=False,
    )
    if gid:
        lab.set_gid(gid)


def _time_brace(ax, x0, x1, y, tick, label, color):
    ax.plot(
        [x0, x0, x1, x1], [y + tick, y, y, y + tick],
        color=color, lw=1.25, zorder=8, solid_capstyle="butt", clip_on=False,
    )
    ax.text(
        (x0 + x1) / 2, y - tick * 0.15, label, ha="center", va="top",
        color=color, fontproperties=FONT, fontsize=8.2, zorder=9, clip_on=False,
    )


def _preferred_and_others(sets):
    pref = next((s for s in sets if s.get("preferred_ref")), sets[0] if sets else None)
    others = [s for s in sets if s is not pref]
    return pref, others


def _draw_segment_arrows(ax, df15, pref, adv, h, l, c):
    """Short up/down arrows on official preferred-set legs, plus rebound arrows when ready."""
    if pref is None:
        return
    def px(i, which):
        i = int(i)
        if which == "h":
            return float(h[i])
        if which == "l":
            return float(l[i])
        return float(c[i])

    p0 = adv.get("p0") if adv else pref.get("p0")
    L, lt, Hh, rt, R = pref["L"], pref["lt"], pref["H"], pref["rt"], pref["R"]
    pairs = []
    if p0 is not None:
        pairs.append((p0, "l", L, "h", True, "ls_up", "#3d5a80"))
    pairs.extend([
        (L, "h", lt, "l", False, "ls_dn", "#3d5a80"),
        (lt, "l", Hh, "h", True, "h_up", "#c9a227"),
        (Hh, "h", rt, "l", False, "h_dn", "#9b2226"),
        (rt, "l", R, "h", True, "rs_up", "#e76f51"),
    ])
    brk = (adv or {}).get("break_i")
    if brk is not None:
        pairs.append((R, "h", brk, "c", False, "rs_dn", "#6a040f"))
    reb = (adv or {}).get("rebound") or {}
    if reb.get("start") is not None and reb.get("end") is not None:
        if reb.get("status") == "confirmed" or reb.get("start") != reb.get("end"):
            pairs.append((reb["start"], "l", reb["end"], "h", True, "reb_up", "#7b2cbf"))
    dn = (adv or {}).get("reb_down") or {}
    if dn.get("status") == "confirmed" and dn.get("start") is not None and dn.get("end") is not None:
        pairs.append((dn["start"], "h", dn["end"], "l", False, "reb_dn", "#5a189a"))
    for x0, w0, x1, w1, up, name, col in pairs:
        try:
            _add_leg_arrow(ax, int(x0), px(x0, w0), int(x1), px(x1, w1), col, up, gid=f"hs_leg_arrow:{name}")
        except Exception:
            continue


def _volume_segments(adv) -> list:
    """Inclusive segments for volume-pane bands and short labels."""
    if not adv:
        return []
    import volume_score_annotate as VSA
    items = []

    def add(key, start, end, lab, col, vol=None):
        s, e = adv_get_idx(start), adv_get_idx(end)
        if s is None or e is None or s > e:
            return
        if vol is None:
            # fall back later
            vol = None
        items.append(dict(key=key, start=int(s), end=int(e), label=lab, color=col, volume=vol))

    def adv_get_idx(x):
        try:
            if x is None or (isinstance(x, float) and not np.isfinite(x)):
                return None
            return int(x)
        except (TypeError, ValueError):
            return None

    ls, hd, hdn, rs = adv.get("ls") or {}, adv.get("head") or {}, adv.get("head_decline") or {}, adv.get("rs") or {}
    add("ls_up", ls.get("start"), ls.get("end"), "左肩↑", "#3d5a80", (ls or {}).get("volume"))
    add("h_up", hd.get("start"), hd.get("end"), "头↑", "#c9a227", (hd or {}).get("volume"))
    add("h_dn", hdn.get("start"), hdn.get("end"), "头↓", "#9b2226", (hdn or {}).get("volume"))
    add("rs_up", rs.get("start"), rs.get("end"), "右肩↑", "#e76f51", (rs or {}).get("volume"))
    vrd = adv.get("rs_down") or {}
    if not vrd.get("missing"):
        add("rs_dn", vrd.get("start"), vrd.get("end"), "右肩↓", "#6a040f", vrd.get("volume"))
    reb = adv.get("rebound") or {}
    if reb.get("status") == "confirmed" and not reb.get("missing"):
        add("reb", reb.get("start"), reb.get("end"), "反扑↑第一波", "#7b2cbf", reb.get("volume"))
    dn = adv.get("reb_down") or {}
    if dn.get("status") == "confirmed" and not dn.get("missing"):
        add("reb_dn", dn.get("start"), dn.get("end"), "反扑后↓", "#5a189a", dn.get("volume"))
    return items


def _draw_five_wave_overlay(ax, df, row, high, low, font):
    """t516 round3：五浪虚线路径 + 点标记 + 左侧图例。

    点旁不放「起点/1浪·左肩/5浪·右肩」等长文，也不放短号，避免压 K 线、
    避免与峰标「左肩/头/右肩」及右侧破位/止损标注叠字。完整浪名只在左侧图例。
    不挪止损/入场/目标价。
    """
    gate = row.get("notify_structure_gate") or {}
    wp = gate.get("wave_plot") or {}
    waves = gate.get("waves") or {}
    if not wp and waves:
        wp = dict(
            p0=waves.get("p0"), w1=waves.get("w1"), w2=waves.get("w1_pullback_low"),
            w3=waves.get("w3"), w4=waves.get("w3_pullback_low"), w5=waves.get("w5"),
            case=gate.get("wave_case"), ls_wave=gate.get("row_ls_wave"),
        )
    if not wp or wp.get("p0") is None:
        return
    case = wp.get("case") or gate.get("wave_case") or ""
    if case == "情形甲":
        ls_tag, h_tag, rs_tag = "左肩=3浪", "头=5浪", "右肩=五浪后反弹"
        specs = [
            ("p0", "起", "起点", True),
            ("w1", "1", "1浪", False),
            ("w2", "2", "2浪低", True),
            ("w3", "3", "3浪(=左肩)", False),
            ("w4", "4", "4浪低", True),
            ("w5", "5", "5浪(=头)", False),
        ]
    else:
        ls_tag, h_tag, rs_tag = "左肩=1浪", "头=3浪", "右肩=5浪"
        specs = [
            ("p0", "起", "起点", True),
            ("w1", "1", "1浪(=左肩)", False),
            ("w2", "2", "2浪低", True),
            ("w3", "3", "3浪(=头)", False),
            ("w4", "4", "4浪低", True),
            ("w5", "5", "5浪(=右肩)", False),
        ]

    raw = []
    for key, short, long_lab, is_low in specs:
        i = wp.get(key)
        if i is None:
            continue
        i = int(i)
        if i < 0 or i >= len(high):
            continue
        y = float(low[i]) if is_low else float(high[i])
        raw.append((i, y, short, long_lab, is_low))
    if len(raw) < 2:
        return

    ax.plot([p[0] for p in raw], [p[1] for p in raw],
            color="#495057", linewidth=1.3, linestyle="-", alpha=0.9, zorder=5, gid="hs_five_wave_path")
    for i, y, short, _long, _is_low in raw:
        sc = ax.scatter([i], [y], s=22, color="#495057", zorder=6, edgecolors="white", linewidths=0.4)
        sc.set_gid(f"hs_five_wave_dot:{short}")

    legend_lines = [f"{short} {long_lab}" for _i, _y, short, long_lab, _il in raw]
    head = "｜".join(x for x in (case, ls_tag, h_tag, rs_tag) if x)
    htf = "高周期支持做空" if row.get("htf_supports_short") else ""
    body = "\n".join(legend_lines)
    if head:
        body = head + "\n" + body
    if htf:
        body = body + "\n" + htf
    ax.text(
        0.01, 0.98, body, transform=ax.transAxes, ha="left", va="top",
        fontsize=6.4, color="#212529", fontproperties=font, linespacing=1.25,
        bbox=dict(boxstyle="round,pad=0.28", facecolor="white", alpha=0.88,
                  edgecolor="#ced4da", linewidth=0.5),
        zorder=10, gid="hs_five_wave_legend",
    )





def relayout_price_labels(ax, df, row, font=None):
    """t516 round3：价格窗文字不压 K 线、不互相叠字。

    K 线形态名从各点旁挪到价格窗下方空白处清单，保留点位名与全部形态名。
    五浪图例若与顶部决策条重叠则下移。
    左肩/头/右肩峰标若压到 K 线、水平线或其他文字则挪开。
    右侧「颈线 +x°」若与入场价签重叠，只挪颈线文字。
    不挪止损、入场、TP1 线及其价签。
    """
    from matplotlib.transforms import Bbox

    fig = ax.figure
    if getattr(fig, "_t516_relayout_done", False):
        return
    fig._t516_relayout_done = True
    font = font or FONT

    labs = row.get("candle_pattern_labels") or {}
    key_cn = {"p0": "起点", "L": "左肩", "lt": "左谷", "H": "头", "rt": "右谷", "R": "右肩", "break_i": "破位"}
    order = ["p0", "L", "lt", "H", "rt", "R", "break_i"]
    items = []
    for k in order + [k for k in labs if k not in order]:
        if k in labs and labs[k]:
            items.append(f"{key_cn.get(k, k)}：{labs[k]}")
    for t in list(ax.texts):
        gid = t.get_gid() or ""
        if gid.startswith("candle_pattern:"):
            t.set_visible(False)
    for ln in list(ax.lines):
        gid = ln.get_gid() or ""
        if gid.startswith("candle_pattern_leader:"):
            ln.set_visible(False)
    if items:
        body = "K线形态\n" + "\n".join(items)
        box = ax.text(
            0.012, 0.28, body, transform=ax.transAxes, ha="left", va="bottom",
            fontsize=6.3, color="#495057", fontproperties=font, linespacing=1.22,
            bbox=dict(boxstyle="round,pad=0.25", facecolor="white", edgecolor="#ced4da",
                      linewidth=0.5, alpha=0.92),
            zorder=10,
        )
        box.set_gid("hs_candle_pattern_legend")

    leg = dec = None
    for t in ax.texts:
        if t.get_gid() == "hs_five_wave_legend":
            leg = t
        elif t.get_gid() == "hs_decision_bar":
            dec = t
    # One layout draw is enough for extents. savefig() draws the finished figure.
    cv = fig.canvas
    cv.draw()
    rend = cv.get_renderer()
    if leg is not None and dec is not None:
        lb = leg.get_window_extent(rend)
        db = dec.get_window_extent(rend)
        if lb.overlaps(db):
            inv = ax.transAxes.inverted()
            _, y_top = inv.transform((lb.x0, db.y0 - 5))
            leg.set_position((0.012, float(y_top)))
            leg.set_va("top")
            cv.draw()
            rend = cv.get_renderer()

    high = df["high"].to_numpy(dtype=float)
    low = df["low"].to_numpy(dtype=float)
    x0v, x1v = ax.get_xlim()
    candles = []
    i0 = max(0, int(np.floor(min(x0v, x1v))))
    i1 = min(len(df) - 1, int(np.ceil(max(x0v, x1v))))
    for i in range(i0, i1 + 1):
        a = ax.transData.transform((i, float(low[i])))
        b = ax.transData.transform((i, float(high[i])))
        bl = ax.transData.transform((i - 0.38, 0))[0]
        br = ax.transData.transform((i + 0.38, 0))[0]
        candles.append(Bbox.from_extents(min(bl, br), min(a[1], b[1]), max(bl, br), max(a[1], b[1])))

    def line_segments():
        segs = []
        for ln in ax.lines:
            if not ln.get_visible():
                continue
            pts = ln.get_xydata()
            if pts is None or len(pts) < 2:
                continue
            dp = ln.get_transform().transform(pts)
            for j in range(len(dp) - 1):
                segs.append((dp[j], dp[j + 1]))
        for col in ax.collections:
            try:
                cs = col.get_segments()
            except Exception:
                continue
            tr = col.get_transform()
            for sgm in cs:
                if len(sgm) < 2:
                    continue
                dp = tr.transform(sgm)
                for j in range(len(dp) - 1):
                    segs.append((dp[j], dp[j + 1]))
        return segs

    segs = line_segments()
    # 止损/入场/TP 横线若画成别的 artist，按价格补成水平线段
    for key in ("stop", "suggest_entry", "official_entry", "target_1h"):
        yv = row.get(key)
        try:
            yv = float(yv)
        except (TypeError, ValueError):
            continue
        if not np.isfinite(yv):
            continue
        xa, xb = ax.get_xlim()
        pa = ax.transData.transform((xa, yv))
        pb = ax.transData.transform((xb, yv))
        segs.append((pa, pb))

    def seg_hits(p, q, bb):
        x0, y0 = float(p[0]), float(p[1])
        x1, y1 = float(q[0]), float(q[1])
        dx, dy = x1 - x0, y1 - y0
        t0, t1 = 0.0, 1.0
        for pp, qq in ((-dx, x0 - bb.x0), (dx, bb.x1 - x0), (-dy, y0 - bb.y0), (dy, bb.y1 - y0)):
            if pp == 0:
                if qq < 0:
                    return False
            else:
                rr = qq / pp
                if pp < 0:
                    if rr > t1:
                        return False
                    if rr > t0:
                        t0 = rr
                else:
                    if rr < t0:
                        return False
                    if rr < t1:
                        t1 = rr
        return True

    axbb = ax.get_window_extent(rend)
    pt_to_px = float(fig.dpi) / 72.0
    extent_by_id = {}

    def refresh_extent_cache():
        extent_by_id.clear()
        for txt in ax.texts:
            if txt.get_visible() and str(txt.get_text()).strip():
                extent_by_id[id(txt)] = txt.get_window_extent(rend)

    refresh_extent_cache()

    def others_bb(skip):
        out = []
        for t in ax.texts:
            if t is skip or not t.get_visible() or not str(t.get_text()).strip():
                continue
            bb_o = extent_by_id.get(id(t))
            if bb_o is None:
                bb_o = t.get_window_extent(rend)
            out.append(bb_o)
        return out

    def translated_bb(bb, dx_px, dy_px):
        return Bbox.from_extents(bb.x0 + dx_px, bb.y0 + dy_px, bb.x1 + dx_px, bb.y1 + dy_px)

    def bad(bb, skip, margin=6.0):
        b = Bbox.from_extents(bb.x0 - margin, bb.y0 - margin, bb.x1 + margin, bb.y1 + margin)
        if b.x0 < axbb.x0 + 2 or b.x1 > axbb.x1 - 2 or b.y0 < axbb.y0 + 2 or b.y1 > axbb.y1 - 2:
            return True
        for cb in candles:
            if b.overlaps(cb):
                return True
        for ob in others_bb(skip):
            if bb.overlaps(ob):
                return True
        for p, q in segs:
            if seg_hits(p, q, Bbox.from_extents(bb.x0 - 2, bb.y0 - 2, bb.x1 + 2, bb.y1 + 2)):
                return True
        return False

    def shift_points(t, dx_pt, dy_pt):
        if hasattr(t, "xyann"):
            x, y = t.xyann
            t.xyann = (x + dx_pt, y + dy_pt)

    for t in list(ax.texts):
        gid = t.get_gid() or ""
        if not gid.startswith("hs_peak_label:"):
            continue
        bb = extent_by_id.get(id(t), t.get_window_extent(rend))
        if not bad(bb, t, margin=4.0):
            continue
        moved = False
        for dy in (6, 10, 14, 18, 24, -10, -16):
            for dx in (0, -12, 12, -20, 20):
                # Trial offsets stay geometric: no full-figure redraw per candidate.
                bb2 = translated_bb(bb, dx * pt_to_px, dy * pt_to_px)
                if not bad(bb2, t, margin=4.0):
                    shift_points(t, dx, dy)
                    extent_by_id[id(t)] = bb2
                    moved = True
                    break
            if moved:
                break

    neck = entry = None
    for t in ax.texts:
        if t.get_gid() == "hs_neck_right_label":
            neck = t
        elif t.get_gid() == "hs_entry_label":
            entry = t
    if neck is not None and entry is not None:
        nb = extent_by_id.get(id(neck), neck.get_window_extent(rend))
        eb = extent_by_id.get(id(entry), entry.get_window_extent(rend))
        if nb.overlaps(eb):
            x, y = neck.get_position()
            px = ax.transData.transform((x, y))
            placed = False
            for step in (16, 24, 32, -16, -24, -32, 40, -40, 48, -48, 56, -56, 64, -64, 72, -72):
                nb2 = translated_bb(nb, 0.0, float(step))
                if (not nb2.overlaps(eb)) and (not bad(nb2, neck, margin=3.0)):
                    ny = ax.transData.inverted().transform((px[0], px[1] + step))[1]
                    neck.set_position((x, float(ny)))
                    extent_by_id[id(neck)] = nb2
                    placed = True
                    break
            if not placed:
                neck.set_position((x, y))


def plot_setup(df15: pd.DataFrame, row: dict, out_path: Path, title_extra: str = "", tf_label: str = "15m"):
    """Main decision chart, simplified per 2026-12-01 23:27 volume-score annotate spec.

    No scoreboard essay, no dual-neckline long text, no Fibonacci label wall,
    no Bollinger on this main chart. Volume and RSI/MACD stay as annotation only.
    """
    global FONT
    FONT = CJK.ensure_cjk_font()
    import volume_score_annotate as VSA
    n = len(df15)
    L, Hh, R = row["L"], row["H"], row["R"]
    other = row.get("_nested_other")
    role = row.get("nested_role") if other else None
    if row.get("neck_s2") is None and row.get("neck_class_cn") is None:
        attach_neck_slope(row, df15)
    attach_shoulder_prop(row, df15)

    last_closed = n - 1
    try:
        import chart_payload_spec as CPS
        CPS.hydrate_chart_display(row, df15, side="short")
    except Exception as e:
        print(f"  chart display hydrate skipped: {type(e).__name__} {e}", flush=True)
    try:
        sets_vol = VSA.volumes_for_row(df15, row, last_closed=last_closed) if "volume" in df15.columns else []
        adv = VSA.preferred_adv(sets_vol)
        if adv and not isinstance(row.get("volume_advance"), dict):
            row["volume_advance"] = adv
    except Exception as e:
        print(f"  volume segments skipped: {type(e).__name__} {e}", flush=True)
        sets_vol, adv = [], None
    span = (adv or {}).get("time_span") or VSA.official_time_span(row, (adv or {}).get("p0"), (adv or {}).get("break_i"))

    # Window: include LS origin, break, first wave and post-rebound down when present.
    p0 = (adv or {}).get("p0")
    left_candidates = [L - 12]
    if other:
        left_candidates.append(int(other["L"]) - 12)
    if p0 is not None:
        left_candidates.append(int(p0) - 2)
    left = max(0, min(left_candidates))
    right_candidates = [R + 16, n - 1]
    for obj in ((adv or {}).get("rebound") or {}, (adv or {}).get("reb_down") or {}, (adv or {}).get("rs_down") or {}):
        for k in ("start", "end"):
            if obj.get(k) is not None:
                right_candidates.append(int(obj[k]) + 6)
    if (adv or {}).get("break_i") is not None:
        right_candidates.append(int(adv["break_i"]) + 8)
    right = min(n - 1, max(right_candidates))
    if right - left > 300:
        left = max(0, right - 300)

    idx = np.arange(left, right + 1)
    o = df15["open"].to_numpy()
    h = df15["high"].to_numpy()
    l = df15["low"].to_numpy()
    c = df15["close"].to_numpy()
    times = df15["dt"]

    fig, (ax, ax_vol, ax_ratio, ax_rsi, ax_mh) = plt.subplots(
        5, 1, figsize=(13.2, 11.4), dpi=120, sharex=True,
        gridspec_kw={"height_ratios": [3.45, 0.98, 0.92, 0.92, 0.98], "hspace": 0.10},
    )
    # Bollinger and Fibonacci are off the main decision chart by default.
    wick_segs = []
    bodies = []
    body_colors = []
    for i in idx:
        up = c[i] >= o[i]
        col = "#2a9d8f" if up else "#c1121f"
        wick_segs.append(((i, l[i]), (i, h[i])))
        body_lo, body_hi = min(o[i], c[i]), max(o[i], c[i])
        height = max(body_hi - body_lo, (h[i] - l[i]) * 0.002 + 1e-12)
        bodies.append([
            (i - 0.32, body_lo), (i + 0.32, body_lo),
            (i + 0.32, body_lo + height), (i - 0.32, body_lo + height),
        ])
        body_colors.append(col)
    ax.add_collection(LineCollection(wick_segs, colors=body_colors, linewidths=0.9, zorder=2))
    ax.add_collection(PolyCollection(
        bodies, facecolors=body_colors, edgecolors=body_colors, linewidths=0.4, zorder=3,
    ))

    lt, y1, rt, y2 = row["lt"], row["y1"], row["rt"], row["y2"]
    small = role == "inner"
    sets = hs_chart_structure_sets(row)
    pref, others = _preferred_and_others(sets)
    if pref is None and sets:
        pref = sets[0]
        others = sets[1:]

    # Only the official preferred-set polyline + one official slanted neckline.
    if pref is not None:
        _draw_hs_structure_overlay(
            ax, pref, h, right,
            preferred=True, nested_small=small, show_labels=False, multi=False,
            polyline_label=None, neck_label=None,
        )
        # Right-end neck label only: 「颈线 +x.x°」. No second horizontal neck, no long caption.
        try:
            nxs, nys = hs_neck_vertices(pref, right)
            lab = ax.text(
                nxs[-1] + 0.6, nys[-1], _neck_right_label(row),
                color="#1d3557", fontproperties=FONT, fontsize=8.5,
                va="center", ha="left", zorder=7, clip_on=False,
            )
            lab.set_gid("hs_neck_right_label")
        except Exception:
            pass

    # Other valid left shoulders of the same H+RS: small dot + short name only.
    # No second dense polyline or long notes.
    labeled_ls = {int(pref["L"])} if pref is not None else set()
    for s in others:
        lx = int(s["L"])
        if lx in labeled_ls:
            continue
        wave = (s.get("wave_label") or "").strip() or "其余左肩"
        short = wave if ("左肩" in wave) else f"{wave}左肩" if wave not in ("单套", "") else "其余左肩"
        if "紧凑" in wave and "左肩" not in short:
            short = "紧凑左肩"
        sc = ax.scatter([lx], [float(h[lx])], s=28, facecolors="none", edgecolors="#3d5a80",
                        linewidths=1.1, zorder=6)
        sc.set_gid("hs_other_ls_dot")
        an = ax.annotate(
            short, (lx, float(h[lx])), xytext=(6, 10), textcoords="offset points",
            ha="left", color="#3d5a80", fontproperties=FONT, fontsize=7.5, zorder=8,
        )
        an.set_gid("hs_other_ls_label")
        labeled_ls.add(lx)

    # Short peak labels LS/H/RS on the preferred set, with Beijing time of the pivot bar.
    import chart_cst_time as CCT
    peak_src = pref if pref is not None else row
    if peak_src is not None and all(peak_src.get(k) is not None for k in ("L", "H", "R")):
        peaks = [
            (int(peak_src["L"]), float(h[int(peak_src["L"])]), "左肩", "#3d5a80", "L"),
            (int(peak_src["H"]), float(h[int(peak_src["H"])]), "头", "#c9a227", "H"),
            (int(peak_src["R"]), float(h[int(peak_src["R"])]), "右肩", "#e76f51", "R"),
        ]
        for x, y, lab, col, kind in peaks:
            ax.scatter([x], [y], s=52, color=col, zorder=6, edgecolors="k", linewidths=0.35)
            ts = CCT.bar_open_ts(df15, x)
            an = CCT.annotate_peak_cst(
                ax, x, y, lab, ts, side="short", color=col, font=FONT,
                gid=f"hs_peak_label:{kind}", fontsize=9.0,
            )
            if an is None:
                an = ax.annotate(
                    lab, (x, y), xytext=(0, 8), textcoords="offset points",
                    ha="center", va="bottom", color=col, fontproperties=FONT, fontsize=9.5, zorder=8,
                )
                an.set_gid(f"hs_peak_label:{kind}")

    # t516：五浪路径标注（不做空门；门在 notify_structure_gate）
    # 旧五浪计数路径与左侧浪图例由封版 v2 主周期大浪标注取代，不再绘制。

    # t505：起点/峰/谷/终点 K 线形态标注（只标注，非淘汰门）
    try:
        import candle_pattern_labels as CPL
        # 补 p0 / break_i 供标注
        if row.get("p0") is None and (adv or {}).get("p0") is not None:
            row["p0"] = int(adv["p0"])
        if row.get("break_i") is None and (adv or {}).get("break_i") is not None:
            row["break_i"] = int(adv["break_i"])
        CPL.annotate_row_candle_patterns(row, df15)
        CPL.draw_labels_on_ax(ax, df15, row, font=FONT, zorder=8)
    except Exception as e:  # annotation only
        print(f"  candle pattern labels skipped: {type(e).__name__} {e}", flush=True)

    # Short names for first-wave top and post-rebound low; no long prose.
    reb = (adv or {}).get("rebound") or {}
    if reb.get("status") == "confirmed" and reb.get("end") is not None:
        i = int(reb["end"])
        ax.scatter([i], [float(h[i])], s=28, color="#7b2cbf", zorder=6, edgecolors="k", linewidths=0.3)
        an = ax.annotate(
            "第一波顶点", (i, float(h[i])), xytext=(4, 8), textcoords="offset points",
            ha="left", color="#7b2cbf", fontproperties=FONT, fontsize=7.5, zorder=8,
        )
        an.set_gid("hs_reb_top_label")
    dn = (adv or {}).get("reb_down") or {}
    if dn.get("status") == "confirmed" and dn.get("end") is not None:
        i = int(dn["end"])
        ax.scatter([i], [float(l[i])], s=28, color="#5a189a", zorder=6, edgecolors="k", linewidths=0.3)
        an = ax.annotate(
            "反扑后低点", (i, float(l[i])), xytext=(4, -10), textcoords="offset points",
            ha="left", va="top", color="#5a189a", fontproperties=FONT, fontsize=7.5, zorder=8,
        )
        an.set_gid("hs_reb_low_label")

    _draw_segment_arrows(ax, df15, pref, adv, h, l, c)
    _draw_chart_contrast_peaks(ax, row)

    # Entry / stop / TP1 / reclaim line; labels on the right edge (clean precision, no float tails).
    from render_ltf_status_chart import fmt_chart_px as _fmt_cpx
    xmin, xmax = left, right
    _ent_v = row.get("suggest_entry") or row.get("official_entry")
    _stop_v = row.get("stop")
    _tp1_v = row.get("target_1h")
    if _tp1_v is None:
        _tp1_v = row.get("tp1") if row.get("tp1") is not None else row.get("t1")
    _hline_right(ax, _ent_v, "#1d3557", f"入场  {_fmt_cpx(_ent_v)}", xmax, xmin, gid="hs_entry_label")
    _hline_right(ax, _stop_v, "#c1121f", f"止损  {_fmt_cpx(_stop_v)}", xmax, xmin, gid="hs_stop_label")
    _hline_right(ax, _tp1_v, "#2a9d8f", f"TP1  {_fmt_cpx(_tp1_v)}", xmax, xmin, gid="hs_tp1_label")
    # T-98：在主周期图上画出并标注当前站回线价位
    _rl_v = row.get("reclaim_line")
    if _rl_v is None and lt is not None and rt is not None and rt != lt and row.get("y1") is not None and row.get("y2") is not None:
        try:
            _nk_end = float(row["y1"]) + (float(row["y2"]) - float(row["y1"])) / float(rt - lt) * float(xmax - lt)
            _rl_v = max(_nk_end, float(_ent_v)) if _ent_v is not None else _nk_end
        except Exception:
            _rl_v = None
    if _rl_v is not None:
        ax.hlines(float(_rl_v), xmin, xmax, colors="#e07a00", linestyles="--", linewidth=1.1, alpha=0.88, zorder=4)
        _an_rl = ax.annotate(
            f"站回线  {_fmt_cpx(_rl_v)}",
            xy=(xmax, float(_rl_v)), xytext=(4, 9), textcoords="offset points",
            va="bottom", ha="left", fontsize=8.0, color="#b85d00", fontproperties=FONT, zorder=9,
            bbox=dict(boxstyle="round,pad=0.12", fc="#fff3e0", ec="#e07a00", lw=0.6, alpha=0.92),
        )
        _an_rl.set_gid("hs_reclaim_label")

    # Time-span ticks on the formation, just above the volume pane (bottom of price pane).
    try:
        _t1_ylim = float(_tp1_v) if _tp1_v is not None else float("nan")
    except (TypeError, ValueError):
        _t1_ylim = float("nan")
    ymin = min(
        float(np.nanmin(l[idx])),
        _t1_ylim if np.isfinite(_t1_ylim) else float(np.nanmin(l[idx])),
    )
    ymax = float(np.nanmax(h[idx]))
    rng = max(ymax - ymin, 1e-9)
    band = 0.32 * rng
    tick = 0.018 * rng
    y_brace = ymin - 0.30 * band
    ax.set_ylim(ymin - band, ymax + 0.38 * rng)
    span_l, span_h, span_r = span.get("span_left"), span.get("span_head"), span.get("span_right")
    # T-82: 左肩起点只认颈线向左首次相交；无交点时不画左括号、不回退到 L 或窗口左缘。
    x0 = span.get("p0") if span.get("p0") is not None else (adv or {}).get("p0")
    x_lt = span.get("lt") if span.get("lt") is not None else lt
    x_rt = span.get("rt") if span.get("rt") is not None else rt
    # 未破颈：右端不画括号，绝不用右肩 R 或窗口最后一根顶替。
    x_brk = span.get("break_i") if span.get("break_i") is not None else (adv or {}).get("break_i")
    if None not in (x_lt, x_rt):
        if x0 is not None:
            _time_brace(ax, int(x0), int(x_lt), y_brace, tick, f"左  {span_l if span_l is not None else '—'}根", "#3d5a80")
        _time_brace(ax, int(x_lt), int(x_rt), y_brace, tick, f"头  {span_h if span_h is not None else '—'}根", "#c9a227")
        if x_brk is not None:
            _time_brace(ax, int(x_rt), int(x_brk), y_brace, tick, f"右  {span_r if span_r is not None else '—'}根", "#e76f51")
        else:
            _ub = ax.text(
                int(x_rt) + 1.0, y_brace - tick * 0.15, "右 未破颈", ha="left", va="top",
                color="#e76f51", fontproperties=FONT, fontsize=8.2, zorder=9, clip_on=False,
            )
            _ub.set_gid("hs_time_span_right_unbroken")
        _nx0 = int(x0) if x0 is not None else int(x_lt)
        _nx1 = int(x_brk) if x_brk is not None else int(x_rt)
        _ratio_txt = span.get("ratio", "—")
        if x0 is None:
            _ratio_txt = f"{_ratio_txt}    左肩起点未与颈线相交"
            _ni = ax.text(
                int(x_lt), y_brace + tick * 0.6, "左肩起点未与颈线相交", ha="right", va="bottom",
                color="#3d5a80", fontproperties=FONT, fontsize=7.6, zorder=9, clip_on=False,
            )
            _ni.set_gid("hs_ls_origin_no_intersect")
        note = ax.text(
            (_nx0 + _nx1) / 2, y_brace - 3.15 * tick,
            f"时间跨度  {_ratio_txt}    {span.get('note', '越对称越好')}",
            ha="center", va="top", color="#444", fontproperties=FONT, fontsize=8.0, zorder=9, clip_on=True,
        )
        note.set_gid("hs_time_span")

    # Top-left decision bar: angle / RR / five-wave / volume ratio + score100 blocks.
    chip = _decision_bar_text(row, tf_label)
    tb = ax.text(
        0.01, 0.985, chip, transform=ax.transAxes, fontproperties=FONT,
        fontsize=8.6, color="#222", va="top", ha="left", linespacing=1.25,
        bbox=dict(boxstyle="round,pad=0.28", facecolor="white", edgecolor="#cfcfcf", alpha=0.92, lw=0.6),
        zorder=9, clip_on=True,
    )
    tb.set_gid("hs_decision_bar")

    ax.set_ylabel("价格", fontproperties=FONT, fontsize=9)
    # Main decision chart title: do not write '可入场' (fixture/status label, not a new entry call).
    _st = str(row.get("status") or "").strip()
    _st_show = "" if _st in {"可入场", "可入场（纸面）"} else _st
    title = f"{EXCHANGE_CN.get(row.get('exchange') or '', '')} {row.get('symbol', '')}  {tf_label}  {_st_show}  {title_extra}".strip()
    title = "  ".join(title.split())
    ax.set_title(title, fontproperties=FONT, fontsize=13, pad=14)
    ax.grid(True, alpha=0.25)
    ax.set_xlim(left - 1.2, right + 12)
    try:
        CCT.annotate_last_bar_cst(
            ax, right, float(h[right]), float(l[right]), CCT.bar_open_ts(df15, right),
            side="short", font=FONT, gid="hs_last_bar_cst",
        )
        CCT.expand_xlim_right(ax, extra=1.6)
    except Exception as e:
        print(f"  last-bar CST label skipped: {type(e).__name__} {e}", flush=True)
    if ax.get_legend() is not None:
        ax.get_legend().remove()

    _draw_volume(ax_vol, df15, idx, row, adv=adv)
    conf = _draw_momentum(ax, ax_rsi, ax_mh, df15, idx, row, h)
    _draw_ratio_rows(ax_ratio, adv, conf)

    ticks = np.linspace(left, right, num=min(7, right - left + 1), dtype=int)
    labels = [to_shanghai(times.iloc[i])[5:] for i in ticks]  # MM-DD HH:MM
    ax_mh.set_xticks(ticks)
    ax_mh.set_xticklabels(labels, rotation=20, ha="right")
    fig.subplots_adjust(left=0.07, right=0.96, top=0.94, bottom=0.06, hspace=0.12)
    # 2026-12-08 四层打分上图 + 段内红绿（只标注；row 无 four_layer_* 字段时不画，图形与原先一致）
    try:
        import four_layer_chart_overlay as FLCH
        FLCH.draw_overlay(fig, row)
        FLCH.rebalance_ratio_pane(fig)
    except ImportError:
        pass
    except Exception as e:  # cosmetic only
        print(f"  four-layer overlay skipped: {type(e).__name__} {e}", flush=True)
    try:
        # transData is valid after subplots_adjust; savefig() draws the finished figure.
        ang = neck_visual_angle_deg(ax, lt, y1, rt, y2)
    except Exception:
        ang = None
    row["neck_angle_deg"] = None if ang is None else round(float(ang), 1)
    try:
        attach_dual_neck(row)  # payload only; not drawn on the main decision chart
    except Exception:
        pass
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if not (row.get("candle_pattern_labels") or {}):
        try:
            relayout_price_labels(ax, df15, row, font=FONT)
        except Exception as e:
            print(f"  price label relayout skipped: {type(e).__name__} {e}", flush=True)
    try:
        import chart_payload_spec as CPS
        CPS.separate_decision_bar_from_peaks(
            ax, "hs_decision_bar", ("hs_peak_label:",), last_gid="hs_last_bar_cst",
        )
    except Exception as e:
        print(f"  decision-bar/peak split skipped: {type(e).__name__} {e}", flush=True)
    try:
        import five_wave_reference_overlay as FWR
        FWR.draw_main_waves(ax, h, l, row, side="short", font=FONT)
    except Exception as e:
        print(f"  five-wave reference skipped: {type(e).__name__} {e}", flush=True)
    fig.savefig(out_path)
    plt.close(fig)

NESTED_COLOR = "#7b2cbf"


def _wrap_cn(text: str, width: int) -> str:
    """Wrap a Chinese info line at punctuation (，；。（ / space) so prices are never split."""
    lines, cur = [], ""
    tokens, tok = [], ""
    for ch in text:
        tok += ch
        if ch in "，；。）/":
            tokens.append(tok); tok = ""
    if tok:
        tokens.append(tok)
    for tk in tokens:
        if cur and len(cur) + len(tk) > width:
            lines.append(cur); cur = ""
        cur += tk
    if cur:
        lines.append(cur)
    return "\n".join(lines)


def exch_label(r: dict) -> str:
    return EXCHANGE_CN.get(r.get("exchange") or EXCHANGE_BINANCE, str(r.get("exchange")))


def chart_path(r: dict) -> Path:
    """Binance keeps the historical names; OKX gets an okx_ prefix so nothing is overwritten."""
    prefix = "okx_" if r.get("exchange") == EXCHANGE_OKX else ""
    base = f"{prefix}{r['symbol']}"
    if r.get("nested_signal"):
        if r["status"] == "可入场":
            nest_sfx = ""
        elif r["status"] == STATUS_RETEST:
            nest_sfx = "_retest"
        else:
            nest_sfx = "_watch"
        return OUT_DIR / f"{base}_nested{nest_sfx}.png"
    if r["status"] == STATUS_OBSERVE:
        return OUT_DIR / f"{base}_observe.png"
    if r["status"] == STATUS_RETEST:
        sfx = "_observe_retest" if r.get("tier") == TIER_WATCH else "_retest"
        return OUT_DIR / f"{base}{sfx}.png"
    p = OUT_DIR / f"{base}.png"
    if p.exists() and r["status"] == "观望":
        return OUT_DIR / f"{base}_watch.png"
    return p


def tag_same_coin(rows: list[dict]) -> int:
    """Mark rows whose coin also fired on the other exchange in this slot. Returns #rows marked."""
    by_coin: dict[str, list[dict]] = {}
    for r in rows:
        by_coin.setdefault(r.get("coin") or "", []).append(r)
    n = 0
    for coin, rs in by_coin.items():
        if not coin:
            continue
        for r in rs:
            others = [o for o in rs if o.get("exchange") != r.get("exchange")]
            if others:
                o = others[0]
                r["same_coin_on_other_exchange"] = {
                    "exchange": o.get("exchange"),
                    "exchange_cn": EXCHANGE_CN.get(o.get("exchange"), ""),
                    "symbol": o.get("symbol"),
                    "status": o.get("status"),
                    "tier": o.get("tier"),
                }
                n += 1
            else:
                r["same_coin_on_other_exchange"] = None
    return n


def write_outputs(meta: dict, rows: list[dict]):
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    serializable = []
    for r in rows:
        item = {k: v for k, v in r.items() if k not in ("L", "H", "R", "lt", "rt", "y1", "y2")
                and not k.startswith("_")}
        serializable.append(item)
    payload = {**meta, "n": len(rows), "signals": serializable}
    (OUT_DIR / "signals.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, default=str), encoding="utf-8"
    )

    lines = [
        "# 15m 头肩顶做空扫描（A+C，不自动下单）",
        "",
        f"扫描时间：{meta['asof_shanghai']}（北京时间）",
        f"最后一根已收盘 15m：{meta['last_bar_shanghai']}（北京时间）",
        f"核心池：币安 {meta.get('pool_size_binance', meta['pool_size'])} 个（`core_pool.json`）"
        f" + 欧易 {meta.get('pool_size_okx', 0)} 个（`okx_pool.json`）"
        + ("" if meta.get("okx_ok", True) else f"；欧易本轮跳过：{meta.get('okx_error', '')}"),
        "欧易与币安用同一套规则；规则只在币安数据上回测过，欧易未单独验证。",
        "规则：`hs_15m_breakout_quality.md`（破位即入 + 高质量三门槛 + λ=1.5 + 1H 明显偏多禁空 + 量度 60%@1.0H / 余仓 1.5H）。",
        "",
        f"可入场 {meta['n_entry']} 个，观望 {meta['n_watch']} 个，观察（未验证 near-miss）{meta.get('n_observe', 0)} 个。",
        "",
    ]
    nested_rows = [r for r in rows if r.get("nested_signal")]
    rows = [r for r in rows if not r.get("nested_signal")]
    entries = [r for r in rows if r["status"] == "可入场"]
    watches = [r for r in rows if r["status"] == "观望"]
    if entries:
        lines += [
            "## 可入场",
            "",
            "| 交易所 | 品种 | 左/头/右（北京） | 颈线 | 建议入场 | 止损 | 1.0H | 1.5H | 当前价 | 风报 | 距止损 | 图 |",
            "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|",
        ]
        for r in entries:
            lines.append(
                f"| {exch_label(r)} | {r['symbol']} | {r['L_time']} / {r['H_time']} / {r['R_time']} | "
                f"{fmt_px(r['neck'])} | {fmt_px(r['suggest_entry'])} | {fmt_px(r['stop'])} | "
                f"{fmt_px(r['target_1h'])} | {fmt_px(r['target_15h'])} | {fmt_px(r['current'])} | "
                f"{fmt_rr(r['rr'])} | {r['dist_stop_pct']:+.2f}% | `{Path(r['chart']).name}` |"
            )
            if r.get("note"):
                lines.append(f"|  |  | {r['note']} | | | | | | | | | |")
        lines.append("")
    else:
        lines += ["## 可入场", "", "当前没有可按规则考虑入场的破位单。", ""]

    if watches:
        lines += [
            "## 观望（形态已凝固、尚未有效跌破）",
            "",
            "| 交易所 | 品种 | 左/头/右（北京） | 颈线 | 预估止损 | 预估 1.0H / 1.5H | 当前价 | 状态 | 图 |",
            "|---|---|---|---:|---:|---:|---:|---|---|",
        ]
        for r in watches:
            lines.append(
                f"| {exch_label(r)} | {r['symbol']} | {r['L_time']} / {r['H_time']} / {r['R_time']} | "
                f"{fmt_px(r['neck'])} | {fmt_px(r['stop'])} | "
                f"{fmt_px(r['target_1h'])} / {fmt_px(r['target_15h'])} | "
                f"{fmt_px(r['current'])} | 观望 | `{Path(r['chart']).name}` |"
            )
            if r.get("note"):
                lines.append(f"|  |  | {r['note']} | | | | | | |")
        lines.append("")
    else:
        lines += ["## 观望", "", "当前没有高质量、右肩已确认且仍在 24 根破位窗内的观望形态。", ""]

    observes = [r for r in rows if r["status"] == STATUS_OBSERVE]
    if observes:
        lines += [
            "## 观察（near-miss，未验证，建议风险 0.5%）",
            "",
            "| 交易所 | 品种 | 左/头/右（北京） | 差的条件 | 建议入场 | 止损 | 1.0H | 1.5H | 当前价 | 风报 | 图 |",
            "|---|---|---|---|---:|---:|---:|---:|---:|---:|---|",
        ]
        for r in observes:
            lines.append(
                f"| {exch_label(r)} | {r['symbol']} | {r['L_time']} / {r['H_time']} / {r['R_time']} | "
                f"{r.get('missed_text', '')} | {fmt_px(r['suggest_entry'])} | {fmt_px(r['stop'])} | "
                f"{fmt_px(r['target_1h'])} | {fmt_px(r['target_15h'])} | {fmt_px(r['current'])} | "
                f"{fmt_rr(r['rr'])} | `{Path(r['chart']).name}` |"
            )
        lines.append("")
    else:
        lines += ["## 观察", "", "当前没有差一条的 near-miss 形态。", ""]

    lines += [
        "建议入场对「可入场」是现价或官方下一根开盘；对「观望」必须等有效跌破，不要提前空。",
        f"风报 = (当前价 − 1.0H) / (止损 − 当前价)，必须 ≥ {RR_MIN:.1f} 才允许标成可入场。",
        "「同币另一所」列出同一轮里另一家交易所也出信号的同一个币，可合并看。",
        "本扫描不自动下单。",
        "",
    ]
    if nested_rows:
        lines += ["## 嵌套小头肩（大头肩右肩内的小头肩，未验证，建议风险 0.5%，独立记账）", ""]
        for r in nested_rows:
            lines.append(f"- {exch_label(r)} {r['symbol']} {r['status']}：{r.get('nested_text', '')} "
                         f"入场 {fmt_px(r.get('suggest_entry') or r.get('break_level'))} 止损 {fmt_px(r.get('stop'))} "
                         f"1.0H {fmt_px(r.get('target_1h'))} 1.5H {fmt_px(r.get('target_15h'))} `{Path(r['chart']).name}`")
        lines.append("")
    same = [r for r in rows if r.get("same_coin_on_other_exchange")]
    if same:
        lines += ["## 同一个币两所同时出信号", ""]
        for r in same:
            o = r["same_coin_on_other_exchange"]
            lines.append(
                f"- {exch_label(r)} {r['symbol']}（{r['status']}） ↔ "
                f"{EXCHANGE_CN.get(o.get('exchange'), o.get('exchange'))} {o.get('symbol')}（{o.get('status')}）"
            )
        lines.append("")
    (OUT_DIR / "scan.md").write_text("\n".join(lines), encoding="utf-8")


def make_demo_chart() -> str:
    """Reproduce the 2026-11-07 NEARUSDT A+C winner to prove annotations render."""
    from hs_backtest import load_ohlcv
    try:
        raw15 = load_ohlcv("NEARUSDT", "15m")
        raw1 = load_ohlcv("NEARUSDT", "1h")
    except Exception:
        raw15 = raw1 = None
    if raw15 is None or len(raw15) < 200:
        raw15 = fetch_klines("NEARUSDT", "15m", 1500)
        raw1 = fetch_klines("NEARUSDT", "1h", 500)
    if raw15 is None or len(raw15) < 200:
        return "demo skipped (no NEARUSDT data)"
    df15 = add_indicators(raw15)
    df1 = add_indicators(raw1)
    sigs = collect_ac_signals("NEARUSDT", df15, df1)
    target = pd.Timestamp("2026-11-07 10:00:00", tz="UTC")  # 18:00 Beijing
    chosen = None
    for sig in sigs:
        if abs((_ts(sig.entry_time) - target) / pd.Timedelta(minutes=15)) <= 4:
            chosen = sig
            break
    if chosen is None and sigs:
        # fall back to the signal whose entry is closest to that stamp
        chosen = min(sigs, key=lambda s: abs((_ts(s.entry_time) - target).total_seconds()))
    if chosen is None:
        return "demo skipped (no A+C signal on NEARUSDT)"
    lt, y1, rt, y2 = troughs(df15, chosen.L, chosen.H, chosen.R)
    row = {
        "symbol": "NEARUSDT",
        "status": "示范（历史成交）",
        "L": int(chosen.L), "H": int(chosen.H), "R": int(chosen.R),
        "lt": lt, "y1": y1, "rt": rt, "y2": y2,
        "suggest_entry": float(chosen.entry_px),
        "official_entry": float(chosen.entry_px),
        "stop": float(chosen.stop),
        "target_1h": float(chosen.target),
        "target_15h": float(chosen.target15),
    }
    attach_neck_slope(row, df15)
    attach_shoulder_prop(row, df15)
    out = OUT_DIR / "_demo_NEARUSDT.png"
    plot_setup(df15, row, out, title_extra="demo NEAR 2026-11-07")
    return f"wrote {out} ({out.stat().st_size} bytes)"


def clear_old_charts():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for p in OUT_DIR.glob("*.png"):
        if p.name.startswith("_demo_"):
            continue
        p.unlink(missing_ok=True)


def live_v6(symbol: str, df15: pd.DataFrame, df1: pd.DataFrame, now: pd.Timestamp,
            events: list[dict] | None = None, exchange: str | None = None) -> list[dict]:
    """2026-11-14 三栋: 15m v6 rows (可入场 / 已破位·等回踩) after a close below the v6 neckline.
    Same live gates as the old rule (fresh <= 24 bars, price between stop and TP1, R:R >= RR_MIN,
    1H veto now). Tier 'v6', 0.5% risk, own paper book; unvalidated."""
    import scan_v6 as S6
    if events is None:
        events = S6.detect_15m(symbol, df15, df1)
    rows: list[dict] = []
    for ev in events:
        sig = ev["sig"]
        if ev["kind"] == "entry":
            got = live_entries(symbol, df15, df1, [sig], now)
            # t505：现价盈亏比 < 1 但颈线回踩盈亏比仍 ≥ 1 → 仍发「已破位·等回踩」，不改成可入场
            if not got:
                got = live_retest(symbol, df15, df1, [sig], now, tier=S6.TIER_V6,
                                  suggested_risk_pct=S6.V6_RISK_PCT, break_levels=[float(ev["brk"])])
        else:
            got = live_retest(symbol, df15, df1, [sig], now, tier=S6.TIER_V6,
                              suggested_risk_pct=S6.V6_RISK_PCT, break_levels=[float(ev["brk"])])
        for r in got:
            et = pd.Timestamp(r["official_entry_time"]).tz_localize("Asia/Shanghai")
            valid_until = et + ENTRY_FRESH_BARS * BAR_15
            lev = None
            ref = float(r.get("suggest_entry") or r.get("official_entry") or 0)
            if ref and r["stop"] > ref:
                d = (r["stop"] - ref) / ref
                lev = max(1, min(50, int(math.floor(1.0 / (2.0 * d + 0.005)))))
            r.update({
                "tier": S6.TIER_V6, "suggested_risk_pct": S6.V6_RISK_PCT, "timeframe": "15m",
                "neck": float(ev["neck"]), "break_level": float(ev["brk"]),
                "break_bar_shanghai": to_shanghai(df15["dt"].iloc[int(ev["t"])]),
                "valid_until_shanghai": r.get("valid_until_shanghai") or to_shanghai(valid_until.tz_convert("UTC")),
                "leverage_cap": lev, "leverage_note": (f"杠杆≤{lev}x（强平距离≥2×止损距离）" if lev else None),
                "exits": "TP1=1.0H 平60%后止损移到保本；TP2=1.5H 平余仓",
                "entry_projected": bool(ev.get("entry_projected")),
            })
            S6.decorate(r, df15, int(ev["t"]), "15m", pivot_confirmation)
            vol_ann = S6.break_vol_annotation(
                ev.get("vol_ratio", getattr(sig, "vol_ratio", 0.0)),
                lam=ev.get("vol_ratio_lam", LAM),
            )
            r.update(vol_ann)
            r["break_i"] = int(ev["t"])
            head = ("15m 已收盘跌破 v6 颈线（三栋认肩），" if r["status"] == "可入场" else "")
            proj_note = ""
            if ev.get("entry_projected"):
                proj_note = " " + (ev.get("entry_projected_note") or S6.ENTRY_PROJECTED_NOTE)
                # Prefer projected-entry wording over live_entries' "下一根已开盘" default.
                if "破位下一根已开盘" in (r.get("note") or ""):
                    r["note"] = "破位当根收盘可发；下一根尚未开出，官方入场为投影（收盘价 / +15m）。"
            r["note"] = (head + (r.get("note") or "")
                         + " 15m·v6 三栋认肩·未验证，建议风险 0.5%，单独记账（paper_v6_15m）。"
                         + " " + vol_ann["break_vol_text"] + proj_note)
            attach_shoulder_prop(r, df15)
            import same_hr_ls as SHLS
            SHLS.finalize_row(r, df15, ev, to_shanghai)
            S6.attach_pattern_quality(r, df15, ev)
            # t516 round3：attach 前写齐破位棒下标（break_i 已在上方写入；_ev_t 不得拖到 attach 后）
            r["_ev_t"] = int(ev["t"])
            try:
                import first_break_prep as _FBP
                _FBP.stamp_bar_ohlc(r, df15, break_i=int(ev["t"]))
            except Exception:
                pass
            if exchange:
                r["exchange"] = exchange
            r.setdefault("timeframe", "15m")
            NSP.attach_scoreboard(r, df15, df_htf=df1, htf_ts=now, htf_bar_delta=BAR_1H, require_htf=True)
            if r.get("htf_supports_short") is False:
                try:
                    import htf_short_support as _HSS
                    _HSS.maybe_log_htf_gate_block(r, side="short", df_htf=df1, htf_ts=now)
                except Exception:
                    pass
            VAO.attach_to_row(r, df15)
            import notify_score_and_alt_stop as NSAS
            NSAS.attach_score_and_alt_stop(r, df15, df_htf=df1, htf_ts=now, htf_bar_delta=BAR_1H)
            # t505：K线形态识别（置 pivot_engulfing/dark_cloud_cover；只标注，非门）
            try:
                import candle_pattern_labels as CPL
                CPL.annotate_row_candle_patterns(r, df15)
            except Exception as e:
                print(f"  candle pattern attach skipped: {type(e).__name__} {e}", flush=True)
            # 2026-12-08 四层打分上图 + 段内红绿（只标注；在 NSAS 之后、通知门判定之前/之后均不改门）
            try:
                import four_layer_score_chart as FL
                FL.attach_four_layer(r, df15, df_htf=df1, htf_ts=now, htf_bar_delta=BAR_1H)
                FL.attach_notify_line(r)
            except Exception as e:  # annotation only; never break the scan
                print(f"  four-layer annotation skipped: {type(e).__name__} {e}", flush=True)
            # 2026-12-09 t491u：对称优选左肩 + 形态淘汰（淘汰不通知）+ 百分制评分
            try:
                import pattern_cull_and_score100 as PCS
                # T-47 候选：打分前用本扫描已有 1H 数据补齐分数板高周期（只标注；不改 in_scope / htf_align_*）
                PCS.attach_cull_and_score100(r, df15, df_htf=df1, htf_ts=now)
                if r.get("notify_blocked_by_cull") or r.get("pattern_cull") is True or r.get("culled_pattern") is True:
                    print(f"  cull {r.get('symbol')} preferred_L={r.get('sym_preferred_L_time')} reasons={r.get('pattern_cull_reasons')}", flush=True)
                    continue
            except Exception as e:  # noqa: BLE001
                print(f"  pattern cull/score100 skipped: {type(e).__name__} {e}", flush=True)
                continue
            # s2 priority band: do not enter the existing neck-break notify review.
            # Observe annotation must not resurrect a vetoed row (keep the veto, do not resend).
            if r.get("status") in NSP.NECK_BREAK_NOTIFY_STATUSES and not NSP.may_enter_neck_break_notify_review(r):
                continue
            # PR #24 方案 B：仅对已过初筛的候选评估直属 1H + 按需背景 4H/1D/BTC。
            if r.get("status") in NSP.NECK_BREAK_NOTIFY_STATUSES:
                try:
                    import htf_strict_gate as HSG
                    HSG.attach_htf_strict_gate(
                        r, side="short", tf="15m", asof_ts=now, df_direct=df1,
                        direct_bar_delta=BAR_1H, allow_fetch=True,
                    )
                    if HSG.htf_strict_notify_blocked(r):
                        continue
                    if not NSP.may_enter_neck_break_notify_review(r):
                        continue
                    try:
                        import ltf_preentry_split as LPS
                        LPS.attach_to_row(r)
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
            # PR-3: M1-M4a/b + N1 pure shadow labels (record only; HS_HARD_M_GATES default 0).
            try:
                import shadow_m_gates as SMG
                SMG.attach(r, df15, side="short")
                if SMG.hard_blocked(r):
                    print(f"  shadow-m hard gate 15m {symbol} blocked reasons={r.get('shadow_m_hard_reasons')}", flush=True)
                    continue
            except Exception as e:  # noqa: BLE001
                print(f"  shadow m-gates skipped: {type(e).__name__} {e}", flush=True)
            rows.append(r)
    entry_heads = {r["H"] for r in rows if r["status"] == "可入场"}
    return [r for r in rows if r["status"] == "可入场" or r["H"] not in entry_heads]


def scan_symbol(exchange: str, sym: str, df15: pd.DataFrame, df1: pd.DataFrame,
                now: pd.Timestamp) -> tuple[list[dict], pd.DataFrame | None]:
    """15m scan for one symbol on one exchange. Since 2026-11-14 (V6_15M) only the v6 三栋认肩
    rule produces rows; the old A+C formal / 观望 / 观察 tiers are no longer generated."""
    df15i = add_indicators(df15)
    df1i = add_indicators(df1)
    if V6_15M:
        try:
            rows = live_v6(sym, df15i, df1i, now, exchange=exchange)
        except Exception as e:  # noqa: BLE001
            print(f"  FAIL {exchange}:{sym} v6: {type(e).__name__} {e}", flush=True)
            rows = []
        print(f"  {exchange[:3]} {sym:18s} v6 entry={sum(r['status'] == '可入场' for r in rows)} "
              f"retest={sum(r['status'] == STATUS_RETEST for r in rows)}", flush=True)
        if NESTED_15M:
            try:
                import nested_hs
                nest = nested_hs.scan_15m_nested(sym, df15i, df1i, rows, now=now)
                if nest:
                    print(f"  {exchange[:3]} {sym:18s} nested={len(nest)}", flush=True)
                rows = rows + nest
            except Exception as e:  # noqa: BLE001
                print(f"  FAIL {exchange}:{sym} nested: {type(e).__name__} {e}", flush=True)
        # Package 4: 旧票 fib 1.0 后保留反向孕育观察，不得被旧票池/跟踪态压制。
        try:
            import scan_v6 as _S6w
            import reverse_relay as _RR
            _tickets, _states = _RR.load_stage_tracking_readonly()
            _obs = _RR.collect_reverse_observe_rows(
                exchange=exchange, symbol=sym, tf="15m",
                watch_structs=list(getattr(_S6w, "WATCH_STRUCTURES_BUF", []) or []),
                active_tickets=_tickets, ticket_states=_states, side="short",
            )
            if _obs:
                for _o in _obs:
                    _RR.fill_missing_trade_levels(_o, df15i)
                rows = list(rows) + _obs
            for _r in rows:
                _RR.attach_reverse_relay_to_row(_r, active_tickets=_tickets, ticket_states=_states)
            _RR.persist_reverse_incubating([r for r in rows if r.get("reverse_incubating")])
            getattr(_S6w, "WATCH_STRUCTURES_BUF", []).clear()
        except Exception:
            try:
                import scan_v6 as _S6w
                getattr(_S6w, "WATCH_STRUCTURES_BUF", []).clear()
            except Exception:
                pass
        for r in rows:
            r["exchange"] = exchange
            r["exchange_cn"] = EXCHANGE_CN[exchange]
            r["coin"] = okx_market.coin_key(sym, exchange)
            # Nested inner rows (and any missed base row): overlay quality on output only.
            import scan_v6 as _S6q
            _S6q.attach_pattern_quality(r, df15i)
        return rows, df15i
    recs = scan_line(sym, df15i, BAR_15, df1i, BAR_1H)
    sigs = collect_ac_signals(sym, df15i, df1i, recs=recs)
    ents = live_entries(sym, df15i, df1i, sigs, now)
    retests = live_retest(sym, df15i, df1i, collect_lowrr_breakouts(recs), now)
    wts = [watch_to_row(w, df15i) for w in find_watch(sym, df15i, df1i, now)]
    try:
        obs = live_observe(sym, df15i, df1i, recs, now)
        obs += live_observe_retest(sym, df15i, df1i, recs, now)
        obs = merge_tiers(ents + retests, obs)
    except Exception as e:  # near-miss tier must never break formal scanning
        print(f"  FAIL {exchange}:{sym} observe: {type(e).__name__} {e}", flush=True)
        obs = []
    print(f"  {exchange[:3]} {sym:18s} ac={len(sigs):3d} entry={len(ents)} retest={len(retests)} "
          f"watch={len(wts)} observe={len(obs)}",
          flush=True)
    rows = ents + retests + wts + obs
    if NESTED_15M:
        # 2026-11-12 嵌套头肩 (unvalidated, own book, never gates or changes the BASE rows' levels)
        try:
            import nested_hs
            nest = nested_hs.scan_15m_nested(sym, df15i, df1i, rows, now=now)
            if nest:
                print(f"  {exchange[:3]} {sym:18s} nested={len(nest)}", flush=True)
            rows = rows + nest
        except Exception as e:  # noqa: BLE001
            print(f"  FAIL {exchange}:{sym} nested: {type(e).__name__} {e}", flush=True)
    for r in rows:
        r["exchange"] = exchange
        r["exchange_cn"] = EXCHANGE_CN[exchange]
        r["coin"] = okx_market.coin_key(sym, exchange)
        if r.get("htf_supports_short") is False:
            try:
                import htf_short_support as _HSS
                _HSS.maybe_log_htf_gate_block(r, side="short", df_htf=df1i, htf_ts=now)
            except Exception:
                pass
    return rows, df15i


CYCLE_BARS_CACHE_PATH = OUT_DIR / "_cycle_bars_cache.pkl"


def _save_cycle_bars_cache(bars_cache: dict) -> None:
    """Persist this cycle's fetched 15m/1h DataFrames so ihs_long_notify_path skips duplicate HTTP."""
    if not bars_cache:
        return
    try:
        import os, pickle
        OUT_DIR.mkdir(parents=True, exist_ok=True)
        tmp = CYCLE_BARS_CACHE_PATH.with_suffix(".pkl.tmp")
        with open(tmp, "wb") as f:
            pickle.dump({"ts": time.time(), "bars": bars_cache}, f, protocol=pickle.HIGHEST_PROTOCOL)
        os.replace(tmp, CYCLE_BARS_CACHE_PATH)
    except Exception as e:  # noqa: BLE001
        print(f"  cycle_bars_cache save skip: {type(e).__name__}: {e}", flush=True)


def _stage_state_differs_from_disk(STF, state: dict) -> bool:
    """True when writing ``state`` would change the on-disk stage state (or the file is absent/unreadable)."""
    try:
        path = Path(STF.STATE_PATH)
        if not path.exists():
            return True
        disk = json.loads(path.read_text(encoding="utf-8"))
    except Exception:  # noqa: BLE001
        return True
    return disk != state


def _prebreak_legacy_ingest(exchange: str, sym: str, df1) -> None:
    """Original per-symbol load/ingest/save path (fallback only if the hoisted preload failed)."""
    import prebreak_watch_pool as PWP
    import stage_tracking_followup as STF
    _st = STF._load_stage_state({"emitted": {}, "tickets": {}, "delivered_tickets": {}})
    _pool = PWP.load_pool(_st)
    PWP.ingest_frame(_pool, exchange=exchange, symbol=sym, tf="1h", df=df1)
    try:
        import kline_cache as KC
        _df4 = KC.load_cached(exchange, sym, "4h")
    except Exception:
        _df4 = None
    if _df4 is not None and len(_df4):
        PWP.ingest_frame(_pool, exchange=exchange, symbol=sym, tf="4h", df=_df4)
    PWP.save_pool(_st, _pool)
    STF._atomic_write(STF.STATE_PATH, _st)


def _prebreak_hoisted_ingest(ctx: dict, exchange: str, sym: str, df1) -> None:
    """Ingest one symbol into the in-memory pool loaded once per run_exchange.

    Rolls the pool back to its pre-symbol snapshot if this symbol raises, matching the
    old per-symbol path where a failed symbol never reached save_pool.
    """
    import copy
    PWP = ctx["PWP"]
    pool = ctx["pool"]
    st = ctx["st"]
    snap = dict(pool)
    marks_snap = copy.deepcopy(st.get(PWP.INGEST_MARKS_KEY)) if isinstance(st, dict) else None
    try:
        # T-131b: 1H/4H detection only depends on closed HTF bars; if the last closed bar is the
        # same one already ingested (same rules version), skip the repeated ingest_frame.
        if not PWP.ingest_unchanged(st, exchange=exchange, symbol=sym, tf="1h", df=df1):
            PWP.ingest_frame(pool, exchange=exchange, symbol=sym, tf="1h", df=df1)
            PWP.record_ingest_mark(st, exchange=exchange, symbol=sym, tf="1h", df=df1)
        try:
            import kline_cache as KC
            _df4 = KC.load_cached(exchange, sym, "4h")
        except Exception:
            _df4 = None
        if _df4 is not None and len(_df4):
            if not PWP.ingest_unchanged(st, exchange=exchange, symbol=sym, tf="4h", df=_df4):
                PWP.ingest_frame(pool, exchange=exchange, symbol=sym, tf="4h", df=_df4)
                PWP.record_ingest_mark(st, exchange=exchange, symbol=sym, tf="4h", df=_df4)
    except Exception:
        pool.clear()
        pool.update(snap)
        if isinstance(st, dict):
            if marks_snap is None:
                st.pop(PWP.INGEST_MARKS_KEY, None)
            else:
                st[PWP.INGEST_MARKS_KEY] = marks_snap
        raise
    ctx["ok"] += 1


def _prebreak_flush(ctx: dict | None, exchange: str) -> None:
    """Persist the hoisted pool at most once per run_exchange, and only if the file would change."""
    if not ctx or ctx.get("ok", 0) <= 0:
        return
    try:
        PWP = ctx["PWP"]
        STF = ctx["STF"]
        PWP.save_pool(ctx["st"], ctx["pool"])
        if _stage_state_differs_from_disk(STF, ctx["st"]):
            STF._atomic_write(STF.STATE_PATH, ctx["st"])
    except Exception as _pwp_ex:  # noqa: BLE001
        print(
            f"  [ERROR] prebreak watch pool flush {exchange}: "
            f"{type(_pwp_ex).__name__} {_pwp_ex}",
            flush=True,
        )


def run_exchange(exchange: str, symbols: list[str], fetch, now: pd.Timestamp, rows: list[dict],
                 bars_cache: dict | None = None):
    """Scan one exchange's pool with bounded concurrent kline fetch.
    Returns (newest_bar_ts, n_ok, n_fail). Never raises. Preserves symbol order in rows."""
    import os
    from concurrent.futures import ThreadPoolExecutor

    newest = None
    n_ok = n_fail = 0
    if not symbols:
        return newest, n_ok, n_fail

    default_workers = "6" if exchange == EXCHANGE_BINANCE else "4"
    env_key = "HS_SCAN_WORKERS_BINANCE" if exchange == EXCHANGE_BINANCE else "HS_SCAN_WORKERS_OKX"
    workers = max(1, min(10, int(os.environ.get(env_key, default_workers))))

    def _fetch_one(sym: str):
        try:
            df15 = fetch(sym, "15m", KLINE_LIMIT_15M)
            df1 = fetch(sym, "1h", KLINE_LIMIT_1H)
            return sym, df15, df1, None
        except Exception as e:  # noqa: BLE001
            return sym, None, None, e

    if workers == 1 or len(symbols) <= 1:
        fetched_iter = (_fetch_one(sym) for sym in symbols)
        pool_ctx = None
    else:
        pool_ctx = ThreadPoolExecutor(max_workers=workers)
        fetched_iter = pool_ctx.map(_fetch_one, symbols)

    # T-131: load the stage state + prebreak pool once per exchange instead of once per symbol
    # (the state file is multi-MB; per-symbol full read/serialize/write dominated scan time).
    _pwp_ctx = None
    _pwp_legacy = False
    try:
        import prebreak_watch_pool as _PWP0
        import stage_tracking_followup as _STF0
        _st0 = _STF0._load_stage_state({"emitted": {}, "tickets": {}, "delivered_tickets": {}})
        _pwp_ctx = {"PWP": _PWP0, "STF": _STF0, "st": _st0, "pool": _PWP0.load_pool(_st0), "ok": 0}
    except Exception as _pwp_pre_ex:  # noqa: BLE001
        _pwp_legacy = True
        print(
            f"  [ERROR] prebreak watch pool preload {exchange}: "
            f"{type(_pwp_pre_ex).__name__} {_pwp_pre_ex}; falling back to per-symbol path",
            flush=True,
        )

    try:
        for sym, df15, df1, err in fetched_iter:
            if err is not None:
                n_fail += 1
                print(f"  FAIL {exchange}:{sym} fetch: {type(err).__name__} {err}", flush=True)
                continue
            if bars_cache is not None:
                if df15 is not None and len(df15):
                    bars_cache[(exchange, sym, "15m")] = df15
                if df1 is not None and len(df1):
                    bars_cache[(exchange, sym, "1h")] = df1
            if df15 is None or len(df15) < 120 or df1 is None or len(df1) < 80:
                print(f"  skip {exchange}:{sym} short history 15m={0 if df15 is None else len(df15)}", flush=True)
                continue
            try:
                found, df15i = scan_symbol(exchange, sym, df15, df1, now)
                try:
                    if _pwp_legacy or _pwp_ctx is None:
                        _prebreak_legacy_ingest(exchange, sym, df1)
                    else:
                        _prebreak_hoisted_ingest(_pwp_ctx, exchange, sym, df1)
                except Exception as _pwp_ex:  # noqa: BLE001
                    print(
                        f"  [ERROR] prebreak watch ingest {exchange}:{sym}: "
                        f"{type(_pwp_ex).__name__} {_pwp_ex}",
                        flush=True,
                    )
                last = _ts(df15i["dt"].iloc[-1])
                newest = last if newest is None else max(newest, last)
                n_ok += 1
                for r in found:
                    chart = chart_path(r)
                    plot_setup(df15i, r, chart, title_extra=(r.get("tier_cn") or "") if r.get("v6") else "")
                    r["chart"] = str(chart)
                    r["data_source"] = binance_data.source_of(sym, exchange)
                    try:
                        r["chart_spec"] = chart_spec(df15i, r, "15m", title_extra=(r.get("tier_cn") or "") if r.get("v6") else "")
                    except Exception as e:  # noqa: BLE001  (chart spec is optional)
                        print(f"  chart_spec {exchange}:{sym}: {type(e).__name__} {e}", flush=True)
                    rows.append(r)
            except Exception as e:
                # One symbol must not abort the whole scan (and miss alerts / journal updates).
                n_fail += 1
                print(f"  FAIL {exchange}:{sym} scan: {type(e).__name__} {e}", flush=True)
                continue
    finally:
        if pool_ctx is not None:
            pool_ctx.shutdown(wait=True)
        _prebreak_flush(_pwp_ctx, exchange)
    return newest, n_ok, n_fail


def fetch_okx(sym: str, interval: str, limit: int) -> pd.DataFrame:
    try:
        import kline_cache as KC
        return KC.fetch_okx_closed(sym, interval, limit)
    except Exception as e:
        try:
            import kline_cache as KC
            KC.note_error(f"scan_15m.fetch_okx {sym} {interval}", e)
        except Exception:
            print(f"  kline_cache error scan_15m.fetch_okx {sym} {interval}: {type(e).__name__}: {e}", flush=True)
        okx_bar = {"1h": "1H", "4h": "4H", "1d": "1Dutc", "1D": "1Dutc"}.get(interval, interval)
        return okx_market.fetch_okx_klines(sym, okx_bar, limit)


OKX_MAX_CONSEC_FAIL = 5  # e.g. OKX down: stop hammering it this slot


def main() -> int:
    t_start = time.monotonic()
    if not POOL_PATH.exists():
        print(f"missing {POOL_PATH}; run build_core_pool.py first", file=sys.stderr)
        return 2
    pool = json.loads(POOL_PATH.read_text())
    symbols = [s["symbol"] if isinstance(s, dict) else s for s in pool["symbols"]]
    try:  # T-76：剔除已交割/结算/非 TRADING 的币安合约
        import contract_trading_filter as CTF
        _n0 = len(symbols)
        symbols = CTF.filter_symbols("binance", symbols)
        if len(symbols) != _n0:
            print(f"pool binance dropped {_n0 - len(symbols)} non-TRADING contracts", flush=True)
    except Exception as e:  # noqa: BLE001
        print(f"  contract trading filter skipped: {type(e).__name__} {e}", flush=True)
    print(f"pool binance {len(symbols)} symbols", flush=True)
    clear_old_charts()

    now = now_utc()
    rows: list[dict] = []
    bars_cache: dict = {}
    try:
        import htf_strict_gate as HSG
        HSG.reset_round_cache()
        HSG.prefetch_btc_background(EXCHANGE_BINANCE, allow_fetch=True)
    except Exception as e:  # noqa: BLE001
        print(f"  htf strict BTC prefetch skip: {type(e).__name__}: {e}", flush=True)
    newest, b_ok, b_fail = run_exchange(EXCHANGE_BINANCE, symbols, fetch_klines, now, rows, bars_cache=bars_cache)
    t_binance = time.monotonic() - t_start

    # ---- OKX: any failure skips OKX for this slot, never breaks Binance results ----
    okx_ok, okx_error, okx_syms = True, "", []
    t_okx0 = time.monotonic()
    o_ok = o_fail = 0
    try:
        okx_syms = okx_market.load_okx_pool(log=lambda m: print(m, flush=True))
        if not okx_syms:
            raise okx_market.OkxError("okx pool unavailable")
        print(f"pool okx {len(okx_syms)} symbols", flush=True)
        try:
            import htf_strict_gate as HSG
            HSG.prefetch_btc_background(EXCHANGE_OKX, allow_fetch=True)
        except Exception as e:  # noqa: BLE001
            print(f"  htf strict BTC prefetch skip okx: {type(e).__name__}: {e}", flush=True)
        consec = {"n": 0}

        def guarded_fetch(sym, interval, limit):
            if consec["n"] >= OKX_MAX_CONSEC_FAIL:
                raise okx_market.OkxError("too many consecutive OKX failures; skipping rest")
            try:
                df = fetch_okx(sym, interval, limit)
            except Exception:
                consec["n"] += 1
                raise
            consec["n"] = 0
            return df

        okx_rows: list[dict] = []
        o_newest, o_ok, o_fail = run_exchange(EXCHANGE_OKX, okx_syms, guarded_fetch, now, okx_rows, bars_cache=bars_cache)
        if o_ok == 0:
            raise okx_market.OkxError(f"no OKX symbol scanned ({o_fail} failures)")
        rows.extend(okx_rows)
        if consec["n"] >= OKX_MAX_CONSEC_FAIL:
            okx_ok, okx_error = False, f"partial: stopped after {OKX_MAX_CONSEC_FAIL} consecutive failures"
    except Exception as e:
        okx_ok, okx_error = False, f"{type(e).__name__}: {e}"
        print(f"OKX skipped this slot: {okx_error}", flush=True)
    t_okx = time.monotonic() - t_okx0

    _save_cycle_bars_cache(bars_cache)
    n_same = tag_same_coin(rows)

    try:
        demo_msg = make_demo_chart()
        print(demo_msg, flush=True)
    except Exception as _demo_exc:
        print(f"demo skipped (error: {type(_demo_exc).__name__}: {_demo_exc})", flush=True)

    meta = {
        "asof_utc": now.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "asof_shanghai": now.tz_convert("Asia/Shanghai").strftime("%Y-%m-%d %H:%M"),
        "last_bar_shanghai": (
            newest.tz_convert("Asia/Shanghai").strftime("%Y-%m-%d %H:%M") if newest is not None else ""
        ),
        "pool_size": len(symbols) + len(okx_syms),
        "pool_size_binance": len(symbols),
        "pool_size_okx": len(okx_syms),
        "exchanges": [EXCHANGE_BINANCE] + ([EXCHANGE_OKX] if okx_syms else []),
        "okx_ok": okx_ok,
        "okx_error": okx_error,
        "okx_scanned": o_ok,
        "binance_scanned": b_ok,
        "n_same_coin_rows": n_same,
        "n_entry": sum(1 for r in rows if r["status"] == "可入场" and not r.get("nested_signal")),
        "n_retest": sum(1 for r in rows if r["status"] == STATUS_RETEST and not r.get("nested_signal")),
        "n_watch": sum(1 for r in rows if r["status"] == "观望" and not r.get("nested_signal")),
        "n_nested": sum(1 for r in rows if r.get("nested_signal")),
        "n_observe": sum(1 for r in rows if r["status"] == STATUS_OBSERVE),
        "rule": "hs_15m_breakout_quality.md A+C",
        "okx_validation": "OKX 用同一规则扫描；规则只在币安数据上回测，欧易未单独验证。",
        "demo_chart": demo_msg,
        "scan_seconds_binance": round(t_binance, 1),
        "scan_seconds_okx": round(t_okx, 1),
        "scan_seconds_total": round(time.monotonic() - t_start, 1),
        "binance_data": binance_data.summary(),
    }
    # formal tier first (priority), observe last; Binance before OKX within a status
    order = {"可入场": 0, STATUS_RETEST: 1, "观望": 2, STATUS_OBSERVE: 3}
    rows.sort(key=lambda r: (order.get(r["status"], 9), 0 if r.get("exchange") == EXCHANGE_BINANCE else 1))
    write_outputs(meta, rows)
    print(f"wrote {OUT_DIR / 'signals.json'} entries={meta['n_entry']} retests={meta['n_retest']} "
          f"watches={meta['n_watch']} observes={meta['n_observe']} okx_ok={okx_ok} same_coin_rows={n_same}")
    print(f"scan duration total={meta['scan_seconds_total']}s binance={meta['scan_seconds_binance']}s "
          f"okx={meta['scan_seconds_okx']}s")
    print(f"wrote {OUT_DIR / 'scan.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
