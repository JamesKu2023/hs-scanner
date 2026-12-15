"""t516 高周期支持做空（结构门，隔离候选）。

规格：/workspace/trading/coordination/20261212_t516_htf_support_and_rising_five_wave_gate_spec.md

只回答：高周期（已收盘）是否支持做空。
- 下跌：高点降低，且低点不再抬升、前一个摆动低点已被跌破。
- 上涨后的破坏：此前高低点抬升，之后已收盘跌破最近一个抬升低点。
成交量 / RSI / MACD / 高周期看跌 K 线只记录，不单独放行，也不在结构已支持时再加必须全满足的门。
缺失或不支持 → 不通知。缺失不得当成支持。

摆动端点沿用 hs_shoulder_v3_core.SW_LEFT / SW_RIGHT 与现有 swing_highs；
摆动低点与 five_wave_notify_gate._swing_lows 同口径。不新发明深度倍数。
倒头肩做多路径不要调用本模块做否决。
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np

AUDIT_KEY = "htf_short_support"


def _finite(x):
    if x is None:
        return None
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return v if math.isfinite(v) else None


def _swing_lows(low):
    import hs_shoulder_v3_core as V
    n = len(low)
    out = np.zeros(n, bool)
    for p in range(V.SW_LEFT, n - V.SW_RIGHT):
        if low[p] <= low[p - V.SW_LEFT:p].min() and low[p] < low[p + 1:p + 1 + V.SW_RIGHT].min():
            out[p] = True
    return out


def _confirmed_swings(high, low, end: int, unit=None):
    """Confirmed swing highs/lows with right-side closed bars through end (inclusive).

    若提供 unit，则只保留「像样独立回调」深度 ≥ k·u 的显著摆动（k 沿用 hs_v6_core.K=1.5），
    避免微摆动把下跌误判成仍抬升。不新发明深度倍数。
    """
    import hs_shoulder_v3_core as V
    import hs_v6_core as C6
    sw = V.swing_highs(high)
    sl = _swing_lows(low)
    highs, lows = [], []
    for p in range(0, end + 1):
        if sw[p] and p + V.SW_RIGHT <= end:
            highs.append(int(p))
        if sl[p] and p + V.SW_RIGHT <= end:
            lows.append(int(p))
    if unit is None:
        return highs, lows
    k = float(C6.K)

    def thr(i):
        u = unit[i] if 0 <= i < len(unit) else float("nan")
        return k * u if u == u and u > 0 else float("inf")

    # 显著高点：其后到下一更高高点（或 end）窗口内，最深回撤 ≥ k·u
    sig_h = []
    for i, p in enumerate(highs):
        stop = end
        for q in highs[i + 1:]:
            if high[q] > high[p]:
                stop = q - 1
                break
        depth = 0.0
        for j in range(p + 1, stop + 1):
            depth = max(depth, float(high[p] - low[j]))
        if depth >= thr(p):
            sig_h.append(p)
    # 显著低点：对称（其后反弹 ≥ k·u）
    sig_l = []
    for i, p in enumerate(lows):
        stop = end
        for q in lows[i + 1:]:
            if low[q] < low[p]:
                stop = q - 1
                break
        rise = 0.0
        for j in range(p + 1, stop + 1):
            rise = max(rise, float(high[j] - low[p]))
        if rise >= thr(p):
            sig_l.append(p)
    return sig_h, sig_l


def _record_aux(df, end: int) -> dict:
    """Volume / RSI / MACD / last closed candle — record only, never gate alone."""
    out = dict(volume=None, rsi=None, macd_hist=None, bearish_candle=None)
    if df is None or end < 0 or end >= len(df):
        return out
    row = df.iloc[end]
    out["volume"] = _finite(row["volume"]) if "volume" in df.columns else None
    out["rsi"] = _finite(row["rsi"]) if "rsi" in df.columns else None
    if "macd_hist" in df.columns:
        out["macd_hist"] = _finite(row["macd_hist"])
    elif "macdhist" in df.columns:
        out["macd_hist"] = _finite(row["macdhist"])
    try:
        o, c = float(row["open"]), float(row["close"])
        out["bearish_candle"] = bool(c < o)
    except Exception:
        out["bearish_candle"] = None
    return out


def evaluate_htf_support(df_htf, *, asof_ts=None, bar_delta=None, end_index: int | None = None) -> dict:
    """Evaluate HTF short-support from closed structure.

    Parameters
    ----------
    df_htf : DataFrame with high/low/close (and preferably dt).
    asof_ts / bar_delta : if end_index is None, pick last HTF bar fully closed by asof_ts.
    end_index : explicit last closed bar index (inclusive).
    """
    out: dict[str, Any] = dict(
        evaluated=False,
        supports_short=False,
        reason="高周期数据缺失",
        mode=None,
        tf_end=None,
        swing_highs=[],
        swing_lows=[],
        last_hh=None,
        prev_hh=None,
        last_hl=None,
        prev_hl=None,
        broken_lifted_low=None,
        aux=None,
        note="t516：结构门；量/RSI/MACD/阴线只记录",
    )
    if df_htf is None or len(df_htf) == 0:
        return out
    high = df_htf["high"].to_numpy(dtype=float)
    low = df_htf["low"].to_numpy(dtype=float)
    close = df_htf["close"].to_numpy(dtype=float) if "close" in df_htf.columns else None

    end = end_index
    if end is None and asof_ts is not None and bar_delta is not None and "dt" in df_htf.columns:
        try:
            import pandas as pd
            ts = pd.Timestamp(asof_ts)
            if ts.tzinfo is None:
                ts = ts.tz_localize("UTC")
            else:
                ts = ts.tz_convert("UTC")
            delta = pd.Timedelta(bar_delta)
            end = None
            for i in range(len(df_htf)):
                t0 = pd.Timestamp(df_htf["dt"].iloc[i])
                if t0.tzinfo is None:
                    t0 = t0.tz_localize("UTC")
                else:
                    t0 = t0.tz_convert("UTC")
                if t0 + delta <= ts:
                    end = i
            if end is None:
                return out
        except Exception:
            return out
    if end is None:
        # no as-of: use last bar but caller should prefer closed-only frames
        end = len(df_htf) - 1
    end = int(end)
    if end < 0 or end >= len(df_htf):
        return out

    atrv = df_htf["atr"].to_numpy(dtype=float) if "atr" in df_htf.columns else None
    unit = None
    if atrv is not None:
        import hs_shoulder_v3_core as V
        unit = V.unit_series(atrv)
    highs, lows = _confirmed_swings(high, low, end, unit=unit)
    out.update(
        evaluated=True,
        swing_highs=highs[-6:],
        swing_lows=lows[-6:],
        tf_end=end,
        aux=_record_aux(df_htf, end),
    )
    if len(highs) < 2 or len(lows) < 1:
        out["reason"] = "高周期摆动不足，无法判定结构"
        out["supports_short"] = False
        out["mode"] = "insufficient_swings"
        return out

    h1, h0 = highs[-1], highs[-2]
    l1 = lows[-1]
    l0 = lows[-2] if len(lows) >= 2 else None
    out.update(
        last_hh=int(h1), prev_hh=int(h0),
        last_hl=int(l1), prev_hl=(None if l0 is None else int(l0)),
    )
    hh_lower = bool(high[h1] < high[h0])
    hh_higher = bool(high[h1] > high[h0])
    ll_lower = bool(l0 is not None and low[l1] < low[l0])
    hl_higher = bool(l0 is not None and low[l1] > low[l0])

    # --- 近端峰值后的破坏（覆盖头肩反弹造成「最后两高抬升」的误判）---
    # 在最近最多 4 个显著高点中取最高者 Hmax；若其后已收盘/摆动低点跌破 Hmax 之前的最近摆动低点，
    # 记为上涨后的破坏或下跌延续。不新发明深度倍数。
    recent_h = highs[-4:] if len(highs) >= 4 else list(highs)
    Hmax = max(recent_h, key=lambda i: float(high[i]))
    L_pres = [x for x in lows if x < Hmax]
    L_pre = L_pres[-1] if L_pres else None
    L_afters = [x for x in lows if x > Hmax]
    broken_pre = False
    if L_pre is not None:
        if any(float(low[x]) < float(low[L_pre]) - 1e-15 for x in L_afters):
            broken_pre = True
        if close is not None and np.isfinite(close[end]) and float(close[end]) < float(low[L_pre]) - 1e-15:
            broken_pre = True
    out["peak_high_idx"] = int(Hmax)
    out["peak_pre_low_idx"] = None if L_pre is None else int(L_pre)
    out["broken_lifted_low"] = None if L_pre is None else float(low[L_pre])

    # 下跌状态：最后两高降低，且低点不再抬升、前低已破
    prev_swing_low_broken = bool(ll_lower)
    if l0 is not None and close is not None and np.isfinite(close[end]):
        if float(close[end]) < float(low[l0]):
            prev_swing_low_broken = True
    lows_not_rising = (l0 is None) or (not hl_higher)

    if hh_lower and lows_not_rising and prev_swing_low_broken:
        out.update(
            supports_short=True,
            mode="downtrend",
            reason="高周期下跌：高点降低且低点不再抬升、前低已破",
        )
        return out

    # 上涨后的破坏：近端峰值之后跌破峰值前抬升/摆动低点；或此前 HH+HL 后收盘跌破最近抬升低点
    if broken_pre and L_pre is not None:
        out.update(
            supports_short=True,
            mode="uptrend_broken",
            reason="高周期上涨后的破坏：近端峰值之后已跌破峰值前摆动低点",
        )
        return out

    lifted_low_idx = None
    if hl_higher:
        lifted_low_idx = l1
    else:
        for j in range(len(lows) - 1, 0, -1):
            if low[lows[j]] > low[lows[j - 1]]:
                lifted_low_idx = lows[j]
                break
    was_up = False
    if hh_higher and hl_higher:
        was_up = True
    elif len(highs) >= 3 and len(lows) >= 3:
        if high[highs[-2]] > high[highs[-3]] and low[lows[-2]] > low[lows[-3]]:
            was_up = True
            if lifted_low_idx is None:
                lifted_low_idx = lows[-2]

    if was_up and lifted_low_idx is not None and close is not None:
        lift_px = float(low[lifted_low_idx])
        broken = bool(float(close[end]) < lift_px)
        if not broken and ll_lower and low[l1] < lift_px:
            broken = True
        out["broken_lifted_low"] = lift_px
        if broken:
            out.update(
                supports_short=True,
                mode="uptrend_broken",
                reason="高周期上涨后的破坏：已收盘跌破最近抬升低点",
            )
            return out

    # 明显仍看多：最近高低点抬升，且近端峰值前低未被跌破
    if hh_higher and hl_higher and not broken_pre:
        out.update(
            supports_short=False,
            mode="still_up",
            reason="高周期仍看多：高低点抬升且未跌破抬升低点",
        )
        return out

    out.update(
        supports_short=False,
        mode="not_support",
        reason="高周期结构不支持做空",
    )
    return out



def attach_htf_support(row: dict, df_htf=None, *, htf_ts=None, htf_bar_delta=None) -> dict:
    """Write AUDIT_KEY onto row. Never raises."""
    if not isinstance(row, dict):
        return row
    try:
        audit = evaluate_htf_support(df_htf, asof_ts=htf_ts, bar_delta=htf_bar_delta)
        row[AUDIT_KEY] = audit
        row["htf_supports_short"] = bool(audit.get("supports_short"))
        row["htf_support_reason"] = audit.get("reason")
        row["htf_support_mode"] = audit.get("mode")
    except Exception as exc:  # noqa: BLE001
        row[AUDIT_KEY] = dict(
            evaluated=False, supports_short=False, reason="高周期数据缺失",
            error=f"{type(exc).__name__}: {exc}",
        )
        row["htf_supports_short"] = False
        row["htf_support_reason"] = "高周期数据缺失"
    return row


def htf_support_passes(row) -> bool:
    """Gate helper: missing/unevaluated/not-support → False (缺失不当成支持)."""
    if not isinstance(row, dict):
        return False
    a = row.get(AUDIT_KEY)
    if not isinstance(a, dict):
        # allow explicit flag written without full audit
        if "htf_supports_short" in row:
            return bool(row.get("htf_supports_short"))
        return False
    if not a.get("evaluated"):
        return False
    return bool(a.get("supports_short"))
