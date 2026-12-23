"""PR #24 / 方案 B：多空镜像高周期硬门（单真源纯函数）。

直属高一周期：15m→1H / 1H→4H / 4H→1D。只消费 t0 + bar_delta <= asof_ts 的已收盘 K 线。
EMA20 / EMA50 / ATR14 复用 hs_backtest.ema / hs_backtest.atr，不发明新公式。
候选数值门槛一律标注「未验证候选阈值」。

三档环境变量 HS_HTF_STRICT_MODE（忽略大小写）：
  off     — 关闭方案 B，完全沿用 PR #23（A+C+D）基线
  shadow  — 只记结构化差异日志与黄牌警示，不拦截线上推送
  enforce — 默认值（未设置环境变量时即启用），按规则硬门拦截

底层评估只写一套做多逻辑；做空把 OHLC 取负翻转后走同一套，再映射结论。
"""
from __future__ import annotations

import math
import os
import sys
import threading
import time
from typing import Any

import numpy as np
import pandas as pd

# 未验证候选阈值：CHOCH 收盘突破幅度相对高周期 ATR14 的倍数，允许 0.3–0.5，默认 0.3。
CHOCH_ATR_MULT_DEFAULT = 0.3
CHOCH_ATR_MULT_MIN = 0.3
CHOCH_ATR_MULT_MAX = 0.5
# 未验证候选阈值：向下发散 EMA50 强压 / 向上发散 EMA50 承托的距离上限（× ATR14）。
EMA50_PRESS_ATR_MULT = 0.5

STRICT_MODE_ENV = "HS_HTF_STRICT_MODE"
VALID_MODES = ("off", "shadow", "enforce")
DEFAULT_MODE = "enforce"

DIRECT_TF = {"15m": "1h", "1h": "4h", "4h": "1d"}
DIRECT_DELTA = {
    "1h": pd.Timedelta(hours=1),
    "4h": pd.Timedelta(hours=4),
    "1d": pd.Timedelta(days=1),
}
BG_DELTA = {
    "4h": pd.Timedelta(hours=4),
    "1d": pd.Timedelta(days=1),
}

YELLOW_SIZE_HINT = "≤50% 减半档 / 同源批簇最多 1 笔"
YELLOW_MARK = "黄牌强警示"
SHADOW_LOG_PREFIX = "[htf-strict-shadow]"
BG_MISS_LOG_PREFIX = "[htf-strict-bg-miss]"

FETCH_TIMEOUT_SEC = float(os.environ.get("HS_HTF_STRICT_FETCH_TIMEOUT_SEC", "4"))
BTC_SYMBOL = {"binance": "BTCUSDT", "okx": "BTC-USDT-SWAP"}
BG_LIMIT = {"4h": 300, "1d": 200}

AUDIT_KEY = "htf_strict_gate"

_ROUND: dict[str, Any] = {
    "btc": {},          # (exchange, tf) -> df or None
    "btc_tried": set(),
    "frames": {},       # (exchange, sym, tf) -> df or None
    "bg_logged": set(),
}
_SHADOW_LOGGED: set[tuple] = set()
_STRICT_BLOCK_LOGGED: set[tuple] = set()


def _finite(x):
    if x is None:
        return None
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return v if math.isfinite(v) else None


def resolve_strict_mode(raw: str | None = None) -> str:
    """HS_HTF_STRICT_MODE; unset / unknown → enforce. Case-insensitive."""
    if raw is None:
        raw = os.environ.get(STRICT_MODE_ENV)
    if raw is None or str(raw).strip() == "":
        return DEFAULT_MODE
    mode = str(raw).strip().lower()
    return mode if mode in VALID_MODES else DEFAULT_MODE


def clamp_choch_atr_mult(value) -> float:
    v = _finite(value)
    if v is None:
        return CHOCH_ATR_MULT_DEFAULT
    return float(min(CHOCH_ATR_MULT_MAX, max(CHOCH_ATR_MULT_MIN, v)))


def reset_round_cache() -> None:
    """Clear per-scan-round BTC / background frames and log dedupe."""
    _ROUND["btc"] = {}
    _ROUND["btc_tried"] = set()
    _ROUND["frames"] = {}
    _ROUND["bg_logged"] = set()
    _SHADOW_LOGGED.clear()
    _STRICT_BLOCK_LOGGED.clear()


def _norm_tf(tf) -> str:
    s = str(tf or "15m").strip().lower()
    if s.startswith("nested-"):
        s = s[len("nested-"):]
    if s in ("1dutc", "1Dutc", "1day"):
        return "1d"
    if s in ("60m", "1hour"):
        return "1h"
    return s or "15m"


def _norm_side(side) -> str:
    return "long" if str(side or "").strip().lower() == "long" else "short"


def _offline_mode() -> bool:
    if os.environ.get("PYTEST_CURRENT_TEST"):
        return True
    if os.environ.get("HS_HTF_STRICT_OFFLINE") == "1":
        return True
    if os.environ.get("HS_BTC_CONTEXT_OFFLINE") == "1":
        return True
    if "--offline" in sys.argv:
        return True
    return False


def _ts_utc(value):
    ts = pd.Timestamp(value)
    if ts.tzinfo is None:
        return ts.tz_localize("UTC")
    return ts.tz_convert("UTC")


def last_closed_index(df, asof_ts, bar_delta) -> int | None:
    """Last bar with t0 + bar_delta <= asof_ts. None if no closed bar (no lookahead)."""
    if df is None or len(df) == 0 or asof_ts is None or bar_delta is None:
        return None
    if "dt" not in df.columns:
        return None
    try:
        ts = _ts_utc(asof_ts)
        delta = pd.Timedelta(bar_delta)
        end = None
        for i in range(len(df)):
            t0 = _ts_utc(df["dt"].iloc[i])
            if t0 + delta <= ts:
                end = i
        return end
    except Exception:
        return None


def _bar_ts(df, end: int):
    if df is None or end is None or end < 0:
        return None
    try:
        if "dt" in df.columns and end < len(df):
            return str(df["dt"].iloc[int(end)])
        if "open_time" in df.columns and end < len(df):
            return str(df["open_time"].iloc[int(end)])
    except Exception:
        return None
    return None


def flip_ohlc_frame(df):
    """Negate OHLC (high/low swapped). Never mutates the input. ATR stays unused until recompute."""
    if df is None or len(df) == 0:
        return None
    out = df.copy()
    high_o = df["high"].to_numpy(dtype=float)
    low_o = df["low"].to_numpy(dtype=float)
    out["high"] = -low_o
    out["low"] = -high_o
    if "open" in df.columns:
        out["open"] = -df["open"].astype(float)
    if "close" in df.columns:
        out["close"] = -df["close"].astype(float)
    drop = [c for c in ("ema20", "ema50", "ema60", "atr") if c in out.columns]
    if drop:
        out = out.drop(columns=drop)
    return out


def ensure_strict_indicators(df):
    """Copy +同源 EMA20 / EMA50 / ATR14. Never mutates the input / shared cache."""
    if df is None or len(df) == 0:
        return df
    work = df.copy()
    if "dt" not in work.columns and "open_time" in work.columns:
        work["dt"] = pd.to_datetime(work["open_time"], unit="ms", utc=True)
    if not all(c in work.columns for c in ("high", "low", "close")):
        return work
    from hs_backtest import atr as atr14
    from hs_backtest import ema as ema_fn
    close = work["close"].to_numpy(dtype=float)
    high = work["high"].to_numpy(dtype=float)
    low = work["low"].to_numpy(dtype=float)
    if "ema20" not in work.columns or not np.isfinite(work["ema20"].to_numpy(dtype=float)).any():
        work["ema20"] = ema_fn(close, 20)
    if "ema50" not in work.columns or not np.isfinite(work["ema50"].to_numpy(dtype=float)).any():
        work["ema50"] = ema_fn(close, 50)
    if "atr" not in work.columns:
        work["atr"] = atr14(high, low, close, 14)
    else:
        atrv = work["atr"].to_numpy(dtype=float)
        if not (np.isfinite(atrv).any() and np.nanmax(np.where(np.isfinite(atrv), atrv, np.nan)) > 0):
            work["atr"] = atr14(high, low, close, 14)
    return work.reset_index(drop=True)


def _swing_lows(low):
    import hs_shoulder_v3_core as V
    n = len(low)
    out = np.zeros(n, bool)
    for p in range(V.SW_LEFT, n - V.SW_RIGHT):
        if low[p] <= low[p - V.SW_LEFT:p].min() and low[p] < low[p + 1:p + 1 + V.SW_RIGHT].min():
            out[p] = True
    return out


def _confirmed_swings(high, low, end: int):
    import hs_shoulder_v3_core as V
    sw = V.swing_highs(high)
    sl = _swing_lows(low)
    highs, lows = [], []
    for p in range(0, end + 1):
        if sw[p] and p + V.SW_RIGHT <= end:
            highs.append(int(p))
        if sl[p] and p + V.SW_RIGHT <= end:
            lows.append(int(p))
    return highs, lows


def _ema_ready(df, end: int) -> bool:
    if df is None or end is None or end < 1:
        return False
    need = ("close", "ema20", "ema50", "atr")
    if any(c not in df.columns for c in need):
        return False
    try:
        vals = [
            float(df["close"].iloc[end]),
            float(df["ema20"].iloc[end]),
            float(df["ema20"].iloc[end - 1]),
            float(df["ema50"].iloc[end]),
            float(df["ema50"].iloc[end - 1]),
            float(df["atr"].iloc[end]),
        ]
    except Exception:
        return False
    if not all(math.isfinite(v) for v in vals):
        return False
    return vals[-1] > 0


def _stack_at(df, end: int) -> str | None:
    """bull: close > ema20 > ema50; bear: close < ema20 < ema50; else None."""
    if not _ema_ready(df, end):
        return None
    c = float(df["close"].iloc[end])
    e20 = float(df["ema20"].iloc[end])
    e50 = float(df["ema50"].iloc[end])
    if c > e20 > e50:
        return "bull"
    if c < e20 < e50:
        return "bear"
    return "range"


def _prepare_closed(df, asof_ts, bar_delta):
    if df is None or len(df) == 0:
        return None, None
    work = ensure_strict_indicators(df)
    if asof_ts is None or bar_delta is None:
        end = len(work) - 1 if work is not None and len(work) else None
        return work, end
    end = last_closed_index(work, asof_ts, bar_delta)
    return work, end


def _stage_new_low_index(low, swing_lows: list[int]) -> int | None:
    """Latest swing low that prints a stage new low vs prior swing lows."""
    if not swing_lows:
        return None
    stage = None
    running_min = None
    for p in swing_lows:
        px = float(low[p])
        if running_min is None or px < running_min - 1e-15:
            stage = int(p)
            running_min = px
    return stage if stage is not None else int(swing_lows[-1])


def _last_independent_high_before(swing_highs: list[int], before_idx: int) -> int | None:
    prev = [p for p in swing_highs if p < before_idx]
    return int(prev[-1]) if prev else None


def _eval_direct_long_canonical(df, end: int, *, choch_atr_mult: float) -> dict:
    """Single long-side direct-HTF core. Shorts reach here only after OHLC flip."""
    out = dict(
        ok=False,
        with_trend=False,
        choch_ok=False,
        mode="choch_fail",
        reason_code="choch_fail",
        reason="直属高周期逆势且未形成有效 CHOCH",
        lh_idx=None,
        lh_px=None,
        stage_low_idx=None,
        close=None,
        ema20=None,
        ema50=None,
        atr=None,
        htf_ts=_bar_ts(df, end),
    )
    if not _ema_ready(df, end):
        out.update(
            mode="direct_missing",
            reason_code="direct_missing",
            reason="直属高周期缺失或无法计算 EMA/ATR",
        )
        return out
    close = float(df["close"].iloc[end])
    ema20 = float(df["ema20"].iloc[end])
    ema20_prev = float(df["ema20"].iloc[end - 1])
    ema50 = float(df["ema50"].iloc[end])
    ema50_prev = float(df["ema50"].iloc[end - 1])
    atr = float(df["atr"].iloc[end])
    out.update(close=close, ema20=ema20, ema50=ema50, atr=atr)

    # 顺势直接过：close > ema50 且 ema20 >= ema50
    if close > ema50 and ema20 >= ema50:
        out.update(
            ok=True,
            with_trend=True,
            mode="with_trend",
            reason_code="with_trend",
            reason="直属高周期顺势：收盘站上 EMA50 且 EMA20 不低于 EMA50",
        )
        return out

    high = df["high"].to_numpy(dtype=float)
    low = df["low"].to_numpy(dtype=float)
    swing_highs, swing_lows = _confirmed_swings(high, low, end)
    stage_low = _stage_new_low_index(low, swing_lows)
    lh_idx = _last_independent_high_before(swing_highs, stage_low) if stage_low is not None else None
    out["stage_low_idx"] = stage_low
    out["lh_idx"] = lh_idx
    if lh_idx is None:
        out["reason"] = "直属高周期逆势：找不到创阶段新低前的独立波段高点 LH"
        return out
    lh_px = float(high[lh_idx])
    out["lh_px"] = lh_px
    # 未验证候选阈值：收盘突破 LH 幅度 >= choch_atr_mult × ATR14（默认 0.3，区间 0.3–0.5）
    broke = (close - lh_px) >= (choch_atr_mult * atr)
    ema20_up = ema20 >= ema20_prev
    close_above_ema20 = close > ema20
    # 未验证候选阈值：向下发散 EMA50 下方 < 0.5×ATR14 强压拒绝
    pressed = (
        ema50 < ema50_prev
        and ema20 < ema50
        and 0.0 <= (ema50 - close) < (EMA50_PRESS_ATR_MULT * atr)
    )
    out["choch_break"] = bool(broke)
    out["choch_ema20"] = bool(close_above_ema20 and ema20_up)
    out["choch_pressed"] = bool(pressed)
    if broke and close_above_ema20 and ema20_up and not pressed:
        out.update(
            ok=True,
            choch_ok=True,
            mode="choch_pass",
            reason_code="choch_pass",
            reason="直属高周期逆势但有效 CHOCH：收盘突破 LH 且站上走平/拐头向上的 EMA20",
        )
        return out
    bits = []
    if not broke:
        bits.append("收盘未以足够幅度突破 LH")
    if not close_above_ema20:
        bits.append("收盘未站上 EMA20")
    if not ema20_up:
        bits.append("EMA20 未走平或拐头向上")
    if pressed:
        bits.append("压在向下发散的 EMA50 下方不足 0.5×ATR")
    out["reason"] = "直属高周期逆势且未形成有效 CHOCH：" + "；".join(bits)
    return out


_SHORT_REASON = {
    "with_trend": "直属高周期顺势：收盘跌破 EMA50 且 EMA20 不高于 EMA50",
    "choch_pass": "直属高周期逆势但有效 CHOCH：收盘跌破 HL 且跌破走平/拐头向下的 EMA20",
    "choch_fail": "直属高周期逆势且未形成有效 CHOCH",
    "direct_missing": "直属高周期缺失或无法计算 EMA/ATR",
}


def evaluate_direct_htf(
    df_htf,
    *,
    side: str,
    asof_ts=None,
    bar_delta=None,
    choch_atr_mult: float = CHOCH_ATR_MULT_DEFAULT,
) -> dict:
    """Direct higher-TF trend / CHOCH. Closed bars only. Mirror via OHLC flip."""
    side_s = _norm_side(side)
    mult = clamp_choch_atr_mult(choch_atr_mult)
    work, end = _prepare_closed(df_htf, asof_ts, bar_delta)
    missing = dict(
        ok=False,
        with_trend=False,
        choch_ok=False,
        mode="direct_missing",
        reason_code="direct_missing",
        reason="直属高周期缺失或无法计算 EMA/ATR",
        htf_ts=None,
        tf_end=end,
        has_atr=False,
        side=side_s,
    )
    if work is None or end is None:
        return missing
    has_atr = "atr" in (df_htf.columns if df_htf is not None else [])
    if side_s == "long":
        audit = _eval_direct_long_canonical(work, end, choch_atr_mult=mult)
        audit.update(tf_end=end, has_atr=bool(has_atr), side="long")
        return audit
    flipped = flip_ohlc_frame(work)
    flipped = ensure_strict_indicators(flipped)
    audit = _eval_direct_long_canonical(flipped, end, choch_atr_mult=mult)
    code = audit.get("reason_code")
    audit["reason"] = _SHORT_REASON.get(code, audit.get("reason"))
    if code == "choch_fail" and audit.get("reason"):
        # keep detailed fail bits; wording stays short-side via the fail prefix
        detail = str(audit.get("reason") or "")
        if "：" in detail:
            audit["reason"] = "直属高周期逆势且未形成有效 CHOCH：" + detail.split("：", 1)[-1]
    audit.update(tf_end=end, has_atr=bool(has_atr), side="short", mirrored=True)
    # Map LH on flipped frame back: flipped high = -orig low, so LH_flip is orig HL.
    if audit.get("lh_idx") is not None:
        audit["hl_idx"] = audit.get("lh_idx")
        audit["hl_px"] = None if audit.get("lh_px") is None else -float(audit["lh_px"])
    return audit


def _bg_eval_frame(df, asof_ts, tf: str):
    delta = BG_DELTA.get(tf)
    work, end = _prepare_closed(df, asof_ts, delta)
    if work is None or end is None or not _ema_ready(work, end):
        return dict(available=False, stack=None, close=None, ema20=None, ema50=None, htf_ts=None, tf_end=end)
    return dict(
        available=True,
        stack=_stack_at(work, end),
        close=float(work["close"].iloc[end]),
        ema20=float(work["ema20"].iloc[end]),
        ema50=float(work["ema50"].iloc[end]),
        htf_ts=_bar_ts(work, end),
        tf_end=end,
        close_vs_ema50=float(work["close"].iloc[end]) - float(work["ema50"].iloc[end]),
    )


def _against_stack(side: str, stack: str | None) -> bool:
    if stack is None:
        return False
    if _norm_side(side) == "long":
        return stack == "bear"
    return stack == "bull"


def evaluate_cross_level(
    *,
    side: str,
    tf: str,
    asof_ts=None,
    df_direct=None,
    df_own_4h=None,
    df_own_1d=None,
    df_btc_4h=None,
    df_btc_1d=None,
    direct_bar_delta=None,
) -> dict:
    """15m red-card / yellow-card resonance. Background miss → yellow, never hard-kill."""
    side_s = _norm_side(side)
    tf_s = _norm_tf(tf)
    # 1H 的直属 4H / 4H 的直属 1D 同时充当跨级背景，供黄牌判定。
    if tf_s == "1h" and (df_own_4h is None or (hasattr(df_own_4h, "__len__") and len(df_own_4h) == 0)):
        df_own_4h = df_direct
    if tf_s == "4h" and (df_own_1d is None or (hasattr(df_own_1d, "__len__") and len(df_own_1d) == 0)):
        df_own_1d = df_direct
    own4 = _bg_eval_frame(df_own_4h, asof_ts, "4h")
    own1d = _bg_eval_frame(df_own_1d, asof_ts, "1d")
    btc4 = _bg_eval_frame(df_btc_4h, asof_ts, "4h")
    btc1d = _bg_eval_frame(df_btc_1d, asof_ts, "1d")
    direct_delta = direct_bar_delta or DIRECT_DELTA.get(DIRECT_TF.get(tf_s, "1h"))
    direct_work, direct_end = _prepare_closed(df_direct, asof_ts, direct_delta)
    direct_close = None
    direct_ema50 = None
    if direct_work is not None and direct_end is not None and _ema_ready(direct_work, direct_end):
        direct_close = float(direct_work["close"].iloc[direct_end])
        direct_ema50 = float(direct_work["ema50"].iloc[direct_end])

    own_against = bool(own4.get("available") and own1d.get("available")
                       and _against_stack(side_s, own4.get("stack"))
                       and _against_stack(side_s, own1d.get("stack")))
    btc_against = bool(
        (btc4.get("available") and _against_stack(side_s, btc4.get("stack")))
        or (btc1d.get("available") and _against_stack(side_s, btc1d.get("stack")))
    )
    own_any_against = bool(
        (own4.get("available") and _against_stack(side_s, own4.get("stack")))
        or (own1d.get("available") and _against_stack(side_s, own1d.get("stack")))
    )
    bg_missing = not all(x.get("available") for x in (own4, own1d, btc4, btc1d))

    # 红牌豁免：做多直属 1H close > ema50；做空镜像 close < ema50
    exempt = False
    if direct_close is not None and direct_ema50 is not None:
        if side_s == "long":
            exempt = direct_close > direct_ema50
        else:
            exempt = direct_close < direct_ema50

    red = False
    yellow = False
    reason_code = "pass"
    reason = "跨级共振未触发硬拦"
    if tf_s == "15m" and own_against and btc_against and not exempt:
        red = True
        reason_code = "red_card"
        reason = (
            "15m 跨级共振红牌：自身 4H 与 1D 双逆排且 BTC 4H 或 1D 逆排"
            if side_s == "long"
            else "15m 跨级共振红牌：自身 4H 与 1D 双逆排且 BTC 4H 或 1D 逆排（做空镜像）"
        )
    else:
        one_sided = (own_any_against and not btc_against) or (btc_against and not own_against)
        htf_cross = tf_s in ("1h", "4h") and (own_any_against or btc_against)
        if one_sided or htf_cross or bg_missing or (own_against and btc_against and exempt):
            yellow = True
            if bg_missing and not (one_sided or htf_cross or own_against):
                reason_code = "yellow_bg_missing"
                reason = "更高级背景周期取数失败或缺失，降级为黄牌警示"
            elif own_against and btc_against and exempt:
                reason_code = "red_card_exempt"
                reason = "跨级共振本可红牌，但直属高周期收盘站稳 EMA50，豁免放行并黄牌警示"
            else:
                reason_code = "yellow_card"
                reason = "单侧逆风或大周期跨级逆风，放行并黄牌强警示"

    yellow_text = None
    if yellow:
        yellow_text = (
            f"⚠️ {YELLOW_MARK}：{reason}（{YELLOW_SIZE_HINT}）"
        )
    return dict(
        red=red,
        yellow=yellow,
        exempt=exempt,
        reason_code=reason_code,
        reason=reason,
        yellow_text=yellow_text,
        own_against=own_against,
        btc_against=btc_against,
        bg_missing=bg_missing,
        own_4h=own4,
        own_1d=own1d,
        btc_4h=btc4,
        btc_1d=btc1d,
        direct_close=direct_close,
        direct_ema50=direct_ema50,
        side=side_s,
        tf=tf_s,
    )


def evaluate_htf_strict(
    *,
    side: str,
    tf: str,
    asof_ts=None,
    df_direct=None,
    df_own_4h=None,
    df_own_1d=None,
    df_btc_4h=None,
    df_btc_1d=None,
    direct_bar_delta=None,
    choch_atr_mult: float = CHOCH_ATR_MULT_DEFAULT,
    mode: str | None = None,
    btc_relay_facts: dict | None = None,
) -> dict:
    """Stateless scheme-B evaluator. Inject historical frames for对照回测.

    Only closed HTF bars (t0 + bar_delta <= asof_ts) are consumed.
    Package 4 overlays 变盘过渡 after the existing 单边空/单边多 hard gate.
    """
    mode_s = resolve_strict_mode(mode)
    side_s = _norm_side(side)
    tf_s = _norm_tf(tf)
    direct_tf = DIRECT_TF.get(tf_s, "1h")
    delta = direct_bar_delta if direct_bar_delta is not None else DIRECT_DELTA.get(direct_tf)
    out: dict[str, Any] = dict(
        evaluated=False,
        allow=True,
        blocked=False,
        would_block=False,
        yellow=False,
        yellow_text=None,
        mode=None,
        reason_code="off" if mode_s == "off" else None,
        reason="方案 B 关闭" if mode_s == "off" else None,
        strict_mode=mode_s,
        strict_gate=None,
        side=side_s,
        tf=tf_s,
        direct_tf=direct_tf,
        has_atr=False,
        htf_ts=None,
        note="方案 B 多空镜像高周期硬门；CHOCH 0.3×ATR 与 EMA50 0.5×ATR 为未验证候选阈值",
    )
    if mode_s == "off":
        out["evaluated"] = False
        out["strict_gate"] = "off"
        return out

    direct = evaluate_direct_htf(
        df_direct, side=side_s, asof_ts=asof_ts, bar_delta=delta, choch_atr_mult=choch_atr_mult,
    )
    cross = evaluate_cross_level(
        side=side_s, tf=tf_s, asof_ts=asof_ts, df_direct=df_direct,
        df_own_4h=df_own_4h, df_own_1d=df_own_1d,
        df_btc_4h=df_btc_4h, df_btc_1d=df_btc_1d,
        direct_bar_delta=delta,
    )
    out["direct"] = direct
    out["cross"] = cross
    out["has_atr"] = bool(direct.get("has_atr"))
    out["htf_ts"] = direct.get("htf_ts")
    out["evaluated"] = True

    blocked = False
    would_block = False
    yellow = bool(cross.get("yellow"))
    yellow_text = cross.get("yellow_text")
    reason_code = "pass"
    reason = "方案 B 放行"
    gate_mode = "pass"

    if direct.get("reason_code") == "direct_missing" or not direct.get("ok"):
        would_block = True
        reason_code = direct.get("reason_code") or "choch_fail"
        reason = direct.get("reason") or "直属高周期未通过"
        gate_mode = direct.get("mode") or "choch_fail"
    elif cross.get("red"):
        would_block = True
        reason_code = "red_card"
        reason = cross.get("reason")
        gate_mode = "red_card"
    elif cross.get("yellow"):
        reason_code = cross.get("reason_code") or "yellow_card"
        reason = cross.get("reason")
        gate_mode = "yellow"

    if mode_s == "shadow":
        blocked = False
        allow = True
        if would_block:
            yellow = True
            extra = f"⚠️ {YELLOW_MARK}：影子模式本可拦截（{reason}）（{YELLOW_SIZE_HINT}）"
            yellow_text = extra if not yellow_text else (yellow_text + "；" + extra)
            reason_code = "shadow_" + str(reason_code)
            gate_mode = "shadow"
    else:
        blocked = bool(would_block)
        allow = not blocked

    out.update(
        allow=allow,
        blocked=blocked,
        would_block=would_block,
        yellow=yellow,
        yellow_text=yellow_text,
        mode=gate_mode,
        reason_code=reason_code,
        reason=reason,
        strict_gate=reason_code,
        strict_mode=mode_s,
    )
    try:
        import market_regime as MR
        daily_stack = ((cross.get("btc_1d") or {}) if isinstance(cross, dict) else {}).get("stack")
        h4_stack = ((cross.get("btc_4h") or {}) if isinstance(cross, dict) else {}).get("stack")
        facts = dict(btc_relay_facts) if isinstance(btc_relay_facts, dict) else {}
        if not facts:
            facts = MR.infer_btc_4h_relay_facts(df_btc_4h, asof_ts=asof_ts)
        facts.setdefault("daily_stack", daily_stack)
        facts.setdefault("btc_4h_stack", h4_stack)
        regime_eval = MR.evaluate_market_regime(
            daily_stack=daily_stack,
            btc_4h_stack=h4_stack,
            btc_relay_facts=facts,
        )
        out = MR.apply_regime_to_gate(out, side=side_s, regime_eval=regime_eval)
        out["plan_b_regime_eval"] = regime_eval
        # Shadow never hard-blocks; keep that contract after the overlay.
        if mode_s == "shadow":
            out["blocked"] = False
            out["allow"] = True
        elif mode_s == "enforce":
            out["allow"] = not bool(out.get("blocked"))
    except Exception:
        pass
    return out


def _log_bg_miss(exchange, sym, tf, detail: str) -> None:
    key = (str(exchange or ""), str(sym or ""), str(tf or ""), str(detail))
    if key in _ROUND["bg_logged"]:
        return
    _ROUND["bg_logged"].add(key)
    try:
        print(
            f"{BG_MISS_LOG_PREFIX} exchange={exchange or '-'} sym={sym or '-'} tf={tf or '-'} "
            f"detail={str(detail).replace(' ', '_')}",
            flush=True,
        )
    except Exception:
        return


def log_strict_gate_block(row: dict | None, audit: dict | None, *, df_htf=None, htf_ts=None) -> None:
    """Reuse [htf-gate-block] and append strict_gate / strict_mode. Never raises."""
    try:
        import htf_short_support as HSS
        row = row if isinstance(row, dict) else {}
        audit = audit if isinstance(audit, dict) else {}
        exchange = str(row.get("exchange") or "")
        sym = str(row.get("symbol") or row.get("sym") or "")
        tf = str(row.get("timeframe") or row.get("tf") or "")
        side_s = _norm_side(row.get("side") or audit.get("side"))
        if not sym:
            return
        key = (exchange, sym, tf, side_s, "strict")
        if key in _STRICT_BLOCK_LOGGED:
            return
        mode = audit.get("mode") or row.get("htf_mode")
        reason = audit.get("reason") or row.get("htf_reason") or ""
        has_atr = audit.get("has_atr")
        if has_atr is None:
            has_atr = HSS.frame_has_atr(df_htf)
        ts = audit.get("htf_ts") or htf_ts
        reason_s = str(reason).replace("\n", " ").replace(" ", "_")
        print(
            f"{HSS.HTF_GATE_BLOCK_PREFIX} exchange={exchange or '-'} sym={sym} tf={tf or '-'} "
            f"side={side_s} htf_mode={mode or '-'} htf_reason={reason_s or '-'} "
            f"has_atr={str(bool(has_atr)).lower()} htf_ts={ts or '-'} "
            f"strict_gate={audit.get('strict_gate') or '-'} strict_mode={audit.get('strict_mode') or '-'}",
            flush=True,
        )
        _STRICT_BLOCK_LOGGED.add(key)
    except Exception:
        return


def log_strict_shadow(row: dict | None, audit: dict | None) -> None:
    try:
        row = row if isinstance(row, dict) else {}
        audit = audit if isinstance(audit, dict) else {}
        exchange = str(row.get("exchange") or "")
        sym = str(row.get("symbol") or row.get("sym") or "")
        tf = str(row.get("timeframe") or row.get("tf") or "")
        side_s = _norm_side(row.get("side") or audit.get("side"))
        key = (exchange, sym, tf, side_s, "shadow")
        if not sym or key in _SHADOW_LOGGED:
            return
        print(
            f"{SHADOW_LOG_PREFIX} exchange={exchange or '-'} sym={sym} tf={tf or '-'} "
            f"side={side_s} would_block={str(bool(audit.get('would_block'))).lower()} "
            f"strict_gate={audit.get('strict_gate') or '-'} strict_mode=shadow "
            f"htf_reason={str(audit.get('reason') or '-').replace(' ', '_')}",
            flush=True,
        )
        _SHADOW_LOGGED.add(key)
    except Exception:
        return


def _fetch_closed_frame(exchange: str, sym: str, tf: str, timeout: float | None = None):
    timeout = FETCH_TIMEOUT_SEC if timeout is None else float(timeout)
    box: dict = {}

    def _work():
        try:
            import scan_15m as SC
            limit = BG_LIMIT.get(tf, 200)
            if exchange == "okx":
                df = SC.fetch_okx(sym, tf, limit)
            else:
                df = SC.fetch_klines(sym, tf, limit)
            box["df"] = df
        except Exception as e:  # noqa: BLE001
            box["err"] = f"{type(e).__name__}: {e}"

    th = threading.Thread(target=_work, daemon=True)
    th.start()
    th.join(timeout)
    if th.is_alive() or "df" not in box:
        return None
    df = box["df"]
    if df is None or not len(df):
        return None
    out = df.copy()
    if "dt" not in out.columns and "open_time" in out.columns:
        out["dt"] = pd.to_datetime(out["open_time"], unit="ms", utc=True)
    return out.reset_index(drop=True)


def prefetch_btc_background(exchange: str, *, allow_fetch: bool = True) -> None:
    """BTC 4H/1D at most once per exchange per round."""
    if resolve_strict_mode() == "off":
        return
    ex = "okx" if str(exchange).lower() == "okx" else "binance"
    btc = BTC_SYMBOL[ex]
    for tf in ("4h", "1d"):
        key = (ex, tf)
        if key in _ROUND["btc_tried"]:
            continue
        _ROUND["btc_tried"].add(key)
        cached = _ROUND["frames"].get((ex, btc, tf))
        if cached is not None and len(cached):
            _ROUND["btc"][key] = cached
            continue
        if not allow_fetch or _offline_mode():
            _ROUND["btc"][key] = None
            continue
        df = _fetch_closed_frame(ex, btc, tf)
        _ROUND["btc"][key] = df
        if df is not None:
            _ROUND["frames"][(ex, btc, tf)] = df


def _lookup_frame(cycle_cache, exchange, sym, tf):
    if isinstance(cycle_cache, dict):
        hit = cycle_cache.get((exchange, sym, tf))
        if hit is not None and len(hit):
            return hit
        # scan_htf cache keys use binance interval names already (4h / 1d)
        hit = cycle_cache.get((exchange, sym, tf.upper() if tf != "1d" else "1d"))
        if hit is not None and len(hit):
            return hit
    hit = _ROUND["frames"].get((exchange, sym, tf))
    if hit is not None and len(hit):
        return hit
    return None


def resolve_background_frames(
    *,
    exchange: str,
    sym: str,
    tf: str,
    cycle_cache=None,
    allow_fetch: bool = False,
    df_own_4h=None,
    df_own_1d=None,
    df_btc_4h=None,
    df_btc_1d=None,
) -> dict:
    """Prefer injected / cycle_cache frames. Fetch own 4H/1D only when asked (candidates)."""
    ex = "okx" if str(exchange).lower() == "okx" else "binance"
    tf_s = _norm_tf(tf)
    out = dict(df_own_4h=df_own_4h, df_own_1d=df_own_1d, df_btc_4h=df_btc_4h, df_btc_1d=df_btc_1d)

    def _own(tf_bg, injected):
        if injected is not None and len(injected):
            return injected
        hit = _lookup_frame(cycle_cache, ex, sym, tf_bg)
        if hit is not None:
            return hit
        if allow_fetch and not _offline_mode():
            df = _fetch_closed_frame(ex, sym, tf_bg)
            _ROUND["frames"][(ex, sym, tf_bg)] = df
            if df is None:
                _log_bg_miss(ex, sym, tf_s, f"own_{tf_bg}_fetch_failed")
            return df
        if injected is None and hit is None:
            _log_bg_miss(ex, sym, tf_s, f"own_{tf_bg}_missing")
        return None

    # 15m needs own 4H+1D; 1H cross-level yellow uses own 1D; 4H has no higher own TF.
    if tf_s == "15m":
        out["df_own_4h"] = _own("4h", df_own_4h)
        out["df_own_1d"] = _own("1d", df_own_1d)
    elif tf_s == "1h":
        out["df_own_1d"] = _own("1d", df_own_1d)
        if df_own_4h is not None:
            out["df_own_4h"] = df_own_4h

    prefetch_btc_background(ex, allow_fetch=allow_fetch)
    btc = BTC_SYMBOL[ex]
    if out["df_btc_4h"] is None:
        out["df_btc_4h"] = _ROUND["btc"].get((ex, "4h"))
        if out["df_btc_4h"] is None:
            out["df_btc_4h"] = _lookup_frame(cycle_cache, ex, btc, "4h")
    if out["df_btc_1d"] is None:
        out["df_btc_1d"] = _ROUND["btc"].get((ex, "1d"))
        if out["df_btc_1d"] is None:
            out["df_btc_1d"] = _lookup_frame(cycle_cache, ex, btc, "1d")
    if out["df_btc_4h"] is None:
        _log_bg_miss(ex, btc, tf_s, "btc_4h_missing")
    if out["df_btc_1d"] is None:
        _log_bg_miss(ex, btc, tf_s, "btc_1d_missing")
    return out


def attach_htf_strict_gate(
    row: dict,
    *,
    side: str,
    tf: str | None = None,
    asof_ts=None,
    df_direct=None,
    df_own_4h=None,
    df_own_1d=None,
    df_btc_4h=None,
    df_btc_1d=None,
    direct_bar_delta=None,
    cycle_cache=None,
    allow_fetch: bool = False,
    choch_atr_mult: float = CHOCH_ATR_MULT_DEFAULT,
    mode: str | None = None,
    btc_relay_facts: dict | None = None,
) -> dict:
    """Attach scheme-B audit onto a scan row. Never raises. Does not change frozen gates."""
    if not isinstance(row, dict):
        return row
    try:
        mode_s = resolve_strict_mode(mode)
        row["strict_mode"] = mode_s
        if mode_s == "off":
            row[AUDIT_KEY] = dict(evaluated=False, allow=True, blocked=False, strict_mode="off", strict_gate="off")
            row["htf_strict_blocked"] = False
            return row
        tf_s = _norm_tf(tf or row.get("timeframe") or row.get("tf") or "15m")
        side_s = _norm_side(side or row.get("side"))
        exchange = str(row.get("exchange") or "binance")
        sym = str(row.get("symbol") or row.get("sym") or "")
        bg = resolve_background_frames(
            exchange=exchange, sym=sym, tf=tf_s, cycle_cache=cycle_cache, allow_fetch=allow_fetch,
            df_own_4h=df_own_4h, df_own_1d=df_own_1d, df_btc_4h=df_btc_4h, df_btc_1d=df_btc_1d,
        )
        audit = evaluate_htf_strict(
            side=side_s, tf=tf_s, asof_ts=asof_ts, df_direct=df_direct,
            df_own_4h=bg.get("df_own_4h"), df_own_1d=bg.get("df_own_1d"),
            df_btc_4h=bg.get("df_btc_4h"), df_btc_1d=bg.get("df_btc_1d"),
            direct_bar_delta=direct_bar_delta, choch_atr_mult=choch_atr_mult, mode=mode_s,
            btc_relay_facts=btc_relay_facts,
        )
        row[AUDIT_KEY] = audit
        row["strict_gate"] = audit.get("strict_gate")
        row["strict_mode"] = audit.get("strict_mode")
        row["htf_strict_blocked"] = bool(audit.get("blocked"))
        row["htf_strict_would_block"] = bool(audit.get("would_block"))
        # 4H only: relax scheme-B hard block solely when daily structure is not_support.
        try:
            import htf_short_support as _HSS
            daily_mode = str(row.get("htf_mode") or row.get("htf_support_mode") or "")
            if (
                str(tf_s) == "4h"
                and mode_s == "enforce"
                and row.get("htf_strict_blocked") is True
                and daily_mode == "not_support"
                and str(audit.get("reason_code") or "") != "direct_missing"
                and str(audit.get("strict_gate") or "") != "direct_missing"
            ):
                audit = dict(audit)
                audit["blocked"] = False
                audit["allow"] = True
                audit["yellow"] = True
                audit["reason_code"] = "yellow_card"
                audit["strict_gate"] = "yellow_card"
                mark = _HSS.DAILY_YELLOW_MARK
                prev_reason = str(audit.get("reason") or "日线逆风")
                extra = f"⚠️ {mark}：{prev_reason}（{YELLOW_SIZE_HINT}）"
                prev_y = str(audit.get("yellow_text") or "")
                audit["yellow_text"] = extra if not prev_y else (prev_y + "；" + extra)
                audit["reason"] = f"{mark}：{prev_reason}"
                row[AUDIT_KEY] = audit
                row["strict_gate"] = audit.get("strict_gate")
                row["htf_strict_blocked"] = False
                row["htf_strict_would_block"] = True
        except Exception:
            pass
        try:
            import market_regime as MR
            MR.stamp_regime_fields(row, audit.get("plan_b_regime_eval") or {
                "regime": audit.get("plan_b_regime"),
                "transition": audit.get("plan_b_regime") == MR.REGIME_TRANSITION,
                "yellow_risk_cap_u": audit.get("plan_b_yellow_cap_u"),
            })
        except Exception:
            if audit.get("plan_b_regime"):
                row["plan_b_regime"] = audit.get("plan_b_regime")
                row["market_regime_state"] = audit.get("plan_b_regime")
        if audit.get("yellow") and audit.get("yellow_text"):
            row["htf_strict_yellow"] = True
            row["htf_strict_yellow_text"] = audit.get("yellow_text")
            if str(tf_s) == "4h" and "日线逆风·黄牌" in str(audit.get("yellow_text") or ""):
                try:
                    import htf_short_support as _HSS
                    row["daily_headwind_yellow"] = True
                    row["daily_headwind_yellow_text"] = _HSS.DAILY_YELLOW_MARK
                    row["suggested_risk_u"] = _HSS.daily_yellow_risk_u(row)
                    row["yellow_risk_cap_u"] = _HSS.DAILY_YELLOW_CAP_U
                    row["suggested_risk_u_text"] = (
                        f"建议风险 {float(row['suggested_risk_u']):.0f}U"
                        f"（减半档，封顶 ≤{_HSS.DAILY_YELLOW_CAP_U:.0f}U）"
                    )
                except Exception:
                    pass
            # C 链路透传：黄牌写入 btc_line / 逆势警示可读字段，不改拦单结论以外的交易硬门。
            prev = str(row.get("btc_line") or "")
            yt = str(audit.get("yellow_text"))
            if yt not in prev:
                row["btc_line"] = (prev + "；" + yt) if prev else yt
            row["btc_wind"] = row.get("btc_wind") or "逆风"
        if mode_s == "shadow" and audit.get("would_block"):
            log_strict_shadow(row, audit)
        if audit.get("blocked"):
            # Keep A-path htf_mode/reason if already set; still stamp B fields for D logs.
            row["htf_mode"] = row.get("htf_mode") or audit.get("mode")
            row["htf_reason"] = audit.get("reason")
            log_strict_gate_block(row, audit, df_htf=df_direct, htf_ts=asof_ts)
        return row
    except Exception as exc:  # noqa: BLE001
        mode_s = resolve_strict_mode(mode)
        row[AUDIT_KEY] = dict(
            evaluated=False, allow=(mode_s != "enforce"), blocked=(mode_s == "enforce"),
            strict_mode=mode_s, strict_gate="direct_missing",
            reason="直属高周期缺失或无法计算 EMA/ATR",
            error=f"{type(exc).__name__}: {exc}",
        )
        row["strict_mode"] = mode_s
        row["strict_gate"] = "direct_missing"
        row["htf_strict_blocked"] = bool(mode_s == "enforce")
        if mode_s == "enforce":
            try:
                log_strict_gate_block(row, row[AUDIT_KEY], df_htf=df_direct, htf_ts=asof_ts)
            except Exception:
                pass
        return row


def htf_strict_notify_blocked(row) -> bool:
    """True only when enforce attached an explicit hard block. Missing field → False."""
    if not isinstance(row, dict):
        return False
    if resolve_strict_mode() == "off":
        return False
    return row.get("htf_strict_blocked") is True
