"""t543 高周期支持做多（结构门，隔离候选）。

完全镜像 htf_short_support：把高周期 OHLC 取负后走 evaluate_htf_support，
再把 supports_short 映射为 supports_long。不新发明摆动深度或数字门槛。

规格镜像：/workspace/trading/coordination/20261212_t516_htf_support_and_rising_five_wave_gate_spec.md
做多口径：
- 上涨：高点抬升、低点抬升（在翻转序列上等价于短边「下跌」）。
- 下跌后的破坏：此前下跌，之后已收盘突破最近一个压低高点
  （翻转序列上等价于短边「上涨后的破坏」）。
仍在下跌且无向上破坏 → 不支持。缺失不得当成支持。

高周期对应：15m→1H，1H→4H，4H→日线；只用已收盘高周期 K 线。
头肩顶做空路径不要调用本模块。
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd

AUDIT_KEY = "htf_long_support"

_MODE_MAP = {
    "downtrend": "uptrend",
    "uptrend_broken": "downtrend_broken",
    "still_up": "still_down",
    "not_support": "not_support",
    "insufficient_swings": "insufficient_swings",
    "atr_missing": "atr_missing",
}

_REASON_MAP = {
    "高周期下跌：高点降低且低点不再抬升、前低已破":
        "高周期上涨：低点抬升且高点抬升、前高已破（或结构对称成立）",
    "高周期上涨后的破坏：近端峰值之后已跌破峰值前摆动低点":
        "高周期下跌后的破坏：近端谷值之后已突破谷值前摆动高点",
    "高周期上涨后的破坏：已收盘跌破最近抬升低点":
        "高周期下跌后的破坏：已收盘突破最近压低高点",
    "高周期仍看多：高低点抬升且未跌破抬升低点":
        "高周期仍看空：高低点降低且未突破压低高点",
    "高周期结构不支持做空": "高周期结构不支持做多",
    "高周期摆动不足，无法判定结构": "高周期摆动不足，无法判定结构",
    "高周期数据缺失": "高周期数据缺失",
    "高周期ATR缺失，无法过滤微摆动": "高周期ATR缺失，无法过滤微摆动",
}


def _finite(x):
    if x is None:
        return None
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return v if math.isfinite(v) else None


def _flip_htf_frame(df_htf):
    """Negate OHLC so short-support structure on flipped = long-support on original."""
    if df_htf is None or len(df_htf) == 0:
        return None
    out = df_htf.copy()
    for col in ("open", "high", "low", "close"):
        if col in out.columns:
            out[col] = -out[col].astype(float)
    # after negate, high/low must be re-ordered: flipped high = -orig low, etc.
    if "high" in out.columns and "low" in out.columns:
        h = out["high"].to_numpy(dtype=float)
        l = out["low"].to_numpy(dtype=float)
        # Currently both already negated from original high/low independently.
        # Original: high_o, low_o. We set high=-high_o, low=-low_o which is WRONG
        # for candle geometry. Correct flip: high'=-low_o, low'=-high_o.
        high_o = df_htf["high"].to_numpy(dtype=float)
        low_o = df_htf["low"].to_numpy(dtype=float)
        out["high"] = -low_o
        out["low"] = -high_o
    if "open" in out.columns:
        out["open"] = -df_htf["open"].astype(float)
    if "close" in out.columns:
        out["close"] = -df_htf["close"].astype(float)
    # ATR stays positive; unit_series uses atr magnitude. Never negate atr.
    # high-low / abs(high-prev_close) / abs(low-prev_close) are sign-safe, so
    # ATR recomputed on the flipped frame is strictly mirror-equivalent.
    if "atr" in out.columns:
        out["atr"] = out["atr"].astype(float).abs()
    return out


def _map_audit(short_audit: dict) -> dict:
    out = dict(short_audit or {})
    supports = bool(out.get("supports_short"))
    mode = out.get("mode")
    reason = out.get("reason")
    out.pop("supports_short", None)
    out["supports_long"] = supports
    out["mode"] = _MODE_MAP.get(mode, mode)
    if isinstance(reason, str):
        out["reason"] = _REASON_MAP.get(reason, reason.replace("做空", "做多").replace("看多", "看空"))
        # refine still_down / uptrend reasons when map missed phrasing variants
        if out["mode"] == "uptrend" and "上涨" not in str(out["reason"]):
            out["reason"] = "高周期上涨：结构镜像短边下跌门成立"
        if out["mode"] == "downtrend_broken" and "破坏" not in str(out["reason"]):
            out["reason"] = "高周期下跌后的破坏：结构镜像短边上涨破坏门成立"
        if out["mode"] == "still_down":
            out["reason"] = "高周期仍看空：高低点降低且未突破压低高点"
    out["note"] = "t543：做多高周期结构门（翻转镜像 htf_short_support）；量/RSI/MACD/K线只记录"
    out["mirror_of"] = "htf_short_support.evaluate_htf_support"
    return out


def evaluate_htf_long_support(df_htf, *, asof_ts=None, bar_delta=None, end_index: int | None = None) -> dict:
    """高周期是否支持做多。缺失/无法判定 → supports_long=False, evaluated 可能 False。"""
    import htf_short_support as HSS

    if df_htf is None or len(df_htf) == 0:
        return dict(
            evaluated=False,
            supports_long=False,
            reason="高周期数据缺失",
            mode=None,
            note="t543：缺失不得当成支持",
        )
    flipped = _flip_htf_frame(df_htf)
    short_audit = HSS.evaluate_htf_support(
        flipped, asof_ts=asof_ts, bar_delta=bar_delta, end_index=end_index
    )
    return _map_audit(short_audit)


def attach_htf_long_support(row: dict, df_htf=None, *, htf_ts=None, htf_bar_delta=None) -> dict:
    """Write AUDIT_KEY onto row. Never raises."""
    if not isinstance(row, dict):
        return row
    try:
        audit = evaluate_htf_long_support(df_htf, asof_ts=htf_ts, bar_delta=htf_bar_delta)
        row[AUDIT_KEY] = audit
        row["htf_supports_long"] = bool(audit.get("supports_long"))
        row["htf_support_reason"] = audit.get("reason")
        row["htf_support_mode"] = audit.get("mode")
        if audit.get("mode") is not None:
            row["htf_mode"] = audit.get("mode")
        if audit.get("reason") is not None:
            row["htf_reason"] = audit.get("reason")
        if not row["htf_supports_long"]:
            import htf_short_support as HSS
            if not HSS.is_4h_daily_not_support_yellow(row, side="long"):
                HSS.maybe_log_htf_gate_block(row, side="long", df_htf=df_htf, htf_ts=htf_ts)
    except Exception as exc:  # noqa: BLE001
        row[AUDIT_KEY] = dict(
            evaluated=False, supports_long=False, reason="高周期数据缺失",
            error=f"{type(exc).__name__}: {exc}",
        )
        row["htf_supports_long"] = False
        row["htf_support_reason"] = "高周期数据缺失"
        try:
            import htf_short_support as HSS
            HSS.maybe_log_htf_gate_block(row, side="long", df_htf=df_htf, htf_ts=htf_ts)
        except Exception:
            pass
    return row


def htf_long_support_passes(row) -> bool:
    """Gate helper: missing/unevaluated/not-support → False."""
    if not isinstance(row, dict):
        return False
    a = row.get(AUDIT_KEY)
    if not isinstance(a, dict):
        if "htf_supports_long" in row:
            return bool(row.get("htf_supports_long"))
        return False
    if not a.get("evaluated"):
        return False
    return bool(a.get("supports_long"))
