"""盘中首次破颈检查（隔离候选，可跑代码）。

对已认出的头肩/倒头肩结构，用当前形成中 15m K 线：
  做多：high 越过外延颈线；做空：low 越过外延颈线。
不等收盘。文案状态：盘中触线·未收盘。
若该根最终收盘收回颈内 → 触线后收回（不是入场）。
入场纪律仍：未回踩不追多/不追空。不加 5m 头肩。不改 RR_MIN/止损。不下单。
"""
from __future__ import annotations

from typing import Any

import numpy as np

STATUS_TOUCH = "盘中触线·未收盘"
STATUS_TOUCH_RECLAIMED = "触线后收回"
STATUS_CLOSE_BREAK_LONG = "可入场"  # 仅镜像既有收盘破；调用方决定是否用
SIDE_LONG = "long"
SIDE_SHORT = "short"


def neck_at(x1, y1, x2, y2, x: float) -> float:
    x1, x2 = float(x1), float(x2)
    if x2 == x1:
        return float(y1)
    return float(y1 + (y2 - y1) * (float(x) - x1) / (x2 - x1))


def extended_neck(row: dict, bar_i: int) -> float | None:
    try:
        lt, rt = int(row["lt"]), int(row["rt"])
        y1, y2 = float(row["y1"]), float(row["y2"])
    except (KeyError, TypeError, ValueError):
        return None
    return neck_at(lt, y1, rt, y2, int(bar_i))


def _side(row: dict) -> str:
    if row.get("side") in (SIDE_LONG, SIDE_SHORT):
        return row["side"]
    if row.get("pattern") == "ihs" or row.get("pattern_cn") and "倒" in str(row.get("pattern_cn")):
        return SIDE_LONG
    return SIDE_SHORT


def bar_touches_neck(row: dict, bar: dict, bar_i: int) -> bool:
    """bar keys: open, high, low, close (floats)."""
    nk = extended_neck(row, bar_i)
    if nk is None:
        return False
    if _side(row) == SIDE_LONG:
        return float(bar["high"]) > nk
    return float(bar["low"]) < nk


def bar_close_reclaims_neck(row: dict, bar: dict, bar_i: int) -> bool:
    """收盘回到颈线内侧（做多 close<=颈；做空 close>=颈）。"""
    nk = extended_neck(row, bar_i)
    if nk is None:
        return False
    if _side(row) == SIDE_LONG:
        return float(bar["close"]) <= nk
    return float(bar["close"]) >= nk


def bar_close_breaks_neck(row: dict, bar: dict, bar_i: int) -> bool:
    """既有收盘破口径：开盘未破侧、收盘越过。"""
    nk = extended_neck(row, bar_i)
    if nk is None:
        return False
    o, c = float(bar["open"]), float(bar["close"])
    if _side(row) == SIDE_LONG:
        return o <= nk and c > nk
    return o >= nk and c < nk


def first_forming_touch(
    row: dict,
    bars: list[dict],
    *,
    start_i: int | None = None,
    end_i: int | None = None,
) -> dict | None:
    """在 [start_i, end_i] 内找第一根 high/low 越过外延颈的棒（含形成中）。

    bars[i] 需含 open/high/low/close。start 默认右肩次根。
    返回 touch 事件 dict；无则 None。
    """
    R = row.get("R")
    if start_i is None:
        if R is None:
            return None
        start_i = int(R) + 1
    if end_i is None:
        end_i = len(bars) - 1
    start_i, end_i = int(start_i), int(end_i)
    for i in range(max(0, start_i), min(end_i, len(bars) - 1) + 1):
        bar = bars[i]
        if not bar_touches_neck(row, bar, i):
            continue
        nk = extended_neck(row, i)
        closed = bool(bar.get("closed", True))  # 调用方可标 forming closed=False
        reclaim = bar_close_reclaims_neck(row, bar, i) if closed else None
        cbreak = bar_close_breaks_neck(row, bar, i) if closed else False
        status = STATUS_TOUCH
        if closed and reclaim:
            status = STATUS_TOUCH_RECLAIMED
        return dict(
            kind="forming_neck_touch",
            status=status,
            touch_i=i,
            neck=nk,
            open=float(bar["open"]),
            high=float(bar["high"]),
            low=float(bar["low"]),
            close=float(bar["close"]),
            closed=closed,
            close_reclaimed=reclaim,
            close_break=bool(cbreak),
            side=_side(row),
            entry_discipline="未回踩不追多" if _side(row) == SIDE_LONG else "未回踩不追空",
            notify_tag="盘中触线·未收盘",
            annotation_only_note="触线通知≠入场；收盘收回则记触线后收回",
        )
    return None


def evaluate_touch_vs_close_break(row: dict, bars: list[dict], *, start_i: int | None = None) -> dict:
    """对照：第一触线棒 vs 第一收盘破颈棒，及落后根数。"""
    R = int(row["R"]) if row.get("R") is not None else None
    start = start_i if start_i is not None else ((R + 1) if R is not None else 0)
    touch = first_forming_touch(row, bars, start_i=start)
    close_ev = None
    for i in range(start, len(bars)):
        if bar_close_breaks_neck(row, bars[i], i):
            close_ev = dict(close_i=i, neck=extended_neck(row, i), **{k: float(bars[i][k]) for k in ("open", "high", "low", "close")})
            break
    lag = None
    if touch and close_ev:
        lag = int(close_ev["close_i"]) - int(touch["touch_i"])
    return dict(
        touch=touch,
        close_break=close_ev,
        lag_bars=lag,
        lag_minutes=None if lag is None else lag * 15,
    )


def touch_notify_fields(row: dict, touch: dict) -> dict:
    """生成可并入通知行的字段；不改官方止损/RR。状态用盘中触线，不冒充可入场。"""
    out = dict(row)
    out["status"] = touch.get("status") or STATUS_TOUCH
    out["notify_tag"] = STATUS_TOUCH
    out["touch_i"] = touch.get("touch_i")
    out["touch_neck"] = touch.get("neck")
    out["kind"] = "touch"
    # 明确不是入场许可
    if out.get("status") == "可入场":
        out["status"] = STATUS_TOUCH
    out["entry_gate_note"] = "执行门未过，未回踩不追多" if _side(row) == SIDE_LONG else "执行门未过，未回踩不追空"
    return out
