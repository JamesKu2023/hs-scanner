"""T-87（三栋 2026-12-19 16:11）：无量突破醒目标注。

仅作参考提示：首次破颈线通知 / 首次轻仓入场通知的「概要：」中，若突破棒量能不足
（突破棒量比 < 1.0×近20根均量，或 100 分评分里量能分 = 0），醒目标出
「⚠️ 无量突破、谨防假破」。绝不扣发、不改任何判定或门槛。
"""
from __future__ import annotations

import re

MARK = "⚠️ 无量突破、谨防假破"
LOW_VOL_RATIO = 1.0
_VOL_SCORE_RE = re.compile(r"量能\s*(\d+(?:\.\d+)?)\s*/\s*100")


def _f(v):
    try:
        return None if v is None else float(v)
    except (TypeError, ValueError):
        return None


def volume_score_of(obj: dict | None):
    """Return the 量能 /100 score from a row/signal/ticket, or None."""
    if not isinstance(obj, dict):
        return None
    srcs = [obj]
    if isinstance(obj.get("row"), dict):
        srcs.append(obj["row"])
    for s in srcs:
        for k in ("score100_volume", "volume_score", "score_volume"):
            v = _f(s.get(k))
            if v is not None:
                return v
        sc = s.get("score100")
        if isinstance(sc, dict):
            for k in ("volume", "vol", "volume_score", "量能"):
                v = _f(sc.get(k))
                if v is not None:
                    return v
        for k in ("score100_summary_line", "notify_line", "notify_body", "text", "note", "candidate_notify_body"):
            t = s.get(k)
            if isinstance(t, str):
                m = _VOL_SCORE_RE.search(t)
                if m:
                    return float(m.group(1))
    return None


def break_vol_ratio(bars: list, bi: int, n: int = 20):
    """Break-bar volume / mean volume of up to n preceding bars."""
    try:
        if bi is None or bi < 0 or bi >= len(bars):
            return None
        b = bars[bi]
        if len(b) <= 5 or b[5] is None:
            return None
        vols = [float(x[5]) for x in bars[max(0, bi - n):bi] if len(x) > 5 and x[5] is not None and float(x[5]) >= 0]
        if not vols:
            return None
        base = sum(vols) / len(vols)
        if base <= 0:
            return None
        return float(b[5]) / base
    except Exception:
        return None


def is_low_volume(*, vol_ratio=None, volume_score=None) -> bool:
    vr = _f(vol_ratio)
    vs = _f(volume_score)
    if vr is not None and vr < LOW_VOL_RATIO - 1e-12:
        return True
    if vs is not None and vs <= 0:
        return True
    return False


def row_is_low_volume(row: dict | None, *, bars: list | None = None, bi: int | None = None) -> bool:
    if not isinstance(row, dict):
        row = {}
    vr = _f(row.get("vol_ratio"))
    if vr is None and isinstance(row.get("row"), dict):
        vr = _f(row["row"].get("vol_ratio"))
    if vr is None and bars is not None and bi is not None:
        vr = break_vol_ratio(bars, bi)
    return is_low_volume(vol_ratio=vr, volume_score=volume_score_of(row))


def mark_summary(text: str) -> str:
    """Insert MARK right after the leading 「概要：」 (after 【补发】 if present). Idempotent."""
    if not isinstance(text, str) or not text or MARK in text:
        return text
    lines = text.split("\n")
    for i, ln in enumerate(lines[:3]):
        if ln.startswith("概要："):
            rest = ln[len("概要："):]
            pre = ""
            if rest.startswith("【补发】"):
                pre, rest = "【补发】", rest[len("【补发】"):]
            lines[i] = "概要：" + pre + MARK + "｜" + rest
            return "\n".join(lines)
    return text
