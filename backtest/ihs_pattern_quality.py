"""IHS hard structure errors — mirror of pattern_quality.hard_structure_errors for short.

Keeps left-side same-bar / no-independent-rebound hard errors.
Does NOT hard-error on right-shoulder same-bar alone (MYX dual-HS cut mirrored).
"""
from __future__ import annotations

from typing import Any


def _i(x):
    if x is None:
        return None
    try:
        return int(x)
    except (TypeError, ValueError):
        return None


def hard_structure_errors_ihs(struct: dict, high=None, low=None) -> list[str]:
    """Structural hard errors for IHS long. Left same-bar / no independent rebound kept."""
    reasons: list[str] = []
    L, H, R = _i(struct.get("L")), _i(struct.get("H")), _i(struct.get("R"))
    lt, rt = _i(struct.get("lt")), _i(struct.get("rt"))
    p0 = _i(struct.get("p0") if struct.get("p0") is not None else struct.get("v6_ls_start"))
    spans = struct.get("v6_spans") or struct.get("spans") or {}
    span_ls = _i(spans.get("ls") if isinstance(spans, dict) else None)
    if span_ls is None:
        span_ls = _i(struct.get("span_ls"))
    if span_ls is None and p0 is not None and lt is not None:
        span_ls = int(lt - p0)
    if span_ls is None and p0 is not None and L is not None:
        span_ls = int(L - p0)

    if L is not None and H is not None and R is not None:
        if not (L < H < R):
            reasons.append("端点顺序不是 LS < 头 < RS")
        if low is not None:
            try:
                if not (float(low[H]) < float(low[L]) and float(low[H]) < float(low[R])):
                    reasons.append("头未低于两肩")
            except Exception:
                pass

    if span_ls is not None and span_ls <= 1:
        reasons.append("左浪跨度不足一根以上，无法形成独立下跌—反弹（谷峰同根或缺独立反弹）")
    if p0 is not None and L is not None and p0 == L:
        reasons.append("左肩起跌高点与左肩谷同根，没有独立反弹")
    if p0 is not None and lt is not None and p0 == lt:
        reasons.append("左肩起跌高点与反弹高点同根，没有独立反弹")
    if L is not None and lt is not None and L == lt:
        reasons.append("左肩谷与反弹高点同根")
    if H is not None and lt is not None and H == lt:
        reasons.append("头与左颈线锚点同根")
    if H is not None and rt is not None and H == rt:
        reasons.append("头与右颈线锚点同根")
    # Right-shoulder same-bar is NOT a standalone hard error (mirror MYX cut).
    if lt is not None and rt is not None and lt == rt:
        reasons.append("颈线双锚点同根，颈线不能成立")

    if L is not None and H is not None and lt is not None:
        if not (L < lt <= H):
            reasons.append("左反弹高点不在左肩到头之间的独立区间")

    return reasons
