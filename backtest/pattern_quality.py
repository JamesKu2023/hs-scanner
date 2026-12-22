"""形态质量三级（优质/中等/一般）：只叠在已合格结构上，先资格后质量。

依据：
  /workspace/trading/coordination/20261127_filed_pattern_quality_tiers.md
  /workspace/trading/coordination/20261127_pattern_quality_tiers_draft_rev2.md

本模块不改现用 v6 认肩，不改通知入口，不改已写死风控数字，不锁新的对称 /
头高出幅度 / 颈线锚点价差切割阈值。测试通过不是盈利验证；质量三级未验证。

字段前缀 pattern_quality_*，与 dual_neck_* / nested_* / same_hr_ls_* 分开。
"""
from __future__ import annotations

from typing import Any, Iterable

import numpy as np

FIELD_PREFIX = "pattern_quality_"

QUAL_PASS = "合格"
QUAL_FAIL = "不合格"
QUAL_REVIEW = "待核"

TIER_HIGH = "优质"
TIER_MID = "中等"
TIER_LOW = "一般"

REVIEW_OK = "可参考"
REVIEW_PENDING = "待核"
REVIEW_REJECT = "否决"

# 引用已备案、已写在 hs_nearmiss.py 里的观察档容差，只作「一般」的描述锚点。
# 不改观察档本身，不是新锁的质量阈值，不改通知档，不进入资格判定。
# 正式档对应值是旧 v2.0「高质量 C」，不得搬来当本轮优质切割。
try:
    from hs_nearmiss import (  # type: ignore
        NM_HEAD_RS_MIN,
        NM_NECK_FLAT_MAX,
        NM_SYM_MAX,
        soft_eval,
    )
except Exception:  # pragma: no cover - fallback keeps the filed numbers visible
    NM_NECK_FLAT_MAX = 1.00
    NM_HEAD_RS_MIN = 0.75
    NM_SYM_MAX = 1.00
    soft_eval = None  # type: ignore

# Formal-tier constants are loaded only to reuse the already-coded 'near' band
# of hs_nearmiss.soft_eval (formal-fail but within NM_*). They are not quality
# cuts for 优质 vs 中等.
try:
    from hs_opt_strategy import HEAD_RS_ATR, LAM, NECK_FLAT_ATR, SHOULDER_SYM_ATR  # type: ignore
except Exception:  # pragma: no cover
    NECK_FLAT_ATR = 0.75
    HEAD_RS_ATR = 1.0
    SHOULDER_SYM_ATR = 0.75
    LAM = 1.5
# LAM is cited only to tag D-VOL-LAM when break-bar volume is short of the
# already-locked 1.5× vol_ma20 notify threshold. It is not a new quality cut
# and must not change eligibility or block notify entry.

WATCH_EDGE_NOTE = (
    "「接近观察档容差边缘」只引用已备案观察档容差作为「一般」的描述锚点："
    f"NM_NECK_FLAT_MAX={NM_NECK_FLAT_MAX:.2f}、NM_HEAD_RS_MIN={NM_HEAD_RS_MIN:.2f}、"
    f"NM_SYM_MAX={NM_SYM_MAX:.2f}（见 hs_nearmiss.py）。"
    "这是引用已有观察档容差的描述，不改观察档，不是新锁的质量阈值，不改通知档，"
    "不进入资格判定。正式档对应值是旧 v2.0 高质量 C，不作为本轮优质切割。"
)

# Quality never writes these; tests freeze them against scan_runner.
ACTIONABLE_FROZEN = frozenset({"可入场", "观察", "已破位·等回踩"})
HTF_ACTIONABLE_FROZEN = frozenset({"可入场", "已破位·等回踩"})
NESTED_ACTIONABLE_FROZEN = frozenset({"可入场", "已破位·等回踩"})


def _finite(x) -> bool:
    try:
        return x is not None and np.isfinite(float(x))
    except (TypeError, ValueError):
        return False


def _f(x):
    if not _finite(x):
        return None
    return float(x)


def _i(x):
    if x is None or (isinstance(x, float) and not np.isfinite(x)):
        return None
    try:
        return int(x)
    except (TypeError, ValueError):
        return None


def _safe(v):
    if v is None:
        return None
    if isinstance(v, (str, bool, int)):
        return v
    if isinstance(v, float):
        return None if not np.isfinite(v) else v
    if isinstance(v, (np.floating, np.integer)):
        x = v.item()
        if isinstance(x, float) and not np.isfinite(x):
            return None
        return x
    if isinstance(v, dict):
        return {str(k): _safe(val) for k, val in v.items()}
    if isinstance(v, (list, tuple)):
        return [_safe(x) for x in v]
    return v


def _ratio(a, b):
    a, b = _f(a), _f(b)
    if a is None or b is None or a <= 0 or b <= 0:
        return None
    return float(max(a, b) / min(a, b))


def _atr_mult(diff, atr):
    d, a = _f(diff), _f(atr)
    if d is None or a is None or a <= 0:
        return None
    return float(d / a)


def _empty_quality() -> dict:
    return dict(
        pattern_quality_tier=None,
        pattern_quality_defects=None,
        pattern_quality_defect_codes=None,
        pattern_quality_near_watch_edge=None,
        pattern_quality_near_watch_edge_note=None,
    )


# ---------------------------------------------------------------------------
# Qualification helpers (do not replace v6 recognition; only classify inputs)
# ---------------------------------------------------------------------------

def missing_key_anchors(struct: dict) -> list[str]:
    """Key bars / anchors required to judge the structure at all."""
    missing = []
    for k in ("L", "H", "R"):
        if _i(struct.get(k)) is None:
            missing.append(k)
    # Neck anchors: if any of the four is absent, the neckline cannot be judged.
    neck_keys = ("lt", "y1", "rt", "y2")
    if any(struct.get(k) is None or (k in ("y1", "y2") and not _finite(struct.get(k)))
           or (k in ("lt", "rt") and _i(struct.get(k)) is None) for k in neck_keys):
        # Only report the ones actually missing.
        for k in neck_keys:
            if k in ("y1", "y2"):
                if not _finite(struct.get(k)):
                    missing.append(k)
            elif _i(struct.get(k)) is None:
                missing.append(k)
    return missing


def hard_structure_errors(struct: dict, high=None, low=None) -> list[str]:
    """Structural hard errors (不合格). No new proportion cuts (no min3, no [1/6,3], no [1/6,6]).

    LINK 1/22/16 is the canonical case of 峰谷同根 / 没有独立回调: a 1-bar left wave
    cannot contain a strict start-peak-trough. Detected by general rules, not a coin blacklist.
    """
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
        if high is not None:
            try:
                if not (float(high[H]) > float(high[L]) and float(high[H]) > float(high[R])):
                    reasons.append("头未高出两肩")
            except Exception:
                pass

    # 峰谷同根 / 一根基差不能构成独立上涨—回调浪
    if span_ls is not None and span_ls <= 1:
        reasons.append("左浪跨度不足一根以上，无法形成独立上涨—回调（峰谷同根或缺独立回调）")
    if p0 is not None and L is not None and p0 == L:
        reasons.append("左肩起涨低点与左肩峰同根，没有独立回调")
    if p0 is not None and lt is not None and p0 == lt:
        reasons.append("左肩起涨低点与回落低点同根，没有独立回调")
    if L is not None and lt is not None and L == lt:
        reasons.append("左肩峰与回落低点同根")
    if H is not None and lt is not None and H == lt:
        reasons.append("头与左颈线锚点同根")
    if H is not None and rt is not None and H == rt:
        reasons.append("头与右颈线锚点同根")
    # 2026-12-05 t450u：取消「右肩峰与回落低点同根」作为单独通知硬错。
    # 右肩当根长下影不得把已认出、已破颈、已过其它风控门的形态扣下。
    # 左侧同棒 / 无独立回调硬错全部保留（LINK 类仍否决）。
    if lt is not None and rt is not None and lt == rt:
        reasons.append("颈线双锚点同根，颈线不能成立")

    if high is not None and low is not None and L is not None and H is not None:
        try:
            # Independent left pullback must exist as a low strictly after L and at/before H,
            # distinct from the peak bar.
            if lt is None:
                pass
            else:
                if not (L < lt <= H):
                    reasons.append("左回调低点不在左肩到头之间的独立区间")
        except Exception:
            pass

    return reasons


_BAR_INDEX_ABS_MAX = 10_000_000
_STRUCT_KEYS = ("L", "H", "R", "lt", "rt", "p0")


def _as_int(x):
    if x is None or (isinstance(x, float) and not np.isfinite(x)):
        return None
    try:
        return int(x)
    except (TypeError, ValueError):
        return None


def _looks_like_bar_index(x) -> bool:
    i = _as_int(x)
    return i is not None and abs(i) < _BAR_INDEX_ABS_MAX


def _is_long_pattern(obj: dict) -> bool:
    row = obj.get("row") if isinstance(obj.get("row"), dict) else {}
    cs = obj.get("chart_spec") if isinstance(obj.get("chart_spec"), dict) else {}
    if not cs and isinstance(row.get("chart_spec"), dict):
        cs = row["chart_spec"]
    for src in (obj, row, cs):
        if not isinstance(src, dict):
            continue
        sid = str(src.get("signal_id") or "")
        if sid.startswith("ihs-long"):
            return True
        if str(src.get("pattern") or "").lower() in ("ihs", "ihs_long"):
            return True
        if str(src.get("side") or "").lower() == "long":
            return True
    return False


def _chart_idx_ms(obj: dict) -> dict:
    row = obj.get("row") if isinstance(obj.get("row"), dict) else {}
    for src in (obj, row):
        cs = src.get("chart_spec") if isinstance(src, dict) else None
        if isinstance(cs, dict) and isinstance(cs.get("idx_ms"), dict):
            return cs["idx_ms"]
    return {}


def _structure_for_hard_errors(obj: dict) -> dict:
    """Build L/H/R/lt/rt for hard_structure_errors. Prefer integer bar indices;
    otherwise use comparable timestamps from chart_spec.idx_ms / *_ms / t1."""
    row = obj.get("row") if isinstance(obj.get("row"), dict) else {}
    sources = [obj, row]
    bar: dict = {}
    for src in sources:
        if not isinstance(src, dict):
            continue
        for k in _STRUCT_KEYS:
            if k not in bar and _looks_like_bar_index(src.get(k)):
                bar[k] = int(src.get(k))
        spans = src.get("v6_spans") or src.get("spans")
        if "v6_spans" not in bar and isinstance(spans, dict):
            bar["v6_spans"] = spans
        if "span_ls" not in bar and src.get("span_ls") is not None:
            bar["span_ls"] = src.get("span_ls")
        if "v6_ls_start" not in bar and src.get("v6_ls_start") is not None:
            bar["v6_ls_start"] = src.get("v6_ls_start")
    if bar.get("L") is not None or bar.get("lt") is not None or bar.get("H") is not None:
        return bar

    idx = _chart_idx_ms(obj)
    ts: dict = {}
    ts_map = (
        ("L", ("L",), ("L_ms",)),
        ("H", ("H",), ("H_ms",)),
        ("R", ("R",), ("R_ms", "rs_t")),
        ("lt", ("lt",), ("lt_ms", "t1")),
        ("rt", ("rt",), ("rt_ms", "t2")),
        ("p0", ("p0",), ("p0_ms",)),
    )
    for dst, idx_keys, ms_keys in ts_map:
        val = None
        for k in idx_keys:
            if idx.get(k) is not None:
                val = idx.get(k)
                break
        if val is None:
            for src in sources:
                if not isinstance(src, dict):
                    continue
                for k in ms_keys + idx_keys:
                    cand = src.get(k)
                    if cand is None:
                        continue
                    if k in idx_keys and _looks_like_bar_index(cand):
                        continue
                    val = cand
                    break
                if val is not None:
                    break
        iv = _as_int(val)
        if iv is not None:
            ts[dst] = iv
    return ts


def is_hard_structure_unqualified(obj) -> tuple[bool, list[str]]:
    """True when a signal row or delivered-ticket snapshot is a structural hard error / 不合格.

    Reuses PQ.hard_structure_errors (short) and IPQ.hard_structure_errors_ihs (long).
    Does not treat R == rt as a standalone hard error (2026-12-05 t450u).
    """
    if not isinstance(obj, dict):
        return False, []
    reasons: list[str] = []
    row = obj.get("row") if isinstance(obj.get("row"), dict) else {}
    elig = obj.get("pattern_quality_eligibility")
    if elig is None:
        elig = row.get("pattern_quality_eligibility")
    if elig == QUAL_FAIL:
        reasons.append("pattern_quality_eligibility=不合格")

    is_long = _is_long_pattern(obj)
    struct = _structure_for_hard_errors(obj)
    if any(struct.get(k) is not None for k in ("L", "H", "R", "lt", "rt", "p0")):
        if is_long:
            import ihs_pattern_quality as IPQ
            hard = IPQ.hard_structure_errors_ihs(struct)
        else:
            hard = hard_structure_errors(struct)
        for item in hard:
            if item not in reasons:
                reasons.append(item)

    has_elig = (
        obj.get("pattern_quality_eligibility") is not None
        or row.get("pattern_quality_eligibility") is not None
    )
    has_chart = isinstance(obj.get("chart_spec"), dict) or isinstance(row.get("chart_spec"), dict)
    if not has_elig and not has_chart:
        L_ms = obj.get("L_ms")
        if L_ms is None:
            L_ms = row.get("L_ms")
        t1 = obj.get("t1")
        if t1 is None:
            t1 = row.get("t1")
        if L_ms is not None and t1 is not None:
            try:
                if int(L_ms) == int(t1):
                    msg = "左肩谷与反弹高点同根" if is_long else "左肩峰与回落低点同根"
                    if msg not in reasons:
                        reasons.append(msg)
            except (TypeError, ValueError):
                pass

    return (bool(reasons), reasons)


def resolve_eligibility(
    struct: dict,
    *,
    qualification: str | None = None,
    structure_ok: Any = None,
    already_v6_qualified: bool = False,
    same_level_unproven: bool = False,
    evidence_contradictory: bool = False,
    high=None,
    low=None,
) -> tuple[str, list[str]]:
    """Return (资格, 理由). structure_ok never substitutes for eligibility and never opens quality."""
    reasons: list[str] = []
    missing = missing_key_anchors(struct)
    hard = hard_structure_errors(struct, high=high, low=low)

    # Critical gaps or contradictions: stop at 待核 / 不合格. Never rate mid/low.
    if hard and (qualification == QUAL_FAIL or (not already_v6_qualified and qualification != QUAL_PASS)):
        # If it is already a hard error, 不合格.
        return QUAL_FAIL, hard
    if hard and qualification == QUAL_PASS:
        # Caller claimed 合格 but the structure is a hard error — override.
        return QUAL_FAIL, hard + ["声称合格但存在结构硬错，资格改为不合格"]
    if hard and already_v6_qualified:
        # Live v6 rows already passed recognition. Do not silently downgrade a
        # production-qualified row on a conservative extra check unless the hard
        # error is unambiguous (same-bar / 1-bar left wave). Those should not
        # have passed v6; if they appear, still 不合格.
        return QUAL_FAIL, hard

    undetermined = bool(missing) or bool(evidence_contradictory) or bool(same_level_unproven)
    if undetermined:
        if missing:
            reasons.append("缺关键K线或锚点：" + ",".join(missing))
        if evidence_contradictory:
            reasons.append("依据互相矛盾到无法判定")
        if same_level_unproven:
            reasons.append("同级浪未证，停在待核，不得先打成一般再放行")
        # If already a clear hard error we returned above. Here we cannot judge.
        return QUAL_REVIEW, reasons

    if qualification in (QUAL_FAIL, QUAL_REVIEW, QUAL_PASS):
        if qualification != QUAL_PASS:
            extra = []
            if qualification == QUAL_FAIL:
                extra.append("资格判定为不合格")
            else:
                extra.append("资格判定为待核")
            if structure_ok:
                extra.append("structure_ok 不能替代资格判定，也不能打开质量栏")
            return qualification, extra
        return QUAL_PASS, ["按现用 v6 资格已合格" if already_v6_qualified else "资格已合格"]

    # No explicit qualification.
    if already_v6_qualified:
        return QUAL_PASS, ["现用 v6 扫描已给出合格结构（先资格后质量）"]

    # structure_ok alone cannot open quality and cannot stand in for 合格.
    if structure_ok:
        return QUAL_REVIEW, ["仅有 structure_ok，不能替代资格判定，质量栏留空"]

    return QUAL_REVIEW, ["资格未判定，质量栏留空"]


# ---------------------------------------------------------------------------
# Observations (always record facts; no cuts)
# ---------------------------------------------------------------------------

def _swing_tie_anchors(low, start, end, chosen) -> list[int]:
    if low is None or start is None or end is None or chosen is None:
        return []
    if start < 0 or end >= len(low) or start > end:
        return []
    seg = np.asarray(low[start:end + 1], dtype=float)
    if seg.size == 0 or not np.isfinite(seg).any():
        return []
    m = np.nanmin(seg)
    if not np.isfinite(m):
        return []
    hits = [int(start + i) for i, v in enumerate(seg) if np.isfinite(v) and np.isclose(v, m, rtol=0.0, atol=0.0)]
    return [i for i in hits if i != int(chosen)]


def record_observations(struct: dict, high=None, low=None, atr=None, times=None) -> dict:
    """Visible facts only. No upgrade/downgrade thresholds are applied here."""
    L, H, R = _i(struct.get("L")), _i(struct.get("H")), _i(struct.get("R"))
    lt, rt = _i(struct.get("lt")), _i(struct.get("rt"))
    y1, y2 = _f(struct.get("y1")), _f(struct.get("y2"))
    p0 = _i(struct.get("p0") if struct.get("p0") is not None else struct.get("v6_ls_start"))
    t_end = _i(struct.get("t"))
    spans_in = struct.get("v6_spans") or {}

    def px(arr, i):
        if arr is None or i is None:
            return None
        try:
            return _f(arr[i])
        except Exception:
            return None

    ls_high = _f(struct.get("ls_high")) or px(high, L)
    hs_high = _f(struct.get("hs_high")) or _f(struct.get("head_high")) or px(high, H)
    rs_high = _f(struct.get("rs_high")) or px(high, R)

    span_ls = _i(spans_in.get("ls")) if isinstance(spans_in, dict) else None
    span_h = _i(spans_in.get("head")) if isinstance(spans_in, dict) else None
    span_rs = _i(spans_in.get("rs")) if isinstance(spans_in, dict) else None
    if span_ls is None and p0 is not None and lt is not None:
        span_ls = int(lt - p0)
    if span_h is None and lt is not None and rt is not None:
        span_h = int(rt - lt)
    if span_rs is None and rt is not None and t_end is not None:
        span_rs = int(t_end - rt)
    # Fallback: peak-to-peak as a recorded fact (not a substitute for wave spans).
    span_lh = int(H - L) if (H is not None and L is not None) else None
    span_hr = int(R - H) if (R is not None and H is not None) else None

    time_sym_rh_hl = None
    if H is not None and L is not None and R is not None and H != L:
        time_sym_rh_hl = _f((R - H) / (H - L))

    # Rise amplitudes: peak minus the wave start/trough available to us.
    amp_ls = None
    if ls_high is not None:
        base = px(low, p0) if p0 is not None else px(low, lt)
        if base is not None:
            amp_ls = ls_high - base
    amp_rs = None
    if rs_high is not None:
        base = px(low, lt) if lt is not None else (y1 if y1 is not None else px(low, H))
        # More natural: RS rise from right trough (or head-to-RS trough).
        base_r = px(low, rt) if rt is not None else y2
        if base_r is not None:
            amp_rs = rs_high - base_r
    amp_head = None
    if hs_high is not None:
        neck_at_h = _f(struct.get("neck"))
        if neck_at_h is not None:
            amp_head = hs_high - neck_at_h
        else:
            base_h = min([v for v in (y1, y2, px(low, lt), px(low, rt)) if v is not None], default=None)
            if base_h is not None:
                amp_head = hs_high - base_h

    sh_diff = None if (ls_high is None or rs_high is None) else abs(ls_high - rs_high)
    head_over_ls = None if (hs_high is None or ls_high is None) else hs_high - ls_high
    head_over_rs = None if (hs_high is None or rs_high is None) else hs_high - rs_high
    head_over_max_sh = None
    if hs_high is not None and ls_high is not None and rs_high is not None:
        head_over_max_sh = hs_high - max(ls_high, rs_high)

    atr_h = _f(struct.get("atr_h")) or px(atr, H)
    atr_r = _f(struct.get("atr_r")) or px(atr, R) or atr_h
    atr_t = _f(struct.get("atr_t")) or (px(atr, t_end) if t_end is not None else None) or atr_r

    neck_gap = None if (y1 is None or y2 is None) else abs(y2 - y1)
    neck_s2 = _f(struct.get("neck_s2"))
    neck_angle = _f(struct.get("neck_angle_deg"))

    ties_l = _swing_tie_anchors(low, L, H, lt) if (L is not None and H is not None) else []
    ties_r = _swing_tie_anchors(low, H, R, rt) if (H is not None and R is not None) else []

    def _t(i, key):
        v = struct.get(key)
        if v:
            return v
        if times is None or i is None:
            return None
        try:
            return str(times[i])
        except Exception:
            return None

    obs = dict(
        L=L, H=H, R=R, p0=p0, t=t_end,
        lt=lt, y1=y1, rt=rt, y2=y2,
        L_time=_t(L, "L_time"), H_time=_t(H, "H_time"), R_time=_t(R, "R_time"),
        lt_time=_t(lt, "lt_time"), rt_time=_t(rt, "rt_time"),
        ls_high=ls_high, head_high=hs_high, rs_high=rs_high,
        span_ls=span_ls, span_head=span_h, span_rs=span_rs,
        span_L_to_H_bars=span_lh, span_H_to_R_bars=span_hr,
        time_span_ratio_lr=_ratio(span_ls, span_rs) if (span_ls and span_rs) else _ratio(span_lh, span_hr),
        time_sym_RH_over_HL=time_sym_rh_hl,
        rise_amp_ls=amp_ls, rise_amp_rs=amp_rs, rise_amp_head=amp_head,
        rise_amp_ratio_lr=_ratio(amp_ls, amp_rs),
        shoulder_high_diff=sh_diff,
        shoulder_high_diff_atr=_atr_mult(sh_diff, atr_r),
        head_excess_over_ls=head_over_ls,
        head_excess_over_rs=head_over_rs,
        head_excess_over_max_shoulder=head_over_max_sh,
        head_excess_over_rs_atr=_atr_mult(head_over_rs, atr_h),
        head_excess_over_max_shoulder_atr=_atr_mult(head_over_max_sh, atr_h),
        neck_anchor_price_diff=neck_gap,
        neck_anchor_price_diff_atr=_atr_mult(neck_gap, atr_r),
        neck_s2=neck_s2,
        neck_angle_deg=neck_angle,
        neck_value=_f(struct.get("neck")),
        neck_chosen_reason="现用 v6：左回调低点取 [LS,头] 最低，右回调低点取 [头,RS] 最低",
        competing_trough_ties_left=ties_l,
        competing_trough_ties_right=ties_r,
        rs_high_basis=struct.get("rs_high_basis") or "头后对应反弹段最高点（现用认肩，本模块不改）",
        prop_score=struct.get("prop_score"),
        prop_score_unverified=True,
        preferred_ref=bool(struct.get("preferred_ref")) if struct.get("preferred_ref") is not None else None,
        n_qualified_ls=_i(struct.get("n_qualified_ls")),
        atr_h=atr_h, atr_r=atr_r,
        vol_ratio=_f(struct.get("vol_ratio")),
        vol_ratio_lam=_f(struct.get("vol_ratio_lam")) or float(LAM),
        break_vol_ok=struct.get("break_vol_ok"),
        break_vol_short=struct.get("break_vol_short"),
        # Echo of cited observation-tier anchors (documentation only).
        cited_watch_edge=dict(
            NM_NECK_FLAT_MAX=float(NM_NECK_FLAT_MAX),
            NM_HEAD_RS_MIN=float(NM_HEAD_RS_MIN),
            NM_SYM_MAX=float(NM_SYM_MAX),
            role="descriptive_anchor_for_low_tier_only",
            changes_watch_tier=False,
            new_quality_threshold=False,
            used_in_eligibility=False,
        ),
    )
    return _safe(obs)


def annotation_gaps_as_quality_defects(struct: dict, obs: dict) -> list[str]:
    """Incomplete records that do not block structure judgement (D-ANN only if already 合格)."""
    gaps = []
    if not obs.get("L_time") or not obs.get("H_time") or not obs.get("R_time"):
        gaps.append("端点时间标注不完整")
    if obs.get("lt_time") is None or obs.get("rt_time") is None:
        # times are optional if indices and prices exist
        if obs.get("lt") is not None and obs.get("rt") is not None:
            if not struct.get("lt_time") and not struct.get("rt_time"):
                gaps.append("颈线锚点时间标注不完整")
    if obs.get("span_ls") is None or obs.get("span_head") is None or obs.get("span_rs") is None:
        gaps.append("跨度记录不完整")
    if not obs.get("rs_high_basis"):
        gaps.append("右肩最高点依据未写明")
    if obs.get("neck_value") is None and obs.get("y1") is not None:
        gaps.append("判定时颈线值未写明")
    if struct.get("annotation_vague") or struct.get("d_ann"):
        gaps.append("标注记录表述含糊或不完整")
    return gaps


def soft_status_from_obs(obs: dict, provided: dict | None = None) -> dict:
    """Reuse hs_nearmiss 'near' status as a descriptive 一般 anchor. Not a new cut.

    Only neck_flat / head_rs / shoulder_sym participate (quality dimensions).
    Volume and MACD are ignored even if present.
    """
    if provided:
        return {k: provided.get(k) for k in ("neck_flat", "head_rs", "shoulder_sym")}
    st = {}
    neck = obs.get("neck_anchor_price_diff_atr")
    if neck is not None:
        st["neck_flat"] = "pass" if neck <= NECK_FLAT_ATR else ("near" if neck <= NM_NECK_FLAT_MAX else "fail")
    head = obs.get("head_excess_over_rs_atr")
    if head is not None:
        st["head_rs"] = "pass" if head >= HEAD_RS_ATR else ("near" if head >= NM_HEAD_RS_MIN else "fail")
    sym = obs.get("shoulder_high_diff_atr")
    if sym is not None:
        st["shoulder_sym"] = "pass" if sym <= SHOULDER_SYM_ATR else ("near" if sym <= NM_SYM_MAX else "fail")
    return st


def collect_defects(
    struct: dict,
    obs: dict,
    *,
    extra_codes: Iterable[str] | None = None,
    soft_status: dict | None = None,
) -> tuple[list[dict], bool]:
    """Defects for already-qualified structures only. No new numeric cuts for
    D-SYM / D-HEAD-MARG / 颈线价差. Those three are auto-tagged only when the
    existing observation-tier 'near' band is hit (descriptive 一般 anchor).

    Returns (defects, near_watch_edge).
    """
    defects: list[dict] = []
    soft = soft_status_from_obs(obs, soft_status)
    near_edge = any(v == "near" for v in soft.values())

    for gap in annotation_gaps_as_quality_defects(struct, obs):
        defects.append(dict(code="D-ANN", detail=gap))

    # Near-edge descriptive tags (cite NM_*; do not invent new cuts).
    if soft.get("shoulder_sym") == "near":
        defects.append(dict(
            code="D-SYM-P",
            detail=(
                f"两肩高点差 {obs.get('shoulder_high_diff_atr')} ATR，"
                f"已接近观察档容差边缘 NM_SYM_MAX={NM_SYM_MAX:.2f}（只作一般描述锚点，不改观察档）"
            ),
            near_watch_edge=True,
        ))
    if soft.get("head_rs") == "near":
        defects.append(dict(
            code="D-HEAD-MARG",
            detail=(
                f"头相对右肩高出 {obs.get('head_excess_over_rs_atr')} ATR，"
                f"已接近观察档容差边缘 NM_HEAD_RS_MIN={NM_HEAD_RS_MIN:.2f}（只作一般描述锚点，不改观察档）"
            ),
            near_watch_edge=True,
        ))
    if soft.get("neck_flat") == "near":
        defects.append(dict(
            code="D-NK-UNCLEAR",
            detail=(
                f"颈线锚点价差 {obs.get('neck_anchor_price_diff_atr')} ATR，"
                f"已接近观察档容差边缘 NM_NECK_FLAT_MAX={NM_NECK_FLAT_MAX:.2f}（只作一般描述锚点，不改观察档）"
            ),
            near_watch_edge=True,
        ))

    ties = list(obs.get("competing_trough_ties_left") or []) + list(obs.get("competing_trough_ties_right") or [])
    if ties or struct.get("d_nk_amb") or struct.get("competing_neck_anchors"):
        extra = struct.get("competing_neck_anchors") or ties
        defects.append(dict(
            code="D-NK-AMB",
            detail=f"颈线存在竞争锚点（同最低价的其他低点或已记录的竞争锚点）：{extra}；已记录现用选用规则",
        ))

    if struct.get("d_nk_unclear") and soft.get("neck_flat") != "near":
        # Caller-flagged vague but still determinable neck (if undeterminable, eligibility
        # should have been 待核 and we never get here).
        defects.append(dict(code="D-NK-UNCLEAR", detail="锚点可标但辨认困难或斜线依据含糊（仍可判定，故作质量缺陷）"))

    if struct.get("d_sym_t"):
        defects.append(dict(
            code="D-SYM-T",
            detail=(
                f"左右时间跨度明显不平衡（只记录，不按未锁数字自动升降级）："
                f"左{obs.get('span_ls')} 右{obs.get('span_rs')} 比 {obs.get('time_span_ratio_lr')}"
            ),
        ))
    if struct.get("d_sym_p") and soft.get("shoulder_sym") != "near":
        defects.append(dict(
            code="D-SYM-P",
            detail=(
                f"左右上涨幅度或两肩高点明显不平衡（只记录，不按未锁数字自动升降级）："
                f"幅度比 {obs.get('rise_amp_ratio_lr')} 两肩差 {obs.get('shoulder_high_diff')}"
            ),
        ))
    if struct.get("d_head_marg") and soft.get("head_rs") != "near":
        defects.append(dict(
            code="D-HEAD-MARG",
            detail=(
                f"头只略高于某一肩（记下价差，不按未锁数字自动升降级）："
                f"对左 {obs.get('head_excess_over_ls')} 对右 {obs.get('head_excess_over_rs')}"
            ),
        ))
    if struct.get("d_wave_thin"):
        defects.append(dict(
            code="D-WAVE-THIN",
            detail=(
                f"某一浪相对另外两浪明显过短或过弱（记下根数与幅度，不因未生效 min3 自动否决）："
                f"跨度 左{obs.get('span_ls')} 头{obs.get('span_head')} 右{obs.get('span_rs')}"
            ),
        ))

    # Break-bar volume vs existing LAM: quality defect / 减分 only.
    # Must not change eligibility, must not block notify entry, must not alter LAM.
    vr = _f(struct.get("vol_ratio"))
    if vr is None:
        vr = _f(obs.get("vol_ratio"))
    lam = _f(struct.get("vol_ratio_lam")) or _f(obs.get("vol_ratio_lam")) or float(LAM)
    short = struct.get("break_vol_short")
    if short is None and vr is not None:
        short = bool(vr <= lam)
    if short:
        if vr is not None:
            detail = (
                f"破位量能不足：量比 {vr:.2f}，未达到 {lam:.1f} 倍 20 周期均量"
                "（只作质量缺陷/减分标注，不改资格，不挡通知入口，不改 LAM 阈值）"
            )
        else:
            detail = "破位量能不足（只作质量缺陷/减分标注，不改资格，不挡通知入口，不改 LAM 阈值）"
        defects.append(dict(code="D-VOL-LAM", detail=detail, vol_ratio=vr, lam=lam))

    for code in extra_codes or []:
        if code and not any(d["code"] == code for d in defects):
            defects.append(dict(code=str(code), detail="调用方按缺陷清单记录"))

    return defects, near_edge


def synthesize_tier(
    eligibility: str,
    defects: list[dict] | None,
    *,
    near_watch_edge: bool = False,
    preferred_ref: bool | None = None,
    n_qualified_ls: int | None = None,
) -> str | None:
    """优质 / 中等 / 一般, or None when quality must stay empty."""
    if eligibility != QUAL_PASS:
        return None
    defs = list(defects or [])
    n_ls = n_qualified_ls if n_qualified_ls is not None else 1
    is_pref = True if preferred_ref is None else bool(preferred_ref)
    if n_ls > 1 and not is_pref:
        # Not the more-symmetric reference set: cannot be 优质. Typically 中等
        # unless other defects / near-edge make it 一般. Not a new numeric cut
        # (reuses same_hr_ls preferred-ref comparison).
        if near_watch_edge or len(defs) >= 2:
            return TIER_LOW
        return TIER_MID
    if not defs and not near_watch_edge:
        return TIER_HIGH
    if near_watch_edge or len(defs) >= 2:
        return TIER_LOW
    return TIER_MID


def break_state_of(struct: dict, df=None) -> str:
    status = struct.get("status")
    if status in ("可入场", "已破位·等回踩", "观察"):
        return "已收盘破颈"
    if status == "观望":
        return "未破"
    if struct.get("break_state"):
        return str(struct["break_state"])
    if struct.get("broken_close"):
        return "已收盘破颈"
    if struct.get("wick_only_break") or struct.get("intrabar_pierce"):
        return "仅盘中刺破"
    return "未破"


def existing_tier_label(struct: dict) -> tuple[str | None, str | None]:
    """Copy the notification/accounting tier as-is. Never convert to 优质/中等/一般."""
    raw = struct.get("tier")
    raw_s = None if raw is None else str(raw)
    if struct.get("nested_signal") or struct.get("nested"):
        label = "嵌套"
    elif raw_s == "htf":
        label = "高周期"
    elif raw_s == "watch":
        label = "观察"
    elif raw_s == "formal":
        label = "正式"
    elif raw_s == "v6":
        label = "v6"
    else:
        label = raw_s
    return raw_s, label


def review_label(eligibility: str, tier: str | None) -> str:
    if eligibility == QUAL_PASS and tier:
        return REVIEW_OK
    if eligibility == QUAL_FAIL:
        return REVIEW_REJECT
    return REVIEW_PENDING


def quality_text(result: dict) -> str:
    elig = result["pattern_quality_eligibility"]
    tier = result.get("pattern_quality_tier")
    brk = result.get("pattern_quality_break_state")
    if elig != QUAL_PASS:
        return (
            f"资格：{elig}。质量栏留空（先资格后质量；待核与不合格不得评级）。"
            f"破位状态：{brk}。质量三级未验证，不是入场或新通知入口。"
        )
    defs = result.get("pattern_quality_defects")
    if defs == "无" or not defs:
        dtxt = "缺陷无"
    else:
        codes = result.get("pattern_quality_defect_codes") or []
        dtxt = "缺陷 " + "、".join(codes)
    pref = result.get("pattern_quality_preferred_ref")
    pref_s = "；本套为优先参考套" if pref else ""
    edge = ""
    if result.get("pattern_quality_near_watch_edge"):
        edge = "；已接近观察档容差边缘（只作一般描述锚点，不改观察档、不改通知档）"
    return (
        f"形态质量：{tier}（未验证；资格已合格；{dtxt}{pref_s}{edge}）。"
        f"破位状态：{brk}。未破颈线即使优质也不能当入场。"
        "质量三级未验证，只是叠在已合格结构上的说明，不是入场或新通知入口，不改通知档与风控。"
    )


def assess(
    struct: dict | None = None,
    *,
    high=None,
    low=None,
    atr=None,
    times=None,
    qualification: str | None = None,
    structure_ok: Any = None,
    already_v6_qualified: bool = False,
    same_level_unproven: bool = False,
    evidence_contradictory: bool = False,
    extra_codes: Iterable[str] | None = None,
    soft_status: dict | None = None,
    preferred_ref: bool | None = None,
    n_qualified_ls: int | None = None,
    existing_tier: str | None = None,
) -> dict:
    """Core assessor. Quality is filled only when eligibility is 合格."""
    struct = dict(struct or {})
    if existing_tier is not None and "tier" not in struct:
        struct["tier"] = existing_tier
    if preferred_ref is not None:
        struct["preferred_ref"] = preferred_ref
    if n_qualified_ls is not None:
        struct["n_qualified_ls"] = n_qualified_ls

    elig, reasons = resolve_eligibility(
        struct,
        qualification=qualification,
        structure_ok=structure_ok,
        already_v6_qualified=already_v6_qualified,
        same_level_unproven=same_level_unproven,
        evidence_contradictory=evidence_contradictory,
        high=high,
        low=low,
    )
    obs = record_observations(struct, high=high, low=low, atr=atr, times=times)
    raw_tier, tier_label = existing_tier_label(struct)
    brk = break_state_of(struct)
    pref = struct.get("preferred_ref")
    n_ls = _i(struct.get("n_qualified_ls")) or (len(struct.get("same_hr_ls_structures") or []) or 1)

    out = dict(
        pattern_quality_eligibility=elig,
        pattern_quality_eligibility_reasons=reasons,
        pattern_quality_observations=obs,
        pattern_quality_existing_tier=raw_tier,
        pattern_quality_existing_tier_label=tier_label,
        pattern_quality_break_state=brk,
        pattern_quality_preferred_ref=bool(pref) if pref is not None else (n_ls <= 1),
        pattern_quality_n_qualified_ls=n_ls,
        pattern_quality_unverified=True,
        pattern_quality_marks_entry=False,
        pattern_quality_validated=False,
    )
    out.update(_empty_quality())

    if elig != QUAL_PASS:
        out["pattern_quality_review_label"] = review_label(elig, None)
        out["pattern_quality_text"] = quality_text(out)
        return out

    defects, near_edge = collect_defects(struct, obs, extra_codes=extra_codes, soft_status=soft_status)
    # If a 'fail' soft status appears we still do not change eligibility (already 合格
    # by v6); we only use 'near' as a 一般 descriptive anchor. 'fail' is recorded.
    obs["watch_soft_status"] = soft_status_from_obs(obs, soft_status)
    out["pattern_quality_observations"] = obs
    tier = synthesize_tier(
        elig, defects,
        near_watch_edge=near_edge,
        preferred_ref=out["pattern_quality_preferred_ref"],
        n_qualified_ls=n_ls,
    )
    out["pattern_quality_tier"] = tier
    if defects:
        out["pattern_quality_defects"] = defects
        out["pattern_quality_defect_codes"] = [d["code"] for d in defects]
    else:
        out["pattern_quality_defects"] = "无"
        out["pattern_quality_defect_codes"] = []
    out["pattern_quality_near_watch_edge"] = bool(near_edge)
    out["pattern_quality_near_watch_edge_note"] = WATCH_EDGE_NOTE if near_edge else None
    out["pattern_quality_review_label"] = review_label(elig, tier)
    out["pattern_quality_text"] = quality_text(out)
    return out


def _struct_from_row(row: dict) -> dict:
    s = dict(row)
    if s.get("n_qualified_ls") is None:
        n = s.get("same_hr_ls_count")
        structs = s.get("same_hr_ls_structures") or []
        if n is None and structs:
            n = len(structs)
        if n is not None:
            s["n_qualified_ls"] = n
    pref_id = s.get("same_hr_ls_preferred_structure_id")
    if s.get("preferred_ref") is None and pref_id and s.get("same_hr_ls_structures"):
        # Primary row: preferred if its L/H/R matches the preferred structure.
        for st in s["same_hr_ls_structures"]:
            if st.get("structure_id") == pref_id or st.get("preferred_ref"):
                s["preferred_ref"] = (
                    _i(st.get("L")) == _i(s.get("L"))
                    and _i(st.get("H")) == _i(s.get("H"))
                    and _i(st.get("R")) == _i(s.get("R"))
                )
                break
    elif s.get("preferred_ref") is None:
        n = _i(s.get("n_qualified_ls")) or 1
        s["preferred_ref"] = n <= 1
    return s


def _arrays_from_df(df):
    if df is None:
        return None, None, None, None
    high = df["high"].to_numpy(dtype=float) if "high" in df.columns else None
    low = df["low"].to_numpy(dtype=float) if "low" in df.columns else None
    atr = df["atr"].to_numpy(dtype=float) if "atr" in df.columns else None
    times = df["dt"] if "dt" in df.columns else None
    return high, low, atr, times


def assess_same_hr_ls_structures(row: dict, df=None, ev=None) -> list[dict]:
    """Rate each qualified left-shoulder set independently. Does not change same_hr_ls wording."""
    structs = list(row.get("same_hr_ls_structures") or [])
    if not structs:
        return structs
    high, low, atr, times = _arrays_from_df(df)
    n = len(structs)
    out = []
    for st in structs:
        packed = dict(st)
        packed["status"] = row.get("status")
        packed["tier"] = row.get("tier")
        packed["n_qualified_ls"] = n
        packed.setdefault("preferred_ref", bool(st.get("preferred_ref")))
        q = assess(
            packed, high=high, low=low, atr=atr, times=times,
            already_v6_qualified=True, qualification=QUAL_PASS,
            preferred_ref=bool(packed.get("preferred_ref")),
            n_qualified_ls=n,
        )
        merged = dict(st)
        merged.update(q)
        out.append(merged)
    return out


def attach_to_row(
    row: dict,
    df=None,
    ev=None,
    *,
    already_v6_qualified: bool = True,
    qualification: str | None = None,
    **kwargs,
) -> dict:
    """Write pattern_quality_* onto a scan row. Idempotent. Never changes L/H/R/neck/status/tier
    trade or notify fields, and never marks entry from quality."""
    if row is None:
        return row
    high, low, atr, times = _arrays_from_df(df)
    struct = _struct_from_row(row)
    # Rate companion left-shoulder sets first so the primary row can cite them.
    if row.get("same_hr_ls_structures"):
        row["same_hr_ls_structures"] = assess_same_hr_ls_structures(row, df, ev)

    q = assess(
        struct, high=high, low=low, atr=atr, times=times,
        already_v6_qualified=already_v6_qualified,
        qualification=qualification if qualification is not None else (QUAL_PASS if already_v6_qualified else None),
        **kwargs,
    )
    # Do not overwrite notification/accounting tier or status.
    for k, v in q.items():
        row[k] = v
    # Overlay explanation on the existing note; do not invent a new trigger.
    text = q.get("pattern_quality_text")
    if text:
        note = row.get("note") or ""
        if text not in note:
            row["note"] = (note + " " + text).strip()
    return row


def payload_fields(sig: dict) -> dict:
    """Audit fields for an already-built payload. Not a notification trigger."""
    keys = [
        "pattern_quality_eligibility",
        "pattern_quality_tier",
        "pattern_quality_defects",
        "pattern_quality_defect_codes",
        "pattern_quality_existing_tier",
        "pattern_quality_existing_tier_label",
        "pattern_quality_break_state",
        "pattern_quality_preferred_ref",
        "pattern_quality_n_qualified_ls",
        "pattern_quality_observations",
        "pattern_quality_near_watch_edge",
        "pattern_quality_near_watch_edge_note",
        "pattern_quality_review_label",
        "pattern_quality_text",
        "pattern_quality_unverified",
        "pattern_quality_marks_entry",
        "pattern_quality_validated",
        "pattern_quality_eligibility_reasons",
    ]
    return {k: _safe(sig.get(k)) for k in keys}


def notify_status_sets_unchanged() -> dict:
    """The quality module does not own or mutate notify entry sets."""
    return dict(
        ACTIONABLE=set(ACTIONABLE_FROZEN),
        HTF_ACTIONABLE=set(HTF_ACTIONABLE_FROZEN),
        NESTED_ACTIONABLE=set(NESTED_ACTIONABLE_FROZEN),
    )
