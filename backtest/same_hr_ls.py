"""Same-head, same-right-shoulder, different qualified left shoulders (candidate only).

This is NOT dual_neck (sloped vs horizontal neckline) and NOT nested H&S
(inner head = outer right shoulder). Field prefix: same_hr_ls_*.

Primary structure remains C6.pick_ls (deepest independent pullback on the rising
leg). Other left shoulders are enumerated with the same v6 recognition rules
(swing high, depth >= k*u, cobbled_ok) and must independently pass existing
geometry (L→R span 12..80, trough gap, |RS-LS|<=0.5*hgt, head excess >=0.2*hgt)
and time symmetry (R-H)/(H-L) in [1/3, 3]. Neckline angle is annotated only.

R:R >= RR_MIN at the break level is recorded (watch_rr_ok).
Authorized 2026-11-28: RR_MIN = 1.0 inclusive. A set that meets 1.0 may still
enter; a set below 1.0 cannot be a standalone entry. A companion that fails
only this R:R gate is still written into the same notification body
(三栋 2026-11-26: 可写进破位正文) but must say the R:R is unmet and it cannot
be a standalone entry; it does not independently enter the watch pool or
trigger a break notification.

Preferred-reference label uses existing prop_score, then left/right span
closeness; display only, never a filter, never deletes the other set.
「优先参考」means morphological symmetry only; if that set's R:R is unmet,
its neckline must not be used as the trading basis.
All independently qualified left shoulders (watch-ok and R:R-unmet comparison
sets) stay on the same row / same notification.
"""
from __future__ import annotations

from typing import Callable, Iterable

import numpy as np

import hs_shoulder_v3_core as V
import hs_v6_core as C6

# Must stay visually distinct from dual_neck_* and nested_*.
FIELD_PREFIX = "same_hr_ls_"
RR_MIN = 1.0
STOP_ATR = 0.5



# ---------------------------------------------------------------- PR-2 (P0) gates
# F1: 1.0 <= RR_tp1 < RR_TP1_MAX. RR_MIN stays 1.0 (unchanged). HS_RR_TP1_MAX="0"
# (or any value <= 0) disables the upper cap and restores the previous behaviour.
RR_TP1_MAX_DEFAULT = 3.0


def rr_tp1_max():
    """Upper cap for RR to TP1, or None when disabled (HS_RR_TP1_MAX <= 0)."""
    import os
    raw = os.environ.get("HS_RR_TP1_MAX", "")
    try:
        v = float(str(raw).strip()) if str(raw).strip() != "" else RR_TP1_MAX_DEFAULT
    except (TypeError, ValueError):
        v = RR_TP1_MAX_DEFAULT
    if not np.isfinite(v):
        v = RR_TP1_MAX_DEFAULT
    return None if v <= 0 else float(v)


def rr_tp1_within_max(rr) -> bool:
    """True if rr < RR_TP1_MAX (strict). Missing / non-finite rr is left to the existing RR_MIN gate."""
    cap = rr_tp1_max()
    if cap is None or rr is None:
        return True
    try:
        v = float(rr)
    except (TypeError, ValueError):
        return True
    if not np.isfinite(v):
        return True
    return bool(v < cap)


def htf_angle_hard_gate_enabled() -> bool:
    """F2 switch. Default on; HS_HTF_ANGLE_HARD_GATE="0" restores the previous behaviour."""
    import os
    return str(os.environ.get("HS_HTF_ANGLE_HARD_GATE", "1")).strip() != "0"


def _side_is_long(row: dict) -> bool:
    side = str(row.get("side") or "").lower()
    if side in ("long", "short"):
        return side == "long"
    return str(row.get("pattern") or "").lower() in ("ihs", "ihs_long")


def angle_hard_gate_reason(row: dict, df=None, *, side: str | None = None) -> str:
    """PR-2 F2: bilateral inclusive neck-angle hard gate, identical to prebreak T-133.

    Short (head-and-shoulders top): [-6.0, +9.0]; long (IHS): [-9.0, +6.0]; both inclusive,
    on the angle rounded to 0.1 deg. Missing coordinates / uncomputable angle -> Fail-Closed.
    Returns "" when the row passes (or when the gate is switched off).
    """
    if not htf_angle_hard_gate_enabled():
        return ""
    if not isinstance(row, dict):
        return "angle_missing"
    import math
    try:
        import neck_slope_priority as NSP
        long_side = (side == "long") if side in ("long", "short") else _side_is_long(row)
        if long_side:
            import ihs_notify_gate as IG
            theta = None
            if all(row.get(k) is not None for k in ("lt", "y1", "rt", "y2", "head_low")):
                theta = IG.rounded_standard_neck_angle_deg_ihs(
                    row.get("lt"), row.get("y1"), row.get("rt"), row.get("y2"), row.get("head_low")
                )
            if theta is None and row.get("neck_standard_angle_deg") is not None:
                try:
                    v = float(row.get("neck_standard_angle_deg"))
                    theta = v if math.isfinite(v) else None
                except (TypeError, ValueError):
                    theta = None
            theta = None if theta is None else NSP.round_to_tenth_deg(theta)
            lo, hi = IG.NECK_STANDARD_ANGLE_BAND
        else:
            theta = NSP.rounded_standard_angle_from_row(row, df=df)
            lo, hi = NSP.standard_angle_band()
    except Exception as ex:  # noqa: BLE001  Fail-Closed on gate errors
        return f"angle_gate_error {type(ex).__name__}"
    if theta is None:
        return "angle_missing"
    if not (float(lo) <= float(theta) <= float(hi)):
        return f"angle_out_of_band theta={float(theta):+.1f} band=[{float(lo):+.1f},{float(hi):+.1f}]"
    return ""

def _S6():
    import scan_v6 as S6
    return S6


def iter_qualified_ls(high, low, sw, nge, H, u, k=C6.K, *, include_local_leg: bool = False) -> list[dict]:
    """Every v6-qualified left shoulder on the rising leg into H (not just the deepest).

    scan_htf.ls_candidates is close-based pullback and is not reused: it does not
    match v6 recognition (wick depth + cobbled_ok).

    include_local_leg (2026-12-05 t450u MYX): when True, also accept nearer
    independent LS that fail global cobbled_ok but pass C6.local_leg_ok. Default
    False keeps companion annotation counts stable; detect enables it only when
    pick_ls symmetry/geometry fails on the current R.
    """
    A = V.leg_origin(high, low, H)
    out: list[dict] = []
    lo = max(V.SW_LEFT, int(A) + 1)
    if include_local_leg:
        lo = max(V.SW_LEFT, min(lo, int(H) - int(V.MAX_SIDE)))
    for p in range(lo, H - V.MIN_SEP + 1):
        if not sw[p] or high[p] >= high[H]:
            continue
        e = min(int(nge[p]), H)
        d = float(high[p] - low[p:e + 1].min())
        if d < k * u:
            continue
        global_ok = (p > A) and V.cobbled_ok(high, low, p, H, u, k)
        local_ok = bool(include_local_leg) and (not global_ok) and C6.local_leg_ok(high, low, p, u, k)
        if not (global_ok or local_ok):
            continue
        p0_bound = int(A) if global_ok else max(0, int(p) - int(V.MAX_SIDE))
        out.append(dict(
            L=int(p), A=int(A),
            p0=int(C6.ls_start(high, low, p, p0_bound, k * u)),
            lt=int(p + int(np.argmin(low[p:H + 1]))),
            depth=d,
            ls_qualify="global_cobbled" if global_ok else "local_leg",
        ))
    out.sort(key=lambda x: (-x["depth"], -x["L"]))
    return out




def _rr_at(brk: float, stop: float, t1: float) -> float:
    if stop > brk > t1:
        return float((brk - t1) / (stop - brk))
    return 0.0


def _neck_s2(high, H, lt, y1, rt, y2, hgt) -> float | None:
    try:
        if not (np.isfinite(hgt) and hgt > 0):
            return None
        s2 = (float(y2) - float(y1)) / float(hgt)
        return float(s2) if np.isfinite(s2) else None
    except Exception:
        return None


def pack_structure(high, low, L, H, R, t, g, *, atrv, stop_atr=STOP_ATR, rr_min=RR_MIN,
                   role: str = "companion") -> dict:
    lt, y1, rt, y2, hgt = g
    nk, brk = _S6().v6_break_level(lt, y1, rt, y2, t, None if atrv is None else atrv[t])
    atr_t = float(atrv[t]) if atrv is not None and np.isfinite(atrv[t]) else 0.0
    stop = float(high[R] + stop_atr * atr_t) if atr_t > 0 else float("nan")
    t1, t2 = float(nk - hgt), float(nk - 1.5 * hgt)
    rr_est = _rr_at(float(brk), stop, t1) if np.isfinite(stop) else 0.0
    prop = _S6().prop_score(high, low, int(L), int(H), int(R), int(t))
    spans = prop.get("v6_spans") or {}
    span_close = _S6()._closeness(spans.get("ls") or 0, spans.get("rs") or 0)
    time_sym = float((R - H) / (H - L)) if H != L else float("nan")
    s2 = _neck_s2(high, H, lt, y1, rt, y2, hgt)
    return dict(
        structure_id=f"L{int(L)}_H{int(H)}_R{int(R)}",
        ls_role=role,
        L=int(L), H=int(H), R=int(R),
        lt=int(lt), y1=float(y1), rt=int(rt), y2=float(y2),
        head_height=float(hgt), neck=float(nk), break_level=float(brk),
        stop=float(stop) if np.isfinite(stop) else None,
        t1=t1, t2=t2,
        time_sym=time_sym,
        span_lr=int(R - L),
        neck_s2=None if s2 is None else round(float(s2), 4),
        rr_est=float(rr_est),
        watch_rr_ok=bool(np.isfinite(stop) and stop > brk > t1 and t2 > 0 and rr_est >= rr_min
                        and rr_tp1_within_max(rr_est)),
        prop_score=prop.get("prop_score"),
        prop_score_text=prop.get("prop_score_text"),
        v6_spans=prop.get("v6_spans"),
        v6_ratios=prop.get("v6_ratios"),
        span_ls_rs_closeness=float(span_close),
        ls_high=float(high[L]),
        preferred_ref=False,
        wave_label="",
    )


def collect_same_hr_ls(high, low, sw, nge, H, u, k, primary_L, R, t, *,
                       geo_fn: Callable, atrv=None, stop_atr=STOP_ATR,
                       rr_min=RR_MIN) -> list[dict]:
    """Primary pick_ls structure first, then other independently qualified LS on the same H+R.

    geo_fn(L, H, R) -> (lt, y1, rt, y2, hgt) or None.
    Primary must already have passed symmetry+geometry in the caller (it is the main set).
    Companions must pass the same symmetry+geometry independently.
    """
    g0 = geo_fn(int(primary_L), int(H), int(R))
    if g0 is None:
        return []
    if not (V.SYM_LO <= (R - H) / (H - primary_L) <= V.SYM_HI):
        return []
    out = [pack_structure(high, low, primary_L, H, R, t, g0, atrv=atrv,
                          stop_atr=stop_atr, rr_min=rr_min, role="primary_pick_ls")]
    seen = {int(primary_L)}
    for cand in iter_qualified_ls(high, low, sw, nge, H, u, k):
        L = int(cand["L"])
        if L in seen:
            continue
        if not (V.SYM_LO <= (R - H) / (H - L) <= V.SYM_HI):
            continue
        g = geo_fn(L, int(H), int(R))
        if g is None:
            continue
        out.append(pack_structure(high, low, L, H, R, t, g, atrv=atrv,
                                  stop_atr=stop_atr, rr_min=rr_min, role="companion"))
        seen.add(L)
    _label_and_prefer(out)
    return out


def _prefer_key(s: dict) -> tuple:
    """三栋 t491u：横向时间对称优先，再纵向肩高接近，最后才看比例分。"""
    sym = s.get("time_sym")
    if sym is None or not np.isfinite(sym):
        sym_score = -10.0
    else:
        sym_score = -abs(float(sym) - 1.0)
    ls_h = s.get("ls_high"); rs_h = None
    # approximate vertical balance via neck height if present
    hgt = s.get("head_height")
    # pack_structure stores ls_high; rs high is high[R] not stored — use time first
    close = s.get("span_ls_rs_closeness") or 0.0
    ps = s.get("prop_score")
    if ps is None or not np.isfinite(ps):
        ps = -1
    return (float(sym_score), float(close), float(ps))


def _label_and_prefer(structs: list[dict]) -> None:
    if not structs:
        return
    by_L = sorted(structs, key=lambda s: s["L"])
    if len(by_L) == 1:
        by_L[0]["wave_label"] = "单套"
    else:
        by_L[0]["wave_label"] = "大浪"
        for i, s in enumerate(by_L[1:], start=1):
            s["wave_label"] = "紧凑" if i == len(by_L) - 1 or len(by_L) == 2 else f"中间{i}"
            # If exactly 2, later = 紧凑. If >2, last = 紧凑, middles numbered.
        if len(by_L) > 2:
            by_L[-1]["wave_label"] = "紧凑"
    best = max(structs, key=_prefer_key)
    for s in structs:
        s["preferred_ref"] = s is best or (
            s["structure_id"] == best["structure_id"] and s["L"] == best["L"]
        )


def companion_break_trigger(close_t, open_t, structs: Iterable[dict], primary_L: int) -> dict | None:
    """A companion may trigger a post-break event only if its own neck is broken
    on a bearish close AND it independently meets the R:R >= RR_MIN gate."""
    if not (close_t < open_t):
        return None
    hits = [s for s in structs
            if int(s["L"]) != int(primary_L)
            and s.get("watch_rr_ok")
            and close_t < float(s["break_level"])]
    if not hits:
        return None
    # Prefer an entry-quality close (rr at close) then listed order.
    return hits[0]


def format_times(structs: list[dict], times, to_shanghai) -> list[dict]:
    """Copy structs and add L/H/R / trough times; structure_id becomes L_time|H_time|R_time."""
    out = []
    for raw in structs:
        s = dict(raw)
        s["L_time"] = to_shanghai(times.iloc[int(s["L"])])
        s["H_time"] = to_shanghai(times.iloc[int(s["H"])])
        s["R_time"] = to_shanghai(times.iloc[int(s["R"])])
        s["lt_time"] = to_shanghai(times.iloc[int(s["lt"])])
        s["rt_time"] = to_shanghai(times.iloc[int(s["rt"])])
        s["structure_id"] = f"{s['L_time']}|{s['H_time']}|{s['R_time']}"
        out.append(s)
    return out


def fmt_rr(rr) -> str:
    try:
        v = float(rr)
    except (TypeError, ValueError):
        return "—"
    if not np.isfinite(v):
        return "—"
    return f"{v:.3f}"


def rr_notice(s: dict) -> str:
    """Per-set R:R clause for payload and user-visible text (三栋 2026-11-26)."""
    rr_s = fmt_rr(s.get("rr_est"))
    if s.get("watch_rr_ok"):
        return f"预估R:R {rr_s}（已过R:R≥{RR_MIN:.1f}门槛）"
    return f"预估R:R {rr_s}（未达R:R≥{RR_MIN:.1f}，不能单独当入场）"


def preferred_tag(s: dict) -> str:
    if not s.get("preferred_ref"):
        return ""
    if s.get("watch_rr_ok"):
        return "【优先参考：只指形态对称】"
    return "【优先参考：只指形态对称，不以该未达标颈线作为交易依据】"


def preferred_disclaimer(structs: list[dict]) -> str | None:
    pref = next((s for s in structs if s.get("preferred_ref")), None)
    if pref is None:
        return None
    if not pref.get("watch_rr_ok"):
        return ("优先参考只指形态对称，不以该未达标颈线作为交易依据。"
                f"未过R:R≥{RR_MIN:.1f}的套不能单独当入场。"
                "全部合格左肩（含未过R:R仅作对照的套）写在同一条通知，不删套、不拆条。")
    return "优先参考只指形态对称。全部合格左肩写在同一条通知，不删套、不拆条。"


def attach_notices(structs: list[dict]) -> list[dict]:
    """Fill machine-readable wording fields used by payload and render_text."""
    for s in structs:
        s["cannot_use_as_standalone_entry"] = not bool(s.get("watch_rr_ok"))
        s["rr_notice"] = rr_notice(s)
        if s.get("preferred_ref"):
            if s.get("watch_rr_ok"):
                s["preferred_ref_note"] = "优先参考只指形态对称，不替代主挑肩入场字段"
            else:
                s["preferred_ref_note"] = "优先参考只指形态对称，不以该未达标颈线作为交易依据；不能单独当入场"
        else:
            s["preferred_ref_note"] = None
    return structs


def render_text(structs: list[dict]) -> str:
    if not structs:
        return ""
    if len(structs) == 1:
        return ""
    attach_notices(structs)
    parts = ["同头同右肩·多左肩（全部合格左肩写在同一条通知，比例分未验证，不改入场字段，不替代主挑肩）："]
    for s in structs:
        spans = s.get("v6_spans") or {}
        s2 = s.get("neck_s2")
        s2s = "—" if s2 is None else f"{s2:+.4f}"
        parts.append(
            f"{s.get('wave_label') or ''}{preferred_tag(s)} LS {s.get('L_time')} 高 {s.get('ls_high'):.5g}，"
            f"H {s.get('H_time')}，RS {s.get('R_time')}；"
            f"跨度 左{spans.get('ls')}·头{spans.get('head')}·右{spans.get('rs')} 根，"
            f"时间对称 (R-H)/(H-L)={s.get('time_sym'):.3f}；"
            f"颈线点 {s.get('lt_time')}@{s.get('y1'):.6g} → {s.get('rt_time')}@{s.get('y2'):.6g}，"
            f"颈/破位 {s.get('neck'):.6g}，s2={s2s}；"
            f"比例分 {s.get('prop_score')}/100；{s.get('rr_notice')}。"
        )
    disc = preferred_disclaimer(structs)
    if disc:
        parts.append(disc)
    return "".join(parts)


def finalize_row(row: dict, df, ev: dict, to_shanghai) -> dict:
    """Attach same_hr_ls_* fields onto a live row. Does not change L/H/R/neck trade fields."""
    raw = ev.get("same_hr_ls_raw") or []
    if not raw:
        row["same_hr_ls_count"] = 1
        row["same_hr_ls_structures"] = None
        row["same_hr_ls_preferred_structure_id"] = None
        row["same_hr_ls_preferred_wave_label"] = None
        row["same_hr_ls_preferred_disclaimer"] = None
        row["same_hr_ls_text"] = None
        return row
    times = df["dt"]
    structs = format_times(raw, times, to_shanghai)
    row["same_hr_ls_count"] = len(structs)
    if len(structs) < 2:
        row["same_hr_ls_structures"] = structs
        row["same_hr_ls_preferred_structure_id"] = None
        row["same_hr_ls_preferred_wave_label"] = None
        row["same_hr_ls_preferred_disclaimer"] = None
        row["same_hr_ls_text"] = None
        return row
    attach_notices(structs)
    pref = next((s for s in structs if s.get("preferred_ref")), structs[0])
    row["same_hr_ls_structures"] = structs
    row["same_hr_ls_preferred_structure_id"] = pref.get("structure_id")
    row["same_hr_ls_preferred_wave_label"] = pref.get("wave_label")
    row["same_hr_ls_preferred_disclaimer"] = preferred_disclaimer(structs)
    row["same_hr_ls_text"] = render_text(structs)
    note = row.get("note") or ""
    text = row["same_hr_ls_text"]
    if text and text not in note:
        row["note"] = (note + " " + text).strip()
    return row


def payload_fields(sig: dict) -> dict:
    """Fields to include in a webhook/summarize payload. Distinct from dual_neck_*."""
    return {
        "same_hr_ls_count": sig.get("same_hr_ls_count"),
        "same_hr_ls_structures": sig.get("same_hr_ls_structures"),
        "same_hr_ls_preferred_structure_id": sig.get("same_hr_ls_preferred_structure_id"),
        "same_hr_ls_preferred_wave_label": sig.get("same_hr_ls_preferred_wave_label"),
        "same_hr_ls_preferred_disclaimer": sig.get("same_hr_ls_preferred_disclaimer"),
        "same_hr_ls_text": sig.get("same_hr_ls_text"),
    }
