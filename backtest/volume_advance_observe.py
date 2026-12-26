"""上涨段量能标注与破位后内部观察（只标注，不成门）。

规格：/workspace/trading/coordination/20261201_volume_advance_observe_spec.md
依据：2026-12-01 20:28（北京时间）修订全文，不是未修订稿。
三栋点头只补两项（t346s1545）：收盘站上头部标「完全失败」；头下跌段量对照右肩上涨段。
本轮不加接近破位提醒，不把破位放量另写成新条款，不把新字段接到通知否决函数。

- 主口径：上涨段累计量 VL/VH/VR（不含回落段），另单独列出头下跌段 V_HD。
- 对照：现有峰位 3 根均量，计算不变。
- 破位后站回：内部观察，不发入场通知。
- 收盘 > 右肩高：该结构入场观察结束，不发失败或新入场通知。
- 收盘 > 头部高：再标「完全失败」，仍不发通知、不恢复观察。
- 先过右肩、尚未过头部：入场观察已结束，仍记录随后是否收盘站上头部，只作结案标注。
- 反攻量能只标注倍数，不设阈值门。
- 不得把任何本模块字段接到通知否决函数上；volume_vetoes_notify 保持原样。
- 不得写成「右肩对头量能背离」。头下跌相对右肩上涨不得称为背离。
- 缺失写「未核到」，不编造。
"""
from __future__ import annotations

import numpy as np
import pandas as pd

MISSING = "未核到"
FORBIDDEN_RS_HEAD_DIV_PHRASE = "右肩对头量能背离"
CONTRAST_LABEL = "对照，峰位 3 根均量"

# Internal observe states (not user-facing statuses).
STATE_NA = "not_applicable"
STATE_STILL = "still_observable"  # already broke; no stand-back; not ended. First-break notify unchanged.
STATE_STAND_BACK = "internal_observe_stand_back"  # close stood back; do not send entry
STATE_ENDED = "observe_ended"  # close > right-shoulder high; entry-observe ends
STATE_COMPLETE_FAILURE = "complete_failure"  # close > head high; 完全失败, no resume

# Display labels (spec section 6): 内部观察 / 观察结束 / 完全失败
LABEL_INTERNAL = "内部观察"
LABEL_ENDED = "观察结束"
LABEL_COMPLETE = "完全失败"

# Display wording (section 5).
DECAY_YES_NOTE = "符合下降结构，不称背离"
DECAY_NO_NOTE = "右肩量能未衰减"
HD_GT_RS_NOTE = "头下跌放量、右肩上涨相对缩量"
HD_NOT_GT_NOTE = "头下跌量未大于右肩上涨量"
RALLY_OPEN_NOTE = "反攻段未结束"


def _finite(x) -> float | None:
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return v if np.isfinite(v) else None


def _idx(x) -> int | None:
    try:
        if x is None or (isinstance(x, float) and not np.isfinite(x)):
            return None
        return int(x)
    except (TypeError, ValueError):
        return None


def fmt_vol(v) -> str:
    x = _finite(v)
    if x is None:
        return MISSING
    if abs(x) >= 1000:
        return f"{x:,.0f}"
    return f"{x:.4f}"


def fmt_ratio(numer, denom) -> str:
    a, b = _finite(numer), _finite(denom)
    if a is None or b is None or b == 0:
        return MISSING
    return f"{a / b:.4f}"


def yn(flag) -> str:
    if flag is None:
        return "?"
    return "是" if flag else "否"


def interval_volume(volume, start, end, last_closed=None) -> dict:
    """Inclusive sum of `volume` on [start, end]. Start later than end -> 未核到.

    Only closed bars: if end is after last_closed, the interval is 未核到
    (do not truncate or borrow neighboring bars). Any non-finite volume in
    the interval is also 未核到. Do not average; do not drop wick bars.
    """
    out = {
        "volume": None,
        "bar_count": None,
        "mean": None,
        "start": _idx(start),
        "end": _idx(end),
        "missing": True,
        "missing_reason": None,
    }
    s, e = out["start"], out["end"]
    if s is None or e is None:
        out["missing_reason"] = "missing_index"
        return out
    if s > e:
        out["missing_reason"] = "start_after_end"
        return out
    n = len(volume)
    if s < 0 or e < 0 or s >= n or e >= n:
        out["missing_reason"] = "index_out_of_range"
        return out
    lc = _idx(last_closed)
    if lc is not None and e > lc:
        out["missing_reason"] = "end_not_closed"
        return out
    seg = np.asarray(volume[s : e + 1], dtype=float)
    if seg.size == 0 or not np.isfinite(seg).all():
        out["missing_reason"] = "nonfinite_volume"
        return out
    total = float(seg.sum())
    count = int(seg.size)
    out.update(
        volume=total,
        bar_count=count,
        mean=(total / count if count else None),
        missing=False,
        missing_reason=None,
    )
    return out


LS_ORIGIN_NO_INTERSECT_NOTE = "左肩起点未与颈线相交"


def side_of_set(s: dict) -> str:
    """Display-side marker, same convention as chart_payload_spec.side_of."""
    if not isinstance(s, dict):
        return "short"
    sid = str(s.get("signal_id") or "")
    side = str(s.get("side") or "").strip().lower()
    pattern = str(s.get("pattern") or "").strip().lower()
    if side == "long" or pattern in {"ihs", "ihs_long"} or "ihs-long" in sid or "|long|" in sid:
        return "long"
    return "short"


def ls_lookback_cap(lt, rt) -> int:
    """T-66 lookback cap: max(3 * H_width, 120)."""
    lt_i, rt_i = _idx(lt), _idx(rt)
    if lt_i is None or rt_i is None:
        return 120
    return max(3 * max(1, rt_i - lt_i), 120)


def p0_in_bounds(p0, L, lt=None, rt=None, n: int | None = None) -> bool:
    """True when 0 <= p0 < L and L - p0 <= max(3 * (rt - lt), 120)."""
    p0_i, L_i = _idx(p0), _idx(L)
    if p0_i is None or L_i is None:
        return False
    if p0_i < 0 or p0_i >= L_i:
        return False
    if n is not None and p0_i >= int(n):
        return False
    return (L_i - p0_i) <= ls_lookback_cap(lt, rt)


def neck_left_origin(df, s: dict) -> tuple[int | None, dict]:
    """Left-shoulder origin from the shared neck_left_intersection source (mirror long/short).

    Returns (p0, meta). p0 is None when the neck cannot be evaluated or the left
    extension never meets price within max(3H, 120); meta then carries
    neck_left_no_intersect / ls_origin_unavailable. Never falls back to the
    window's left edge or to the legacy up-wave start.
    """
    meta: dict = {"ls_origin_source": "neck_left_intersection"}
    if df is None or not isinstance(s, dict):
        meta["ls_origin_unavailable"] = True
        return None, meta
    L = _idx(s.get("L"))
    lt, rt = _idx(s.get("lt")), _idx(s.get("rt"))
    try:
        y1 = float(s.get("y1"))
        y2 = float(s.get("y2"))
    except (TypeError, ValueError):
        y1 = y2 = float("nan")
    n = len(df)
    if (L is None or lt is None or rt is None or not np.isfinite(y1) or not np.isfinite(y2)
            or lt == rt or not (0 <= L < n) or "high" not in df.columns or "low" not in df.columns):
        meta["ls_origin_unavailable"] = True
        return None, meta
    import symmetry_select_and_score100 as S100
    side = side_of_set(s)
    p0, m = S100.neck_left_intersection(
        df["high"].to_numpy(dtype=float), df["low"].to_numpy(dtype=float),
        L, lt, y1, rt, y2, side=side,
    )
    meta.update(m or {})
    meta["ls_origin_side"] = side
    if p0 is not None and not p0_in_bounds(p0, L, lt, rt, n):
        p0 = None
        meta["neck_left_no_intersect"] = True
    return (None if p0 is None else int(p0)), meta


def judgments(vl, vh, vr, vhd=None) -> dict:
    """Primary judgments. Missing legs yield None, never invented.

    Head-vs-LS divergence: VH <= VL.
    Right-shoulder decay: VR < VH (strict).
    Advance stepdown: VL > VH > VR (does not replace confirmation-count 量能递减).
    Head-decline vs RS advance: V_HD > V_R (strict). Not called 背离. Not a gate.
    """
    vl, vh, vr, vhd = _finite(vl), _finite(vh), _finite(vr), _finite(vhd)
    head_div = None if (vh is None or vl is None) else bool(vh <= vl)
    rs_decay = None if (vr is None or vh is None) else bool(vr < vh)
    step = None if (vl is None or vh is None or vr is None) else bool(vl > vh > vr)
    hd_gt_rs = None if (vhd is None or vr is None) else bool(vhd > vr)
    return {
        "head_vs_ls_div": head_div,
        "rs_decay": rs_decay,
        "advance_stepdown": step,
        "hd_gt_rs": hd_gt_rs,
        "vl": vl, "vh": vh, "vr": vr, "vhd": vhd,
        "vh_over_vl": None if (vh is None or vl is None or vl == 0) else vh / vl,
        "vr_over_vh": None if (vr is None or vh is None or vh == 0) else vr / vh,
        "vhd_over_vr": None if (vhd is None or vr is None or vr == 0) else vhd / vr,
    }


def _set_indices(df, s: dict, last_closed=None) -> dict:
    high = df["high"].to_numpy(dtype=float)
    low = df["low"].to_numpy(dtype=float)
    L, H, R = _idx(s.get("L")), _idx(s.get("H")), _idx(s.get("R"))
    lt, rt = _idx(s.get("lt")), _idx(s.get("rt"))
    # T-82: 左肩起点统一取颈线向左首次相交 K 线；传入的旧 p0（起涨低点 / 错位索引）不再盲信。
    # 颈线信息不足时不回退旧起涨低点 / 传入 p0，左肩起点留空。
    p0, meta = neck_left_origin(df, s)
    return {"p0": p0, "L": L, "H": H, "R": R, "lt": lt, "rt": rt, "last_closed": last_closed,
            "ls_origin_meta": meta}


def advance_volumes_for_set(df: pd.DataFrame, s: dict, last_closed=None) -> dict:
    """Compute VL/VH/VR and standalone V_HD for one LS/H/RS set.

    Decline segments are excluded from advance totals. V_HD is the head-decline
    interval [H, rt] and must not be merged into VH [lt, H] or VR [rt, R].
    """
    vol = df["volume"].to_numpy(dtype=float)
    ix = _set_indices(df, s, last_closed=last_closed)
    ls = interval_volume(vol, ix["p0"], ix["L"], last_closed=last_closed)
    hd_up = interval_volume(vol, ix["lt"], ix["H"], last_closed=last_closed)
    # Head-decline is its own interval; not added into any advance sum.
    hd_dn = interval_volume(vol, ix["H"], ix["rt"], last_closed=last_closed)
    rs = interval_volume(vol, ix["rt"], ix["R"], last_closed=last_closed)
    j = judgments(ls["volume"], hd_up["volume"], rs["volume"], hd_dn["volume"])
    wave = (s.get("wave_label") or "").strip() or "单套"
    return {
        "wave_label": wave,
        "preferred_ref": bool(s.get("preferred_ref")),
        "structure_id": s.get("structure_id"),
        "L": ix["L"], "H": ix["H"], "R": ix["R"],
        "p0": ix["p0"], "lt": ix["lt"], "rt": ix["rt"],
        "ls_origin_meta": ix.get("ls_origin_meta"),
        "ls_origin_no_intersect": bool((ix.get("ls_origin_meta") or {}).get("neck_left_no_intersect")),
        "ls": ls, "head": hd_up, "head_decline": hd_dn, "rs": rs,
        **j,
    }


def iter_structure_sets(row: dict) -> list[dict]:
    import scan_15m as SC
    try:
        return list(SC.hs_chart_structure_sets(row))
    except Exception:
        return [{
            "L": row.get("L"), "H": row.get("H"), "R": row.get("R"),
            "lt": row.get("lt"), "rt": row.get("rt"),
            "y1": row.get("y1"), "y2": row.get("y2"),
            "wave_label": row.get("wave_label") or "单套",
            "preferred_ref": True,
            "structure_id": row.get("structure_id"),
        }]


def advance_volumes_for_row(df: pd.DataFrame, row: dict, last_closed=None) -> list[dict]:
    if last_closed is None:
        last_closed = len(df) - 1
    return [advance_volumes_for_set(df, s, last_closed=last_closed) for s in iter_structure_sets(row)]


def _set_caption(adv: dict) -> str:
    wave = adv.get("wave_label") or "单套"
    tag = "优先参考套" if adv.get("preferred_ref") and wave != "单套" else (
        "其余套" if wave != "单套" else "单套"
    )
    if wave in ("单套",):
        return "单套"
    return f"{wave}（{tag}）"


def _leg_value(adv: dict, key: str, flag_key: str):
    if (adv.get(flag_key) or {}).get("missing"):
        return None
    return adv.get(key)


def format_hd_vs_rs_line(vhd, vr, flag) -> str:
    """Head-decline vs right-shoulder advance. Must not be called 背离."""
    if flag is True:
        mid = f"头下跌量大于右肩上涨量：是  {HD_GT_RS_NOTE}"
    elif flag is False:
        mid = f"头下跌量大于右肩上涨量：否  {HD_NOT_GT_NOTE}"
    else:
        mid = "头下跌量大于右肩上涨量：?"
    line = f"{mid}  （V_HD={fmt_vol(vhd)}  VR={fmt_vol(vr)}  V_HD/VR={fmt_ratio(vhd, vr)}）"
    if "背离" in line:
        raise RuntimeError("head-decline vs RS wording must not be called 背离")
    return line


def format_primary_set(adv: dict) -> str:
    cap = _set_caption(adv)
    vl = _leg_value(adv, "vl", "ls")
    vh = _leg_value(adv, "vh", "head")
    vr = _leg_value(adv, "vr", "rs")
    vhd = _leg_value(adv, "vhd", "head_decline")
    decay = adv.get("rs_decay")
    if decay is True:
        decay_line = f"右肩量能衰减：是  {DECAY_YES_NOTE}"
    elif decay is False:
        decay_line = f"右肩量能衰减：否  {DECAY_NO_NOTE}"
    else:
        decay_line = "右肩量能衰减：?"
    lines = [
        f"上涨段累计量（主口径·{cap}）：左肩 VL={fmt_vol(vl)}  头部 VH={fmt_vol(vh)}  右肩 VR={fmt_vol(vr)}",
        f"头下跌段累计量 V_HD={fmt_vol(vhd)}（头高到右颈谷，不并入上涨段）",
        f"头对左肩量能背离：{yn(adv.get('head_vs_ls_div'))}  （VL={fmt_vol(vl)}  VH={fmt_vol(vh)}  VH/VL={fmt_ratio(vh, vl)}）",
        f"{decay_line}  （VH={fmt_vol(vh)}  VR={fmt_vol(vr)}  VR/VH={fmt_ratio(vr, vh)}）",
        f"上涨段量能递减（左>头>右）：{yn(adv.get('advance_stepdown'))}",
        format_hd_vs_rs_line(vhd, vr, adv.get("hd_gt_rs")),
    ]
    text = "\n".join(lines)
    if FORBIDDEN_RS_HEAD_DIV_PHRASE in text:
        raise RuntimeError("forbidden phrase leaked into primary volume text")
    return text


def format_contrast_text(conf: dict) -> str:
    """Existing 3-bar pivot averages and their original judgments, clearly labeled."""
    conf = conf or {}
    P = conf.get("pivots") or {}
    d = conf.get("div") or {}
    vl = (P.get("LS") or {}).get("vol")
    vh = (P.get("H") or {}).get("vol")
    vr = (P.get("RS") or {}).get("vol")
    head_vs_ls = d.get("vol")
    if head_vs_ls is None and vl is not None and vh is not None:
        head_vs_ls = bool(vh < vl)  # existing contrast: strict <
    rs_decay = None
    if vr is not None and vh is not None:
        rs_decay = bool(vr < vh)  # same 3-bar comparison, section-5 wording
    step = conf.get("vol_stepdown")
    if rs_decay is True:
        decay_line = f"右肩量能衰减：{yn(rs_decay)}  {DECAY_YES_NOTE}"
    elif rs_decay is False:
        decay_line = f"右肩量能衰减：{yn(rs_decay)}  {DECAY_NO_NOTE}"
    else:
        decay_line = f"右肩量能衰减：{yn(rs_decay)}"
    import scan_15m as SC
    text = (
        f"{CONTRAST_LABEL}：左肩 {SC._fmt_confirm_vol(vl)}  头部 {SC._fmt_confirm_vol(vh)}  右肩 {SC._fmt_confirm_vol(vr)}\n"
        f"头对左肩量能背离（对照）：{SC._confirm_yn(head_vs_ls)}\n"
        f"{decay_line}（对照）\n"
        f"左肩量>头部量>右肩量（对照）：{SC._confirm_yn(step)}"
    )
    if FORBIDDEN_RS_HEAD_DIV_PHRASE in text:
        raise RuntimeError("forbidden phrase leaked into contrast volume text")
    return text


def format_observe_label(obs: dict | None) -> str:
    if not obs or obs.get("state") in (None, STATE_NA):
        return ""
    if obs.get("complete_failure") or obs.get("state") == STATE_COMPLETE_FAILURE:
        return LABEL_COMPLETE
    if obs.get("observe_ended") or obs.get("state") == STATE_ENDED:
        return LABEL_ENDED
    if obs.get("broke") or obs.get("state") in {STATE_STILL, STATE_STAND_BACK}:
        return LABEL_INTERNAL
    return ""


def volume_panel_text(conf: dict, df=None, row=None, last_closed=None) -> str:
    """Five-row volume comparison (spec 2026-12-01 23:27) plus one-line 3-bar contrast.

    Primary display is the five section-4 rows (including post-rebound down averages).
    The leftover peak-3-bar contrast shrinks to one line and must not take the main slot.
    Not a notify / entry gate.
    """
    import volume_score_annotate as VSA
    parts: list[str] = []
    if df is not None and row is not None:
        sets = VSA.volumes_for_row(df, row, last_closed=last_closed)
        pref = VSA.preferred_adv(sets)
        if pref:
            parts.append(VSA.format_five_rows_panel(pref, conf=conf))
        else:
            parts.append(VSA.contrast_one_line(conf))
        obs = evaluate_observe(df, row, last_closed=last_closed)
        lab = format_observe_label(obs)
        if lab:
            extra = obs.get("text") or ""
            parts.append(f"破位后观察状态：{lab}" + (f"  {extra}" if extra else ""))
    else:
        parts.append("头↑ : 左肩↑  " + MISSING + "\n头↑ : 右肩↑  " + MISSING
                     + "\n右肩↓ : 头↓  " + MISSING + "\n反扑↑ : 右肩↑  " + MISSING
                     + "\n反扑后↓均量  " + MISSING)
        parts.append(VSA.contrast_one_line(conf))
    text = "\n".join(parts)
    if FORBIDDEN_RS_HEAD_DIV_PHRASE in text:
        raise RuntimeError("forbidden phrase leaked into volume panel text")
    return text


def format_notify_volume_text(row: dict) -> str:
    chunks = []
    for adv in (row.get("volume_advance_sets") or []):
        chunks.append(format_primary_set(adv))
    if row.get("volume_advance_contrast_text"):
        chunks.append(row["volume_advance_contrast_text"])
    elif row.get("_pivot_conf"):
        chunks.append(format_contrast_text(row.get("_pivot_conf") or {}))
    rally = row.get("rally_vol_text")
    if rally:
        chunks.append(rally)
    observe = row.get("post_break_observe_text")
    if observe:
        chunks.append(observe)
    text = "\n".join(c for c in chunks if c)
    if FORBIDDEN_RS_HEAD_DIV_PHRASE in text:
        raise RuntimeError("forbidden phrase leaked into notify volume text")
    return text


# --------------- post-break internal observe (not pushed) ---------------

def _neck_at_bar(row, bar_i: int) -> float | None:
    from hs_backtest import neck_at
    try:
        lt, y1, rt, y2 = int(row["lt"]), float(row["y1"]), int(row["rt"]), float(row["y2"])
        return _finite(neck_at(lt, y1, rt, y2, int(bar_i)))
    except Exception:
        return None


def stand_back_line(row: dict, bar_i: int) -> float | None:
    """max(extended official slanted neckline at this closed bar, official entry).

    If there is no official entry yet, use only the extended slanted neckline.
    """
    neck = _neck_at_bar(row, bar_i)
    official = _finite(row.get("official_entry"))
    if neck is None and official is None:
        return None
    if official is None:
        return neck
    if neck is None:
        return official
    return max(neck, official)


def _peak_high(df, row, keys, idx_key) -> float | None:
    for key in keys:
        v = _finite(row.get(key))
        if v is not None:
            return v
    i = _idx(row.get(idx_key))
    if i is None or df is None:
        return None
    if 0 <= i < len(df):
        high = df["high"]
        return _finite(high.iloc[i] if hasattr(high, "iloc") else high[i])
    return None


def _rs_high(df, row) -> float | None:
    return _peak_high(df, row, ("rs_high",), "R")


def _head_high(df, row) -> float | None:
    return _peak_high(df, row, ("head_high", "H_high"), "H")


def _break_index(row) -> int | None:
    for key in ("break_i", "_ev_t"):
        i = _idx(row.get(key))
        if i is not None:
            return i
    return None


def _clear_pullback_after(high, low, close, peak_i: int, last: int) -> bool:
    """True when bars after the rally high have clearly pulled back."""
    if last <= peak_i:
        return False
    peak_high = _finite(high[peak_i])
    peak_low = _finite(low[peak_i])
    if peak_high is None:
        return False
    later_low = np.asarray(low[peak_i + 1 : last + 1], dtype=float)
    later_close = np.asarray(close[peak_i + 1 : last + 1], dtype=float)
    if later_low.size == 0:
        return False
    if peak_low is not None and np.nanmin(later_low) < peak_low:
        return True
    if np.nanmax(later_close) < peak_high and np.nanmin(later_close) < peak_high:
        return True
    return False


def rally_volume_annotation(df: pd.DataFrame, row: dict, break_i: int | None = None,
                            last_closed: int | None = None) -> dict:
    """Annotate rally volume after the first close-break. No threshold gate."""
    vol = df["volume"].to_numpy(dtype=float)
    high = df["high"].to_numpy(dtype=float)
    low = df["low"].to_numpy(dtype=float)
    close = df["close"].to_numpy(dtype=float)
    n = len(df)
    last = n - 1 if last_closed is None else int(last_closed)
    last = min(last, n - 1)
    brk = _idx(break_i) if break_i is not None else _break_index(row)
    out = {
        "rally_start": None,
        "rally_end": None,
        "rally_volume": None,
        "rally_bars": None,
        "rally_max_bar_volume": None,
        "break_bar_volume": None,
        "rally_cum_over_break": None,
        "rally_max_over_break": None,
        "rally_unfinished": False,
        "text": MISSING,
        "missing": True,
    }
    if brk is None or brk < 0 or brk >= n:
        out["text"] = f"反攻量能：{MISSING}"
        return out
    out["break_bar_volume"] = _finite(vol[brk])
    start = brk + 1
    if start > last:
        out.update(rally_start=start, rally_end=last, rally_unfinished=True, missing=True)
        out["text"] = f"反攻量能：{MISSING}（{RALLY_OPEN_NOTE}）"
        return out
    window_high = high[start : last + 1]
    if window_high.size == 0 or not np.isfinite(window_high).any():
        out["text"] = f"反攻量能：{MISSING}"
        return out
    peak_offset = int(np.nanargmax(window_high))
    peak_i = start + peak_offset
    unfinished = not _clear_pullback_after(high, low, close, peak_i, last)
    end = last if unfinished else peak_i
    seg = interval_volume(vol, start, end, last_closed=last)
    max_bar = None
    if not seg["missing"]:
        chunk = np.asarray(vol[start : end + 1], dtype=float)
        max_bar = float(np.nanmax(chunk)) if chunk.size else None
    brk_vol = out["break_bar_volume"]
    cum = None if seg["missing"] else seg["volume"]
    out.update(
        rally_start=start,
        rally_end=end,
        rally_volume=cum,
        rally_bars=None if seg["missing"] else seg["bar_count"],
        rally_max_bar_volume=max_bar,
        rally_cum_over_break=None if (cum is None or not brk_vol) else cum / brk_vol,
        rally_max_over_break=None if (max_bar is None or not brk_vol) else max_bar / brk_vol,
        rally_unfinished=unfinished,
        missing=bool(seg["missing"]),
    )
    bits = [
        f"反攻段累计量={fmt_vol(out['rally_volume'])}",
        f"根数={MISSING if out['rally_bars'] is None else out['rally_bars']}",
        f"最高单根量={fmt_vol(out['rally_max_bar_volume'])}",
        f"破位根量={fmt_vol(out['break_bar_volume'])}",
        f"累计量/破位根={fmt_ratio(out['rally_volume'], out['break_bar_volume'])}",
        f"最高单根量/破位根={fmt_ratio(out['rally_max_bar_volume'], out['break_bar_volume'])}",
    ]
    if unfinished:
        bits.append(RALLY_OPEN_NOTE)
    bits.append("反攻放量只作危险提醒，不是重新放行入场的理由")
    out["text"] = "反攻量能：" + "  ".join(bits)
    return out


def evaluate_observe(df: pd.DataFrame, row: dict, break_i: int | None = None,
                     last_closed: int | None = None) -> dict:
    """Pure bar-derived observe state for this structure (keyed by current L/H/R).

    Observe-end line is close > right-shoulder high (equality does not count).
    Complete failure is close > head high (equality does not count); it does not
    replace the observe-end line. After observe has ended, only the complete-failure
    record is kept; entry-observe is not resumed. A later reorganization with
    different shoulder endpoints is evaluated independently.
    """
    close = df["close"].to_numpy(dtype=float)
    n = len(df)
    last = n - 1 if last_closed is None else int(last_closed)
    last = min(last, n - 1)
    brk = _idx(break_i) if break_i is not None else _break_index(row)
    rs_high = _rs_high(df, row)
    head_high = _head_high(df, row)
    out = {
        "state": STATE_NA,
        "broke": False,
        "stood_back": False,
        "stood_back_i": None,
        "observe_ended": False,
        "observe_ended_i": None,
        "complete_failure": False,
        "complete_failure_i": None,
        "entry_observe_active": False,
        "rs_high": rs_high,
        "head_high": head_high,
        "break_i": brk,
        "blocks_notify": False,
        "label": "",
        "text": "",
    }
    if brk is None or brk < 0 or brk > last:
        return out
    out["broke"] = True
    # Stand-back / observe-end / complete-failure start from the bar after the
    # first close-break. The break bar itself closed below the neck.
    # After observe ends (close > RS), keep scanning for a later close > head.
    for i in range(brk + 1, last + 1):
        c = _finite(close[i])
        if c is None:
            continue
        if not out["observe_ended"] and rs_high is not None and c > rs_high:
            out["observe_ended"] = True
            out["observe_ended_i"] = i
        if not out["complete_failure"] and head_high is not None and c > head_high:
            out["complete_failure"] = True
            out["complete_failure_i"] = i
            if not out["observe_ended"]:
                # Valid HS: head high > RS high, so a close above the head has
                # already gone above the right shoulder.
                out["observe_ended"] = True
                out["observe_ended_i"] = i
        if not out["observe_ended"]:
            line = stand_back_line(row, i)
            if line is not None and c > line and not out["stood_back"]:
                out["stood_back"] = True
                out["stood_back_i"] = i
        # Once complete failure is recorded, nothing more to track for this structure.
        if out["complete_failure"]:
            break

    if out["complete_failure"]:
        out["state"] = STATE_COMPLETE_FAILURE
        out["blocks_notify"] = True
        out["entry_observe_active"] = False
        out["label"] = LABEL_COMPLETE
        out["text"] = (
            "破位后观察：观察结束；完全失败（收盘已高于头部高）；"
            "不发失败通知，不发新的入场通知，不恢复入场观察。"
        )
    elif out["observe_ended"]:
        out["state"] = STATE_ENDED
        out["blocks_notify"] = True
        out["entry_observe_active"] = False
        out["label"] = LABEL_ENDED
        out["text"] = (
            "破位后观察：该结构观察结束（收盘已高于右肩高）；"
            "不发失败通知，不发新的入场通知；仍记录随后是否收盘站上头部（只作结案标注，不恢复观察）。"
        )
    elif out["stood_back"]:
        out["state"] = STATE_STAND_BACK
        out["blocks_notify"] = True
        out["entry_observe_active"] = True
        out["label"] = LABEL_INTERNAL
        out["text"] = (
            "破位后观察：收盘站回颈线，不当入场，内部观察；"
            "不发入场通知，不把观望当机会推送。"
        )
    else:
        out["state"] = STATE_STILL
        out["blocks_notify"] = False
        out["entry_observe_active"] = True
        out["label"] = LABEL_INTERNAL
        out["text"] = "破位后观察：已破颈，尚未收盘站回，亦未收盘高于右肩高。"
    return out


def observe_blocks_notify(row: dict | None) -> bool:
    """Whether post-break observe should suppress a new entry/failure notification.

    This is not a volume veto and must not be wired into volume_vetoes_notify.
    Complete-failure is also not a notify veto hook: it only suppresses new
    entry/failure notices for this same structure. Already-vetoed reviews stay
    vetoed: callers still apply may_enter_neck_break_notify_review first and
    must not resurrect a dropped row.
    """
    if not row:
        return False
    if row.get("observe_blocks_notify"):
        return True
    st = row.get("post_break_observe_state")
    if st in {STATE_STAND_BACK, STATE_ENDED, STATE_COMPLETE_FAILURE}:
        return True
    if row.get("post_break_observe_ended") or row.get("post_break_complete_failure"):
        return True
    return False


def already_vetoed_kept(row: dict, may_enter) -> bool:
    """If review already vetoed, keep the veto (do not resend)."""
    try:
        allowed = bool(may_enter(row))
    except Exception:
        allowed = False
    return not allowed


def attach_to_row(row: dict, df: pd.DataFrame | None, last_closed=None) -> dict:
    """Fill annotation fields and append readable text to note. Does not change gates."""
    if row is None:
        return row
    last = last_closed
    if last is None and df is not None:
        last = len(df) - 1
    sets: list[dict] = []
    contrast = None
    if df is not None:
        import volume_score_annotate as VSA
        sets = VSA.volumes_for_row(df, row, last_closed=last)
        try:
            import scan_15m as SC
            L, H, R = int(row["L"]), int(row["H"]), int(row["R"])
            conf = SC.pivot_confirmation(df, L, H, R)
            row["_pivot_conf"] = conf
            contrast = format_contrast_text(conf)
        except Exception:
            contrast = None
        obs = evaluate_observe(df, row, last_closed=last)
        rally = rally_volume_annotation(df, row, last_closed=last)
    else:
        obs = {
            "state": STATE_NA, "broke": False, "stood_back": False,
            "observe_ended": False, "complete_failure": False,
            "blocks_notify": False, "label": "", "text": "",
            "entry_observe_active": False,
        }
        rally = {"text": "", "missing": True}
    row["volume_advance_sets"] = sets
    row["volume_advance_contrast_text"] = contrast
    pref = next((s for s in sets if s.get("preferred_ref")), sets[0] if sets else None)
    if pref:
        row["volume_advance_vl"] = _leg_value(pref, "vl", "ls")
        row["volume_advance_vh"] = _leg_value(pref, "vh", "head")
        row["volume_advance_vr"] = _leg_value(pref, "vr", "rs")
        row["volume_advance_vhd"] = _leg_value(pref, "vhd", "head_decline")
        row["volume_advance_p0"] = pref.get("p0")
        row["head_vs_ls_volume_div_advance"] = pref.get("head_vs_ls_div")
        row["rs_volume_decay_advance"] = pref.get("rs_decay")
        row["advance_volume_stepdown"] = pref.get("advance_stepdown")
        row["head_decline_gt_rs_advance"] = pref.get("hd_gt_rs")
        # Five-row extension (annotation only; not a notify / entry gate).
        try:
            import volume_score_annotate as VSA
            pref = VSA.attach_segments_to_adv(df, row, pref, last_closed=last) if df is not None else pref
            row["volume_score_adv"] = pref
            row["volume_vrd"] = pref.get("vrd")
            row["volume_vreb"] = pref.get("vreb")
            row["volume_vreb_dn"] = pref.get("vreb_dn")
            row["volume_vreb_mean"] = pref.get("vreb_mean")
            row["volume_vreb_dn_mean"] = pref.get("vreb_dn_mean")
            row["volume_vrd_mean"] = pref.get("vrd_mean")
            row["volume_five_rows_text"] = (pref.get("comparisons") or {}).get("text")
            row["volume_reb_dn_verdict"] = ((pref.get("comparisons") or {}).get("row5") or {}).get("verdict")
            row["time_span"] = pref.get("time_span")
        except Exception:
            pass
    row["post_break_observe_state"] = obs.get("state")
    row["post_break_stood_back"] = bool(obs.get("stood_back"))
    row["post_break_observe_ended"] = bool(obs.get("observe_ended"))
    row["post_break_complete_failure"] = bool(obs.get("complete_failure"))
    row["post_break_observe_label"] = obs.get("label") or format_observe_label(obs)
    row["post_break_observe_text"] = obs.get("text") or ""
    row["entry_observe_active"] = bool(obs.get("entry_observe_active"))
    row["observe_blocks_notify"] = bool(obs.get("blocks_notify"))
    for k in (
        "rally_volume", "rally_bars", "rally_max_bar_volume", "break_bar_volume",
        "rally_cum_over_break", "rally_max_over_break", "rally_unfinished",
        "rally_start", "rally_end",
    ):
        if k in rally:
            row[k] = rally[k]
    row["rally_vol_text"] = rally.get("text") or ""
    row["volume_advance_text"] = format_notify_volume_text(row)
    vat = row["volume_advance_text"]
    if vat:
        existing = row.get("note") or ""
        if vat not in existing:
            row["note"] = (existing + ("\n" if existing else "") + vat).strip()
        nb = row.get("notify_body") or ""
        if vat not in nb:
            row["notify_body"] = (row.get("note") or vat)
    if FORBIDDEN_RS_HEAD_DIV_PHRASE in (row.get("note") or ""):
        raise RuntimeError("forbidden phrase leaked into row note")
    return row


def contains_forbidden_phrase(text: str | None) -> bool:
    return FORBIDDEN_RS_HEAD_DIV_PHRASE in (text or "")


def hd_line_calls_divergence(text: str | None) -> bool:
    """True if a head-decline vs RS sentence incorrectly uses 背离."""
    if not text:
        return False
    for raw in str(text).splitlines():
        if "头下跌量" in raw and "背离" in raw:
            return True
    return False
