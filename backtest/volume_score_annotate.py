"""量能加减分标注与五行对照（只标注，不成门）。

规格：/workspace/trading/coordination/20261201_volume_score_annotate_spec.md
权威：2026-12-01 23:27 CST 起按三栋 t365u 修订全文。

本模块沿用 2026-12-01 已切产上涨段主口径，补右肩下跌最后一腿 V_RD、
完整第一波反扑 V_reb、反扑后下降 V_reb_dn，以及每根均量五行对照。
不改认肩、盈亏比、夹角门、LAM、止损、未回踩不追空、峰位 3 根均量口径。
任何新字段都不得接到 volume_vetoes_notify 或其它破颈通知否决函数。
"""
from __future__ import annotations

import numpy as np
import pandas as pd

import volume_advance_observe as VAO

MISSING = VAO.MISSING  # 未核到
UNFINISHED_FIRST = "第一波未结束"
UNFINISHED_REBOUND = "反扑未结束/无"
UNFINISHED_DOWN = "下降未结束"
UNFINISHED_OR_MISSING = "未核到/未结束"
EXCEEDED_RS = "已越过右肩"
THREAT_STOP_OR_RS = "已危及止损或右肩"
CONTRAST_ONE_LINE = "对照，峰位 3 根"
FORBIDDEN_RS_HEAD_DIV_PHRASE = VAO.FORBIDDEN_RS_HEAD_DIV_PHRASE

# Section 4 wording (must match the spec).
BONUS_HEAD_LT_LS = "加分（头部上涨量小于左肩上涨）"
PENALTY_HEAD_GE_LS = "减分（头部上涨量大于左肩上涨）"
PENALTY_RS_NOT_BELOW_HEAD = "减分（右肩上涨量未低于头部上涨量）"
BONUS_RD_GT_HD = "加分（右肩下跌量更大）"
NO_BONUS_RD = "未加分（右肩下跌量没有更大）"
PENALTY_REB_GE_RS = "减分（完整第一波量大于右肩上涨）"
BONUS_DN_MORE = "加分（反扑后下降更有量）"
WARN_CONTINUE_REB = "警惕延续反扑上涨"

# Unverified annotation, never a gate.
UNVERIFIED_NOTE = "未验证"


def _finite(x):
    return VAO._finite(x)


def _idx(x):
    return VAO._idx(x)


def fmt_wan(v) -> str:
    """Display in 万, same scale as existing charts / the ENA illustration."""
    x = _finite(v)
    if x is None:
        return MISSING
    wan = x / 1e4
    txt = f"{wan:.1f}"
    if txt.endswith(".0"):
        # keep one decimal when the illustration style uses it (227.3 / 623.9);
        # integers still show one decimal only if needed. Prefer 1 decimal always
        # so 117.6 / 24.2 / 49.8 stay comparable.
        pass
    return f"{txt}万"


def fmt_wan_per_bar(v) -> str:
    x = _finite(v)
    if x is None:
        return MISSING
    return f"{x / 1e4:.1f}万/根"


def fmt_multiple(numer, denom) -> str:
    a, b = _finite(numer), _finite(denom)
    if a is None or b is None or b == 0:
        return MISSING
    r = a / b
    # 2.7:1, 5.3:1, 3.1:1, 1.15:1
    txt = f"{r:.2f}"
    if txt.endswith("0"):
        txt = f"{r:.1f}"
    return f"{txt}:1"


def neck_at_bar(row, bar_i: int):
    return VAO._neck_at_bar(row, bar_i)


def _is_ihs_long(row: dict) -> bool:
    """Display-only side check. Same markers as chart_payload_spec.side_of."""
    if not isinstance(row, dict):
        return False
    sid = str(row.get("signal_id") or "")
    side = str(row.get("side") or "").strip().lower()
    pattern = str(row.get("pattern") or "").strip().lower()
    return side == "long" or pattern in {"ihs", "ihs_long"} or "ihs-long" in sid or "|long|" in sid


def _first_close_above_neck_ihs(df: pd.DataFrame, row: dict, last_closed=None) -> int | None:
    """Inverse H&S long: first closed bar after the right-shoulder low whose close is above the neck.

    Mirror of the short rule (first close below the neck). Search starts after R so the
    right-neck bar, whose close is still under the neck, cannot be treated as the break.
    """
    known = VAO._break_index(row)
    last = len(df) - 1 if last_closed is None else int(last_closed)
    last = min(last, len(df) - 1)
    close = df["close"].to_numpy(dtype=float)
    rs_i = _idx(row.get("R"))
    rt = _idx(row.get("rt"))
    if rs_i is not None:
        start = rs_i + 1
    elif rt is not None:
        start = rt + 1
    else:
        start = 0
    start = max(0, start)
    if known is not None and start <= known <= last:
        nk = neck_at_bar(row, known)
        c = _finite(close[known])
        if nk is not None and c is not None and c > nk:
            return known
    for i in range(start, last + 1):
        nk = neck_at_bar(row, i)
        c = _finite(close[i])
        if nk is None or c is None:
            continue
        if c > nk:
            return i
    return None


def _mirror_price_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Negate prices and swap high/low so the short-side segment chain reads the long mirror."""
    m = df.copy()
    high = df["high"].to_numpy(dtype=float)
    low = df["low"].to_numpy(dtype=float)
    m["high"] = -low
    m["low"] = -high
    if "close" in df.columns:
        m["close"] = -df["close"].to_numpy(dtype=float)
    if "open" in df.columns:
        m["open"] = -df["open"].to_numpy(dtype=float)
    return m


def _mirror_price_row(row: dict) -> dict:
    m = dict(row)
    for k in ("y1", "y2", "stop", "official_stop", "rs_high", "head_high", "H_high", "ls_high"):
        v = _finite(m.get(k))
        if v is not None:
            m[k] = -v
    return m


def first_close_break_index(df: pd.DataFrame, row: dict, last_closed=None) -> int | None:
    """First closed bar whose close is below the then-extended official slanted neck.

    Inverse head-and-shoulders long uses the mirror: first close above the neck after R.
    Short-side behavior is unchanged.
    """
    if _is_ihs_long(row):
        return _first_close_above_neck_ihs(df, row, last_closed=last_closed)
    known = VAO._break_index(row)
    last = len(df) - 1 if last_closed is None else int(last_closed)
    last = min(last, len(df) - 1)
    close = df["close"].to_numpy(dtype=float)
    # Prefer a stored official break index if it is a real close-break and closed.
    if known is not None and 0 <= known <= last:
        nk = neck_at_bar(row, known)
        c = _finite(close[known])
        if nk is not None and c is not None and c < nk:
            return known
    rt = _idx(row.get("rt"))
    start = 0 if rt is None else max(0, rt)
    for i in range(start, last + 1):
        nk = neck_at_bar(row, i)
        c = _finite(close[i])
        if nk is None or c is None:
            continue
        if c < nk:
            return i
    return None


def official_time_span(row: dict, p0, break_i) -> dict:
    """Official v6 spans: left=lt-p0, head=rt-lt, right=first close-break - rt."""
    lt, rt = _idx(row.get("lt")), _idx(row.get("rt"))
    p0_i, brk = _idx(p0), _idx(break_i)
    left = None if (lt is None or p0_i is None) else int(lt - p0_i)
    head = None if (lt is None or rt is None) else int(rt - lt)
    right = None if (rt is None or brk is None) else int(brk - rt)
    note = "越对称越好"
    if None not in (left, head, right) and min(left, head, right) >= 0:
        if head > left and head > right:
            note = "越对称越好；此例头偏长"
        elif left > head and left > right:
            note = "越对称越好；此例左偏长"
        elif right > head and right > left:
            note = "越对称越好；此例右偏长"
        else:
            note = "越对称越好；此例较对称"
    ratio = MISSING
    if None not in (left, head, right):
        ratio = f"{left}:{head}:{right}"
    label = MISSING
    if None not in (left, head, right):
        label = f"左 {left}根 / 头 {head}根 / 右 {right}根"
    # T-82: 未破颈时右端标「未破颈」，不用窗口最后一根顶替右肩终点。
    unbroken = brk is None
    if unbroken and left is not None and head is not None:
        ratio = f"{left}:{head}:未破颈"
        label = f"左 {left}根 / 头 {head}根 / 右 未破颈"
    no_intersect = p0_i is None
    if no_intersect:
        left_txt = VAO.LS_ORIGIN_NO_INTERSECT_NOTE
        if head is not None:
            right_txt = "未破颈" if unbroken else (str(right) if right is not None else "—")
            ratio = f"—:{head}:{right_txt}"
            label = f"左 {left_txt} / 头 {head}根 / 右 {right_txt if right_txt == '未破颈' else right_txt + '根'}"
    return {
        "right_unbroken": unbroken,
        "ls_origin_no_intersect": no_intersect,
        "span_left": left,
        "span_head": head,
        "span_right": right,
        "ratio": ratio,
        "label": label,
        "note": note,
        "p0": p0_i,
        "lt": lt,
        "rt": rt,
        "break_i": brk,
    }


def last_pre_break_rebound_high(high, low, rs_i: int, break_i: int) -> int | None:
    """Last pre-break rebound high between RS high and the first break bar.

    A rebound high: that bar's high is greater than the high of at least one
    bar on each side, and a lower closed low already appeared before it.
    Immediate neighbors are used for the local-high test.
    """
    if rs_i is None or break_i is None or break_i <= rs_i:
        return None
    n = len(high)
    last = None
    # Strictly between RS high and the break bar.
    for i in range(rs_i + 1, break_i):
        if i <= 0 or i >= n - 1:
            continue
        hi = _finite(high[i])
        prev = _finite(high[i - 1])
        nxt = _finite(high[i + 1])
        if hi is None or prev is None or nxt is None:
            continue
        if not (hi > prev and hi > nxt):
            continue
        lo_i = _finite(low[i])
        earlier = [ _finite(low[j]) for j in range(rs_i, i) ]
        earlier = [x for x in earlier if x is not None]
        if lo_i is None or not earlier:
            continue
        if min(earlier) < lo_i:
            last = i
    return last


def v_rd_interval(high, low, rs_i, break_i) -> dict:
    """Right-shoulder down last leg only. Inclusive endpoints. 未核到 if not broken."""
    out = {
        "start": None,
        "end": None,
        "rebound_high": None,
        "missing": True,
        "missing_reason": None,
    }
    if break_i is None:
        out["missing_reason"] = "not_broken"
        return out
    if rs_i is None:
        out["missing_reason"] = "missing_rs"
        return out
    rh = last_pre_break_rebound_high(high, low, rs_i, break_i)
    start = rh if rh is not None else rs_i
    if start > break_i:
        out["missing_reason"] = "start_after_end"
        return out
    out.update(start=int(start), end=int(break_i), rebound_high=rh, missing=False)
    return out


def _first_exceed_neck(df, row, start_i: int, last: int, *, use_high=True) -> int | None:
    high = df["high"].to_numpy(dtype=float)
    close = df["close"].to_numpy(dtype=float)
    for i in range(start_i, last + 1):
        nk = neck_at_bar(row, i)
        if nk is None:
            continue
        px = _finite(high[i] if use_high else close[i])
        if px is not None and px > nk:
            return i
    return None


def post_break_pullback_low(df: pd.DataFrame, row: dict, break_i: int, last: int) -> int | None:
    """Pullback-low bar after the neck break and before price exceeds the extended neck.

    The post-break down move is not counted in rebound-up volume.
    """
    if break_i is None or break_i >= last:
        return None
    low = df["low"].to_numpy(dtype=float)
    exceed = _first_exceed_neck(df, row, break_i + 1, last, use_high=True)
    # Search lows after the break, before (and not requiring) the first exceed.
    end = last if exceed is None else max(break_i + 1, exceed - 1)
    if end <= break_i:
        return None
    window = np.asarray(low[break_i + 1 : end + 1], dtype=float)
    if window.size == 0 or not np.isfinite(window).any():
        return None
    return int(break_i + 1 + int(np.nanargmin(window)))


def _top_confirmed_by_clear_pullback(high, low, peak_i: int, last: int) -> bool:
    """Confirm a first-wave top only after a subsequent clear pullback.

    A later closed bar whose high is strictly below the peak bar's low has
    fully left the peak bar's range. Shallow internal dips that still overlap
    the peak bar (ENA 00:15–00:45) must not cut an unfinished first wave.
    """
    if last <= peak_i:
        return False
    peak_low = _finite(low[peak_i])
    if peak_low is None:
        return False
    later_high = np.asarray(high[peak_i + 1 : last + 1], dtype=float)
    if later_high.size == 0:
        return False
    finite = later_high[np.isfinite(later_high)]
    if finite.size == 0:
        return False
    return bool(np.nanmin(finite) < peak_low)


def _low_confirmed_by_bounce(high, low, close, trough_i: int, last: int) -> bool:
    """Confirm a pullback low only after a subsequent bounce.

    A later close strictly above the trough bar's high has left the trough bar
    and counts as a bounce. A slightly higher high with a close still inside
    the trough bar (an internal dip, e.g. ENA 02:30–02:45) must not end the
    decline early. A later lower low invalidates this trough.
    """
    if last <= trough_i:
        return False
    t_high = _finite(high[trough_i])
    t_low = _finite(low[trough_i])
    if t_low is None or t_high is None:
        return False
    for i in range(trough_i + 1, last + 1):
        lo = _finite(low[i])
        cl = _finite(close[i])
        if lo is not None and lo < t_low:
            return False
        if cl is not None and cl > t_high and (lo is None or lo >= t_low):
            return True
    return False



def _first_wave_peak_and_confirmed_trough(high, low, close, start: int, last: int):
    """Walk the first up-move only. A later second wave (even a higher stop-tag) is excluded.

    Returns (peak_i, trough_i). trough_i is set only when a bounce has confirmed the
    pullback low after that peak. If the first wave is still rising or the dip has
    not been bounce-confirmed, trough_i is None and peak_i is the running max.
    """
    if start is None or start > last:
        return None, None
    running_peak = start
    j = start + 1
    while j <= last:
        hj = _finite(high[j])
        hp = _finite(high[running_peak])
        if hj is not None and hp is not None and hj > hp:
            running_peak = j
            j += 1
            continue
        # Decline from the current first-wave peak; do not look past a new high.
        k = j
        trough = j
        while k <= last:
            hk = _finite(high[k])
            if hk is not None and hp is not None and hk > hp:
                break
            lk = _finite(low[k])
            lt0 = _finite(low[trough])
            if lk is not None and (lt0 is None or lk < lt0):
                trough = k
            if _low_confirmed_by_bounce(high, low, close, trough, k):
                return running_peak, trough
            k += 1
        # New high invalidated the dip as an end-of-wave; continue from k.
        j = k if k > j else j + 1
    return running_peak, None


def complete_first_rebound(df: pd.DataFrame, row: dict, break_i, last_closed=None) -> dict:
    """Complete first rebound wave (not a break-bar multiple, not a short post-break slice)."""
    n = len(df)
    last = n - 1 if last_closed is None else int(last_closed)
    last = min(last, n - 1)
    high = df["high"].to_numpy(dtype=float)
    low = df["low"].to_numpy(dtype=float)
    close = df["close"].to_numpy(dtype=float)
    vol = df["volume"].to_numpy(dtype=float)
    brk = _idx(break_i)
    out = {
        "start": None,
        "end": None,
        "volume": None,
        "bar_count": None,
        "mean": None,
        "missing": True,
        "unfinished": True,
        "status": UNFINISHED_REBOUND,
        "exceeded_rs": False,
        "seg": None,
    }
    if brk is None or brk < 0 or brk >= n:
        return out
    start = post_break_pullback_low(df, row, brk, last)
    if start is None:
        return out
    # Need an up move off that low. If last == start and no later bars, unfinished.
    if start > last:
        return out
    exceed = _first_exceed_neck(df, row, start, last, use_high=True)
    peak_i, trough_i = _first_wave_peak_and_confirmed_trough(high, low, close, start, last)
    if peak_i is None:
        out["status"] = UNFINISHED_FIRST
        out["start"] = start
        return out
    confirmed = trough_i is not None or _top_confirmed_by_clear_pullback(high, low, peak_i, last)
    out["start"] = int(start)
    out["end"] = int(peak_i)
    out["confirmed_trough"] = int(trough_i) if trough_i is not None else None
    if not confirmed:
        out["status"] = UNFINISHED_FIRST
        out["unfinished"] = True
        return out
    seg = VAO.interval_volume(vol, start, peak_i, last_closed=last)
    rs_high = VAO._rs_high(df, row)
    peak_high = _finite(high[peak_i])
    exceeded = bool(rs_high is not None and peak_high is not None and peak_high > rs_high)
    out.update(
        volume=seg.get("volume"),
        bar_count=seg.get("bar_count"),
        mean=seg.get("mean"),
        missing=bool(seg.get("missing")),
        unfinished=False,
        status="confirmed",
        exceeded_rs=exceeded,
        seg=seg,
    )
    return out


def post_rebound_down(df: pd.DataFrame, row: dict, reb: dict, last_closed=None) -> dict:
    """Down segment after a confirmed first-wave top; end only after a bounce confirms the low."""
    n = len(df)
    last = n - 1 if last_closed is None else int(last_closed)
    last = min(last, n - 1)
    high = df["high"].to_numpy(dtype=float)
    low = df["low"].to_numpy(dtype=float)
    close = df["close"].to_numpy(dtype=float)
    vol = df["volume"].to_numpy(dtype=float)
    out = {
        "start": None,
        "end": None,
        "volume": None,
        "bar_count": None,
        "mean": None,
        "missing": True,
        "unfinished": True,
        "status": "未核到",
        "threat_stop_or_rs": False,
        "seg": None,
    }
    if not reb or reb.get("unfinished") or reb.get("status") in {UNFINISHED_FIRST, UNFINISHED_REBOUND}:
        if not reb or reb.get("status") == UNFINISHED_REBOUND or reb.get("start") is None:
            out["status"] = "未核到"
        else:
            out["status"] = "未核到"
        return out
    if reb.get("status") != "confirmed" or reb.get("end") is None:
        out["status"] = "未核到"
        return out
    start = int(reb["end"])
    out["start"] = start
    if start >= last:
        out["status"] = UNFINISHED_DOWN
        return out
    trough_pref = reb.get("confirmed_trough")
    after = np.asarray(low[start + 1: last + 1], dtype=float)
    if after.size == 0 or not np.isfinite(after).any():
        out["status"] = UNFINISHED_DOWN
        return out
    trough_i = start + 1 + int(np.nanargmin(after))
    if trough_pref is not None and start < int(trough_pref) <= last:
        trough_i = int(trough_pref)
    if not _low_confirmed_by_bounce(high, low, close, trough_i, last):
        out["end"] = int(trough_i)
        out["status"] = UNFINISHED_DOWN
        return out
    seg = VAO.interval_volume(vol, start, trough_i, last_closed=last)
    # Threat check: a close recrosses RS or tags the official stop during the decline.
    rs_high = VAO._rs_high(df, row)
    stop = _finite(row.get("stop"))
    threat = False
    for i in range(start, trough_i + 1):
        cl = _finite(close[i])
        hi = _finite(high[i])
        if cl is not None and rs_high is not None and cl > rs_high:
            threat = True
        if stop is not None:
            if (cl is not None and cl >= stop) or (hi is not None and hi >= stop):
                threat = True
    out.update(
        end=int(trough_i),
        volume=seg.get("volume"),
        bar_count=seg.get("bar_count"),
        mean=seg.get("mean"),
        missing=bool(seg.get("missing")),
        unfinished=False,
        status="confirmed",
        threat_stop_or_rs=threat,
        seg=seg,
    )
    return out


def attach_segments_to_adv(df: pd.DataFrame, row: dict, adv: dict, last_closed=None) -> dict:
    """Add V_RD / V_reb / V_reb_dn and time span onto one already-computed advance set."""
    vol = df["volume"].to_numpy(dtype=float)
    high = df["high"].to_numpy(dtype=float)
    low = df["low"].to_numpy(dtype=float)
    last = len(df) - 1 if last_closed is None else int(last_closed)
    # Merge set indices into a neck/break context row so neck_at works.
    ctx = dict(row)
    for k in ("L", "H", "R", "lt", "rt", "y1", "y2", "ls_high", "head_high", "H_high", "rs_high"):
        if adv.get(k) is not None:
            ctx[k] = adv[k]
    brk = first_close_break_index(df, ctx, last_closed=last)
    rs_i = _idx(adv.get("R") if adv.get("R") is not None else ctx.get("R"))
    seg_df, seg_ctx = df, ctx
    seg_high, seg_low = high, low
    if _is_ihs_long(ctx):
        # Price-negated view: last pre-break pullback low, post-break pullback high,
        # and the down-then-up first wave become the short-side rebound geometry.
        seg_df = _mirror_price_frame(df)
        seg_ctx = _mirror_price_row(ctx)
        seg_high = seg_df["high"].to_numpy(dtype=float)
        seg_low = seg_df["low"].to_numpy(dtype=float)
    vrd_ix = v_rd_interval(seg_high, seg_low, rs_i, brk)
    if vrd_ix.get("missing"):
        vrd = dict(VAO.interval_volume(vol, 1, 0, last_closed=last))  # start>end -> 未核到
        vrd["missing"] = True
        vrd["missing_reason"] = vrd_ix.get("missing_reason") or "not_broken"
        vrd["start"] = vrd_ix.get("start")
        vrd["end"] = vrd_ix.get("end")
        vrd["rebound_high"] = vrd_ix.get("rebound_high")
    else:
        vrd = VAO.interval_volume(vol, vrd_ix["start"], vrd_ix["end"], last_closed=last)
        vrd["rebound_high"] = vrd_ix.get("rebound_high")
    reb = complete_first_rebound(seg_df, seg_ctx, brk, last_closed=last)
    if _is_ihs_long(ctx) and brk is None:
        # Not yet closed above the neck: keep the honest unfinished label.
        reb = dict(reb)
        reb["status"] = UNFINISHED_FIRST
        reb["unfinished"] = True
    dn = post_rebound_down(seg_df, seg_ctx, reb, last_closed=last)
    p0 = adv.get("p0")
    span = official_time_span(ctx, p0, brk)
    # Per-bar averages (section 3). Missing/unfinished must not invent an average.
    def _mean(seg, ok=True):
        if not ok or not seg or seg.get("missing") or seg.get("mean") is None:
            return None
        return _finite(seg.get("mean"))

    bar_v_reb = _mean(reb, reb.get("status") == "confirmed" and not reb.get("unfinished"))
    bar_v_dn = _mean(dn, dn.get("status") == "confirmed" and not dn.get("unfinished"))
    bar_v_rd = _mean(vrd, not vrd.get("missing"))
    adv = dict(adv)
    adv.update(
        break_i=brk,
        rs_down=vrd,
        vrd=None if vrd.get("missing") else vrd.get("volume"),
        vrd_bars=None if vrd.get("missing") else vrd.get("bar_count"),
        vrd_mean=bar_v_rd,
        rebound=reb,
        vreb=None if reb.get("unfinished") or reb.get("missing") else reb.get("volume"),
        vreb_bars=None if reb.get("unfinished") or reb.get("missing") else reb.get("bar_count"),
        vreb_mean=bar_v_reb,
        reb_status=reb.get("status"),
        exceeded_rs=bool(reb.get("exceeded_rs")),
        reb_down=dn,
        vreb_dn=None if dn.get("unfinished") or dn.get("missing") else dn.get("volume"),
        vreb_dn_bars=None if dn.get("unfinished") or dn.get("missing") else dn.get("bar_count"),
        vreb_dn_mean=bar_v_dn,
        reb_dn_status=dn.get("status"),
        threat_stop_or_rs=bool(dn.get("threat_stop_or_rs")),
        time_span=span,
    )
    adv["comparisons"] = five_comparisons(adv)
    return adv


def five_comparisons(adv: dict) -> dict:
    """Section 4 wording. No invented hard multiple threshold. Strictly greater."""
    vl = _finite(adv.get("vl")) if not (adv.get("ls") or {}).get("missing") else None
    vh = _finite(adv.get("vh")) if not (adv.get("head") or {}).get("missing") else None
    vr = _finite(adv.get("vr")) if not (adv.get("rs") or {}).get("missing") else None
    vhd = _finite(adv.get("vhd")) if not (adv.get("head_decline") or {}).get("missing") else None
    vrd = _finite(adv.get("vrd"))
    # Rebound completed volume only when confirmed.
    reb_status = adv.get("reb_status")
    dn_status = adv.get("reb_dn_status")
    vreb = _finite(adv.get("vreb")) if reb_status == "confirmed" else None
    vreb_dn = _finite(adv.get("vreb_dn")) if dn_status == "confirmed" else None
    bar_reb = _finite(adv.get("vreb_mean")) if reb_status == "confirmed" else None
    bar_dn = _finite(adv.get("vreb_dn_mean")) if dn_status == "confirmed" else None
    bar_rd = _finite(adv.get("vrd_mean"))

    # Row 1: Head↑ : LS↑
    if vh is None or vl is None:
        row1_verdict = MISSING
        row1_bonus = None
    elif vh < vl:
        row1_verdict = BONUS_HEAD_LT_LS
        row1_bonus = True
    else:
        row1_verdict = PENALTY_HEAD_GE_LS
        row1_bonus = False
    row1 = {
        "name": "头↑ : 左肩↑",
        "ratio": fmt_multiple(vh, vl),
        "left": fmt_wan(vh),
        "right": fmt_wan(vl),
        "verdict": row1_verdict,
        "bonus": row1_bonus,
        "text": f"头↑ : 左肩↑  {fmt_wan(vh)} : {fmt_wan(vl)}  =  {fmt_multiple(vh, vl)}  {row1_verdict}",
    }

    # Row 2: Head↑ : RS↑  — always keep the multiple visible.
    if vh is None or vr is None:
        row2_verdict = MISSING
        row2_decay = None
    elif vr >= vh:
        row2_verdict = PENALTY_RS_NOT_BELOW_HEAD
        row2_decay = False
    else:
        row2_verdict = f"倍数 {fmt_multiple(vh, vr)}"
        row2_decay = True
    decay_bit = ""
    if row2_decay is True:
        decay_bit = "  衰减：是"
    elif row2_decay is False:
        decay_bit = "  衰减：否"
    row2 = {
        "name": "头↑ : 右肩↑",
        "ratio": fmt_multiple(vh, vr),
        "left": fmt_wan(vh),
        "right": fmt_wan(vr),
        "verdict": row2_verdict,
        "decay": row2_decay,
        "text": (
            f"头↑ : 右肩↑  {fmt_wan(vh)} : {fmt_wan(vr)}  =  {fmt_multiple(vh, vr)}"
            f"{decay_bit}"
            + (f"  {PENALTY_RS_NOT_BELOW_HEAD}" if row2_decay is False else "")
        ),
    }

    # Row 3: RS↓ : head↓  (totals of last-leg V_RD vs V_HD)
    if vrd is None or vhd is None:
        row3_verdict = MISSING if vrd is None else NO_BONUS_RD
        row3_bonus = None if vrd is None or vhd is None else False
        if vrd is None:
            row3_verdict = MISSING
            row3_bonus = None
    elif vrd > vhd:
        row3_verdict = BONUS_RD_GT_HD
        row3_bonus = True
    else:
        row3_verdict = NO_BONUS_RD
        row3_bonus = False
    row3 = {
        "name": "右肩↓ : 头↓",
        "ratio": fmt_multiple(vrd, vhd),
        "left": fmt_wan(vrd),
        "right": fmt_wan(vhd),
        "verdict": row3_verdict,
        "bonus": row3_bonus,
        "text": f"右肩↓ : 头↓  {fmt_wan(vrd)} : {fmt_wan(vhd)}  =  {fmt_multiple(vrd, vhd)}  {row3_verdict}",
    }

    # Row 4: Rebound↑ : RS↑
    extra = ""
    if adv.get("exceeded_rs"):
        extra = f"  {EXCEEDED_RS}"
    if reb_status in {UNFINISHED_FIRST, UNFINISHED_REBOUND} or vreb is None:
        label = reb_status if reb_status in {UNFINISHED_FIRST, UNFINISHED_REBOUND} else MISSING
        row4_verdict = label
        row4_text = f"反扑↑ : 右肩↑  {label}  （不编造完成量）{extra}"
    elif vr is None:
        row4_verdict = MISSING
        row4_text = f"反扑↑ : 右肩↑  {fmt_wan(vreb)} : {MISSING}{extra}"
    elif vreb >= vr:
        row4_verdict = PENALTY_REB_GE_RS
        row4_text = (
            f"反扑↑ : 右肩↑  {fmt_wan(vreb)} : {fmt_wan(vr)}  =  {fmt_multiple(vreb, vr)}"
            f"  {PENALTY_REB_GE_RS}{extra}"
        )
    else:
        row4_verdict = "更健康（完整第一波量小于右肩上涨）"
        row4_text = (
            f"反扑↑ : 右肩↑  {fmt_wan(vreb)} : {fmt_wan(vr)}  =  {fmt_multiple(vreb, vr)}"
            f"  {row4_verdict}{extra}"
        )
    row4 = {
        "name": "反扑↑ : 右肩↑",
        "ratio": fmt_multiple(vreb, vr),
        "left": fmt_wan(vreb) if vreb is not None else (reb_status or MISSING),
        "right": fmt_wan(vr),
        "verdict": row4_verdict,
        "exceeded_rs": bool(adv.get("exceeded_rs")),
        "text": row4_text,
    }

    # Row 5: post-rebound down avg vs rebound up avg AND vs RS down avg.
    # Bonus only if bar_v_reb_dn > bar_v_reb AND bar_v_reb_dn > bar_v_rd (strict).
    unfinished = (
        reb_status in {UNFINISHED_FIRST, UNFINISHED_REBOUND, None}
        or dn_status in {UNFINISHED_DOWN, "未核到", None}
        or bar_dn is None or bar_reb is None or bar_rd is None
    )
    if unfinished:
        # Only 未核到/未结束; no bonus; do not write a completed-alert conclusion.
        parts = []
        if reb_status in {UNFINISHED_FIRST, UNFINISHED_REBOUND}:
            parts.append(str(reb_status))
        if dn_status in {UNFINISHED_DOWN, "未核到"}:
            parts.append(str(dn_status))
        if not parts:
            parts.append(UNFINISHED_OR_MISSING)
        row5_verdict = UNFINISHED_OR_MISSING
        row5_alert = False
        row5_bonus = False
        row5_text = (
            f"反扑后↓均量 {fmt_wan_per_bar(bar_dn) if bar_dn is not None else MISSING}"
            f"  :  反扑↑均量 {fmt_wan_per_bar(bar_reb) if bar_reb is not None else MISSING}"
            f"  /  右肩↓均量 {fmt_wan_per_bar(bar_rd) if bar_rd is not None else MISSING}  "
            + "  ".join(parts)
        )
        if WARN_CONTINUE_REB in row5_text or BONUS_DN_MORE in row5_text:
            # Guard: unfinished must not carry a completed conclusion.
            row5_text = row5_text.replace(WARN_CONTINUE_REB, "").replace(BONUS_DN_MORE, "")
            row5_text = f"反扑后↓均量  {UNFINISHED_OR_MISSING}"
    else:
        if bar_dn > bar_reb and bar_dn > bar_rd:
            row5_verdict = BONUS_DN_MORE
            row5_bonus = True
            row5_alert = False
        else:
            row5_verdict = WARN_CONTINUE_REB
            row5_bonus = False
            row5_alert = True
        row5_text = (
            f"反扑后↓均量 {fmt_wan_per_bar(bar_dn)}"
            f"  :  反扑↑均量 {fmt_wan_per_bar(bar_reb)}"
            f"  /  右肩↓均量 {fmt_wan_per_bar(bar_rd)}"
            f"  {row5_verdict}"
        )
        if adv.get("threat_stop_or_rs"):
            row5_text += f"  {THREAT_STOP_OR_RS}"

    row5 = {
        "name": "反扑后↓均量",
        "bar_v_reb_dn": bar_dn,
        "bar_v_reb": bar_reb,
        "bar_v_rd": bar_rd,
        "verdict": row5_verdict,
        "bonus": row5_bonus,
        "alert_caution": row5_alert,
        "unfinished": bool(unfinished),
        "text": row5_text,
    }

    text = "\n".join([row1["text"], row2["text"], row3["text"], row4["text"], row5["text"]])
    if FORBIDDEN_RS_HEAD_DIV_PHRASE in text:
        raise RuntimeError("forbidden phrase leaked into five-row volume text")
    if "背离" in row3["text"] or "背离" in row5["text"]:
        raise RuntimeError("RS-down / post-rebound wording must not be called 背离")
    return {
        "row1": row1, "row2": row2, "row3": row3, "row4": row4, "row5": row5,
        "text": text,
        "alert_caution": bool(row5["alert_caution"]),
        "down_bonus": bool(row5["bonus"]),
        "unfinished": bool(row5["unfinished"]),
    }


def contrast_one_line(conf: dict) -> str:
    """Optional leftover 3-bar average, shrunk to one line. Must not take the main slot."""
    conf = conf or {}
    P = conf.get("pivots") or {}
    import scan_15m as SC
    vl = (P.get("LS") or {}).get("vol")
    vh = (P.get("H") or {}).get("vol")
    vr = (P.get("RS") or {}).get("vol")
    return (
        f"{CONTRAST_ONE_LINE}：左肩 {SC._fmt_confirm_vol(vl)}"
        f"  头部 {SC._fmt_confirm_vol(vh)}  右肩 {SC._fmt_confirm_vol(vr)}"
    )


def format_five_rows_panel(adv: dict, conf: dict | None = None) -> str:
    comps = adv.get("comparisons") or five_comparisons(adv)
    parts = [comps["text"]]
    if conf is not None:
        parts.append(contrast_one_line(conf))
    text = "\n".join(parts)
    if FORBIDDEN_RS_HEAD_DIV_PHRASE in text:
        raise RuntimeError("forbidden phrase leaked into volume panel text")
    return text


def volumes_for_set(df: pd.DataFrame, s: dict, last_closed=None) -> dict:
    adv = VAO.advance_volumes_for_set(df, s, last_closed=last_closed)
    return attach_segments_to_adv(df, s, adv, last_closed=last_closed)


def _set_with_parent_context(parent: dict, s: dict) -> dict:
    """Structure-set indices plus official ticket context (break, entry, stop, neck).

    same_hr_ls structure dicts do not carry the official break_i; without it,
    first-close-below-neck may pick an earlier dip (ENA 21:45) instead of the
    official first close-break (ENA 22:45).
    """
    ctx = dict(parent)
    ctx.update(s)
    for k in (
        "break_i", "break_bar_shanghai", "official_entry", "stop",
        "target_1h", "y1", "y2", "symbol", "exchange",
    ):
        if parent.get(k) is not None:
            ctx[k] = parent[k]
    return ctx


def volumes_for_row(df: pd.DataFrame, row: dict, last_closed=None) -> list[dict]:
    if last_closed is None:
        last_closed = len(df) - 1
    return [
        volumes_for_set(df, _set_with_parent_context(row, s), last_closed=last_closed)
        for s in VAO.iter_structure_sets(row)
    ]


def preferred_adv(sets: list[dict]) -> dict | None:
    if not sets:
        return None
    return next((s for s in sets if s.get("preferred_ref")), sets[0])


def rsi_macd_panel_verdicts(conf: dict, kind: str) -> dict:
    """kind='rsi' or 'hist'. Head vs LS = divergence yes/no; RS vs head = decay / danger.

    Formulas and ±2-bar peak readings stay in scan_15m.pivot_confirmation (unchanged).
    A weaker RS is momentum decay, never called 背离. Stronger RS = 危险提醒 only.
    """
    conf = conf or {}
    P = conf.get("pivots") or {}
    d = conf.get("div") or {}
    key = "rsi" if kind == "rsi" else "hist"
    ls = (P.get("LS") or {}).get(key)
    hd = (P.get("H") or {}).get(key)
    rs = (P.get("RS") or {}).get(key)
    ls_px = (P.get("LS") or {}).get("price")
    hd_px = (P.get("H") or {}).get("price")
    rs_px = (P.get("RS") or {}).get("price")
    div = d.get(key)
    # Divergence is the existing head-vs-LS flag (indicator lower at the head).
    if kind == "rsi":
        import scan_15m as SC
        ls_s, hd_s, rs_s = SC._fmt_confirm_rsi(ls), SC._fmt_confirm_rsi(hd), SC._fmt_confirm_rsi(rs)
    else:
        import scan_15m as SC
        ls_s, hd_s, rs_s = SC._fmt_confirm_macd(ls), SC._fmt_confirm_macd(hd), SC._fmt_confirm_macd(rs)

    def yn(v):
        import scan_15m as SC
        return SC._confirm_yn(v)

    div_part = f"背离：{yn(div)}（左肩 {ls_s}，头部 {hd_s}）"
    rs_part = f"右肩 {rs_s}"
    rs_verdict = None
    # Compare indicators when we have both readings. If RS price is below the head
    # (usual valid HS) and the indicator is also weaker -> 衰减; if stronger -> 危险提醒.
    # If we cannot compare, only show the reading.
    if rs is not None and hd is not None:
        weaker = bool(rs < hd)
        stronger = bool(rs > hd)
        price_below = None
        if rs_px is not None and hd_px is not None:
            price_below = bool(rs_px < hd_px)
        if stronger:
            rs_verdict = "危险提醒"
        elif weaker:
            # Weaker RS is 衰减, never 背离 — even if price is not below head we
            # still do not invent a new RS divergence formula.
            rs_verdict = "衰减"
        else:
            rs_verdict = "未衰减"
        if price_below is False and weaker:
            # Price not below head: still do not call it 背离; keep the reading.
            rs_verdict = "衰减"
    rs_text = rs_part if rs_verdict is None else f"{rs_part} {rs_verdict}"
    text = f"{div_part}；{rs_text}"
    if "右肩" in text and "背离" in rs_text:
        raise RuntimeError("weaker RS must not be called 背离")
    return {
        "text": text,
        "div": div,
        "ls": ls, "head": hd, "rs": rs,
        "rs_verdict": rs_verdict,
        "ls_s": ls_s, "head_s": hd_s, "rs_s": rs_s,
    }
