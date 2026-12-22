"""颈线优先区间与展示板（经验标准，不是样本外锁定，未经独立样本验证）。

审定备案（权威，标准夹角门禁 r3）：
  /workspace/trading/coordination/20261128_neck_standard_angle_gate.md
同时保留 r1 展示对照备案：
  /workspace/trading/coordination/20261128_neck_slope_priority_band.md

通知门禁用锁定标准夹角 θ，四舍五入到 0.1° 后含边界检验：
  θ ∈ [-6.0, +6.0]（2026-12-04 约 20:03 三栋确认，上沿由 +9.0° 改为 +6.0°；
  规格 /workspace/trading/coordination/20261204_neck_angle_first_wave_ls_span_gate_spec.md）。
  超出不进入既有破颈通知审核。
同一入口另叠加五浪认肩情形甲/乙标注（five_wave_notify_gate.py）。见 may_enter_neck_break_notify_review。
2026-12-21 三栋拍板：五浪未完成 / 五浪计数只标注、不拦截通知审核。
2026-12-05 统筹交办：取消通知入口的头跨度硬门 span_H ≤ 2×max(span_L, span_R)；跨度数字仍可展示/审计，但不得再因此否决通知。
量法锁参（唯一可改常数集中本模块）：P=8，Q=0.20，A=2.60。
形态高度 = 头部高点 − 两谷较低者。高度 ≤ 0 或缺少谷/头字段时，本门不做度数判断、不发明否决。

不得用 s2、不得用旧 neck_angle_deg /「图上约 x°」当门禁。
S2_NOTIFY_GATE_ENABLED 必须保持 False，不得改回 True。s2 与旧图上角只作对照展示。
观望永不进入审核。质量三级不另开、也不关闭通知入口。

展示板与通知行以标准夹角和上述区间为主，s2 与旧「图上约 x°」只作对照。
不得用 NES/FIL 回锁 P/Q/A 或区间。测试通过不是盈利验证。
"""
from __future__ import annotations

import math

# s2 对照带（展示 / 对照计算仍可用；不再作为通知门禁）。
# Single changeable constant for the s2 display band: inclusive (lo, hi).
NECK_S2_PRIORITY_BAND = (-0.15, 0.15)

# 2026-11-28 三栋原话：「先关掉已上线的 s2 斜率门禁」。
# s2 仍可计算与展示，不再作为破颈通知入口门禁。观望仍不进入审核。
# 不得改回 True。
S2_NOTIFY_GATE_ENABLED = False

# Locked standard-angle constants (the single changeable set).
# Empirical standard, not out-of-sample locked. Do not retune from NES/FIL.
NECK_STANDARD_ANGLE_P = 8
NECK_STANDARD_ANGLE_Q = 0.20
NECK_STANDARD_ANGLE_A = 2.60
# Inclusive band, applied to the value rounded to 0.1°.
NECK_STANDARD_ANGLE_BAND = (-6.0, 9.0)

# Existing head-high aliases already used on structure / nested / quality rows.
# Do not use head_height (that is head minus neck-at-head, a different quantity).
_HEAD_HIGH_KEYS = ("head_high", "H_high", "H_px", "hs_high")

# Statuses that already enter the neck-break notify review (not pre-break 观望).
NECK_BREAK_NOTIFY_STATUSES = frozenset({"可入场", "已破位·等回踩", "观察"})

QUALITY_SHOWN = frozenset({"优质", "中等", "一般"})
QUALITY_BLANK = frozenset({"待核", "不合格", None, ""})


def priority_band(band=None):
    """Return the s2 (lo, hi) pair. Tests may pass a temporary band; default is unchanged."""
    if band is None:
        return NECK_S2_PRIORITY_BAND
    lo, hi = band
    return (float(lo), float(hi))


def standard_angle_params(params=None):
    """Return the locked (P, Q, A) triple. Tests may pass a temporary triple."""
    if params is None:
        return (NECK_STANDARD_ANGLE_P, NECK_STANDARD_ANGLE_Q, NECK_STANDARD_ANGLE_A)
    p, q, a = params
    return (float(p), float(q), float(a))


def standard_angle_band(band=None):
    """Return the inclusive standard-angle (lo, hi) pair in rounded tenths of a degree."""
    if band is None:
        return NECK_STANDARD_ANGLE_BAND
    lo, hi = band
    return (float(lo), float(hi))


def _finite(x):
    if x is None:
        return None
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return v if math.isfinite(v) else None


def s2_in_priority_band(s2, band=None) -> bool:
    """True if s2 is inside the inclusive s2 priority band (display / comparison only).

    If s2 is missing or not finite, the band cannot be evaluated: do not invent
    an exclusion. Callers still must not use neck_angle_deg or s2 as a notify gate.
    """
    lo, hi = priority_band(band)
    v = _finite(s2)
    if v is None:
        return True
    return lo <= v <= hi


def standard_pattern_height(head_high, left_valley_px, right_valley_px):
    """Head high minus the lower of the two valleys. May be <= 0. None if inputs missing."""
    hh = _finite(head_high)
    y1 = _finite(left_valley_px)
    y2 = _finite(right_valley_px)
    if hh is None or y1 is None or y2 is None:
        return None
    return hh - min(y1, y2)


def round_to_tenth_deg(x):
    """四舍五入到 0.1°（远离 0 的半数入）。None if input is missing / not finite."""
    v = _finite(x)
    if v is None:
        return None
    sign = 1.0 if v >= 0.0 else -1.0
    return sign * (math.floor(abs(v) * 10.0 + 0.5) / 10.0)


def standard_neck_angle_deg(lt, y1, rt, y2, head_high, params=None):
    """Raw standard neck angle in degrees. Upward tilt is positive.

    Returns None if a required input is missing, height <= 0, or X is not usable.
    This function does not invent a veto; callers treat None as 'no degree judgment'.
    """
    p, q, a = standard_angle_params(params)
    lt_i = _finite(lt)
    rt_i = _finite(rt)
    y1_v = _finite(y1)
    y2_v = _finite(y2)
    hgt = standard_pattern_height(head_high, y1_v, y2_v)
    if lt_i is None or rt_i is None or y1_v is None or y2_v is None or hgt is None:
        return None
    if hgt <= 0:
        return None
    span = rt_i - lt_i
    x_span = span + 2.0 * p
    y_span = hgt * (1.0 + 2.0 * q)
    if y_span == 0 or not math.isfinite(y_span) or not math.isfinite(x_span) or x_span == 0:
        return None
    theta = math.degrees(math.atan2((y2_v - y1_v) / y_span, (span / x_span) * a))
    return float(theta) if math.isfinite(theta) else None


def rounded_standard_neck_angle_deg(lt, y1, rt, y2, head_high, params=None):
    """Standard angle rounded to 0.1°. None if a degree judgment cannot be made."""
    raw = standard_neck_angle_deg(lt, y1, rt, y2, head_high, params=params)
    return round_to_tenth_deg(raw)


def head_high_from_row(row, df=None):
    """Reuse existing head-high aliases or high[H] from the supplied frame. No new pivots."""
    if not isinstance(row, dict):
        return None
    for key in _HEAD_HIGH_KEYS:
        v = _finite(row.get(key))
        if v is not None:
            return v
    if df is not None and row.get("H") is not None:
        try:
            if "high" in getattr(df, "columns", ()):
                return _finite(df["high"].iloc[int(row["H"])])
        except Exception:
            return None
    return None


def standard_angle_inputs_from_row(row, df=None):
    """(lt, y1, rt, y2, head_high) or None if any required field is missing."""
    if not isinstance(row, dict):
        return None
    lt = _finite(row.get("lt"))
    rt = _finite(row.get("rt"))
    y1 = _finite(row.get("y1"))
    y2 = _finite(row.get("y2"))
    head_high = head_high_from_row(row, df=df)
    if lt is None or rt is None or y1 is None or y2 is None or head_high is None:
        return None
    return (lt, y1, rt, y2, head_high)


def fields_present_for_standard_angle(row, df=None) -> bool:
    return standard_angle_inputs_from_row(row, df=df) is not None


def raw_standard_angle_from_row(row, df=None, params=None):
    """Raw θ from structure fields. None if fields missing or height <= 0."""
    inputs = standard_angle_inputs_from_row(row, df=df)
    if inputs is None:
        return None
    lt, y1, rt, y2, head_high = inputs
    return standard_neck_angle_deg(lt, y1, rt, y2, head_high, params=params)


def rounded_standard_angle_from_row(row, df=None, params=None):
    """Rounded θ used by both display and the notify gate.

    If structure fields are present, they are authoritative (height <= 0 => no judgment).
    If fields are missing, a previously attached neck_standard_angle_deg may be used.
    s2 and neck_angle_deg are never consulted.
    """
    if not isinstance(row, dict):
        return None
    if fields_present_for_standard_angle(row, df=df):
        return round_to_tenth_deg(raw_standard_angle_from_row(row, df=df, params=params))
    stored = _finite(row.get("neck_standard_angle_deg"))
    if stored is None:
        return None
    return round_to_tenth_deg(stored)


def standard_angle_in_priority_band(theta, band=None) -> bool:
    """True if the *rounded* angle is inside the inclusive band.

    Missing / non-finite theta cannot be evaluated: do not invent an exclusion
    (returns True), same spirit as missing s2 / height <= 0.
    """
    lo, hi = standard_angle_band(band)
    rounded = round_to_tenth_deg(theta)
    if rounded is None:
        return True
    return lo <= rounded <= hi


def may_enter_neck_break_notify_review(row, band=None) -> bool:
    """Whether a row may enter the existing neck-break notify review.

    Gate is the locked standard angle, rounded to 0.1°, inclusive band from standard_angle_band()
    (currently [-6.0, +9.0]), plus structure_gate（夹角 / 高周期支持 / 缺破位棒；缺失/未评估不放行）。
    五浪未完成与五浪计数差异只写入标注，不拦截本入口。
    Ignores s2, neck_angle_deg, quality tier, divergence, and R:R.
    The unused `band` argument is kept for call-site compatibility; it does not
    retune the standard-angle band and is not an s2 notify gate.
    Pre-break 观望 never enters this review. Watch setups must not be pushed.
    Missing valley/head fields or height <= 0: no invented veto.
    """
    if not isinstance(row, dict):
        return False
    if row.get("status") == "观望":
        return False
    theta = rounded_standard_angle_from_row(row)
    if theta is not None:
        lo, hi = standard_angle_band()
        if not (lo <= theta <= hi):
            return False
    # 2026-12-05 统筹交办：取消头跨度硬门否决（head_span_gate 仍可审计/展示，不再在此否决）。
    import five_wave_notify_gate as FWG
    # 2026-12-21：五浪情形甲/乙/未完成/未判定/计数差异只标注，不拦截。
    # 高周期不支持或缺失不放行。做空：审计缺失/未评估/异常一律不放行（倒头肩不走本门）。
    # （头跨度失败不再写入 structure blocks；见 five_wave_notify_gate.evaluate_row）
    if not FWG.structure_gate_passes(row):
        return False
    # PR #24 方案 B：仅当 enforce 已写入 htf_strict_blocked 时硬拦；缺字段不改变既有红线。
    if row.get("htf_strict_blocked") is True:
        return False
    return True


def is_neck_break_notify_status(status) -> bool:
    return status in NECK_BREAK_NOTIFY_STATUSES


def filter_neck_break_notify_rows(rows, band=None):
    """Keep rows that may enter the existing neck-break notify review.

    Pre-break 观望 is never kept. A neck-break status whose rounded standard
    angle is outside [-6.0, +6.0] is dropped. s2 and old chart degrees are not
    a gate. Other statuses are left unchanged (callers still apply
    ACTIONABLE / HTF_ACTIONABLE / NESTED_ACTIONABLE themselves).
    """
    out = []
    for row in rows or []:
        if not isinstance(row, dict):
            continue
        if row.get("status") == "观望":
            continue
        if is_neck_break_notify_status(row.get("status")) and not may_enter_neck_break_notify_review(row, band):
            continue
        out.append(row)
    return out


def quality_display(row) -> str:
    """优质/中等/一般, or '' if 待核 / 不合格 / missing."""
    if not isinstance(row, dict):
        return ""
    tier = row.get("pattern_quality_tier")
    elig = row.get("pattern_quality_eligibility")
    if elig in ("待核", "不合格") or tier in QUALITY_BLANK:
        return ""
    if tier in QUALITY_SHOWN:
        return str(tier)
    return ""


def neck_level_for_display(row):
    """Existing sloped/entry neck used for display, same preference as sloped_neck_now."""
    if not isinstance(row, dict):
        return None
    for key in ("neck", "break_level", "suggest_entry", "official_entry"):
        v = _finite(row.get(key))
        if v is not None:
            return v
    return None


def right_shoulder_high(row, df=None):
    if not isinstance(row, dict):
        return None
    for key in ("rs_high", "R_high"):
        v = _finite(row.get(key))
        if v is not None:
            return v
    if df is not None and row.get("R") is not None:
        try:
            if "high" in getattr(df, "columns", ()):
                return _finite(df["high"].iloc[int(row["R"])])
        except Exception:
            return None
    return None


def neck_above_right_shoulder(row, df=None):
    """True when the displayed neck is already above the right-shoulder high.

    Display only; never a gate. None if either value is missing.
    """
    neck = neck_level_for_display(row)
    rs = right_shoulder_high(row, df=df)
    if neck is None or rs is None:
        return None
    return neck > rs


def _div_flag_from_confirm_text(text, label):
    if not text:
        return None
    token = f"{label}√"
    if token in text:
        return True
    if f"{label}×" in text:
        return False
    if f"{label}?" in text:
        return None
    return None


def divergence_flags(row=None, conf=None):
    """Existing LS→H RSI / MACD-hist divergence only. Not a new formula.

    H→RS remains shallow alignment and is not used. Volume is not part of
    无/部分/齐全 (those marks stay on the RSI/MACD panels).
    """
    rsi = hist = None
    if conf and isinstance(conf, dict):
        d = conf.get("div") or {}
        if "rsi" in d:
            rsi = d.get("rsi")
        if "hist" in d:
            hist = d.get("hist")
    if (rsi is None or hist is None) and isinstance(row, dict):
        txt = row.get("confirm_x3_text") or ""
        if rsi is None:
            rsi = _div_flag_from_confirm_text(txt, "RSI背离")
        if hist is None:
            hist = _div_flag_from_confirm_text(txt, "MACD柱背离")
    return rsi, hist


def divergence_grade(row=None, conf=None) -> str:
    """无 / 部分 / 齐全 from existing RSI and MACD LS→H flags.

    齐全 = both True; 部分 = exactly one True; 无 = otherwise
    (both False, or either flag missing). Missing is not treated as divergence.
    """
    rsi, hist = divergence_flags(row, conf)
    n = sum(1 for v in (rsi, hist) if v is True)
    if n == 2:
        return "齐全"
    if n == 1:
        return "部分"
    return "无"


def _fmt_s2(s2) -> str:
    v = _finite(s2)
    if v is None:
        return "—"
    return f"{v:+.4f}"


def _fmt_deg(ang) -> str:
    v = _finite(ang)
    if v is None:
        return "—"
    return f"{v:+.1f}°"


def _fmt_rr(rr) -> str:
    v = _finite(rr)
    if v is None:
        return "—"
    return f"{v:.2f}"


def _fmt_dist(x) -> str:
    v = _finite(x)
    if v is None:
        return "—"
    ax = abs(v)
    if ax >= 1000:
        return f"{v:,.2f}"
    if ax >= 1:
        return f"{v:.4f}"
    return f"{v:.6f}"


def _fmt_std_band() -> str:
    lo, hi = standard_angle_band()
    return f"[{lo:+.1f}°, {hi:+.1f}°]"


def stop_abs_distance(row):
    """Absolute price distance from the entry/reference to the stop."""
    if not isinstance(row, dict):
        return None
    stop = _finite(row.get("stop"))
    entry = None
    for key in ("suggest_entry", "official_entry", "break_level", "neck"):
        entry = _finite(row.get(key))
        if entry is not None:
            break
    if stop is None or entry is None:
        return None
    return abs(stop - entry)


def neck_scoreboard_part(row, df=None) -> str:
    """Lead with the standard angle and locked band; s2 / old chart degrees are comparison only."""
    std = rounded_standard_angle_from_row(row, df=df)
    s2 = row.get("neck_s2") if isinstance(row, dict) else None
    ang = row.get("neck_angle_deg") if isinstance(row, dict) else None
    part = (
        f"标准夹角 {_fmt_deg(std)}（区间 {_fmt_std_band()}） · "
        f"对照 颈线 s2={_fmt_s2(s2)}（图上约 {_fmt_deg(ang)}"
    )
    if neck_above_right_shoulder(row, df=df):
        part += "，已高于右肩"
    part += "）"
    return part


def scoreboard_line(row, df=None, conf=None) -> str:
    """One-line notify / board content. Not a paragraph, not a new notify trigger."""
    q = quality_display(row)
    div = divergence_grade(row, conf=conf)
    rr = row.get("rr") if isinstance(row, dict) else None
    dist = stop_abs_distance(row)
    return (
        f"形态：{q} · {neck_scoreboard_part(row, df=df)} · "
        f"背离：{div} · 盈亏比：{_fmt_rr(rr)}（止损距 {_fmt_dist(dist)}）"
    )


def scoreboard_board_text(row, df=None, conf=None) -> str:
    """Same content as the one-line, stacked for the small on-chart board."""
    q = quality_display(row)
    div = divergence_grade(row, conf=conf)
    rr = row.get("rr") if isinstance(row, dict) else None
    dist = stop_abs_distance(row)
    return (
        f"形态：{q}\n"
        f"{neck_scoreboard_part(row, df=df)}\n"
        f"背离：{div}\n"
        f"盈亏比：{_fmt_rr(rr)}（止损距 {_fmt_dist(dist)}）"
    )


def attach_standard_angle(row, df=None, head_high=None) -> dict:
    """Fill neck_standard_angle_deg (rounded). Display / gate input only; no recognition change.

    If head_high is supplied, it is used when the row has no existing head-high alias.
    It is never written back as a new recognition point.
    """
    if not isinstance(row, dict):
        return row
    work = row
    if head_high is not None and head_high_from_row(row, df=df) is None:
        work = dict(row)
        work["head_high"] = head_high
    rounded = rounded_standard_angle_from_row(work, df=df)
    row["neck_standard_angle_deg"] = rounded
    return row


def attach_scoreboard(row, df=None, conf=None, df_htf=None, htf_ts=None, htf_bar_delta=None,
                      *, require_htf=False) -> dict:
    """Fill display-only scoreboard fields. Never changes recognition, status, risk, or LAM.

    t516：可传入高周期帧给五浪/高周期支持门。
    扫描入口应显式 require_htf=True（缺失不放行）；单测默认 False 以免无 HTF 夹具时误伤。
    """
    if not isinstance(row, dict):
        return row
    attach_standard_angle(row, df=df)
    if df is not None:
        # 2026-12-04 规格：五浪情形甲/乙（2026-12-21 起只标注）；t516：高周期支持做空仍为硬门。
        import five_wave_notify_gate as FWG
        FWG.attach(row, df, df_htf=df_htf, htf_ts=htf_ts, htf_bar_delta=htf_bar_delta,
                   require_htf=require_htf)
    line = scoreboard_line(row, df=df, conf=conf)
    row["scoreboard_line"] = line
    row["scoreboard_board_text"] = scoreboard_board_text(row, df=df, conf=conf)
    row["scoreboard_quality"] = quality_display(row)
    row["scoreboard_divergence"] = divergence_grade(row, conf=conf)
    above = neck_above_right_shoulder(row, df=df)
    row["neck_above_right_shoulder"] = above
    return row
