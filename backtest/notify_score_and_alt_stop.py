"""Four-dimension score + comparison-stop + HTF bearish-align annotation.

Isolation candidate 2026-12-02 (htf_bearish_align_annotate). Annotation only:
does not change official stop / TP / RR_MIN / notify gates / quality labels /
T-15 five-row volume copy / existing 15m htf_bullish_at hard gate /
htf_trend_note.

Pattern-dimension items follow r2: HTF bearish align 0-2; official RR removed
from the pattern dimension; neck-angle max 1 (1 / 0.5 / 0, theta cuts unchanged).
HTF align is not a hard gate. Scores, placeholder tiers, comparison-stop and
bearish-align hard-gate remain 未验证 / 未锁. Passing tests is not profit validation.
"""
from __future__ import annotations

import math
import re
from decimal import Decimal, ROUND_HALF_UP

import numpy as np
import pandas as pd

BREAK_NECK_STATUSES = frozenset({"可入场", "已破位·等回踩"})
QUAL_PASS = "合格"
QUAL_BLANK = frozenset({"待核", "不合格", None, ""})

# Body markers — used to insert and to make re-attach idempotent.
SCORE_PREFIX = "四维打分（只标注，不挡通知，切档未锁）："
ALT_PREFIX = "对照止损（不是官方止损；官方止损仍为右肩高+0.5×破位棒ATR）："
ALT_MISSING_PREFIX = "对照止损缺数据"
# Combined block start for stripping prior insertions.
HTF_ALIGN_PREFIX = "高周期："
HTF_MISSING_TEXT = "高周期数据缺失"
_ANNOTATION_STARTS = (SCORE_PREFIX, HTF_ALIGN_PREFIX, HTF_MISSING_TEXT, ALT_MISSING_PREFIX, ALT_PREFIX)

# Payload keys (spec §6). Official keys must never be written by this module.
FOUR_DIM_KEYS = (
    "four_dim_pattern",
    "four_dim_volume",
    "four_dim_rsi",
    "four_dim_macd",
    "four_dim_total",
    "four_dim_total_denom",
    "four_dim_placeholder_tier",
    "four_dim_tier_locked",
    "four_dim_unfinished",
    "four_dim_score_text",
)
ALT_STOP_KEYS = (
    "alt_stop",
    "alt_stop_anchor",
    "alt_stop_atr",
    "alt_stop_rr",
    "alt_stop_rr_below_min",
    "alt_stop_vs_head",
    "alt_stop_vs_head_dist",
    "alt_position_factor",
    "alt_stop_missing",
    "alt_stop_missing_reason",
    "alt_stop_text",
)
HTF_ALIGN_KEYS = (
    "htf_align_state",
    "htf_align_tf",
    "htf_align_score",
    "htf_align_text",
)
PAYLOAD_KEYS = FOUR_DIM_KEYS + ALT_STOP_KEYS + HTF_ALIGN_KEYS

# Internal-only (row), not required in the outbound template but harmless if copied.
INTERNAL_KEYS = (
    "alt_stop_official_crosscheck_delta",
    "four_dim_peak_span_ratios",
    "four_dim_pattern_items",
    "four_dim_volume_items",
    "four_dim_rsi_items",
    "four_dim_macd_items",
    "htf_align_ema20",
    "htf_align_ema60",
    "htf_align_bar_open",
    "htf_align_bar_close",
)

# Official keys this module must never write or change.
FORBIDDEN_WRITE = frozenset({
    "stop", "official_entry", "target_1h", "target_15h", "official_rr",
    "suggested_risk_pct", "pattern_quality_tier", "scoreboard_line",
    "scoreboard_quality", "volume_advance_text", "volume_five_rows_text",
    "status", "head_height", "leverage_cap",
    "htf_trend_bullish", "htf_trend_note",
})

UNFINISHED_REB_UP = "反扑↑"
UNFINISHED_REB_DN = "反扑后↓"


def _json_time(v):
    """Keep HTF align timestamps JSON-safe (ISO string) without changing display text."""
    if v is None:
        return None
    try:
        ts = pd.Timestamp(v)
        if pd.isna(ts):
            return None
        return ts.isoformat()
    except Exception:
        return str(v)


def _finite(x):
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(v):
        return None
    return v


def _idx(x):
    try:
        i = int(x)
    except (TypeError, ValueError):
        return None
    return i


def round_to_nearest_half_away_from_zero(value) -> float:
    """10 * earned / available, then nearest 0.5; midpoint (e.g. 6.75) away from 0.

    4/6 must become 6.5. Uses Decimal to avoid banker's rounding and float jitter.
    """
    if isinstance(value, tuple) and len(value) == 2:
        earned, available = value
        if available is None or _finite(available) is None or float(available) <= 0:
            raise ValueError("available must be > 0")
        raw = (Decimal(10) * Decimal(str(earned))) / Decimal(str(available))
    else:
        raw = Decimal(str(value))
    sign = Decimal(1) if raw >= 0 else Decimal(-1)
    doubled = (abs(raw) * 2).quantize(Decimal("1"), rounding=ROUND_HALF_UP)
    return float(sign * doubled / 2)


def scale_dimension(earned, available):
    """Return the 0–10 scaled score, or None if no finished items (available <= 0)."""
    av = _finite(available)
    if av is None or av <= 0:
        return None
    ev = _finite(earned)
    if ev is None:
        ev = 0.0
    return round_to_nearest_half_away_from_zero((ev, av))


def official_rr_from_row(row: dict):
    """Official R:R from official entry / official stop / official TP1 only."""
    entry = _finite(row.get("official_entry"))
    stop = _finite(row.get("stop"))
    t1 = _finite(row.get("target_1h") if row.get("target_1h") is not None else row.get("tp1"))
    if entry is None or stop is None or t1 is None:
        return None
    if stop > entry > t1:
        return (entry - t1) / (stop - entry)
    return None


def fmt_px(x) -> str:
    import scan_15m as SC
    return SC.fmt_px(x)


def fmt_rr(x) -> str:
    import scan_15m as SC
    return SC.fmt_rr(x)


def _round_factor(x) -> float:
    v = Decimal(str(x)).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
    return float(v)


def in_scope(row: dict | None) -> bool:
    """Already-qualified, already-gated break-neck notices only."""
    if not isinstance(row, dict):
        return False
    if row.get("status") not in BREAK_NECK_STATUSES:
        return False
    elig = row.get("pattern_quality_eligibility")
    if elig in QUAL_BLANK and elig != QUAL_PASS:
        # Missing eligibility: only score when an existing quality tier shows it already passed.
        if elig in ("待核", "不合格"):
            return False
        if not row.get("pattern_quality_tier"):
            return False
    if elig not in (QUAL_PASS, None, ""):
        return False
    if elig in (None, "") and not row.get("pattern_quality_tier"):
        return False
    if elig in (None, "") and row.get("pattern_quality_tier"):
        # Has a quality label (优质/中等/一般) so eligibility already passed when quality was attached.
        return True
    return elig == QUAL_PASS or bool(row.get("pattern_quality_tier"))


def payload_fields(sig: dict | None) -> dict:
    """Copy §6 keys into an outbound payload. Never invent values."""
    sig = sig or {}
    return {k: sig.get(k) for k in PAYLOAD_KEYS}


def empty_annotation_fields() -> dict:
    out = {k: None for k in PAYLOAD_KEYS}
    out["four_dim_unfinished"] = []
    out["four_dim_score_text"] = ""
    out["alt_stop_text"] = ""
    out["alt_stop_missing"] = None
    out["alt_stop_rr_below_min"] = None
    out["four_dim_tier_locked"] = None
    out["four_dim_placeholder_tier"] = ""
    out["htf_align_state"] = ""
    out["htf_align_tf"] = ""
    out["htf_align_score"] = None
    out["htf_align_text"] = ""
    return out


# --------------- price / ATR helpers ---------------

def _preferred_structure(row: dict) -> dict | None:
    structs = row.get("same_hr_ls_structures") or []
    if not isinstance(structs, list):
        return None
    for s in structs:
        if isinstance(s, dict) and s.get("preferred_ref"):
            return s
    pref_id = row.get("same_hr_ls_preferred_structure_id")
    if pref_id:
        for s in structs:
            if isinstance(s, dict) and s.get("structure_id") == pref_id:
                return s
    return None


def _high_from_df(df, i):
    i = _idx(i)
    if df is None or i is None:
        return None
    try:
        if 0 <= i < len(df):
            high = df["high"]
            v = high.iloc[i] if hasattr(high, "iloc") else high[i]
            return _finite(v)
    except Exception:
        return None
    return None


def ls_high_of_preferred(row: dict, df=None):
    """Preferred-set LS high only. Never borrow a companion set's LS high."""
    pref = _preferred_structure(row)
    if pref is not None:
        v = _finite(pref.get("ls_high"))
        if v is not None:
            return v
        v = _high_from_df(df, pref.get("L"))
        if v is not None:
            return v
    v = _finite(row.get("ls_high"))
    if v is not None:
        return v
    return _high_from_df(df, row.get("L"))


def rs_high_of_row(row: dict, df=None):
    # Same H+RS; official RS high is high[R] of this (small/preferred) pattern.
    v = _finite(row.get("rs_high"))
    if v is not None:
        return v
    pref = _preferred_structure(row)
    if pref is not None:
        v = _high_from_df(df, pref.get("R") if pref.get("R") is not None else row.get("R"))
        if v is not None:
            return v
    return _high_from_df(df, row.get("R"))


def head_high_of_row(row: dict, df=None):
    for key in ("head_high", "H_high"):
        v = _finite(row.get(key))
        if v is not None:
            return v
    pref = _preferred_structure(row)
    if pref is not None:
        v = _finite(pref.get("head_high"))
        if v is not None:
            return v
        v = _high_from_df(df, pref.get("H") if pref.get("H") is not None else row.get("H"))
        if v is not None:
            return v
    return _high_from_df(df, row.get("H"))


def trough_lows(row: dict, df=None):
    y1 = _finite(row.get("y1"))
    y2 = _finite(row.get("y2"))
    if y1 is not None and y2 is not None:
        return y1, y2
    pref = _preferred_structure(row)
    if pref is not None:
        p1, p2 = _finite(pref.get("y1")), _finite(pref.get("y2"))
        if p1 is not None and p2 is not None:
            return p1, p2
    if df is None:
        return y1, y2
    try:
        low = df["low"]
        lt, rt = _idx(row.get("lt")), _idx(row.get("rt"))
        if lt is not None and 0 <= lt < len(df) and y1 is None:
            y1 = _finite(low.iloc[lt] if hasattr(low, "iloc") else low[lt])
        if rt is not None and 0 <= rt < len(df) and y2 is None:
            y2 = _finite(low.iloc[rt] if hasattr(low, "iloc") else low[rt])
    except Exception:
        pass
    return y1, y2


def scoring_height(head, y1, y2):
    """Head high − min(left trough, right trough). Do not write back to official head_height."""
    if head is None or y1 is None or y2 is None:
        return None
    h = head - min(y1, y2)
    if not math.isfinite(h) or h <= 0:
        return None
    return h


def break_bar_index(row: dict):
    for key in ("break_i", "_ev_t"):
        i = _idx(row.get(key))
        if i is not None:
            return i
    return None


def break_bar_atr(row: dict, df=None):
    """True Range 14-period SMA already on df['atr'] of the same break bar. Do not recompute."""
    v = _finite(row.get("break_atr") or row.get("atr_break") or row.get("atr_t"))
    i = break_bar_index(row)
    if df is not None and i is not None and "atr" in getattr(df, "columns", []):
        try:
            if 0 <= i < len(df):
                av = _finite(df["atr"].iloc[i] if hasattr(df["atr"], "iloc") else df["atr"][i])
                if av is not None:
                    return av
        except Exception:
            pass
    return v


def standard_angle_deg(row: dict, df=None):
    v = _finite(row.get("neck_standard_angle_deg"))
    if v is not None:
        return v
    try:
        import neck_slope_priority as NSP
        v = _finite(NSP.rounded_standard_angle_from_row(row, df=df))
        return v
    except Exception:
        return None


# --------------- dimension 1: pattern ---------------

def score_rs_below_ls(ls_h, rs_h, height):
    if ls_h is None or rs_h is None or height is None or height <= 0:
        return None
    if rs_h < ls_h:
        if (ls_h - rs_h) / height >= 0.15:
            return 3
        return 2
    if rs_h == ls_h:
        return 1
    return 0


def score_head_above_shoulders(head, ls_h, rs_h, height):
    if head is None or ls_h is None or rs_h is None or height is None or height <= 0:
        return None
    higher = max(ls_h, rs_h)
    ratio = (head - higher) / height
    if ratio >= 0.20:
        return 2
    if ratio >= 0.10:
        return 1
    return 0


def score_neck_angle(theta):
    """Neck-angle item, r2: max 1. Theta cut points unchanged from the already-cut spec.

    Mapping (advisor-locked suggestion, §3.2 / §12): optimal 1; other in-gate 0.5; near-edge 0.
    """
    if theta is None:
        return None
    # theta already locked-param and rounded to 0.1°.
    t = float(theta)
    if (0.0 <= t <= 4.0) or (abs(t) <= 2.0):
        return 1
    if -6.0 <= t <= 9.0:
        # Within 1.0° of a gate edge: [-6.0, -5.0) or (8.0, 9.0] → 0
        if (-6.0 <= t < -5.0) or (8.0 < t <= 9.0):
            return 0
        return 0.5
    # Outside the gate: should not appear on an already-gated notice. Treat as unfinished
    # rather than inventing a score outside the specified branches.
    return None


def score_time_span(spans: dict | None):
    if not spans:
        return None
    left = _finite(spans.get("ls"))
    right = _finite(spans.get("rs"))
    if left is None or right is None or left <= 0:
        return None
    ratio = right / left
    if ratio > 1.5:
        return 0
    if 0.70 <= ratio <= 1.30:
        return 2
    return 1  # includes exactly 1.5 and other in-gate ratios


def score_official_rr_item(rr):
    """Legacy r1 helper. Official RR is no longer a pattern-dimension item (r2)."""
    if rr is None:
        return None
    if rr >= 1.5:
        return 1
    return 0


def peak_span_ratios(row: dict):
    """LS-peak-to-head-peak and head-peak-to-RS-peak bar ratios. Contrast only, not scored."""
    L, H, R = _idx(row.get("L")), _idx(row.get("H")), _idx(row.get("R"))
    pref = _preferred_structure(row)
    if pref is not None:
        L = _idx(pref.get("L")) if pref.get("L") is not None else L
        H = _idx(pref.get("H")) if pref.get("H") is not None else H
        R = _idx(pref.get("R")) if pref.get("R") is not None else R
    if None in (L, H, R) or H == L:
        return None
    left = H - L
    right = R - H
    if left <= 0:
        return None
    return {
        "ls_peak_to_head_bars": left,
        "head_peak_to_rs_bars": right,
        "head_to_rs_over_ls_to_head": right / left,
    }



# --------------- HTF bearish-align (annotation only, not a hard gate) ---------------

# Pattern TF → HTF label (nested uses the small pattern's own TF).
HTF_TF_LABEL_BY_PATTERN = {
    "15m": "1小时",
    "15M": "1小时",
    "1h": "4小时",
    "1H": "4小时",
    "4h": "日线",
    "4H": "日线",
}
HTF_WINDOW_BARS = {"1小时": 300, "4小时": 300, "日线": 200}
HTF_BAR_DELTA = {
    "1小时": pd.Timedelta(hours=1),
    "4小时": pd.Timedelta(hours=4),
    "日线": pd.Timedelta(days=1),
}
# Accepted interval tags if a frame carries metadata (mismatch → 数据缺失).
HTF_INTERVAL_ALIASES = {
    "1小时": frozenset({"1h", "1H", "60m", "1小时"}),
    "4小时": frozenset({"4h", "4H", "4小时"}),
    "日线": frozenset({"1d", "1D", "1Dutc", "1dutc", "D", "1day", "日线"}),
}
_SPOT_MARKERS = frozenset({"spot", "SPOT", "现货", "CASH", "cash"})


def htf_align_tf_for_row(row: dict | None, htf_bar_delta=None) -> str | None:
    """Which HTF this pattern should look at. Nested uses the small pattern's TF."""
    row = row or {}
    tf = str(row.get("timeframe") or row.get("tf") or "").strip()
    label = HTF_TF_LABEL_BY_PATTERN.get(tf)
    if label:
        return label
    # Infer from a provided bar delta when the row TF is missing but the hook passed one.
    if htf_bar_delta is not None:
        try:
            d = pd.Timedelta(htf_bar_delta)
        except (TypeError, ValueError):
            d = None
        if d is not None:
            for name, delta in HTF_BAR_DELTA.items():
                if d == delta:
                    return name
    return None


def _empty_htf_align(*, tf_label=None, reason="数据缺失") -> dict:
    return {
        "htf_align_state": "数据缺失" if reason else "",
        "htf_align_tf": tf_label or "",
        "htf_align_score": None,  # not 0; this item stays out of the denominator
        "htf_align_text": HTF_MISSING_TEXT if reason else "",
        "htf_align_ema20": None,
        "htf_align_ema60": None,
        "htf_align_bar_open": None,
        "htf_align_bar_close": None,
        "missing": True,
    }


def _frame_interval_tag(df_htf):
    attrs = getattr(df_htf, "attrs", {}) or {}
    for k in ("interval", "timeframe", "bar_interval", "htf_interval"):
        if attrs.get(k) not in (None, ""):
            return str(attrs.get(k))
    if hasattr(df_htf, "columns"):
        for k in ("interval", "timeframe", "bar_interval"):
            if k in df_htf.columns and len(df_htf):
                v = df_htf[k].iloc[0]
                if v not in (None, ""):
                    return str(v)
    return None


def _frame_is_spot(df_htf) -> bool:
    attrs = getattr(df_htf, "attrs", {}) or {}
    for k in ("market", "instType", "inst_type", "contract_type", "product_type", "is_spot"):
        v = attrs.get(k)
        if v is True or (isinstance(v, str) and v in _SPOT_MARKERS):
            return True
    if hasattr(df_htf, "columns"):
        for k in ("market", "instType", "inst_type", "contract_type", "product_type"):
            if k in df_htf.columns and len(df_htf):
                v = df_htf[k].iloc[0]
                if v is True or (isinstance(v, str) and v in _SPOT_MARKERS):
                    return True
    return False


def _htf_frame_mismatch(row, df_htf, tf_label) -> bool:
    """True when the supplied frame is clearly the wrong venue or interval.

    Missing metadata is not a mismatch. Spot or a conflicting interval tag is.
    """
    if df_htf is None:
        return False
    if _frame_is_spot(df_htf):
        return True
    if tf_label:
        tag = _frame_interval_tag(df_htf)
        if tag is not None:
            aliases = HTF_INTERVAL_ALIASES.get(tf_label, frozenset())
            if tag not in aliases:
                return True
    # Exchange mismatch only when both sides are explicitly set.
    row_ex = (row or {}).get("exchange")
    attrs = getattr(df_htf, "attrs", {}) or {}
    frm_ex = attrs.get("exchange")
    if row_ex not in (None, "") and frm_ex not in (None, "") and str(row_ex) != str(frm_ex):
        return True
    return False


def select_last_closed_htf_index(df_htf, ts, bar_delta):
    """Same closed-bar rule as htf_bullish_at: open + period length <= ts.

    Returns the index of the most recent already-closed HTF bar, or None.
    Never falls back to an unclosed bar. Does not call is_4h_bullish.
    """
    if df_htf is None or len(df_htf) == 0 or ts is None or bar_delta is None:
        return None
    if "dt" not in getattr(df_htf, "columns", []):
        return None
    from hs_backtest_v2_3lines import _searchsorted_right, _ts
    ts = _ts(ts)
    try:
        delta = pd.Timedelta(bar_delta)
    except (TypeError, ValueError):
        return None
    t = df_htf["dt"]
    idx = _searchsorted_right(t, ts) - 1
    while idx >= 0:
        if _ts(t.iloc[idx]) + delta <= ts:
            return int(idx)
        idx -= 1
    return None


def _windowed_closed_copy(df_htf, ts, bar_delta, tf_label):
    """Copy of already-closed bars, last N matching the live scan window. Does not mutate caller."""
    from hs_backtest_v2_3lines import _ts
    n = HTF_WINDOW_BARS.get(tf_label or "", 300)
    try:
        delta = pd.Timedelta(bar_delta)
    except (TypeError, ValueError):
        return df_htf.copy()
    ts = _ts(ts)
    mask = []
    for i in range(len(df_htf)):
        try:
            mask.append(_ts(df_htf["dt"].iloc[i]) + delta <= ts)
        except Exception:
            mask.append(False)
    closed = df_htf.loc[list(mask)].copy() if any(mask) else df_htf.iloc[0:0].copy()
    if len(closed) > n:
        closed = closed.iloc[-n:].copy()
    return closed.reset_index(drop=True)


def classify_htf_align(ema20, ema60) -> tuple[str, int | None]:
    """Return (state, score). Score is 2 or 0 when evaluated; None means missing (not a scored 0)."""
    e20 = _finite(ema20)
    e60 = _finite(ema60)
    if e20 is None or e60 is None:
        return "数据缺失", None
    if e20 < e60:
        return "空头排列", 2
    if e20 > e60:
        return "多头排列", 0
    return "均线缠绕", 0


def format_htf_align_text(state, tf_label: str | None) -> str:
    if state == "数据缺失" or not state:
        return HTF_MISSING_TEXT
    tf = tf_label or ""
    if state == "空头排列":
        return f"高周期：空头排列（{tf} EMA20<EMA60）"
    if state == "多头排列":
        return f"高周期：非空头排列（{tf} 仍为多头排列）"
    if state == "均线缠绕":
        return f"高周期：非空头排列（{tf} 均线缠绕）"
    return HTF_MISSING_TEXT


def compute_htf_align(row: dict, df_htf=None, htf_ts=None, htf_bar_delta=None) -> dict:
    """Read-only HTF EMA20 vs EMA60 on the last already-closed higher-TF bar.

    Callers must pass an already-loaded frame and timestamp. This function never
    fetches market data and never calls is_4h_bullish / htf_bullish_at to veto.
    Close vs EMA20 does not change the classification.
    """
    tf_label = htf_align_tf_for_row(row, htf_bar_delta)
    missing = _empty_htf_align(tf_label=tf_label)
    if df_htf is None or len(df_htf) == 0 or htf_ts is None or htf_bar_delta is None:
        return missing
    if _htf_frame_mismatch(row, df_htf, tf_label):
        return missing
    # Prepare indicators on a copy if needed; never rewrite the caller's official price columns.
    work = df_htf
    if "ema20" not in df_htf.columns or "ema60" not in df_htf.columns:
        from hs_backtest import add_indicators
        work = _windowed_closed_copy(df_htf, htf_ts, htf_bar_delta, tf_label)
        if work is None or len(work) == 0:
            return missing
        work = add_indicators(work)
    idx = select_last_closed_htf_index(work, htf_ts, htf_bar_delta)
    if idx is None:
        return missing
    bar = work.iloc[idx]
    e20 = bar["ema20"] if "ema20" in work.columns else None
    e60 = bar["ema60"] if "ema60" in work.columns else None
    state, score = classify_htf_align(e20, e60)
    if state == "数据缺失":
        out = _empty_htf_align(tf_label=tf_label)
        out["htf_align_bar_open"] = _json_time(bar["dt"] if "dt" in work.columns else None)
        return out
    open_t = bar["dt"] if "dt" in work.columns else None
    close_t = None
    if open_t is not None:
        try:
            close_t = pd.Timestamp(open_t) + pd.Timedelta(htf_bar_delta)
        except (TypeError, ValueError):
            close_t = None
    open_t = _json_time(open_t)
    close_t = _json_time(close_t)
    return {
        "htf_align_state": state,
        "htf_align_tf": tf_label or "",
        "htf_align_score": score,
        "htf_align_text": format_htf_align_text(state, tf_label),
        "htf_align_ema20": _finite(e20),
        "htf_align_ema60": _finite(e60),
        "htf_align_bar_open": open_t,
        "htf_align_bar_close": close_t,
        "missing": False,
    }


def score_pattern_dimension(row: dict, df=None, htf_align=None) -> dict:
    ls_h = ls_high_of_preferred(row, df)
    rs_h = rs_high_of_row(row, df)
    head = head_high_of_row(row, df)
    y1, y2 = trough_lows(row, df)
    height = scoring_height(head, y1, y2)
    missing_prices = any(v is None for v in (ls_h, rs_h, head, y1, y2)) or height is None

    htf_score = None
    if htf_align is not None and not htf_align.get("missing") and htf_align.get("htf_align_score") is not None:
        htf_score = htf_align.get("htf_align_score")
    items = {
        "rs_below_ls": None if missing_prices else score_rs_below_ls(ls_h, rs_h, height),
        "head_above_shoulders": None if missing_prices else score_head_above_shoulders(head, ls_h, rs_h, height),
        "neck_angle": score_neck_angle(standard_angle_deg(row, df)),
        "time_span": score_time_span(row.get("v6_spans")),
        "htf_align": htf_score,
    }
    unfinished = []
    if missing_prices:
        # Whole dimension unfinished; do not put zeros into the total denominator.
        return {
            "score": None,
            "earned": None,
            "available": None,
            "items": items,
            "unfinished": ["形态"],
            "whole_unfinished": True,
            "height_used": height,
        }
    # Key prices exist: score finished items; unfinished items (angle / spans / rr if missing)
    # are excluded from this dimension's denominator, not faked as 0.
    earned = 0
    available = 0
    labels = {
        "rs_below_ls": "右肩低于左肩",
        "head_above_shoulders": "头高出两肩",
        "neck_angle": "颈线夹角",
        "time_span": "时间跨度",
        "htf_align": "高周期空头排列",
    }
    max_pts = {
        "rs_below_ls": 3,
        "head_above_shoulders": 2,
        "neck_angle": 1,
        "time_span": 2,
        "htf_align": 2,
    }
    for k, pts in items.items():
        if pts is None:
            unfinished.append(labels[k])
            continue
        earned += pts
        available += max_pts[k]
    if available <= 0:
        return {
            "score": None, "earned": None, "available": None,
            "items": items, "unfinished": unfinished or ["形态"],
            "whole_unfinished": True, "height_used": height,
        }
    return {
        "score": scale_dimension(earned, available),
        "earned": earned,
        "available": available,
        "items": items,
        "unfinished": unfinished,
        "whole_unfinished": False,
        "height_used": height,
    }


# --------------- dimension 2: volume (read T-15 conclusions only) ---------------

def _reb_unfinished_status(status) -> bool:
    if not status:
        return True
    s = str(status)
    return s in {
        "第一波未结束", "反扑未结束/无", "未核到/未结束", "未核到", "下降未结束",
    } or "未结束" in s or "未核到" in s


def score_volume_dimension(row: dict) -> dict:
    adv = row.get("volume_score_adv") or {}
    comps = (adv.get("comparisons") if isinstance(adv, dict) else None) or {}

    items = {}
    unfinished = []
    earned = 0
    available = 0

    # Item 1: VH < VL → 2 else 0; missing → unfinished
    row1 = comps.get("row1") or {}
    bonus1 = row1.get("bonus")
    if bonus1 is True:
        items["vh_lt_vl"] = 2
        earned += 2
        available += 2
    elif bonus1 is False:
        items["vh_lt_vl"] = 0
        available += 2
    else:
        vl = _finite(row.get("volume_advance_vl") if row.get("volume_advance_vl") is not None else (adv.get("vl") if adv else None))
        vh = _finite(row.get("volume_advance_vh") if row.get("volume_advance_vh") is not None else (adv.get("vh") if adv else None))
        if vl is None or vh is None:
            items["vh_lt_vl"] = None
            unfinished.append("头↑:左肩↑")
        else:
            items["vh_lt_vl"] = 2 if vh < vl else 0
            earned += items["vh_lt_vl"]
            available += 2

    # Item 2: VR < VH → 2 else 0
    row2 = comps.get("row2") or {}
    decay2 = row2.get("decay")
    if decay2 is True:
        items["vr_lt_vh"] = 2
        earned += 2
        available += 2
    elif decay2 is False:
        items["vr_lt_vh"] = 0
        available += 2
    else:
        vh = _finite(row.get("volume_advance_vh") if row.get("volume_advance_vh") is not None else (adv.get("vh") if adv else None))
        vr = _finite(row.get("volume_advance_vr") if row.get("volume_advance_vr") is not None else (adv.get("vr") if adv else None))
        if vh is None or vr is None:
            items["vr_lt_vh"] = None
            unfinished.append("头↑:右肩↑")
        else:
            items["vr_lt_vh"] = 2 if vr < vh else 0
            earned += items["vr_lt_vh"]
            available += 2

    # Item 3: V_RD > V_HD → 2 else 0
    row3 = comps.get("row3") or {}
    bonus3 = row3.get("bonus")
    if bonus3 is True:
        items["vrd_gt_vhd"] = 2
        earned += 2
        available += 2
    elif bonus3 is False:
        items["vrd_gt_vhd"] = 0
        available += 2
    else:
        vrd = _finite(row.get("volume_vrd") if row.get("volume_vrd") is not None else (adv.get("vrd") if adv else None))
        vhd = _finite(row.get("volume_advance_vhd") if row.get("volume_advance_vhd") is not None else (adv.get("vhd") if adv else None))
        if vrd is None or vhd is None:
            items["vrd_gt_vhd"] = None
            unfinished.append("右肩↓:头↓")
        else:
            items["vrd_gt_vhd"] = 2 if vrd > vhd else 0
            earned += items["vrd_gt_vhd"]
            available += 2

    # Item 4: rebound up. Confirmed complete first wave only.
    row4 = comps.get("row4") or {}
    reb_status = adv.get("reb_status") if adv else None
    vreb = _finite(adv.get("vreb")) if adv and reb_status == "confirmed" else None
    vr = _finite(adv.get("vr") if adv else row.get("volume_advance_vr"))
    reb_unfinished = (
        not adv
        or _reb_unfinished_status(reb_status)
        or reb_status not in {"confirmed"}
        or vreb is None
    )
    # Prefer comparisons: if row4 has a completed verdict (not unfinished/missing)
    r4v = str(row4.get("verdict") or "")
    if reb_unfinished or "未结束" in r4v or "未核到" in r4v or r4v in {"未核到/未结束", ""}:
        # If comparisons already scored a completed rebound, honour that.
        if "更健康" in r4v:
            items["reb_lt_vr"] = 2
            earned += 2
            available += 2
            reb_unfinished = False
        elif "危险" in r4v or "不小于" in r4v or (reb_status == "confirmed" and vreb is not None and vr is not None):
            if reb_status == "confirmed" and vreb is not None and vr is not None:
                items["reb_lt_vr"] = 2 if vreb < vr else 0
                earned += items["reb_lt_vr"]
                available += 2
                reb_unfinished = False
            elif "危险" in r4v or "不小于" in r4v:
                items["reb_lt_vr"] = 0
                available += 2
                reb_unfinished = False
            else:
                items["reb_lt_vr"] = None
                unfinished.append(UNFINISHED_REB_UP)
        else:
            items["reb_lt_vr"] = None
            unfinished.append(UNFINISHED_REB_UP)
    else:
        if vreb is not None and vr is not None:
            items["reb_lt_vr"] = 2 if vreb < vr else 0
        elif "更健康" in r4v:
            items["reb_lt_vr"] = 2
        else:
            items["reb_lt_vr"] = 0
        earned += items["reb_lt_vr"]
        available += 2

    # Item 5: post-rebound down average. Low confirmed AND avg strictly > both.
    row5 = comps.get("row5") or {}
    dn_unfinished = bool(row5.get("unfinished")) or not adv or _reb_unfinished_status(adv.get("reb_dn_status") if adv else None) or _reb_unfinished_status(reb_status)
    # If first wave unfinished, this item is also unfinished (spec).
    if items.get("reb_lt_vr") is None and UNFINISHED_REB_UP in unfinished:
        dn_unfinished = True
    if dn_unfinished or "未结束" in str(row5.get("verdict") or "") or "未核到" in str(row5.get("verdict") or ""):
        # Honour a completed conclusion only when comparisons say it is not unfinished.
        if row5.get("unfinished") is False and row5.get("bonus") is True:
            items["reb_dn_avg"] = 2
            earned += 2
            available += 2
            dn_unfinished = False
        elif row5.get("unfinished") is False and row5.get("bonus") is False:
            items["reb_dn_avg"] = 0
            available += 2
            dn_unfinished = False
        else:
            items["reb_dn_avg"] = None
            unfinished.append(UNFINISHED_REB_DN)
    else:
        if row5.get("bonus") is True:
            items["reb_dn_avg"] = 2
        else:
            items["reb_dn_avg"] = 0
        earned += items["reb_dn_avg"]
        available += 2

    if available <= 0:
        return {
            "score": None, "earned": None, "available": None,
            "items": items, "unfinished": unfinished or ["量能"],
            "whole_unfinished": True,
            "finished_item_count": 0,
        }
    finished_count = sum(1 for v in items.values() if v is not None)
    return {
        "score": scale_dimension(earned, available),
        "earned": earned,
        "available": available,
        "items": items,
        "unfinished": unfinished,
        "whole_unfinished": False,
        "finished_item_count": finished_count,
    }


# --------------- dimensions 3–4: RSI / MACD ---------------

def _pivot_conf(row: dict, df=None) -> dict:
    conf = row.get("_pivot_conf")
    if isinstance(conf, dict) and conf.get("pivots"):
        return conf
    if df is None:
        return {}
    try:
        import scan_15m as SC
        L, H, R = int(row["L"]), int(row["H"]), int(row["R"])
        return SC.pivot_confirmation(df, L, H, R)
    except Exception:
        return {}


def _pivot_price(pivots, key):
    p = (pivots or {}).get(key) or {}
    return _finite(p.get("price"))


def _pivot_ind(pivots, key, ind):
    p = (pivots or {}).get(key) or {}
    return _finite(p.get(ind))


def score_indicator_dimension(row: dict, df=None, *, kind: str) -> dict:
    """kind='rsi' uses RSI14 peaks; kind='hist' uses MACD hist (12,26,9). Same 6+4 structure."""
    ind = "rsi" if kind == "rsi" else "hist"
    dim_name = "RSI" if kind == "rsi" else "MACD"
    conf = _pivot_conf(row, df)
    pivots = (conf or {}).get("pivots") or {}
    ls_i = _pivot_ind(pivots, "LS", ind)
    h_i = _pivot_ind(pivots, "H", ind)
    rs_i = _pivot_ind(pivots, "RS", ind)
    if ls_i is None or h_i is None or rs_i is None:
        return {
            "score": None, "earned": None, "available": None,
            "items": {"head_vs_ls": None, "rs_vs_head": None},
            "unfinished": [dim_name],
            "whole_unfinished": True,
        }

    ls_px = _pivot_price(pivots, "LS")
    h_px = _pivot_price(pivots, "H")
    rs_px = _pivot_price(pivots, "RS")
    if h_px is None:
        h_px = head_high_of_row(row, df)
    if ls_px is None:
        ls_px = ls_high_of_preferred(row, df)
    if rs_px is None:
        rs_px = rs_high_of_row(row, df)

    # Head vs LS: price new high and indicator lower (divergence) → 6 else 0.
    # Match existing div[kind] when available, but still require 价新高.
    price_new_high = (h_px is not None and ls_px is not None and h_px > ls_px)
    if h_px is None or ls_px is None:
        # Cannot confirm 价新高; do not fake a 0 for a missing input — whole dim unfinished? 
        # Spec: missing indicator readings → unfinished. Missing prices: treat as unfinished
        # rather than inventing 0.
        return {
            "score": None, "earned": None, "available": None,
            "items": {"head_vs_ls": None, "rs_vs_head": None},
            "unfinished": [dim_name],
            "whole_unfinished": True,
        }
    div_map = (conf or {}).get("div") or {}
    div_flag = div_map.get(ind)
    if price_new_high and h_i < ls_i:
        head_pts = 6
    else:
        head_pts = 0
    # Consistency with div['rsi']/div['hist'] when both prices and readings exist:
    # div is bool(b < a) at H vs LS, which is the indicator half. Combined with 价新高.

    # RS vs head: 4 decay / 2 flat / 0 stronger. Never call a weaker RS a divergence.
    # If RS price is not below the head, still 4/2/0 by indicator strength.
    if h_i == rs_i:
        rs_pts = 2
    elif rs_i < h_i:
        rs_pts = 4
    else:
        rs_pts = 0

    earned = head_pts + rs_pts
    return {
        "score": scale_dimension(earned, 10),
        "earned": earned,
        "available": 10,
        "items": {"head_vs_ls": head_pts, "rs_vs_head": rs_pts},
        "unfinished": [],
        "whole_unfinished": False,
        "price_new_high": price_new_high,
        "rs_price_below_head": (rs_px is not None and h_px is not None and rs_px < h_px),
        "called_divergence_on_rs": False,
        "div_flag": div_flag,
    }


# --------------- totals / placeholder ---------------

def placeholder_tier(total, denom, any_dim_unfinished: bool) -> str:
    if any_dim_unfinished:
        return "暂不标"
    if total is None or denom is None:
        return "暂不标"
    # Only apply 28 / 16 cuts when all four dimensions are scaled (denom == 40).
    if denom != 40:
        return "暂不标"
    if total >= 28:
        return "高"
    if total >= 16:
        return "中"
    return "低"


def format_score_text(pattern, volume, rsi, macd, total, denom, tier, volume_unfinished, any_dim_unfinished) -> str:
    def dim_tok(label, res):
        if res is None or res.get("whole_unfinished") or res.get("score") is None:
            return f"{label} 未评完"
        return f"{label} { _fmt_score(res['score']) }"

    vol_tok = dim_tok("量能", volume)
    if volume and not volume.get("whole_unfinished") and volume.get("unfinished"):
        # Recommended: 量能 6.5（前 3 项已评；反扑↑、反扑后↓未结束，未计入）
        n_fin = volume.get("finished_item_count")
        uns = [u for u in volume.get("unfinished") or [] if u]
        uns_txt = "、".join(uns)
        if n_fin:
            vol_tok = (
                f"量能 { _fmt_score(volume['score']) }"
                f"（前 {n_fin} 项已评；{uns_txt}未结束，未计入）"
            )
        else:
            vol_tok = f"量能 { _fmt_score(volume['score']) }（{uns_txt}未结束，未计入）"

    if any_dim_unfinished:
        tier_txt = "暂不标（有维未评完，未锁）"
    else:
        tier_txt = f"{tier}（未锁）"

    # User-facing score text is score100 only. Never emit a /40 total.
    _ = (pattern, volume, rsi, macd, total, denom, tier_txt, vol_tok)
    return ""


def _fmt_score(x):
    if x is None:
        return "—"
    # Drop trailing .0 for integers, keep .5
    v = float(x)
    if v == int(v):
        return str(int(v))
    return f"{v:.1f}"


def _fmt_denom(x):
    if x is None:
        return "—"
    v = float(x)
    if v == int(v):
        return str(int(v))
    return f"{v:.1f}"


def compute_four_dim(row: dict, df=None, df_htf=None, htf_ts=None, htf_bar_delta=None) -> dict:
    htf_align = compute_htf_align(row, df_htf=df_htf, htf_ts=htf_ts, htf_bar_delta=htf_bar_delta)
    pattern = score_pattern_dimension(row, df, htf_align=htf_align)
    volume = score_volume_dimension(row)
    rsi = score_indicator_dimension(row, df, kind="rsi")
    macd = score_indicator_dimension(row, df, kind="hist")

    dims = [("形态", pattern), ("量能", volume), ("RSI", rsi), ("MACD", macd)]
    finished = [(n, d) for n, d in dims if not d.get("whole_unfinished") and d.get("score") is not None]
    unfinished = []
    for n, d in dims:
        if d.get("whole_unfinished") or d.get("score") is None:
            unfinished.append(n)
        else:
            for item in d.get("unfinished") or []:
                unfinished.append(item)

    any_dim_unfinished = len(finished) < 4
    if not finished:
        total, denom = None, None
        tier = "暂不标"
    else:
        total = sum(d["score"] for _, d in finished)
        denom = 10 * len(finished)
        tier = placeholder_tier(total, denom, any_dim_unfinished)

    text = format_score_text(
        pattern, volume, rsi, macd, total, denom, tier,
        volume.get("unfinished") if volume else [],
        any_dim_unfinished,
    )
    return {
        "four_dim_pattern": None if pattern.get("whole_unfinished") else pattern.get("score"),
        "four_dim_volume": None if volume.get("whole_unfinished") else volume.get("score"),
        "four_dim_rsi": None if rsi.get("whole_unfinished") else rsi.get("score"),
        "four_dim_macd": None if macd.get("whole_unfinished") else macd.get("score"),
        "four_dim_total": total,
        "four_dim_total_denom": denom,
        "four_dim_placeholder_tier": tier,
        "four_dim_tier_locked": False,
        "four_dim_unfinished": unfinished,
        "four_dim_score_text": text,
        "four_dim_pattern_items": pattern.get("items"),
        "four_dim_volume_items": volume.get("items"),
        "four_dim_rsi_items": rsi.get("items"),
        "four_dim_macd_items": macd.get("items"),
        "four_dim_peak_span_ratios": peak_span_ratios(row),
        "htf_align_state": htf_align.get("htf_align_state"),
        "htf_align_tf": htf_align.get("htf_align_tf"),
        "htf_align_score": htf_align.get("htf_align_score"),
        "htf_align_text": htf_align.get("htf_align_text"),
        "htf_align_ema20": htf_align.get("htf_align_ema20"),
        "htf_align_ema60": htf_align.get("htf_align_ema60"),
        "htf_align_bar_open": htf_align.get("htf_align_bar_open"),
        "htf_align_bar_close": htf_align.get("htf_align_bar_close"),
        "_htf_align": htf_align,
        "_pattern": pattern,
        "_volume": volume,
        "_rsi": rsi,
        "_macd": macd,
        "_any_dim_unfinished": any_dim_unfinished,
    }


# --------------- comparison stop (display only) ---------------

def compute_alt_stop(row: dict, df=None) -> dict:
    ls_h = ls_high_of_preferred(row, df)
    rs_h = rs_high_of_row(row, df)
    atr = break_bar_atr(row, df)
    head = head_high_of_row(row, df)
    entry = _finite(row.get("official_entry"))
    t1 = _finite(row.get("target_1h") if row.get("target_1h") is not None else row.get("tp1"))
    official_stop = _finite(row.get("stop"))

    missing = []
    if ls_h is None:
        missing.append("缺左肩高")
    if rs_h is None:
        missing.append("缺右肩高")
    if atr is None or atr <= 0:
        missing.append("缺破位棒ATR")

    if missing:
        reason = "、".join(missing)
        text = f"{ALT_MISSING_PREFIX}（{reason}），未编造。"
        return {
            "alt_stop": None,
            "alt_stop_anchor": None,
            "alt_stop_atr": atr if atr is not None and atr > 0 else None,
            "alt_stop_rr": None,
            "alt_stop_rr_below_min": None,
            "alt_stop_vs_head": None,
            "alt_stop_vs_head_dist": None,
            "alt_position_factor": None,
            "alt_stop_missing": True,
            "alt_stop_missing_reason": reason,
            "alt_stop_text": text,
            "alt_stop_official_crosscheck_delta": None,
        }

    alt = max(ls_h, rs_h) + 1.0 * atr
    if ls_h > rs_h:
        anchor = "左肩高"
    elif rs_h > ls_h:
        anchor = "右肩高"
    else:
        anchor = "左右肩等高"

    # Cross-check official stop ≈ RS high + 0.5 × same ATR. Do not change official stop.
    expected_official = rs_h + 0.5 * atr
    delta = None
    if official_stop is not None:
        delta = official_stop - expected_official

    # Comparison RR
    rr = None
    rr_below = None
    rr_missing = False
    if entry is None or t1 is None:
        rr_missing = True
    else:
        denom = alt - entry
        if denom is None or (not math.isfinite(denom)) or denom <= 0:
            rr_missing = True
        else:
            rr = (entry - t1) / denom
            if not math.isfinite(rr):
                rr = None
                rr_missing = True
            else:
                rr_below = bool(rr < 1.0)

    # vs head
    vs_head = None
    vs_dist = None
    vs_head_missing = False
    if head is None:
        vs_head_missing = True
    else:
        vs_dist = alt - head  # positive if above head
        if alt < head:
            vs_head = "下方"
            vs_dist = head - alt
        elif alt == head:
            vs_head = "等高"
            vs_dist = 0.0
        else:
            vs_head = "上方"
            vs_dist = alt - head

    # Position factor (display only)
    factor = None
    factor_missing = False
    if official_stop is None or entry is None:
        factor_missing = True
    else:
        off_dist = official_stop - entry
        alt_dist = alt - entry
        if off_dist is None or alt_dist is None or (not math.isfinite(off_dist)) or (not math.isfinite(alt_dist)) or alt_dist <= 0 or off_dist <= 0:
            factor_missing = True
        else:
            factor = _round_factor(off_dist / alt_dist)

    # Body
    parts = [
        f"{ALT_PREFIX}{fmt_px(alt)}（锚点：{anchor}）"
    ]
    if rr_missing or rr is None:
        parts.append("对照盈亏比 缺数据（按官方入场与官方TP1）")
    else:
        rr_bit = f"对照盈亏比 {fmt_rr(rr)}"
        if rr_below:
            rr_bit += "，对照盈亏比不足 1.0"
        rr_bit += "（按官方入场与官方TP1）"
        parts.append(rr_bit)
    if vs_head_missing:
        parts.append("对照止损相对头部缺数据")
    elif vs_head == "下方":
        parts.append(f"对照止损仍在头部下方，距头高 {fmt_px(vs_dist)}")
    elif vs_head == "等高":
        parts.append("对照止损与头部等高")
    else:
        parts.append(
            f"对照止损已高于头部，距头高 {fmt_px(vs_dist)}（这不是把官方止损改到头部）"
        )
    if factor_missing or factor is None:
        parts.append("若用对照止损，建议仓位比例缺数据（建议风险仍 0.5%，不自动调仓）")
    else:
        parts.append(
            f"若用对照止损，建议仓位约为官方仓位的 {factor:.2f} 倍"
            f"（建议风险仍 0.5%，不自动调仓）"
        )
    text = "；".join(parts) + "。"
    # The first segment already contains a closing? We join with '；' and end with '。'
    # ALT_PREFIX line shouldn't already end with a period before join.
    if text.endswith("。。"):
        text = text[:-1]

    return {
        "alt_stop": alt,
        "alt_stop_anchor": anchor,
        "alt_stop_atr": atr,
        "alt_stop_rr": rr,
        "alt_stop_rr_below_min": rr_below,
        "alt_stop_vs_head": vs_head if not vs_head_missing else None,
        "alt_stop_vs_head_dist": None if vs_head_missing else vs_dist,
        "alt_position_factor": factor,
        "alt_stop_missing": False,
        "alt_stop_missing_reason": None,
        "alt_stop_text": text,
        "alt_stop_official_crosscheck_delta": delta,
        "alt_stop_vs_head_missing": vs_head_missing,
    }


# --------------- note insertion ---------------

_ANNOT_BLOCK_RE = re.compile(
    r"(?:\n|\s)*"
    r"(?:"
    r"四维打分（只标注，不挡通知，切档未锁）：.*?(?=对照止损|头↑\s*:\s*左肩|$)"
    r"|"
    r"对照止损缺数据.*?未编造。"
    r"|"
    r"对照止损（不是官方止损；官方止损仍为右肩高\+0\.5×破位棒ATR）：.*?(?=头↑\s*:\s*左肩|$)"
    r")",
    re.S,
)


def strip_previous_annotation(note: str) -> str:
    if not note:
        return note or ""
    text = note
    # Remove known annotation blocks, possibly multiline, leaving surrounding text.
    # Repeat a conservative line-based strip.
    lines = text.splitlines()
    kept = []
    skipping = False
    for line in lines:
        s = line.strip()
        if any(s.startswith(p) for p in _ANNOTATION_STARTS):
            skipping = True
            continue
        if skipping:
            # Continuation of a wrapped annotation (our blocks are usually 1–2 lines).
            # Stop skipping when we hit volume body or a blank-then-other content
            # that is clearly not our wording.
            if s.startswith("头↑") or s.startswith("对照，峰位") or "量能" in s[:8] and "四维" not in s:
                skipping = False
                kept.append(line)
                continue
            if s.startswith("形态质量：") or s.startswith("资格："):
                skipping = False
                kept.append(line)
                continue
            # If the line is a continuation of alt-stop / score (no new section), drop it.
            if s and not s.startswith("对照") and "对照止损" not in s and "四维" not in s and "占位档" not in s and "建议仓位" not in s:
                skipping = False
                kept.append(line)
                continue
            continue
        kept.append(line)
    out = "\n".join(kept)
    # Also collapse leftover doubled spaces around removed blocks on a single line.
    for p in _ANNOTATION_STARTS:
        if p in out:
            # Fallback: cut from the prefix to the next volume / end.
            idx = out.find(p)
            rest = out[idx:]
            # find volume start in rest
            cut_end = len(out)
            for marker in ("头↑ : 左肩↑", "头↑:左肩↑", "\n头↑"):
                m = rest.find(marker)
                if m >= 0:
                    cut_end = idx + m
                    break
            out = (out[:idx] + out[cut_end:]).strip()
    return out.strip()


def insert_annotation(note: str, annotation: str, *, quality_text: str | None, volume_text: str | None) -> str:
    note = strip_previous_annotation(note or "")
    annotation = (annotation or "").strip()
    if not annotation:
        return note

    vol = (volume_text or "").strip()
    qual = (quality_text or "").strip()

    if vol and vol in note:
        pre, post = note.split(vol, 1)
        pre = pre.rstrip()
        return (pre + "\n" + annotation + "\n" + vol + post).strip()

    if qual and qual in note:
        idx = note.find(qual) + len(qual)
        return (note[:idx].rstrip() + "\n" + annotation + note[idx:]).strip()

    # After the 形态质量 sentence if present as a raw prefix.
    m = re.search(r"形态质量：[^\n]*", note)
    if m:
        idx = m.end()
        return (note[:idx].rstrip() + "\n" + annotation + note[idx:]).strip()

    # No quality sentence: after status/disclaimer, before volume (already handled),
    # otherwise append (end of status/disclaimer).
    if note:
        return (note.rstrip() + "\n" + annotation).strip()
    return annotation


def _annotation_block(score_text: str, htf_text: str, alt_text: str) -> str:
    parts = [t.strip() for t in (score_text, htf_text, alt_text) if t and str(t).strip()]
    return "\n".join(parts)


# --------------- public attach ---------------

def _clear_fields(row: dict) -> None:
    empty = empty_annotation_fields()
    for k, v in empty.items():
        row[k] = v
    for k in INTERNAL_KEYS:
        row[k] = None


def _guard_forbidden(before: dict, after: dict) -> None:
    for k in FORBIDDEN_WRITE:
        if k in before or k in after:
            if before.get(k) != after.get(k):
                # Restore and refuse to keep the write.
                after[k] = before.get(k)


def attach_score_and_alt_stop(row: dict, df=None, df_htf=None, htf_ts=None, htf_bar_delta=None) -> dict:
    """Annotate an already-built scan row. Never vetoes, never changes official fields.

    Call AFTER VAO.attach_to_row so volume segments already exist. Idempotent.
    Callers must pass an already-loaded HTF frame and timestamp; this function
    never fetches market data. Missing HTF input is annotated as 数据缺失 (item
    excluded from the pattern-dimension denominator), not scored as 0, and never
    treated as a bullish veto.
    """
    if not isinstance(row, dict):
        return row
    snapshot = {k: row.get(k) for k in FORBIDDEN_WRITE}

    if not in_scope(row):
        # Leave four-dim and comparison empty; do not invent; do not rewrite note
        # except to strip a stale annotation if this row was re-tagged out of scope.
        stale = (row.get("four_dim_score_text") or row.get("alt_stop_text"))
        if stale:
            if row.get("note"):
                row["note"] = strip_previous_annotation(row["note"])
            if row.get("notify_body"):
                row["notify_body"] = strip_previous_annotation(row["notify_body"])
        _clear_fields(row)
        _guard_forbidden(snapshot, row)
        return row

    scores = compute_four_dim(
        row, df, df_htf=df_htf, htf_ts=htf_ts, htf_bar_delta=htf_bar_delta,
    )
    alt = compute_alt_stop(row, df)

    for k in PAYLOAD_KEYS + INTERNAL_KEYS:
        if k in scores:
            row[k] = scores[k]
        if k in alt:
            row[k] = alt[k]

    block = _annotation_block(
        scores.get("four_dim_score_text") or "",
        scores.get("htf_align_text") or "",
        alt.get("alt_stop_text") or "",
    )
    qual = row.get("pattern_quality_text") or ""
    vol = row.get("volume_advance_text") or ""
    if row.get("note") is not None or block:
        row["note"] = insert_annotation(row.get("note") or "", block, quality_text=qual, volume_text=vol)
    if row.get("notify_body") is not None or row.get("note"):
        # Keep notify_body aligned with note when the row already carries a body,
        # or when we just wrote a note. Do not create a body-only path that bypasses note.
        if row.get("notify_body"):
            row["notify_body"] = insert_annotation(
                row.get("notify_body") or "", block, quality_text=qual, volume_text=vol
            )
        else:
            row["notify_body"] = row.get("note") or ""

    _guard_forbidden(snapshot, row)
    return row
