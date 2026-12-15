"""IHS long notify-entry gate — mirror of neck_slope_priority + five_wave for short.

Locks (must match short current production):
  NECK_STANDARD_ANGLE_BAND = (-6.0, +6.0) inclusive after round-to-0.1°
  S2_NOTIFY_GATE_ENABLED = False  (never open S2 as notify hard gate)
  Head-span audit retained for display; NOT a notify veto
  Case-乙 mirror: confirmed 5th-wave low not below 3rd → that low IS RS;
    do not withhold a neck-break solely to wait for a confirmed rebound high
  Case-甲 mirror (T-33 顾问复验): 五浪已低于第三浪低点 → 通知结构应为
    第三浪左肩 + 第五浪头 + 五浪之后回落右肩；本行不是该套则 blocks / 不放行
    （本候选最小可用：拦错套 + 审计字段；完整改写行留待后续）
  Volume / RSI / MACD / unfinished five-wave must NOT veto an already-qualified
    case-乙 neck break (五浪只用来认准肩)

观望 never enters review. Notify-only; never places orders.
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

_HERE = Path(__file__).resolve().parent
_RS = _HERE.parent / "research"
for _p in (_HERE, _RS):
    s = str(_p)
    if s in sys.path:
        sys.path.remove(s)
    sys.path.insert(0, s)

import neck_slope_priority as NSP  # noqa: E402
import five_wave_notify_gate as FWG  # noqa: E402
import ihs_v6_core as I6  # noqa: E402
import ihs_same_hr_ls as IHLS  # noqa: E402

S2_NOTIFY_GATE_ENABLED = False  # lock: must stay False on long side too
NECK_STANDARD_ANGLE_BAND = NSP.NECK_STANDARD_ANGLE_BAND  # (-6.0, 6.0)
NECK_BREAK_NOTIFY_STATUSES = NSP.NECK_BREAK_NOTIFY_STATUSES

CASE_YI = FWG.CASE_YI
CASE_JIA = FWG.CASE_JIA
CASE_INCOMPLETE = FWG.CASE_INCOMPLETE
CASE_UNKNOWN = FWG.CASE_UNKNOWN
AUDIT_KEY = FWG.AUDIT_KEY  # "notify_structure_gate"
ENTRY_FRESH_BARS = 24  # mirror short scan_15m.ENTRY_FRESH_BARS (15m scale)
FAR_STATUS = "已破位·远离·不追多"
FAR_KIND = "far"


def _finite(x):
    if x is None:
        return None
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return v if math.isfinite(v) else None


def _idx(x):
    v = _finite(x)
    return None if v is None else int(v)


def standard_pattern_height_ihs(head_low, left_peak_px, right_peak_px):
    """max(peaks) - head_low. None if inputs missing. Mirror of short valleys form."""
    hl = _finite(head_low)
    y1 = _finite(left_peak_px)
    y2 = _finite(right_peak_px)
    if hl is None or y1 is None or y2 is None:
        return None
    return max(y1, y2) - hl


def standard_neck_angle_deg_ihs(lt, y1, rt, y2, head_low, params=None):
    """IHS standard neck angle (mirrored definition). Upward tilt of the peak-neck is positive.

    Same P/Q/A lock as short. Height = max(y1,y2) - head_low.
    """
    p, q, a = NSP.standard_angle_params(params)
    lt_i, rt_i = _finite(lt), _finite(rt)
    y1_v, y2_v = _finite(y1), _finite(y2)
    hgt = standard_pattern_height_ihs(head_low, y1_v, y2_v)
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


def rounded_standard_neck_angle_deg_ihs(lt, y1, rt, y2, head_low, params=None):
    return NSP.round_to_tenth_deg(
        standard_neck_angle_deg_ihs(lt, y1, rt, y2, head_low, params=params)
    )


def standard_angle_in_band(theta, band=None) -> bool:
    lo, hi = NSP.standard_angle_band(band)
    rounded = NSP.round_to_tenth_deg(theta)
    if rounded is None:
        return True
    return lo <= rounded <= hi


def head_span_gate_audit(spans, multiple=FWG.HEAD_SPAN_MAX_MULTIPLE) -> dict:
    """Display/audit only. Must NOT veto notify (short current rule mirrored)."""
    return FWG.head_span_gate(spans, multiple=multiple)


def five_wave_points_ihs(high, low, unit, p0, end=None, k=None) -> dict:
    """Five-wave points on IHS (lows) via flip → short five_wave_points."""
    fh, fl = I6.flip_hl(high, low)
    return FWG.five_wave_points(fh, fl, unit, p0, end=end, k=k)


def case_yi_rs_is_w5_low(waves: dict) -> bool:
    """情形乙镜像：已确认第五浪低点且未低于第三浪低点 → 该低点即右肩。"""
    if not isinstance(waves, dict):
        return False
    if waves.get("case") != CASE_YI:
        return False
    return waves.get("w5") is not None


def _row_indices_ihs(row) -> dict:
    out = {}
    for k in ("L", "H", "R", "lt", "rt"):
        out[k] = _idx(row.get(k))
    out["p0"] = _idx(row.get("five_wave_p0"))
    if out["p0"] is None:
        out["p0"] = _idx(row.get("v6_ls_start"))
    if out["p0"] is None:
        out["p0"] = _idx(row.get("p0"))
    out["t"] = _idx(row.get("break_i"))
    if out["t"] is None:
        out["t"] = _idx(row.get("t"))
    if out["t"] is None:
        out["t"] = _idx(row.get("first_break_t"))
    return out


def evaluate_ihs_row(row, df) -> dict:
    """IHS structure audit mirroring short five_wave_notify_gate.evaluate_row.

    Minimal viable 情形甲: if case is 情形甲 and this row is NOT the third-wave
    left-shoulder suite (L==w3 and H==w5), block notify (拦错套). Full price
    rewrite of the third-wave suite is deferred; audit fields record the miss.
    """
    import hs_shoulder_v3_core as V

    audit = dict(
        spec="T-33 IHS mirror of 20261204 five-wave notify gate; case-甲=拦错套 MVP",
        evaluated=False,
        angle_rounded=None,
        angle_passes=True,
        row_span_gate=None,
        wave_case=CASE_UNKNOWN,
        waves=None,
        row_ls_wave=None,
        jia_match=False,
        jia_structure=None,
        notify_structure="row",
        rewrite_to_jia=False,
        blocks=[],
        passes=True,
        note=None,
        side="long",
        pattern="ihs",
    )
    if not isinstance(row, dict) or df is None or not len(df):
        return audit

    high = df["high"].to_numpy(dtype=float)
    low = df["low"].to_numpy(dtype=float)
    atrv = df["atr"].to_numpy(dtype=float) if "atr" in df.columns else None
    unit = V.unit_series(atrv) if atrv is not None else np.full(len(high), np.nan)
    ix = _row_indices_ihs(row)
    audit["indices"] = ix

    theta = row.get("neck_standard_angle_deg")
    if theta is None and all(k in row for k in ("lt", "y1", "rt", "y2", "head_low")):
        theta = rounded_standard_neck_angle_deg_ihs(
            row["lt"], row["y1"], row["rt"], row["y2"], row["head_low"]
        )
    audit["angle_rounded"] = NSP.round_to_tenth_deg(theta) if theta is not None else None
    if audit["angle_rounded"] is not None:
        audit["angle_passes"] = bool(standard_angle_in_band(audit["angle_rounded"]))

    rsg = head_span_gate_audit(row.get("v6_spans") or row.get("spans"))
    audit["row_span_gate"] = rsg

    p0 = ix.get("p0")
    waves = None
    # T-33 顾问复验 R3：五浪结构门截到破位棒 t（含）。破位之后的 K 线不得改判
    # 情形甲/乙/未完成。优先用 five_wave_points 的 end 参数（不改短边文件）。
    t_break = ix.get("t")
    wave_end = None
    if t_break is not None and 0 <= int(t_break) <= len(high) - 1:
        wave_end = int(t_break)
    audit["wave_eval_end"] = wave_end
    audit["wave_eval_asof"] = "break_bar_inclusive" if wave_end is not None else "frame_last_bar"
    if p0 is None:
        audit["note"] = "缺 p0：五浪情形不判定，不发明否决"
    else:
        try:
            waves = five_wave_points_ihs(high, low, unit, int(p0), end=wave_end)
            audit["waves"] = waves
            audit["wave_case"] = waves.get("case", CASE_UNKNOWN) if waves else CASE_UNKNOWN
        except Exception as exc:
            audit["note"] = f"五浪点失败: {type(exc).__name__}: {exc}"
            waves = None
    audit["evaluated"] = True

    L = ix.get("L")
    H_row = ix.get("H")
    if waves is not None and L is not None:
        if waves.get("w1") is not None and int(L) == int(waves["w1"]):
            audit["row_ls_wave"] = "第一浪"
        elif waves.get("w3") is not None and int(L) == int(waves["w3"]):
            audit["row_ls_wave"] = "第三浪"
        else:
            audit["row_ls_wave"] = "其他"

    row_blocks = []
    if not audit["angle_passes"]:
        row_blocks.append("夹角超出 [-6.0°, +9.0°]")
    audit["row_blocks"] = row_blocks
    audit["row_span_note"] = (
        "头跨度超过左右较大者的 2 倍（仅展示，不否决）"
        if (rsg.get("evaluated") and not rsg.get("passes")) else None
    )

    blocks = list(row_blocks)
    wave_blocks = []
    case = audit["wave_case"]
    L_row = ix.get("L")

    jia_match = False
    if case == CASE_JIA and waves is not None and L_row is not None and H_row is not None \
            and waves.get("w3") is not None and waves.get("w5") is not None:
        jia_match = int(L_row) == int(waves["w3"]) and int(H_row) == int(waves["w5"])
    audit["jia_match"] = bool(jia_match)

    if case == CASE_JIA and not jia_match:
        # 情形甲镜像：通知结构 = 左肩第三浪、头部第五浪、右肩五浪之后回落。
        # MVP：本行不是这套 → 拦错套（不退回第一浪左肩凑通知）。完整改写留待后续。
        audit["notify_structure"] = None
        audit["jia_structure"] = dict(
            L=waves.get("w3") if waves else None,
            H=waves.get("w5") if waves else None,
            R=None,
            passes=False,
            reasons=["IHS 情形甲最小可用：仅拦错套，未做第三浪套完整改写"],
            mvp_block_only=True,
        )
        wave_blocks.append(
            "情形甲（五浪已低于三浪）：本行不是第三浪左肩套，不作通知结构；"
            "不改用另一种浪型硬套，不退回第一浪左肩"
        )
    elif case == CASE_INCOMPLETE and audit["row_ls_wave"] == "第一浪" and waves is not None \
            and waves.get("w3") is not None and H_row is not None \
            and int(H_row) == int(waves["w3"]):
        audit["notify_structure"] = None
        wave_blocks.append(
            "五浪未完成：不得提前按情形乙把第一浪定为左肩、第三浪定为头部通知"
        )
    elif case == CASE_JIA and jia_match:
        audit["notify_structure"] = "row"  # already the third-wave suite
    elif case == CASE_YI:
        audit["notify_structure"] = "row"

    audit["wave_blocks"] = wave_blocks
    audit["blocks"] = blocks + wave_blocks
    audit["passes"] = not audit["blocks"]
    return audit


def attach_ihs_structure_gate(row, df) -> dict:
    """Attach notify_structure_gate audit onto an IHS detect row. Never raises."""
    if not isinstance(row, dict):
        return row
    try:
        audit = evaluate_ihs_row(row, df)
        row[AUDIT_KEY] = audit
        if audit.get("row_ls_wave") is not None:
            row["row_ls_wave"] = audit["row_ls_wave"]
    except Exception as exc:
        row[AUDIT_KEY] = dict(
            evaluated=False, passes=True, blocks=[],
            error=f"{type(exc).__name__}: {exc}",
            side="long", pattern="ihs",
        )
    return row


def row_age_bars(row):
    """age = (frame_len-1) - t. Prefer explicit row['age']; else derive from frame_len."""
    a = _finite(row.get("age"))
    if a is None:
        a = _finite(row.get("age_bars"))
    if a is None:
        n = _finite(row.get("frame_len"))
        t = _idx(row.get("break_i"))
        if t is None:
            t = _idx(row.get("t"))
        if n is not None and t is not None:
            a = (n - 1) - t
    return a


def is_far_or_stale_ihs(row) -> bool:
    """远离 / 超新鲜窗：kind=far、status=已破位·远离·不追多，或 age > max_age_bars。

    Mirror short scan_15m: age_bars > ENTRY_FRESH_BARS → skip.
    row['max_age_bars'] None (explicitly stored by detect) disables the age check.
    """
    if not isinstance(row, dict):
        return False
    if row.get("kind") == FAR_KIND or row.get("status") == FAR_STATUS:
        return True
    if "max_age_bars" in row:
        limit = _finite(row.get("max_age_bars"))
    else:
        limit = float(ENTRY_FRESH_BARS)
    if limit is None:
        return False
    age = row_age_bars(row)
    return bool(age is not None and age > limit)


def may_enter_ihs_neck_break_notify_review(row, band=None) -> bool:
    """Whether an IHS long row may enter neck-break notify review.

    Gates: status not 观望; rounded standard angle in [-6,+9];
    case-乙 unfinished-five-wave must NOT block when w5 low is confirmed and not
    below w3. Case-甲 wrong suite blocks. Head-span hard gate is NOT applied
    (display only). S2 never gates. Volume/RSI/MACD never gate here.
    """
    if not isinstance(row, dict):
        return False
    if row.get("status") == "观望":
        return False
    if row.get("status") == "不合格" or row.get("kind") == "hard_fail":
        return False
    # t505：官方计划盈亏比（回踩颈线入场）< 1 不通知；含边界 RR_MIN=1.0
    if row.get("watch_rr_ok") is False:
        return False
    rr = row.get("rr_est")
    if rr is not None:
        try:
            if float(rr) < 1.0:
                return False
        except (TypeError, ValueError):
            pass
    # 远离 / 超新鲜窗：不得进入通知审核（T-33 顾问复验 R3）。
    if is_far_or_stale_ihs(row):
        return False
    if S2_NOTIFY_GATE_ENABLED:
        # Defensive: long side must never open this.
        return False

    theta = row.get("neck_standard_angle_deg")
    if theta is None and all(k in row for k in ("lt", "y1", "rt", "y2", "head_low")):
        theta = rounded_standard_neck_angle_deg_ihs(
            row["lt"], row["y1"], row["rt"], row["y2"], row["head_low"]
        )
    if theta is not None and not standard_angle_in_band(theta, band):
        return False

    # Head span: audit only — explicitly do not veto.
    spans = row.get("v6_spans") or row.get("spans")
    if spans is not None:
        _ = head_span_gate_audit(spans)  # noqa: F841 — display/audit side effect free

    gate = row.get("notify_structure_gate") or {}
    waves = gate.get("waves") or row.get("waves")
    row_ls_wave = row.get("row_ls_wave") or gate.get("row_ls_wave")

    if waves and waves.get("case") == CASE_INCOMPLETE:
        # Mirror short: incomplete five-wave with 第一浪 LS / 第三浪 head must not
        # prematurely notify as case 乙.
        if row_ls_wave == "第一浪" and row.get("H") is not None \
                and waves.get("w3") is not None and int(row["H"]) == int(waves["w3"]):
            return False
    # Explicit: case 乙 with confirmed w5 MUST be allowed past the unfinished-pullback concern.
    if waves and case_yi_rs_is_w5_low(waves):
        pass

    blocks = list(gate.get("blocks") or [])
    # Strip any residual head-span veto wording if a future copy reintroduces it.
    blocks = [b for b in blocks if "头跨度" not in str(b)]
    if blocks:
        return False
    # Also honor evaluate_ihs_row passes flag when present.
    if gate.get("evaluated") and gate.get("passes") is False:
        return False
    return True


def filter_ihs_neck_break_notify_rows(rows, band=None):
    out = []
    for row in rows or []:
        if not isinstance(row, dict):
            continue
        if row.get("status") == "观望":
            continue
        # 远离行 status 不在 NECK_BREAK_NOTIFY_STATUSES 内，原先会漏过；显式剔除。
        if is_far_or_stale_ihs(row):
            continue
        st = row.get("status")
        if st in NECK_BREAK_NOTIFY_STATUSES and not may_enter_ihs_neck_break_notify_review(row, band):
            continue
        out.append(row)
    return out
