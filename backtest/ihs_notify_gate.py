"""IHS long notify-entry gate — mirror of neck_slope_priority + five_wave for short.

Locks (must match short current production):
  NECK_STANDARD_ANGLE_BAND = (-6.0, +6.0) inclusive after round-to-0.1°
  S2_NOTIFY_GATE_ENABLED = False  (never open S2 as notify hard gate)
  Head-span audit retained for display; NOT a notify veto
  Case-乙 mirror: confirmed 5th-wave low not below 3rd → that low IS RS;
    do not withhold a neck-break solely to wait for a confirmed rebound high
  Case-甲 mirror (T-33 顾问复验): 五浪已低于第三浪低点 → 通知结构记录
    第三浪左肩 + 第五浪头 + 五浪之后回落右肩；本行不是该套时只标注，不拦单
    （完整改写行留待后续）
  Volume / RSI / MACD / unfinished five-wave must NOT veto an already-qualified
    case-乙 neck break (五浪只用来认准肩)
  2026-12-21 三栋拍板：五浪未完成 / 五浪计数与做空镜像，一律纯标注放行。

观望 never enters review. Notify-only; never places orders.


t543：高周期支持做多镜像（缺失/不支持不放行）。下降五浪只标注，不作为通知硬门。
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
# T-64: 倒头肩做多夹角硬门严格镜像做空 [-6.0, +9.0] -> [-9.0, +6.0]（下斜容许至 -9°、上斜至 +6°）
NECK_STANDARD_ANGLE_BAND = (-float(NSP.NECK_STANDARD_ANGLE_BAND[1]), -float(NSP.NECK_STANDARD_ANGLE_BAND[0]))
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
    lo, hi = NECK_STANDARD_ANGLE_BAND if band is None else (float(band[0]), float(band[1]))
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

def resolve_falling_start(high, low, L, H, local_p0=None) -> dict:
    """五浪起点 = 形成该倒头肩的下降腿真正起跌高点（镜像 resolve_rising_start）。

    翻转高低后走短边 resolve_rising_start；不新发明深度门槛。
    """
    fh, fl = I6.flip_hl(high, low)
    return FWG.resolve_rising_start(fh, fl, L, H, local_p0=local_p0)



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
    left-shoulder suite (L==w3 and H==w5), record the miss as annotation only.
    Full price rewrite of the third-wave suite is deferred.
    """
    import hs_shoulder_v3_core as V

    audit = dict(
        spec="t543 IHS: declining five-wave + HTF long-support mirror of t516",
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

    # T-66: 统一用颈线延伸交点计算左肩起点与横向跨度，并校验左峰回调不得升破左肩起点（做多镜像）
    ls_neck = None
    ls_neck_meta = {}
    if ix.get("L") is not None and ix.get("lt") is not None and ix.get("rt") is not None:
        try:
            import symmetry_select_and_score100 as _S100
            _lt_i, _rt_i = int(ix["lt"]), int(ix["rt"])
            _y1 = float(row.get("y1")) if row.get("y1") is not None else float(high[_lt_i])
            _y2 = float(row.get("y2")) if row.get("y2") is not None else float(high[_rt_i])
            ls_neck, ls_neck_meta = _S100.neck_left_intersection(
                high, low, int(ix["L"]), _lt_i, _y1, _rt_i, _y2, side="long",
            )
            audit["ls_start_neck"] = ls_neck
            audit["ls_neck_meta"] = ls_neck_meta
        except Exception:
            ls_neck = None
            ls_neck_meta = {}
    _spans_in = row.get("v6_spans") or row.get("spans")
    if ls_neck is not None and ix.get("lt") is not None and ix.get("rt") is not None and ix.get("t") is not None:
        _spans_in = {
            "ls": float(int(ix["lt"]) - int(ls_neck)),
            "head": float(int(ix["rt"]) - int(ix["lt"])),
            "rs": float(int(ix["t"]) - int(ix["rt"])),
        }
    rsg = head_span_gate_audit(_spans_in)
    audit["row_span_gate"] = rsg

    # t543：五浪起点优先整段下降起跌高点（resolve_falling_start = 翻转后 resolve_rising_start）
    local_p0 = ix.get("p0")
    p0 = local_p0
    p0_meta = None
    if ix.get("H") is not None:
        try:
            p0_meta = resolve_falling_start(high, low, ix.get("L"), ix.get("H"), local_p0)
            if p0_meta.get("p0") is not None:
                p0 = int(p0_meta["p0"])
            audit["falling_start"] = p0_meta
        except Exception as exc:  # noqa: BLE001
            audit["falling_start_error"] = f"{type(exc).__name__}: {exc}"
    waves = None
    t_break = ix.get("t")
    wave_end = None
    if t_break is not None and 0 <= int(t_break) <= len(high) - 1:
        wave_end = int(t_break)
    audit["wave_eval_end"] = wave_end
    audit["wave_eval_asof"] = "break_bar_inclusive" if wave_end is not None else None
    if wave_end is None:
        audit["note"] = "缺破位棒：五浪不按帧末判定（t543）；缺破位棒仍不通知"
        waves = None
        audit["wave_case"] = CASE_UNKNOWN
        audit["missing_break_bar"] = True
    elif p0 is None:
        audit["note"] = "缺 p0：五浪情形记未判定（仅标注，不扣发）"
        waves = None
        audit["wave_case"] = CASE_UNKNOWN
    else:
        try:
            waves = five_wave_points_ihs(high, low, unit, int(p0), end=wave_end)
            audit["waves"] = waves
            audit["wave_case"] = waves.get("case", CASE_UNKNOWN) if waves else CASE_UNKNOWN
            # 镜像短边：1 浪回调（翻转后）不得跌破起点 → 原序列 1 浪反弹不得升破起点高点
            w1 = waves.get("w1") if waves else None
            w1pb = waves.get("w1_pullback_low") if waves else None
            if w1 is not None and w1pb is not None:
                fh, fl = I6.flip_hl(high, low)
                if float(fl[int(w1pb)]) < float(fl[int(p0)]) - 1e-15:
                    waves["case"] = CASE_UNKNOWN
                    waves["invalid_reason"] = "1浪反弹升破起点（非有效下降五浪）"
                    audit["wave_case"] = CASE_UNKNOWN
                    audit["w1_pullback_broke_start"] = True
        except Exception as exc:
            audit["note"] = f"五浪点失败: {type(exc).__name__}: {exc}"
            waves = None
            audit["wave_case"] = CASE_UNKNOWN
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
        row_blocks.append(f"夹角超出 [{NECK_STANDARD_ANGLE_BAND[0]:+.1f}°, {NECK_STANDARD_ANGLE_BAND[1]:+.1f}°]")
    if ls_neck_meta.get("neck_left_no_intersect"):
        audit["neck_left_no_intersect"] = True
        row_blocks.append("neck_left_no_intersect: 颈线向左延伸超窗未与价格相交")
    if ls_neck_meta.get("ls_callback_broke_start"):
        audit["ls_callback_broke_start"] = True
        audit["wave_case"] = CASE_UNKNOWN
        row_blocks.append("ls_callback_broke_start: 左肩回调（左峰）升破左肩起点，左肩无效")
    audit["row_blocks"] = row_blocks
    audit["row_span_note"] = (
        "头跨度超过左右较大者的 2 倍（仅展示，不否决）"
        if (rsg.get("evaluated") and not rsg.get("passes")) else None
    )

    blocks = list(row_blocks)
    wave_blocks = []
    wave_notes = []
    if audit.get("missing_break_bar"):
        wave_blocks.append("缺破位棒：不通知")

    case = audit["wave_case"]
    L_row = ix.get("L")

    jia_match = False
    if case == CASE_JIA and waves is not None and L_row is not None and H_row is not None \
            and waves.get("w3") is not None and waves.get("w5") is not None:
        jia_match = int(L_row) == int(waves["w3"]) and int(H_row) == int(waves["w5"])
    audit["jia_match"] = bool(jia_match)

    if case == CASE_JIA and not jia_match:
        audit["notify_structure"] = "row"
        audit["jia_structure"] = dict(
            L=waves.get("w3") if waves else None,
            H=waves.get("w5") if waves else None,
            R=None,
            passes=False,
            reasons=["IHS 情形甲最小可用：记录错套，未做第三浪套完整改写；五浪计数仅标注，不扣发"],
            mvp_block_only=False,
        )
        wave_notes.append(
            "情形甲（五浪已低于三浪）：本行不是第三浪左肩套；五浪计数仅标注，不扣发"
        )
    elif audit.get("row_ls_wave") == "其他":
        wave_notes.append("左肩不是第一浪或情形甲第三浪（中间反弹）：仅标注，不扣发")
        if case == CASE_INCOMPLETE:
            wave_notes.append("五浪未完成（仅标注，不扣发）")
        elif case == CASE_UNKNOWN:
            wave_notes.append("五浪未判定（仅标注，不扣发）")
    elif case == CASE_INCOMPLETE:
        wave_notes.append("五浪未完成（仅标注，不扣发）")
    elif case == CASE_UNKNOWN:
        reason = None
        if isinstance(waves, dict):
            reason = waves.get("invalid_reason")
        wave_notes.append((reason or "五浪未判定") + "（仅标注，不扣发）")
    elif case == CASE_YI:
        if audit.get("row_ls_wave") != "第一浪":
            wave_notes.append("情形乙：左肩未标为第一浪（仅标注，不扣发）")
        else:
            audit["notify_structure"] = "row"
    elif case == CASE_JIA and jia_match:
        audit["notify_structure"] = "row"

    # t543 高周期支持做多：行上已有审计则未评估/不支持 → 不通知
    htf_audit = row.get("htf_long_support")
    if isinstance(htf_audit, dict):
        audit["htf_long_support"] = htf_audit
        if not htf_audit.get("evaluated"):
            wave_blocks.append("高周期缺失或不支持做多：不通知")
        elif not htf_audit.get("supports_long"):
            # 4H daily not_support is a yellow card (pass + halved ≤5U), not a hard block.
            try:
                import htf_short_support as _HSS
                if _HSS.is_4h_daily_not_support_yellow(row, side="long"):
                    _HSS.apply_4h_daily_not_support_yellow(row, side="long")
                    audit["htf_support_ok"] = True
                    audit["htf_daily_yellow"] = True
                else:
                    wave_blocks.append(htf_audit.get("reason") or "高周期不支持做多：不通知")
            except Exception:
                wave_blocks.append(htf_audit.get("reason") or "高周期不支持做多：不通知")
        else:
            audit["htf_support_ok"] = True

    audit["wave_notes"] = wave_notes
    audit["wave_blocks"] = wave_blocks
    audit["blocks"] = blocks + wave_blocks
    audit["passes"] = not audit["blocks"]
    if waves is not None:
        audit["wave_plot"] = dict(
            p0=waves.get("p0"),
            w1=waves.get("w1"),
            w2=waves.get("w1_pullback_low"),
            w3=waves.get("w3"),
            w4=waves.get("w3_pullback_low"),
            w5=waves.get("w5"),
            case=audit.get("wave_case"),
            ls_wave=audit.get("row_ls_wave"),
        )
    return audit


def attach_ihs_structure_gate(row, df, df_htf=None, htf_ts=None, htf_bar_delta=None,
                              *, require_htf=False) -> dict:
    """Attach notify_structure_gate audit onto an IHS detect row. Never raises.

    t543：传入高周期已收盘数据；require_htf=True 时缺失记不支持并不放行。
    扫描/通知入口传 True；单测默认 False。
    """
    if not isinstance(row, dict):
        return row
    try:
        try:
            import htf_long_support as HLS
            if df_htf is not None:
                HLS.attach_htf_long_support(row, df_htf, htf_ts=htf_ts, htf_bar_delta=htf_bar_delta)
            elif require_htf and "htf_long_support" not in row:
                row["htf_long_support"] = dict(
                    evaluated=False, supports_long=False, reason="高周期数据缺失",
                )
                row["htf_supports_long"] = False
                row["htf_support_reason"] = "高周期数据缺失"
        except Exception as htf_exc:  # noqa: BLE001
            if require_htf:
                row["htf_long_support"] = dict(
                    evaluated=False, supports_long=False, reason="高周期数据缺失",
                    error=f"{type(htf_exc).__name__}: {htf_exc}",
                )
                row["htf_supports_long"] = False
        audit = evaluate_ihs_row(row, df)
        row[AUDIT_KEY] = audit
        if audit.get("row_ls_wave") is not None:
            row["row_ls_wave"] = audit["row_ls_wave"]
        # Mirror short-side target aliases so missing target_1h / t1 never KeyErrors later.
        if row.get("target_1h") is None and row.get("t1") is not None:
            row["target_1h"] = row.get("t1")
        elif row.get("t1") is None and row.get("target_1h") is not None:
            row["t1"] = row.get("target_1h")
        if row.get("target_1h") is None and row.get("tp1") is not None:
            row["target_1h"] = row.get("tp1")
        if row.get("target_15h") is None and row.get("t2") is not None:
            row["target_15h"] = row.get("t2")
        elif row.get("t2") is None and row.get("target_15h") is not None:
            row["t2"] = row.get("target_15h")
    except Exception as exc:
        # t543：异常/未评估一律不放行做多通知（镜像短边）
        row[AUDIT_KEY] = dict(
            evaluated=False, passes=False, blocks=["结构门异常：不通知"],
            error=f"{type(exc).__name__}: {exc}",
            side="long", pattern="ihs",
        )
    return row


def ihs_structure_gate_passes(row) -> bool:
    """做多通知入口：审计缺失、未评估、异常或 passes=False → 不放行。"""
    if not isinstance(row, dict):
        return False
    a = row.get(AUDIT_KEY)
    if not isinstance(a, dict):
        return False
    if a.get("error"):
        return False
    if not a.get("evaluated"):
        return False
    return bool(a.get("passes", False))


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

    Gates: status not 观望; rounded standard angle in [-9.0, +6.0];
    t543 HTF long-support structure gate (缺失/未评估不放行).
    五浪未完成 / 五浪计数差异只标注，不拦截。Head-span hard gate is NOT applied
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

    # 2026-12-21：五浪未完成 / 计数差异只标注，不得在此拒推。
    if waves and case_yi_rs_is_w5_low(waves):
        pass

    # t543：审计缺失/未评估/异常/不通过一律不放行（含高周期不支持做多）
    if not ihs_structure_gate_passes(row):
        return False
    blocks = list(gate.get("blocks") or [])
    # Strip any residual head-span veto wording if a future copy reintroduces it.
    blocks = [b for b in blocks if "头跨度" not in str(b)]
    if blocks:
        return False
    # Also honor evaluate_ihs_row passes flag when present.
    if gate.get("evaluated") and gate.get("passes") is False:
        return False
    # PR #24 方案 B：仅当 enforce 已写入 htf_strict_blocked 时硬拦；缺字段不改变既有红线。
    if row.get("htf_strict_blocked") is True:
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
