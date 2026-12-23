"""Production hook: attach symmetry preference + cull + score100 onto notify rows.

Cull ⇒ may_enter_notify_review=False and status=形态淘汰·纵横不对称（不发通知，含盘中触线）。
Horizontal uses chart official_time_span (left/head/right bars), not peak-ratio.
Vertical: LS must clear right-neck trough/peak (DGAI 18:15).
After cull: late fib1–1.272 notify block, sideways tag, dual pessimistic.
Does not change official stop / RR_MIN / entry prices. Candidate only.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
for _p in (HERE, Path("/workspace/trading/backtest"), Path("/workspace/trading/research")):
    if str(_p) not in sys.path:
        sys.path.append(str(_p))

# Prefer sibling candidate module when present
import symmetry_select_and_score100 as S100  # noqa: E402


def _side_of(row: dict) -> str:
    if row.get("side") in ("long", "short"):
        return row["side"]
    if row.get("pattern") == "ihs" or (row.get("pattern_cn") and "倒" in str(row.get("pattern_cn"))):
        return "long"
    return "short"


def expand_L_indices(row: dict, high, low, H: int, u: float, *, side: str,
                       R: int | None = None) -> list[int]:
    """Enumerate qualified LS for symmetry prefer.

    Short: always expand (FF needs 15:00 among swings).
    Long: expand too, but callers use `prefer_with_primary_sticky` so that an
    already-acceptable primary LS (JUP 23:30) is kept; only a culled primary
    is replaced by a better companion.
    """
    Ls = S100.collect_L_indices_from_row(row)
    try:
        import hs_v6_core as C6
        if side == "long":
            import ihs_v6_core as I6
            import ihs_same_hr_ls as IHLS
            sw = I6.swing_lows(low)
            nle = I6.next_lower(low)
            for c in IHLS.iter_qualified_ls(high, low, sw, nle, H, u, C6.K, include_local_leg=True):
                Ls.append(int(c["L"]))
        else:
            import hs_shoulder_v3_core as V
            import same_hr_ls as SHLS
            from scan_v6 import next_greater
            sw = V.swing_highs(high)
            nge = next_greater(high)
            for c in SHLS.iter_qualified_ls(high, low, sw, nge, H, u, C6.K, include_local_leg=True):
                Ls.append(int(c["L"]))
    except Exception:
        pass
    seen, out = set(), []
    for L in Ls:
        if L not in seen:
            seen.add(L)
            out.append(int(L))
    return out


def prefer_with_primary_sticky(high, low, Ls, primary_L: int, H: int, R: int, *,
                               side: str, times=None, close=None, open_=None, break_i=None) -> dict:
    """If primary LS itself would not be culled, keep it (protects JUP).
    If primary would be culled, re-prefer among expanded Ls.
    """
    if not Ls:
        Ls = [int(primary_L)]
    if int(primary_L) not in Ls:
        Ls = [int(primary_L)] + list(Ls)
    primary = S100.build_ls_candidate(
        high, low, int(primary_L), int(H), int(R),
        side=side, times=times, close=close, open_=open_, break_i=break_i,
    )
    primary_dec = S100.cull_decision(primary, side=side)
    if not primary_dec.get("cull"):
        return dict(preferred=primary, candidates=[primary], **primary_dec,
                    sticky_primary=True, expanded_used=False)
    result = S100.enumerate_and_prefer(
        high, low, Ls, H, R, side=side, times=times,
        close=close, open_=open_, break_i=break_i,
    )
    result["sticky_primary"] = False
    result["expanded_used"] = True
    result["primary_culled"] = True
    result["primary_cull_reasons"] = list(primary_dec.get("cull_reasons") or [])
    return result


def _close_and_break(row, df):
    close = break_i = None
    if df is not None and len(df) and "close" in df.columns:
        close = df["close"].to_numpy(dtype=float)
    break_i = row.get("break_i")
    if break_i is None:
        adv = row.get("volume_score_adv") or {}
        if isinstance(adv, dict):
            break_i = adv.get("break_i")
        ts = row.get("time_span") or (adv.get("time_span") if isinstance(adv, dict) else None)
        if isinstance(ts, dict) and ts.get("break_i") is not None:
            break_i = ts.get("break_i")
    return close, break_i



def sync_preferred_ref_to_chart_span(row: dict) -> None:
    """Mark only the chart-span preferred LS as preferred_ref on same_hr sets.
    Other LS stay as secondary dots — not equal main 左肩 on the chart.
    """
    pref_L = row.get("sym_preferred_L")
    if pref_L is None:
        return
    pref_L = int(pref_L)
    structs = row.get("same_hr_ls_structures")
    if not isinstance(structs, list) or not structs:
        return
    matched = False
    for s in structs:
        if s.get("L") is None:
            continue
        is_pref = int(s["L"]) == pref_L
        s["preferred_ref"] = is_pref
        if is_pref:
            matched = True
            row["same_hr_ls_preferred_structure_id"] = s.get("structure_id")
    if not matched and row.get("sym_preferred_L_time"):
        for s in structs:
            if s.get("L_time") == row.get("sym_preferred_L_time"):
                s["preferred_ref"] = True
                row["same_hr_ls_preferred_structure_id"] = s.get("structure_id")
            else:
                s["preferred_ref"] = False


def attach_cull_and_score100(row: dict, df=None, *, df_htf=None, htf_ts=None,
                            htf_fetch: bool = False, _htf_fill: bool = True) -> dict:
    if not isinstance(row, dict):
        return row
    # T-47 候选：打分前补齐分数板高周期 A/B/C（只写 htf_board_state_filled；不写 htf_align_*；异常不影响打分）
    # df_htf：扫描已有的上一周期数据（15m→1H，1H→4H，4H→日线）；htf_fetch=True 时行上缺失才按需只读取数。
    if _htf_fill:
        try:
            import htf_board_fill_candidate as HBF
            HBF.fill_row_before_score(row, df_up=df_htf, htf_ts=htf_ts, allow_fetch=bool(htf_fetch))
        except Exception:  # noqa: BLE001
            pass
    # Resolve L/H/R from row or preferred same_hr / times
    side = _side_of(row)
    L = row.get("L")
    H = row.get("H")
    R = row.get("R")
    if None in (L, H, R):
        # try same_hr preferred / primary
        structs = row.get("same_hr_ls_structures") or []
        pref_s = next((s for s in structs if s.get("preferred_ref")), None)
        prim = next((s for s in structs if s.get("ls_role") == "primary_pick_ls"), None)
        s0 = pref_s or prim or (structs[0] if structs else None)
        if s0:
            L = L if L is not None else s0.get("L")
            H = H if H is not None else s0.get("H")
            R = R if R is not None else s0.get("R")
            if row.get("lt") is None and s0.get("lt") is not None:
                row = dict(row)
                row["lt"] = s0.get("lt")
                row["rt"] = s0.get("rt")
                row["y1"] = s0.get("y1")
                row["y2"] = s0.get("y2")
    if None in (L, H, R):
        return row
    L, H, R = int(L), int(H), int(R)
    row.setdefault("L", L)
    row.setdefault("H", H)
    row.setdefault("R", R)
    times = None
    high = low = None
    u = 1.0
    close, break_i = _close_and_break(row, df)
    if df is not None and len(df):
        high = df["high"].to_numpy(dtype=float)
        low = df["low"].to_numpy(dtype=float)
        if "atr" in df.columns and np.isfinite(df["atr"].iloc[H]):
            u = float(df["atr"].iloc[H])
        if "dt" in df.columns:
            try:
                import pandas as pd
                from zoneinfo import ZoneInfo
                tz = ZoneInfo("Asia/Shanghai")
                times = [pd.Timestamp(df["dt"].iloc[i]).tz_convert(tz).strftime("%Y-%m-%d %H:%M")
                         for i in range(len(df))]
            except Exception:
                times = None
        Ls = expand_L_indices(row, high, low, H, u, side=side, R=R)
        # T-66: 若五浪门已锁定有效左肩（第一浪/第三浪），仅允许在五浪认可的 w1/w3 间优选，禁止用非五浪微波动替代被淘汰的主左肩
        _nsg = row.get("notify_structure_gate") if isinstance(row.get("notify_structure_gate"), dict) else {}
        _wv = _nsg.get("waves") if isinstance(_nsg.get("waves"), dict) else {}
        if _nsg.get("row_ls_wave") in ("第一浪", "第三浪"):
            _allowed = {int(L)}
            for _wk in ("w1", "w3"):
                if _wv.get(_wk) is not None:
                    _allowed.add(int(_wv[_wk]))
            Ls = [int(x) for x in Ls if int(x) in _allowed] or [int(L)]
        open_ = df["open"].to_numpy(dtype=float) if "open" in df.columns else None
        if side == "long":
            result = prefer_with_primary_sticky(
                high, low, Ls, L, H, R, side=side, times=times,
                close=close, open_=open_, break_i=break_i,
            )
            pref = result.get("preferred")
            row["sym_ls_candidates"] = [
                {k: c.get(k) for k in (
                    "L", "L_time", "ls_px", "peak_ratio", "peak_left_bars", "peak_right_bars",
                    "span_left", "span_head", "span_right", "span_label", "span_lr",
                    "shoulder_bal", "head_rel", "protrusion_ratio", "hgt")}
                for c in (result.get("candidates") or ([pref] if pref else []))
            ]
            if pref:
                row["sym_preferred_L"] = pref.get("L")
                row["sym_preferred_L_time"] = pref.get("L_time")
                row["sym_preferred_ls_px"] = pref.get("ls_px")
                row["sym_peak_ratio"] = pref.get("peak_ratio")
                row["sym_span_label"] = pref.get("span_label")
                row["sym_span_left"] = pref.get("span_left")
                row["sym_span_head"] = pref.get("span_head")
                row["sym_span_right"] = pref.get("span_right")
                row["sym_shoulder_bal"] = pref.get("shoulder_bal")
                row["sym_head_rel"] = pref.get("head_rel")
                row["sym_protrusion_ratio"] = pref.get("protrusion_ratio")
                row["sym_metrics"] = pref
                row["sym_sticky_primary"] = bool(result.get("sticky_primary"))
                row["sym_expanded_used"] = bool(result.get("expanded_used"))
                row["pattern_cull"] = bool(result.get("cull"))
                row.update(S100.score_100(row, pref, df=df, side=side, passed=not bool(result.get("cull"))))
            row["pattern_cull"] = bool(result.get("cull"))
            row["pattern_cull_reasons"] = list(result.get("cull_reasons") or [])
            row["pattern_cull_status"] = result.get("status_if_cull")
            if result.get("notify_blocked"):
                row["may_enter_notify_review"] = False
                row["notify_blocked_by_cull"] = True
                if row.get("status") in ("可入场", "已破位·等回踩", "观察", "盘中触线·未收盘"):
                    row["status_before_cull"] = row.get("status")
                    row["status"] = S100.STATUS_CULL
            elif pref and int(pref.get("L")) != int(L):
                row["L_time_preferred"] = pref.get("L_time")
                row["ls_low_preferred"] = pref.get("ls_px")
        else:
            S100.apply_to_row(
                row, high, low, Ls, H, R, side=side, times=times, df=df,
                close=close, break_i=break_i,
            )
    else:
        # metrics-only from row prices / existing time_span
        ls = row.get("ls_high") if side == "short" else row.get("ls_low")
        rs = row.get("rs_high") if side == "short" else row.get("rs_low")
        head = row.get("head_high") if side == "short" else row.get("head_low")
        hgt = row.get("head_height")
        ts = row.get("time_span") or (row.get("volume_score_adv") or {}).get("time_span") or {}
        if not isinstance(ts, dict):
            ts = {}
        # allow caller to pass span_* directly
        span_left = row.get("span_left", ts.get("span_left"))
        span_head = row.get("span_head", ts.get("span_head"))
        span_right = row.get("span_right", ts.get("span_right"))
        y1 = row.get("y1")
        y2 = row.get("y2")
        ls_prot = rs_prot = None
        if None not in (ls, y1) and side == "short":
            ls_prot = float(ls) - float(y1)
        if None not in (rs, y2) and side == "short":
            rs_prot = float(rs) - float(y2)
        if None not in (ls, y1) and side == "long":
            ls_prot = float(y1) - float(ls)
        if None not in (rs, y2) and side == "long":
            rs_prot = float(y2) - float(rs)
        pref = dict(
            L=L, H=H, R=R,
            peak_ratio=S100.peak_ratio(L, H, R),
            y1=y1, y2=y2,
        )
        pref.update(S100.vertical_metrics(
            ls, rs, head, hgt, side=side,
            ls_protrusion=ls_prot, rs_protrusion=rs_prot, y2=y2,
        ))
        pref["y2"] = y2
        pref["y1"] = y1
        # vertical_metrics already has ls_px/rs_px/head_px/hgt
        if pref.get("hgt") is None and hgt is not None:
            pref["hgt"] = hgt
        pref["peak_left_bars"] = H - L
        pref["peak_right_bars"] = R - H
        span = S100.chart_time_span(
            ts.get("p0") or row.get("p0"),
            row.get("lt") or ts.get("lt"),
            row.get("rt") or ts.get("rt"),
            break_i or ts.get("break_i"),
        )
        # if span bars already known on row/ts, prefer those numbers
        if span_left is not None:
            span["span_left"] = int(span_left)
        if span_head is not None:
            span["span_head"] = int(span_head)
        if span_right is not None:
            span["span_right"] = int(span_right)
        if None not in (span.get("span_left"), span.get("span_head"), span.get("span_right")):
            sl, sh, sr = span["span_left"], span["span_head"], span["span_right"]
            span["span_lh"] = (sl / sh) if sh else None
            span["span_rh"] = (sr / sh) if sh else None
            span["span_lr"] = (sl / sr) if sr else None
            span["span_label"] = f"左 {sl}根 / 头 {sh}根 / 右 {sr}根"
            span["span_ratio_label"] = f"{sl}:{sh}:{sr}"
        pref.update(span)
        decision = S100.cull_decision(pref, side=side)
        row["sym_preferred_L"] = L
        row["sym_metrics"] = pref
        row["sym_span_label"] = pref.get("span_label")
        row["sym_ls_vs_right_neck"] = pref.get("ls_vs_right_neck")
        row["sym_ls_clears_right_neck"] = pref.get("ls_clears_right_neck")
        row["pattern_cull"] = bool(decision["cull"])
        row["pattern_cull_reasons"] = decision["cull_reasons"]
        if decision.get("notify_blocked"):
            row["may_enter_notify_review"] = False
            row["notify_blocked_by_cull"] = True
            if row.get("status") in ("可入场", "已破位·等回踩", "观察", "盘中触线·未收盘"):
                row["status_before_cull"] = row.get("status")
                row["status"] = S100.STATUS_CULL
        row.update(S100.score_100(row, pref, side=side, passed=not bool(decision["cull"])))
    # 过门后通知门（迟到目标 / 横盘标签 / 双套）
    pref_for_gate = row.get("sym_metrics")
    S100.apply_notify_gates_after_cull(row, pref_for_gate, side=side, df=df)

    try:
        S100.sanitize_score_fields(row)
    except Exception:  # noqa: BLE001
        pass
    if row.get("score100_summary_line"):
        note = S100.strip_legacy_score_text(row.get("note") or "")
        line = S100.public_score_line(row, prefix=True) or row["score100_summary_line"]
        if line not in note and "100分评分" not in note:
            row["note"] = (note + "\n" + line).strip() if note else line
        else:
            row["note"] = note
        if row.get("notify_body"):
            row["notify_body"] = S100.strip_legacy_score_text(row.get("notify_body") or "")
    if row.get("pattern_cull") and row.get("sym_preferred_L_time"):
        tag = f"对称优选左肩 {row.get('sym_preferred_L_time')} → {S100.STATUS_CULL}"
        note = row.get("note") or ""
        if tag not in note:
            row["note"] = (note + "\n" + tag).strip() if note else tag
    sync_preferred_ref_to_chart_span(row)
    return row


def filter_out_culled(rows: list[dict]) -> list[dict]:
    """Drop morph culls and late-target non-enterable notifies."""
    out = []
    for r in rows:
        if r.get("notify_blocked_by_cull") or r.get("status") == S100.STATUS_CULL:
            continue
        if r.get("notify_blocked_by_late_target") or r.get("status") == S100.STATUS_LATE_TARGET:
            continue
        out.append(r)
    return out
