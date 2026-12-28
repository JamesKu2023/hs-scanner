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


TICKET_CULL_PERSIST_KEYS = (
    "L", "H", "R", "lt", "rt", "p0", "break_i",
    "L_time", "H_time", "R_time", "L_ms", "H_ms", "R_ms",
    "span_left", "span_head", "span_right", "span_lh", "span_rh", "span_lr",
    "sym_span_left", "sym_span_head", "sym_span_right",
    "sym_preferred_L", "sym_preferred_L_time",
    "pattern_cull", "pattern_cull_status", "pattern_cull_reasons",
    "notify_blocked_by_cull", "culled_pattern", "culled_reason",
    "ls_low", "ls_high", "rs_low", "rs_high", "head_low", "head_high",
    "head_height", "neck_standard_angle_deg",
)


def evaluate_issued_structure(high, low, L: int, H: int, R: int, *,
                              side: str, times=None, close=None, open_=None, break_i=None) -> dict:
    """Cull/score only the issued LS/H/RS. Never swap in an alternate shoulder."""
    issued = S100.build_ls_candidate(
        high, low, int(L), int(H), int(R),
        side=side, times=times, close=close, open_=open_, break_i=break_i,
    )
    decision = S100.cull_decision(issued, side=side)
    return dict(preferred=issued, candidates=[issued], **decision,
                issued_L=int(L), expanded_used=False)


def _issued_L_of(row: dict) -> int | None:
    if not isinstance(row, dict) or row.get("L") is None:
        return None
    try:
        return int(row["L"])
    except (TypeError, ValueError):
        return None


def enforce_issued_structure_consistency(row: dict) -> dict:
    """Fail-closed if gate coordinates drifted away from the issued/chart LS."""
    if not isinstance(row, dict):
        return row
    issued = _issued_L_of(row)
    pref = row.get("sym_preferred_L")
    if issued is None or pref is None:
        return row
    try:
        pref_i = int(pref)
    except (TypeError, ValueError):
        pref_i = None
    if pref_i is None or pref_i == issued:
        row["sym_preferred_L"] = issued
        return row
    reasons = list(row.get("pattern_cull_reasons") or [])
    tag = f"issued_L_mismatch: gate L={pref_i} != issued L={issued}"
    if tag not in reasons:
        reasons.append(tag)
    row["pattern_cull"] = True
    row["pattern_cull_reasons"] = reasons
    row["pattern_cull_status"] = S100.STATUS_CULL
    row["notify_blocked_by_cull"] = True
    row["may_enter_notify_review"] = False
    row["culled_pattern"] = True
    row["sym_preferred_L"] = issued
    if row.get("status") in ("可入场", "已破位·等回踩", "观察", "盘中触线·未收盘"):
        row["status_before_cull"] = row.get("status")
        row["status"] = S100.STATUS_CULL
    return row


def _flag_culled(obj: dict | None) -> str:
    if not isinstance(obj, dict):
        return ""
    if obj.get("culled_pattern") is True:
        return "culled_pattern"
    if obj.get("pattern_cull") is True:
        return "pattern_cull"
    if obj.get("notify_blocked_by_cull") is True and obj.get("notify_block_kind") != "late_target":
        return "notify_blocked_by_cull"
    for k in ("status", "pattern_cull_status", "pattern_status"):
        v = obj.get(k)
        if isinstance(v, str) and "淘汰" in v:
            return f"{k}_culled"
    nested = obj.get("row") if isinstance(obj.get("row"), dict) else None
    if nested:
        return _flag_culled(nested)
    return ""


def _span_metrics_of(obj: dict | None) -> dict:
    obj = obj if isinstance(obj, dict) else {}
    nested = obj.get("row") if isinstance(obj.get("row"), dict) else {}
    ts = obj.get("time_span") if isinstance(obj.get("time_span"), dict) else {}
    if not ts and isinstance(nested.get("time_span"), dict):
        ts = nested.get("time_span")
    out = {}
    for src in (obj, nested, ts, obj.get("sym_metrics") if isinstance(obj.get("sym_metrics"), dict) else {}):
        if not isinstance(src, dict):
            continue
        for src_k, dst_k in (
            ("span_left", "span_left"), ("span_head", "span_head"), ("span_right", "span_right"),
            ("sym_span_left", "span_left"), ("sym_span_head", "span_head"), ("sym_span_right", "span_right"),
            ("span_lh", "span_lh"), ("span_rh", "span_rh"), ("span_lr", "span_lr"),
            ("hgt", "hgt"), ("head_height", "hgt"),
            ("ls_px", "ls_px"), ("rs_px", "rs_px"), ("head_px", "head_px"),
            ("ls_low", "ls_px"), ("rs_low", "rs_px"), ("head_low", "head_px"),
            ("ls_high", "ls_px"), ("rs_high", "rs_px"), ("head_high", "head_px"),
            ("shoulder_bal", "shoulder_bal"), ("head_rel", "head_rel"),
            ("protrusion_ratio", "protrusion_ratio"),
            ("ls_clears_right_neck", "ls_clears_right_neck"),
            ("y1", "y1"), ("y2", "y2"),
        ):
            if dst_k not in out and src.get(src_k) is not None:
                out[dst_k] = src.get(src_k)
    sl, sh, sr = out.get("span_left"), out.get("span_head"), out.get("span_right")
    if None not in (sl, sh, sr) and sh:
        out.setdefault("span_lh", float(sl) / float(sh) if float(sh) else None)
        out.setdefault("span_rh", float(sr) / float(sh) if float(sh) else None)
        out.setdefault("span_lr", (float(sl) / float(sr)) if sr else None)
    return out


def ohlc_df_from_bars(bars) -> object:
    import pandas as pd
    rows = []
    for b in bars or []:
        if b is None or len(b) < 5:
            continue
        rows.append({
            "open_time": int(b[0]),
            "open": float(b[1]),
            "high": float(b[2]),
            "low": float(b[3]),
            "close": float(b[4]),
            "volume": float(b[5]) if len(b) > 5 else 0.0,
        })
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    df["dt"] = pd.to_datetime(df["open_time"].astype("int64"), unit="ms", utc=True)
    try:
        from hs_backtest import add_indicators
        df = add_indicators(df)
    except Exception:
        pass
    return df.reset_index(drop=True)


def _idx_of_ms(df, ms) -> int | None:
    if df is None or ms is None or not len(df) or "open_time" not in getattr(df, "columns", []):
        return None
    try:
        target = int(ms)
    except (TypeError, ValueError):
        return None
    ot = df["open_time"].astype("int64")
    hits = [i for i, v in enumerate(ot.tolist()) if int(v) == target]
    if hits:
        return int(hits[0])
    return None


def reconstruct_issued_row(ticket: dict, df) -> dict | None:
    """Rebuild the issued LS/H/RS row from a stage ticket plus OHLC frame."""
    if not isinstance(ticket, dict) or df is None or not len(df):
        return None
    nested = ticket.get("row") if isinstance(ticket.get("row"), dict) else {}
    side = _side_of(ticket if ticket.get("side") or ticket.get("pattern") else nested)
    L = ticket.get("L", nested.get("L"))
    H = ticket.get("H", nested.get("H"))
    R = ticket.get("R", nested.get("R"))
    # Stage-watch bars are a sliced window; scan indices are not valid there.
    L_ms_i = _idx_of_ms(df, ticket.get("L_ms") or nested.get("L_ms"))
    R_ms_i = _idx_of_ms(df, ticket.get("rs_t") or ticket.get("R_ms") or nested.get("R_ms") or nested.get("rs_t"))
    H_ms_i = _idx_of_ms(df, ticket.get("H_ms") or nested.get("H_ms"))
    if L_ms_i is not None:
        L = L_ms_i
    if R_ms_i is not None:
        R = R_ms_i
    if H_ms_i is not None:
        H = H_ms_i
    lt = ticket.get("lt", nested.get("lt"))
    rt = ticket.get("rt", nested.get("rt"))
    t1_i = _idx_of_ms(df, ticket.get("t1") or nested.get("t1"))
    t2_i = _idx_of_ms(df, ticket.get("t2") or nested.get("t2"))
    if t1_i is not None:
        lt = t1_i
    elif lt is None:
        lt = t1_i
    if t2_i is not None:
        rt = t2_i
    if H is None and None not in (L, R):
        try:
            lo, hi = int(L), int(R)
            if 0 <= lo < hi < len(df):
                if side == "long":
                    H = lo + int(df["low"].iloc[lo:hi + 1].astype(float).values.argmin())
                else:
                    H = lo + int(df["high"].iloc[lo:hi + 1].astype(float).values.argmax())
        except Exception:
            H = None
    if None in (L, H, R):
        return None
    row = dict(nested)
    row.update({k: ticket.get(k) for k in TICKET_CULL_PERSIST_KEYS if ticket.get(k) is not None})
    row.update(side=side, L=int(L), H=int(H), R=int(R))
    if lt is not None:
        row["lt"] = int(lt)
    if rt is not None:
        row["rt"] = int(rt)
    if ticket.get("y1") is not None:
        row["y1"] = ticket.get("y1")
    if ticket.get("y2") is not None:
        row["y2"] = ticket.get("y2")
    brk = _idx_of_ms(df, ticket.get("tb") or nested.get("tb"))
    if brk is None:
        brk = ticket.get("break_i", nested.get("break_i"))
        if brk is not None and not (0 <= int(brk) < len(df)):
            brk = None
    if brk is not None:
        row["break_i"] = int(brk)
    # Drop stale scan indices that fall outside this frame.
    for key in ("L", "H", "R", "lt", "rt"):
        if row.get(key) is not None and not (0 <= int(row[key]) < len(df)):
            return None
    return row


def row_pattern_cull_reason(row: dict, df=None) -> str:
    """Single-source cull check for notify / pool / stage ticket rows."""
    flagged = _flag_culled(row)
    if flagged:
        return flagged
    probe = dict(row) if isinstance(row, dict) else {}
    if df is not None and len(df) and None not in (probe.get("L"), probe.get("H"), probe.get("R")):
        try:
            attach_cull_and_score100(probe, df, htf_fetch=False, _htf_fill=False)
        except Exception:
            return "pattern_cull_recheck_error"
        flagged = _flag_culled(probe)
        if flagged:
            return flagged
        if probe.get("pattern_cull") is True:
            return "pattern_cull"
    span = _span_metrics_of(probe)
    if None not in (span.get("span_left"), span.get("span_head"), span.get("span_right")):
        side = _side_of(probe)
        decision = S100.cull_decision(span, side=side)
        if decision.get("cull"):
            return "pattern_cull"
    return ""


_LS_HEAD_REASON_MARKERS = (
    "左/头",
    "neck_left_no_intersect",
    "ls_callback_broke_start",
    "左肩未",
    "左肩无效",
    "尖峰头",
    "形态高度无效",
    "图上横向跨度无效",
    "缺 left/head",
)
_RS_ONLY_REASON_MARKERS = (
    "右/头",
    "左/右",
)


def classify_cull_scope(row: dict) -> str:
    """ls_or_head = this issued structure is finalized; rs_only = only this RS version fails.

    Never a head-level or symbol-level lock: a later qualified RS on the same head
    is a new candidate and must be judged on its own LS/H/RS.
    """
    if not isinstance(row, dict) or not row.get("pattern_cull"):
        return ""
    reasons = [str(x) for x in (row.get("pattern_cull_reasons") or [])]
    if any(any(m in r for m in _LS_HEAD_REASON_MARKERS) for r in reasons):
        return "ls_or_head"
    if reasons and all(any(m in r for m in _RS_ONLY_REASON_MARKERS) or "右肩" in r for r in reasons):
        return "rs_only"
    # Mixed / vertical shoulder imbalance still belongs to this issued ticket only.
    return "issued_ticket"


def stamp_cull_scope(row: dict) -> dict:
    if not isinstance(row, dict):
        return row
    scope = classify_cull_scope(row)
    if scope:
        row["pattern_cull_scope"] = scope
        row["culled_pattern"] = True
        # Explicitly ticket-scoped: never persist a head/symbol permanent ban.
        row["cull_locks_head"] = False
        row["cull_locks_symbol"] = False
    else:
        row.pop("pattern_cull_scope", None)
        if row.get("culled_pattern") is True and row.get("pattern_cull") is not True:
            row["culled_pattern"] = False
        row["cull_locks_head"] = False
        row["cull_locks_symbol"] = False
    return row


def ticket_pattern_cull_reason(ticket: dict, df=None, bars=None) -> str:
    """Fail-closed cull recheck for stage tickets already in the tracking pool."""
    flagged = _flag_culled(ticket)
    if flagged:
        return flagged
    if df is None and bars is not None:
        try:
            df = ohlc_df_from_bars(bars)
        except Exception:
            df = None
    if df is not None and len(df):
        rebuilt = reconstruct_issued_row(ticket, df)
        if rebuilt is not None:
            why = row_pattern_cull_reason(rebuilt, df=df)
            if why:
                return why
    span = _span_metrics_of(ticket)
    lh, rh, lr = span.get("span_lh"), span.get("span_rh"), span.get("span_lr")
    # Horizontal-only fallback when the ticket has span but no OHLC. Do not run
    # full cull_decision here: missing hgt would false-cull live tickets.
    if lh is not None and (float(lh) < S100.SPAN_VS_HEAD_LO or float(lh) > S100.SPAN_VS_HEAD_HI):
        return "pattern_cull"
    if rh is not None and float(rh) > S100.SPAN_VS_HEAD_HI:
        return "pattern_cull"
    if lr is not None and (float(lr) < S100.SPAN_LR_LO or float(lr) > S100.SPAN_LR_HI):
        return "pattern_cull"
    return ""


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
        # Single source of truth: cull/score only the issued LS/H/RS that will be
        # charted and ticketed. Alternate shoulders must never pass the gate for a
        # malformed issued structure.
        Ls = [int(L)]
        open_ = df["open"].to_numpy(dtype=float) if "open" in df.columns else None
        S100.apply_to_row(
            row, high, low, Ls, H, R, side=side, times=times, df=df,
            close=close, open_=open_, break_i=break_i,
        )
        row["sym_expanded_used"] = False
        row["sym_sticky_primary"] = True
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
    enforce_issued_structure_consistency(row)
    stamp_cull_scope(row)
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
        if r.get("pattern_cull") is True or r.get("culled_pattern") is True:
            continue
        if r.get("notify_blocked_by_cull") or r.get("status") == S100.STATUS_CULL:
            continue
        if r.get("notify_blocked_by_late_target") or r.get("status") == S100.STATUS_LATE_TARGET:
            continue
        out.append(r)
    return out
