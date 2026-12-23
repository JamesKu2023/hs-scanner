"""15m first close beyond the neck: one lightweight pending-order prep alert.

1H/4H stay silent until the existing valid-break confirmation. This notice does
not start low-timeframe tracking spam. Copy is mirrored for short and long.
"""
from __future__ import annotations

PREP_KIND = "first_break_prep"
PREP_MARK = "未满 3 根确认，仅备挂颈线/0.50/0.618 观察，不追市价"


def _num(v):
    try:
        if v is None:
            return None
        return float(v)
    except (TypeError, ValueError):
        return None


def _fmt(v) -> str:
    n = _num(v)
    return "—" if n is None else f"{n:.8g}"


def _rr(entry, stop, tp1) -> str:
    en, st, tp = _num(entry), _num(stop), _num(tp1)
    if en is None or st is None or tp is None or st == en:
        return "—"
    return f"{abs(en - tp) / abs(st - en):.2f}"


def _side(row: dict) -> str:
    side = str(row.get("side") or "").lower()
    if side in ("long", "short"):
        return side
    if str(row.get("pattern") or "").lower() in ("ihs", "ihs_long") or str(row.get("signal_id") or "").startswith("ihs-long"):
        return "long"
    return "short"


def _fib_refs(row: dict) -> tuple[str, str]:
    f50 = row.get("fib_50") or row.get("entry_50")
    f618 = row.get("fib_618") or row.get("entry_618") or row.get("wave1_fib618")
    if isinstance(f618, dict):
        f50 = f50 or f618.get("entry_50")
        f618 = f618.get("entry_618")
    return _fmt(f50), _fmt(f618)


def wind_text(row: dict, side: str) -> str:
    try:
        import neck_proximity_action as npa
        return npa.wind_label(row, side)
    except Exception:
        return "顺逆风待核"


def five_wave_text(row: dict) -> str:
    for k in ("five_wave_note", "five_wave_label", "wave_note", "five_wave_annotate"):
        v = row.get(k)
        if v:
            return str(v)
    return "五浪：纯标注，不作为放行条件"


def build_prep_text(row: dict) -> str:
    side = _side(row)
    direction = "倒头肩做多" if side == "long" else "头肩顶做空"
    chase = "不追多" if side == "long" else "不追空"
    neck = row.get("neck") or row.get("break_level") or row.get("official_entry") or row.get("entry")
    entry = row.get("official_entry") or row.get("entry") or neck
    stop = row.get("stop")
    tp1 = row.get("target_1h") or row.get("tp1")
    f50, f618 = _fib_refs(row)
    rr = row.get("rr")
    rr_s = f"{float(rr):.2f}" if _num(rr) is not None else _rr(entry, stop, tp1)
    lines = [
        f"首根破颈预备预警｜{row.get('exchange') or ''} {row.get('symbol') or ''} 15m {direction}",
        PREP_MARK + f"（{chase}）",
        f"颈线 {_fmt(neck)}｜0.50 {f50}｜0.618 {f618}",
        f"官方止损 {_fmt(stop)}｜TP1 {_fmt(tp1)}｜盈亏比 {rr_s}",
        f"顺逆风：{wind_text(row, side)}｜{five_wave_text(row)}",
        "只通知不下单。未满 3 根收盘站稳前，不启动小周期回攻跟踪。",
    ]
    try:
        import ltf_preentry_split as LPS
        LPS.attach_to_row(row)
        for extra in row.get("ltf_preentry_lines") or []:
            if extra and extra not in lines:
                lines.append(str(extra))
    except Exception:
        pass
    score = row.get("score100_summary_line")
    total = row.get("score100") if row.get("score100") is not None else row.get("score100_total")
    if score or total is not None:
        score_s = str(score).strip() if score else ""
        if score_s and not score_s.startswith("100分评分"):
            score_s = "100分评分：" + score_s
        elif not score_s and total is not None:
            try:
                score_s = f"100分评分：{float(total):.0f}/100"
            except (TypeError, ValueError):
                score_s = ""
        if score_s:
            lines.insert(1, score_s)
    for extra in row.get("cross_exchange_lines") or []:
        lines.append(str(extra))
    if row.get("cluster_line") and str(row.get("cluster_line")) not in "\n".join(lines):
        lines.append(str(row.get("cluster_line")))
    if row.get("weak_pattern_caution") and "弱形慎试" not in "\n".join(lines):
        lines.append("⚠️ 弱形慎试：形态偏弱，即使贴颈也只宜谨慎试错，不改硬门放行结论。")
    try:
        import stage_tracking_followup as STF
        warn = STF.countertrend_warning_line(row)
        joined = "\n".join(lines)
        if warn and STF.COUNTERTREND_MARK not in joined:
            lines.append(warn)
    except Exception:
        pass
    return "\n".join(lines)


def build_prep_payload(row: dict) -> dict:
    text = build_prep_text(row)
    side = _side(row)
    sig = dict(row)
    sig["kind"] = PREP_KIND
    sig["text"] = text
    sig["side"] = side
    sig["timeframe"] = sig.get("timeframe") or sig.get("tf") or "15m"
    sig["push"] = True
    sig["first_break_prep"] = True
    try:
        import ltf_preentry_split as LPS
        for k in (
            "ltf_preentry", "ltf_preentry_split", "ltf_preentry_dynamic_neck", "ltf_preentry_concession",
            "ltf_preentry_rr_ceiling", "ltf_preentry_trigger", "ltf_preentry_window_open",
            "ltf_preentry_cancel_reason", "ltf_preentry_forbid_chase", "ltf_preentry_lines",
        ):
            if row.get(k) is not None:
                sig[k] = row.get(k)
        if isinstance(row.get(LPS.AUDIT_KEY), dict):
            sig[LPS.AUDIT_KEY] = row.get(LPS.AUDIT_KEY)
    except Exception:
        pass
    return {
        "kind": PREP_KIND,
        "signals": [sig],
        "text": text,
        "notify_lines": [text],
        "push": True,
        "first_break_prep": True,
    }


def is_15m(row: dict) -> bool:
    tf = str(row.get("timeframe") or row.get("tf") or "15m").lower()
    return tf in ("15m", "15", "nested-15m", "v6-15m")
