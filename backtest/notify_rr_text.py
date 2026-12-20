"""三栋 2026-12-19 09:57：每一次通知都带具体盈亏比数值（两位小数），不写 A/B/C/D。

只做展示：不改 RR_MIN、官方止损公式、夹角门、未回踩不追、分阶段触发条件与仓位核算。
空单盈亏比 = (入场参考 − TP1) / (止损 − 入场参考)；多单 = (TP1 − 入场参考) / (入场参考 − 止损)。
分母 <= 0 或数据缺失时标明不可用，显示「盈亏比 —」。
"""
from __future__ import annotations

import math

RR_MARK = "盈亏比参考："


def _f(v):
    try:
        x = float(v)
        return x if math.isfinite(x) else None
    except (TypeError, ValueError):
        return None


def _px(v) -> str:
    x = _f(v)
    if x is None:
        return "—"
    ax = abs(x)
    if ax >= 1000:
        d = 2
    elif ax >= 100:
        d = 3
    elif ax >= 1:
        d = 4
    elif ax >= 0.0001:
        d = 6
    else:
        d = 8
    s = f"{x:.{d}f}".rstrip("0").rstrip(".")
    return s if s and s != "-0" else "0"


def _safe_int_lev(entry, stop, buffer_mult: float = 1.25) -> int | None:
    """Quick 1.25x-buffer max safe integer leverage estimate for 0.618 parenthetical reference."""
    e, s = _f(entry), _f(stop)
    if e is None or s is None or e <= 0:
        return None
    dist = abs(s - e) / e
    if dist <= 0:
        return None
    raw = 1.0 / (buffer_mult * dist)
    if not math.isfinite(raw) or raw < 1.0:
        return None
    return max(1, min(125, int(math.floor(raw))))


def _fmt_0618_note(side: str, e618, off_entry, tp1, stop) -> str:
    """Format parenthetical 0.618 reference when distinct from official entry."""
    fe618, foff = _f(e618), _f(off_entry)
    if fe618 is None:
        return ""
    if foff is not None and abs(fe618 - foff) <= abs(foff) * 1e-9:
        return ""
    rr618 = rr_value(side, fe618, tp1, stop)
    lev618 = _safe_int_lev(fe618, stop)
    lev_part = f" / {lev618}×" if lev618 is not None else ""
    return f"（0.618回踩参考 {_px(fe618)}：盈亏比 {rr_str(rr618)}{lev_part}）"


def rr_value(side: str, entry, tp1, stop):
    e, t, s = _f(entry), _f(tp1), _f(stop)
    if e is None or t is None or s is None:
        return None
    if str(side).lower() == "long":
        risk, reward = e - s, t - e
    else:
        risk, reward = s - e, e - t
    if risk <= 0:
        return None
    return reward / risk


def rr_str(v) -> str:
    return f"{v:.2f}" if v is not None else "—"


def is_long_sig(sig: dict) -> bool:
    return (str(sig.get("side") or "").lower() == "long"
            or str(sig.get("pattern") or "").lower() == "ihs"
            or str(sig.get("signal_id") or "").startswith("ihs-long"))


def first_notice_rr_line(sig: dict) -> str:
    """T-98 统一口径：主值一律以官方入场参考价为准，1浪0.618仅括号附注，防高估盈亏比/杠杆。"""
    side = "long" if is_long_sig(sig) else "short"
    meta = sig.get("wave1_fib618_meta")
    e618 = None
    if isinstance(meta, dict) and meta.get("entry_618") is not None:
        e618 = meta.get("entry_618")
    elif sig.get("wave1_fib618_entry") is not None:
        e618 = sig.get("wave1_fib618_entry")
    if sig.get("official_entry") is not None:
        entry, basis = sig.get("official_entry"), "官方入场"
    elif sig.get("entry") is not None:
        entry, basis = sig.get("entry"), "官方入场"
    elif sig.get("neck") is not None:
        entry, basis = sig.get("neck"), "触线颈线"
    else:
        entry, basis = e618, "1浪回调0.618"
    stop = sig.get("stop") if sig.get("stop") is not None else sig.get("official_stop")
    tp1 = sig.get("target_1h") if sig.get("target_1h") is not None else sig.get("tp1")
    rr = rr_value(side, entry, tp1, stop)
    line = (f"{RR_MARK}盈亏比 {rr_str(rr)}（入场参考 {_px(entry)}（{basis}）→ 官方 TP1 {_px(tp1)}，"
            f"官方止损 {_px(stop)}）")
    if e618 is not None and basis != "1浪回调0.618":
        line += _fmt_0618_note(side, e618, entry, tp1, stop)
    if rr is None:
        line += "（数据缺失或入场参考已越过止损，盈亏比不可用）" if _f(entry) is not None else ""
    return line


def append_first_notice_rr(sig: dict) -> None:
    """Append the RR line to notify_body / notify_line (idempotent). Never raises."""
    try:
        if not isinstance(sig, dict):
            return
        line = first_notice_rr_line(sig)
        fields = [f for f in ("notify_body", "notify_line") if isinstance(sig.get(f), str)]
        if not fields:
            fields = ["notify_body"]
            sig["notify_body"] = sig.get("note") or ""
        for f in fields:
            if RR_MARK not in (sig.get(f) or ""):
                sig[f] = (sig.get(f) or "").rstrip() + "\n" + line
        rr = None
        try:
            rr = first_notice_rr_line(sig)
        except Exception:
            rr = None
        sig["notify_rr_line"] = line
    except Exception:
        pass


# ---- 阶段跟踪通知（第二次通知 / 各加仓节点 / 警示观察 / 止盈参考）----
ADD_KINDS = {
    "stage_second_entry_hint": "30",
    "stage_retest_fail_nonideal": "30",
    "stage_rebreak_third_entry": "30",
    "stage_third_entry_hint": "50",
    "stage_rs_reject_third_entry": "50",
    "stage_fourth_entry_hint": "20",
}
FIRST_ENTRY_KINDS = frozenset({"stage_first_entry_hint", "stage_three_close_left"})


def stage_rr_line(x: dict, kind: str, ticket_state: dict, ref_close=None) -> str:
    side = "long" if is_long_sig(x) else "short"
    row = x.get("row") if isinstance(x.get("row"), dict) else {}
    tp1 = x.get("tp1") if x.get("tp1") is not None else row.get("target_1h")
    official_stop = x.get("stop") if x.get("stop") is not None else row.get("stop")
    rec = ticket_state.get("t57b_stages") if isinstance(ticket_state.get("t57b_stages"), dict) else {}
    cash = ADD_KINDS.get(kind)
    e618_ref = None
    if kind in FIRST_ENTRY_KINDS:
        # T-98 统一口径：主值一律用官方入场，0.618仅作括号附注
        w1 = ticket_state.get("wave1_fib618")
        if isinstance(w1, dict) and w1.get("entry_618") is not None:
            e618_ref = w1["entry_618"]
        entry = row.get("official_entry") if row.get("official_entry") is not None else x.get("entry")
        basis = "官方入场"
        if entry is None and e618_ref is not None:
            entry, basis = e618_ref, "1浪回调0.618"
    elif cash:
        _slot = {"30": "2", "50": "3", "20": "4"}.get(cash)
        r = (rec.get(_slot) if _slot and isinstance(rec.get(_slot), dict) else None) or (rec.get(cash) if isinstance(rec.get(cash), dict) else {})
        if r.get("price") is not None:
            entry, basis = r["price"], "本次触发参考价"
        elif ref_close is not None:
            entry, basis = ref_close, "本次触发收盘价"
        else:
            entry, basis = x.get("entry"), "官方入场"
    else:
        entry = x.get("entry") if x.get("entry") is not None else row.get("official_entry")
        basis = "官方入场"
    stop, stop_lab = official_stop, "官方止损"
    if cash:
        _slot = {"30": "2", "50": "3", "20": "4"}.get(cash)
        r = (rec.get(_slot) if _slot and isinstance(rec.get(_slot), dict) else None) or (rec.get(cash) if isinstance(rec.get(cash), dict) else {})
        if r.get("tight_stop") is not None:
            stop, stop_lab = r["tight_stop"], "收紧保护止损"
    rr = rr_value(side, entry, tp1, stop)
    if not cash:
        line = (f"{RR_MARK}盈亏比 {rr_str(rr)}（入场参考 {_px(entry)}（{basis}）→ 官方 TP1 {_px(tp1)}，"
                f"{stop_lab} {_px(stop)}）")
        if e618_ref is not None and basis != "1浪回调0.618":
            line += _fmt_0618_note(side, e618_ref, entry, tp1, stop)
        return line
    line = (f"{RR_MARK}本次盈亏比 {rr_str(rr)}（本次入场参考 {_px(entry)}（{basis}）→ 官方 TP1 {_px(tp1)}，"
            f"{stop_lab} {_px(stop)}）")
    _slot = {"30": "2", "50": "3", "20": "4"}.get(cash)
    r = (rec.get(_slot) if _slot and isinstance(rec.get(_slot), dict) else None) or (rec.get(cash) if isinstance(rec.get(cash), dict) else {})
    if r.get("combined_avg") is not None:
        m_avg = r["combined_avg"]
        m_rr = rr_value(side, m_avg, tp1, stop)
        line += f"｜加仓后合并均价 {_px(m_avg)}，合并盈亏比 {rr_str(m_rr)}（按{stop_lab} {_px(stop)}）"
        if cash in ("50", "20") and stop_lab != "官方止损":
            m_rr_off = rr_value(side, m_avg, tp1, official_stop)
            line += f"｜按官方止损 {_px(official_stop)} 合并盈亏比 {rr_str(m_rr_off)}"
    else:
        line += "｜加仓后合并均价/合并盈亏比：本次核算未得到合并仓（以前面未入场单开或核算未取到为准）"
    return line


def annotate_stage_candidates(x: dict, bars: list, ticket_state: dict, cands: list) -> list:
    """Append RR line to every stage candidate text and signals[].text. Never raises."""
    try:
        for c in cands or []:
            kind = str(c.get("kind") or "")
            sig0 = (c.get("signals") or [{}])[0]
            ref_close = None
            try:
                cms = sig0.get("confirm_close_ms")
                step = int(x.get("step") or 0)
                if cms is not None and step:
                    for b in bars or []:
                        if int(b[0]) + step == int(cms):
                            ref_close = float(b[4])
                            break
            except Exception:
                ref_close = None
            line = stage_rr_line(x, kind, ticket_state or {}, ref_close)
            if RR_MARK not in (c.get("text") or ""):
                c["text"] = (c.get("text") or "").rstrip() + "\n" + line
            for s in c.get("signals") or []:
                if isinstance(s, dict) and RR_MARK not in (s.get("text") or ""):
                    s["text"] = (s.get("text") or "").rstrip() + "\n" + line
            c["notify_rr_line"] = line
    except Exception:
        pass
    return cands
