"""通知正文：五浪标注 + 100分评分（做多/做空共用模板；旧 /40 四层评分已停用）。

只改文案标注，不改硬门。短边 ledger 已有四层行，但常缺「五浪 …」可见句；
倒头肩 ledger 有「五浪」但无四层。本模块产出可直接贴进 notify_line / note 的样例行。
"""
from __future__ import annotations


def wave_case_of(row: dict) -> str:
    wc = row.get("wave_case")
    if not wc:
        gate = row.get("notify_structure_gate") or {}
        if isinstance(gate, dict):
            wc = gate.get("wave_case")
    return wc or "未判定"


def wave_line(row: dict) -> str:
    wc = wave_case_of(row)
    ls = row.get("row_ls_wave") or (row.get("notify_structure_gate") or {}).get("row_ls_wave")
    extra = f"（本行左肩={ls}）" if ls else ""
    rewritten = "｜已按情形乙改写为第一浪左肩" if row.get("case_yi_ls_rewritten") else ""
    return f"五浪 {wc}{extra}{rewritten}"


def four_layer_line(row: dict) -> str:
    try:
        import symmetry_select_and_score100 as S100
        return S100.notification_score_line(row, prefix=True)
    except Exception:  # noqa: BLE001
        return ""


def format_ihs_notify_line(s: dict) -> str:
    """倒头肩做多通知一行（含五浪 + 四层）。"""
    def fmt(x, nd=6):
        try:
            v = float(x)
        except (TypeError, ValueError):
            return "—"
        if v != v:
            return "—"
        return f"{v:.{nd}g}"

    parts = [
        f"【做多·倒头肩】{s.get('exchange_cn') or s.get('exchange') or ''} {s.get('symbol')} "
        f"{s.get('timeframe') or '15m'} {s.get('status')}",
        f"左肩 {s.get('L_time') or '—'} 低 {fmt(s.get('ls_low'))}",
        f"头 {s.get('H_time') or '—'} 低 {fmt(s.get('head_low'))}",
        f"右肩 {s.get('R_time') or '—'} 低 {fmt(s.get('rs_low'))}",
        f"入场(破位颈线) {fmt(s.get('entry') or s.get('break_level') or s.get('neck'))}",
        f"止损 {fmt(s.get('stop'))}（{s.get('stop_rule_cn') or '右肩低 − 0.5×破位棒ATR'}）",
        f"TP1 {fmt(s.get('target_1h') or s.get('t1'))}",
        f"RR {fmt(s.get('rr') if s.get('rr') is not None else s.get('rr_est'), 3)}",
        f"夹角 {('+' if (s.get('neck_standard_angle_deg') or 0) >= 0 else '')}"
        f"{s.get('neck_standard_angle_deg') if s.get('neck_standard_angle_deg') is not None else '—'}°",
        f"破位棒 {s.get('break_bar_shanghai') or '—'}",
        wave_line(s),
    ]
    fl = four_layer_line(s)
    if fl:
        parts.append(fl)
    gate = s.get("entry_gate_note") or "执行门未过，未回踩不追多"
    tag = s.get("notify_tag") or ""
    if tag:
        parts.insert(1, tag)
    parts.extend([
        gate,
        "未回踩不追多（入场纪律，不扣发）",
        "未验证，建议风险 0.5%，只通知不下单",
    ])
    return "｜".join(parts)


def ensure_short_note_has_wave_and_score(note: str, row: dict) -> str:
    """给做空 note 补上五浪行；四层行若已有则不重复。"""
    text = note or ""
    lines = text.split("\n")
    # drop old 五浪 standalone lines for idempotency
    lines = [ln for ln in lines if not ln.strip().startswith("五浪 ")]
    w = wave_line(row)
    # insert after first paragraph / at top block
    if lines and lines[0].strip():
        lines.insert(1, w)
    else:
        lines = [w] + lines
    body = "\n".join(lines).strip()
    try:
        import symmetry_select_and_score100 as S100
        body = S100.strip_legacy_score_text(body)
    except Exception:  # noqa: BLE001
        pass
    fl = four_layer_line(row)
    if fl and "100分评分" not in body and "形态 " not in body:
        # place after 四维 if present
        out = []
        inserted = False
        for ln in body.split("\n"):
            out.append(ln)
            if (not inserted) and ln.strip().startswith("四维"):
                out.append(fl)
                inserted = True
        if not inserted:
            out.append(fl)
        body = "\n".join(out).strip()
    return body


def user_facing_ihs_block(s: dict) -> str:
    """顾问转发用的多行正文样例（含五浪与评分）。"""
    fl = four_layer_line(s) or "100分评分：形态 —/100 · 量能 —/100 · RSI —/50 · MACD —/50"
    ang = s.get("neck_standard_angle_deg")
    ang_s = f"{float(ang):+.1f}°" if isinstance(ang, (int, float)) else "—"
    return "\n".join([
        f"【做多·倒头肩】{s.get('exchange_cn') or ''} {s.get('symbol')} 15m {s.get('status') or ''}".strip(),
        "未验证，建议风险 0.5%，只通知不下单。未回踩不追多。",
        f"左肩 {s.get('L_time')} 低 {s.get('ls_low')}｜头 {s.get('H_time')} 低 {s.get('head_low')}｜"
        f"右肩 {s.get('R_time')} 低 {s.get('rs_low')}",
        f"入场参考（破位颈线）{s.get('entry') or s.get('neck')}｜止损 {s.get('stop')}｜"
        f"TP1 {s.get('target_1h') or s.get('t1')}｜TP2 {s.get('target_15h') or s.get('t2')}",
        f"官方回踩盈亏比 {s.get('rr') if s.get('rr') is not None else s.get('rr_est')}｜"
        f"夹角 {ang_s}",
        wave_line(s),
        fl,
        s.get("entry_gate_note") or "执行门未过，未回踩不追多。",
    ])
