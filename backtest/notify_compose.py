"""候选通知正文生成：做多（倒头肩）+ 做空（头肩顶）统一带 五浪标注 + 100分评分 + 出图（旧 /40 四层评分已停用）。

- 收盘破颈通知：沿用原 status（可入场 / 已破位·等回踩 等），本模块不改状态。
- 盘中触线：状态改为「盘中触线·未收盘」；之后收盘收回 → 另记「触线后收回」，不改成可入场。
- 统一追加「执行门未过，未回踩不追多/不追空」。
只标注；不改止损、RR_MIN、通知硬门；不下单。
"""
from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
for _p in (HERE, Path("/workspace/trading/backtest"), Path("/workspace/trading/research")):
    if str(_p) not in sys.path:
        sys.path.append(str(_p))

import notify_wave_score_text as NWT  # noqa: E402
try:
    from notify_status_line import prepend_status
except ImportError:  # pragma: no cover
    prepend_status = None  # type: ignore

TOUCH = "盘中触线·未收盘"
RECLAIMED = "触线后收回"


def _last_closed_index(df) -> int | None:
    if df is None or not len(df):
        return None
    if "closed" in df.columns:
        closed = [i for i in range(len(df)) if bool(df["closed"].iloc[i])]
        return closed[-1] if closed else None
    return len(df) - 1


def normalize_score_inputs_ihs(row: dict, df=None) -> dict:
    """四层评分口径统一：
    - p0 = 五浪起点（notify_structure_gate.waves.p0 / v6_ls_start），不用左肩 L；
    - break_i = 首次收盘上破棒（缺则 None，右肩↑末腿记未核到）；
    """
    gate = row.get("notify_structure_gate") or {}
    waves = gate.get("waves") if isinstance(gate, dict) else None
    p0 = None
    if isinstance(waves, dict) and waves.get("p0") is not None:
        p0 = waves.get("p0")
    if p0 is None:
        p0 = row.get("v6_ls_start") or row.get("five_wave_p0")
    if p0 is not None:
        row["p0"] = int(p0)
    if row.get("break_i") is None and row.get("t") is not None:
        row["break_i"] = int(row["t"])
    return row


def attach_annotations(row: dict, df=None, *, side: str | None = None, chart_dir: Path | None = None,
                       chart_name: str | None = None) -> dict:
    side = side or row.get("side") or ("long" if row.get("pattern") == "ihs" else "short")
    lc = _last_closed_index(df)
    try:
        if side == "long":
            import four_layer_ihs as FLI
            normalize_score_inputs_ihs(row, df)
            FLI.attach_four_layer_ihs(row, df, last_closed=lc)
        else:
            import four_layer_score_chart as FL
            if not row.get("four_layer_summary_line"):
                FL.attach_four_layer(row, df, last_closed=lc)
    except Exception as e:  # annotation only
        row["four_layer_error"] = f"{type(e).__name__}: {e}"
    if side == "long" and chart_dir is not None:
        try:
            from render_ihs_long_chart import plot_ihs_long
            name = chart_name or f"{row.get('exchange')}_{row.get('symbol')}_15m_ihs.png"
            p = plot_ihs_long(df, row, Path(chart_dir) / name)
            row["chart"] = str(p)
            row["chart_note"] = "倒头肩做多候选图"
        except Exception as e:  # chart only
            row["chart"] = None
            row["chart_note"] = f"出图失败 {type(e).__name__}: {e}"
    return row


def _gate_note(side: str) -> str:
    return "执行门未过，未回踩不追多" if side == "long" else "执行门未过，未回踩不追空"


def apply_touch_status(row: dict, touch_event: dict | None) -> dict:
    """Set display status for a touch notification. Never writes 可入场."""
    if not touch_event:
        return row
    row["notify_tag"] = TOUCH
    row["status"] = TOUCH
    if touch_event.get("touch_bar_shanghai"):
        row["touch_bar_shanghai"] = touch_event["touch_bar_shanghai"]
    return row


def compose_long_body(row: dict) -> str:
    row = dict(row)
    row["entry_gate_note"] = row.get("entry_gate_note") or _gate_note("long")
    body = NWT.user_facing_ihs_block(row)
    if row.get("notify_tag"):
        lines = body.split("\n")
        lines.insert(1, f"【{row['notify_tag']}】触线棒 {row.get('touch_bar_shanghai') or '—'}；"
                        "未收盘，之后收盘若收回颈内另记「触线后收回」")
        body = "\n".join(lines)
    if row.get("chart"):
        body += f"\n图：{row['chart']}"
    return body


def compose_short_body(row: dict) -> str:
    note = row.get("notify_body") or row.get("note") or ""
    body = NWT.ensure_short_note_has_wave_and_score(note, row)
    if "未回踩不追空" not in body:
        body = (body + "\n" + _gate_note("short")).strip()
    if row.get("notify_tag"):
        body = f"【{row['notify_tag']}】触线棒 {row.get('touch_bar_shanghai') or '—'}\n" + body
    # t534u/t539u: break notices open with three status lines; never「持仓未知」
    if prepend_status is not None and not (body or "").startswith(("概要：", "阶段：")) and row.get("notify_tag") not in (TOUCH, RECLAIMED):
        try:
            st = str(row.get("status") or "")
            situation = "已破位，开始跟踪"
            if "等回踩" in st:
                situation = "已破位等回踩，开始跟踪"
            elif TOUCH in st:
                situation = "盘中触线，未收盘"
            is_long_row = str(row.get("side") or "").lower() == "long" or str(row.get("pattern") or "").lower() == "ihs"
            summary = (
                "概要：大周期首次突破颈线，观察预警、暂不入场、等待本周期站稳确认。"
                if is_long_row else
                "概要：大周期首次跌破颈线，观察预警、暂不入场、等待本周期站稳确认。"
            )
            body = prepend_status(
                body,
                stage="第一次通知（跌破颈线）",
                entry_hint="尚未提示第一次入场",
                situation=situation,
                summary=summary,
            )
        except Exception:
            pass
    return body


def compose(row: dict, df=None, *, side: str | None = None, touch_event: dict | None = None,
            chart_dir: Path | None = None) -> dict:
    side = side or row.get("side") or ("long" if row.get("pattern") == "ihs" else "short")
    out = dict(row)
    original_status = out.get("status")
    attach_annotations(out, df, side=side, chart_dir=chart_dir)
    if touch_event:
        apply_touch_status(out, touch_event)
    out["original_status"] = original_status
    body_c = compose_long_body(out) if side == "long" else compose_short_body(out)
    try:  # T-87：无量突破醒目标注（仅参考，不扣发）
        import break_volume_note as _BVN
        if "观察预警、暂不入场、等待本周期站稳确认" in (body_c or "") and _BVN.row_is_low_volume(out):
            body_c = _BVN.mark_summary(body_c)
    except Exception:
        pass
    try:  # PR-1: ext 1.0 / 0.8H 与形态 TP1 / TP2 分列标注（纯展示）
        import chart_payload_spec as _CPS_PR1
        body_c = _CPS_PR1.append_ext_split_text(body_c, out)
    except Exception:
        pass
    out["candidate_notify_body"] = body_c
    return out
