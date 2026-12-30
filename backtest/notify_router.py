"""Repo-side notify pre-gate, formatting, and dual-channel routing.

Single source of truth for outbound Telegram + Grok Bot webhook decisions.

Iron rule (HS_GROK_WEBHOOK_MODE, default dual_actionable_only):
- Telegram: every qualified signal (Binance + OKX) when Telegram is configured.
- Grok webhook: Binance, OKX, and cross-exchange merged substantive actionable
  nodes continue in parallel. Observation / watch / prep-only / non-actionable
  nodes stay Telegram-only.
- Explicit opt-in `binance_actionable_only` keeps OKX-only nodes Telegram-only.
- Blocked / deduplicated / expired / delisted / disqualified tickets send neither.
"""
from __future__ import annotations

import os
import re
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
CST = ZoneInfo("Asia/Shanghai")

GROK_MODES = frozenset({"dual_actionable_only", "binance_actionable_only", "all", "off"})
DEFAULT_GROK_MODE = "dual_actionable_only"

OBSERVATION_KINDS = frozenset({
    "stage_reverse_incubating",
    "forming",
    "watch",
    "observe_only",
})
OBSERVATION_STATUSES = frozenset({
    "反向孕育观察",
    "观望",
    "forming",
})
OBSERVATION_TEXT_MARKERS = (
    "反向孕育观察",
    "仅反向孕育观察",
    "不是入场信号",
)

ACTIONABLE_KINDS = frozenset({
    "signals",
    "ihs_long",
    "first_break_prep",
    "missed_fib10_notice",
    "valid_break_confirm",
    "stage_first_entry_hint",
    "stage_three_close_left",
    "stage_first_retest_entry",
    "stage_ltf_preentry_window",
    "stage_ltf_preentry_cancel",
    "stage_second_entry_hint",
    "stage_third_entry_hint",
    "stage_fourth_entry_hint",
    "stage_rebreak_third_entry",
    "stage_rs_reject_second_entry",
    "stage_rs_reject_third_entry",
    "stage_retest_fail_nonideal",
    "stage_retest_fail_after_fib",
    "stage_retest_fail_after_second",
    "stage_rs_intrabar_pierce_alert",
    "stage_intrabar_rs_pierce",
    "stage_rs_reclaim_exit",
    "stage_reclaim_early_exit",
    "stage_retest_success_exit",
    "stage_rs_stop_exit",
    "stage_old_runner_force_exit",
    "stage_reverse_handover",
    "stage_fib_1.0",
    "stage_fib_1.272",
    "stage_fib_1.618",
    "stage_tp1",
    "stage_stop",
    "stage_sl",
    "stage_time_floor_exit",
    "stage_span_stall_exit",
    "stage_ltf_neck_retest_start",
    "stage_ltf_neck_reclaim_success",
    "neckline_retest_failure",
})

try:
    import render_from_payload as _RFP_KINDS
    LTF_CHART_KINDS = _RFP_KINDS.LTF_STAGE_KINDS
except Exception:  # noqa: BLE001
    LTF_CHART_KINDS = frozenset({
        "valid_break_confirm",
        "stage_first_entry_hint",
        "stage_three_close_left",
        "stage_first_retest_entry",
        "stage_second_entry_hint",
        "stage_third_entry_hint",
        "stage_fourth_entry_hint",
        "stage_ltf_preentry_window",
        "stage_ltf_preentry_cancel",
        "stage_ltf_neck_retest_start",
        "stage_reclaim_warn_no_add",
        "stage_ltf_neck_reclaim_success",
        "stage_ltf_neck_reclaim_fail",
        "stage_ltf_rs_retest_start",
        "stage_ltf_rs_reclaim_success",
        "stage_ltf_rs_reclaim_fail",
        "stage_ltf_rs_strong_vol_warn",
        "stage_reclaim_early_exit",
        "stage_intrabar_rs_pierce",
        "stage_rs_intrabar_pierce_alert",
        "stage_rs_reclaim_exit",
    })

# Pre-break pool tickets keep their pool status "观望" after the neck is broken.
# For break / entry / follow-up / exit nodes that leftover status must not turn
# the node into an observation. Pure non-execution notices keep the old rule.
POOL_WATCH_STATUS = "观望"
NON_EXECUTION_NOTICE_KINDS = frozenset({
    "missed_fib10_notice",
    "stage_ltf_preentry_cancel",
})
BREAK_FOLLOWUP_KINDS = frozenset(
    k for k in ACTIONABLE_KINDS
    if k not in NON_EXECUTION_NOTICE_KINDS and not k.endswith("_cancel")
)


def _is_non_execution_notice(payload: dict, sig: dict, kind: str) -> bool:
    if kind in NON_EXECUTION_NOTICE_KINDS or kind.endswith("_cancel"):
        return True
    for src in (sig, payload):
        if src.get("already_realized_skip") is True:
            return True
        if str(src.get("downgrade_reason") or "") == "already_realized_skip":
            return True
        if str(src.get("stage") or "") == "已兑现放弃":
            return True
    return False


_CHART_KEYS = (
    "chart", "chart_path", "chart_png", "ltf_chart", "ltf_chart_path",
    "counter_chart", "png",
)


def grok_webhook_mode(env: dict | None = None) -> str:
    src = env if env is not None else os.environ
    mode = str(src.get("HS_GROK_WEBHOOK_MODE", "")).strip().lower()
    return mode if mode in GROK_MODES else DEFAULT_GROK_MODE


def _rows(payload: dict | None) -> list[dict]:
    if not isinstance(payload, dict):
        return []
    sigs = [s for s in (payload.get("signals") or []) if isinstance(s, dict)]
    return sigs or [payload]


def _kind_of(payload: dict, sig: dict | None = None) -> str:
    for src in (sig or {}, payload or {}):
        k = src.get("kind")
        if isinstance(k, str) and k.strip():
            return k.strip()
    sid = str((sig or {}).get("signal_id") or payload.get("signal_id") or "")
    return sid.split("|", 1)[0] if sid else ""


def _texts_of(payload: dict) -> list[str]:
    out: list[str] = []
    seen: set[str] = set()

    def _add(v) -> None:
        if isinstance(v, str):
            t = v.strip()
            if t and t not in seen:
                seen.add(t)
                out.append(t)
        elif isinstance(v, list):
            for item in v:
                _add(item)

    if isinstance(payload, dict):
        for k in ("text", "notify_body", "notify_line", "note", "body"):
            _add(payload.get(k))
        _add(payload.get("notify_lines"))
        for sig in _rows(payload):
            if sig is payload:
                continue
            for k in ("text", "notify_body", "notify_line", "note", "body"):
                _add(sig.get(k))
    return out


def _norm_exchange(value) -> str:
    s = str(value or "").strip().lower()
    if s in {"binance", "bn", "币安"}:
        return "binance"
    if s in {"okx", "okex", "欧易"}:
        return "okx"
    if s.endswith("-swap") or "-usdt-swap" in s:
        return "okx"
    return s


def _exchange_tokens(obj: dict) -> set[str]:
    found: set[str] = set()
    if not isinstance(obj, dict):
        return found
    for k in ("exchange", "venue", "primary_exchange"):
        ex = _norm_exchange(obj.get(k))
        if ex:
            found.add(ex)
    symbol = str(obj.get("symbol") or "")
    if symbol.upper().endswith("-SWAP"):
        found.add("okx")
    sid = str(obj.get("signal_id") or "")
    head = sid.split("|", 1)[0].lower()
    if head in {"binance", "okx"}:
        found.add(head)
    for peer in obj.get("cross_exchange_peers") or []:
        if isinstance(peer, dict):
            found |= _exchange_tokens(peer)
        else:
            ex = _norm_exchange(peer)
            if ex:
                found.add(ex)
    other = obj.get("same_coin_on_other_exchange")
    if isinstance(other, dict):
        found |= _exchange_tokens(other)
    elif other:
        ex = _norm_exchange(other)
        if ex in {"binance", "okx"}:
            found.add(ex)
    venues = obj.get("exchanges") or obj.get("venues")
    if isinstance(venues, (list, tuple, set)):
        for v in venues:
            if isinstance(v, dict):
                found |= _exchange_tokens(v)
            else:
                ex = _norm_exchange(v)
                if ex:
                    found.add(ex)
    nested = obj.get("row") if isinstance(obj.get("row"), dict) else None
    if nested:
        found |= _exchange_tokens(nested)
    return found


def involves_binance(payload: dict | None) -> bool:
    if not isinstance(payload, dict):
        return True
    tokens: set[str] = set()
    tokens |= _exchange_tokens(payload)
    for sig in _rows(payload):
        tokens |= _exchange_tokens(sig)
    if "binance" in tokens:
        return True
    if "okx" in tokens and "binance" not in tokens:
        return False
    # Historical default in this repo: missing exchange means Binance.
    return True


def is_okx_only(payload: dict | None) -> bool:
    return not involves_binance(payload)


def _status_of(payload: dict, sig: dict) -> str:
    for src in (sig, payload):
        for k in ("status", "stage", "pattern_status"):
            v = src.get(k)
            if isinstance(v, str) and v.strip():
                return v.strip()
    return ""


def is_observation(payload: dict | None) -> bool:
    if not isinstance(payload, dict):
        return False
    blob = "\n".join(_texts_of(payload))
    if any(m in blob for m in OBSERVATION_TEXT_MARKERS):
        # Actionable reverse handover / 20% exit copy may mention the old observation.
        kinds = {_kind_of(payload, s) for s in _rows(payload)}
        if kinds & {"stage_reverse_handover", "stage_old_runner_force_exit"}:
            return False
        if "反向孕育观察" in blob or "仅反向孕育观察" in blob:
            return True
    for sig in _rows(payload):
        kind = _kind_of(payload, sig)
        status = _status_of(payload, sig)
        if kind in OBSERVATION_KINDS:
            return True
        if status in OBSERVATION_STATUSES:
            leftover_pool_watch = (
                status == POOL_WATCH_STATUS
                and kind in BREAK_FOLLOWUP_KINDS
                and not _is_non_execution_notice(payload, sig, kind)
            )
            if not leftover_pool_watch:
                return True
        if sig.get("observe_only") is True or sig.get("watch_only") is True:
            return True
        if sig.get("non_actionable") is True:
            return True
        if str(sig.get("tier") or "").lower() in {"watch_only"}:
            return True
    if payload.get("observe_only") is True or payload.get("watch_only") is True:
        return True
    return False


def is_actionable_node(payload: dict | None) -> bool:
    if not isinstance(payload, dict):
        return False
    if is_observation(payload):
        return False
    kinds = {_kind_of(payload, s) for s in _rows(payload)}
    kinds.discard("")
    if kinds & ACTIONABLE_KINDS:
        return True
    blob = "\n".join(_texts_of(payload))
    markers = (
        "有效跌破", "有效突破", "第一次入场", "回踩入场", "加仓",
        "盘中影线/现价已打穿右肩", "盘中打穿右肩",
        "回攻右肩成功", "建议止损离场",
        "旧票 20% 底仓强制离场提醒",
        "斐波那契 1.0", "fib 1.0", "官方 TP1", "止损",
        "小周期前置回踩",
    )
    if any(m in blob for m in markers):
        return True
    # Unknown qualified kinds stay actionable so Binance live custody is not dropped.
    return True


def _parse_expiry(value) -> datetime | None:
    if not value:
        return None
    try:
        d = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
        return d.replace(tzinfo=CST) if d.tzinfo is None else d
    except ValueError:
        return None


def _expired(payload: dict) -> bool:
    now = datetime.now(CST)
    for src in [payload, *_rows(payload)]:
        exp = _parse_expiry(src.get("valid_until_shanghai") or src.get("valid_until"))
        if exp is not None and exp <= now:
            return True
        if src.get("expired") is True:
            return True
    return False


def pre_gate(payload: dict | None, *, log=None) -> dict:
    """Return blocked=True when neither Telegram nor Grok may send."""
    report = {"blocked": False, "reason": ""}
    if not isinstance(payload, dict):
        report.update(blocked=True, reason="invalid_payload")
        return report
    if payload.get("blocked") is True or payload.get("disqualified") is True:
        report.update(blocked=True, reason="blocked")
        return report
    if payload.get("deduplicated") is True or payload.get("duplicate") is True:
        report.update(blocked=True, reason="deduplicated")
        return report
    if _expired(payload):
        report.update(blocked=True, reason="expired")
        return report
    try:
        import notify_guard as NG
        g = NG.apply_runtime_guard(payload, log=log)
        if g.get("blocked"):
            reasons = []
            for item in g.get("blocked_signals") or []:
                reasons.extend(item.get("reasons") or [])
            if any("non_tradable" in str(r) for r in reasons):
                reason = "delisted"
            elif any("hard_structure" in str(r) or "culled" in str(r) for r in reasons):
                reason = "disqualified"
            else:
                reason = "blocked"
            report.update(blocked=True, reason=reason)
            return report
    except Exception:  # noqa: BLE001
        pass
    return report


def _collect_existing_charts(payload: dict) -> list[Path]:
    found: list[Path] = []
    seen: set[str] = set()

    def _add(val) -> None:
        if isinstance(val, (list, tuple)):
            for item in val:
                _add(item)
            return
        if not val:
            return
        path = Path(str(val))
        if path.suffix.lower() not in {".png", ".jpg", ".jpeg", ".webp"}:
            return
        if not path.is_file():
            return
        key = str(path.resolve())
        if key in seen:
            return
        seen.add(key)
        found.append(path)

    for src in [payload, *_rows(payload)]:
        if not isinstance(src, dict):
            continue
        for k in _CHART_KEYS:
            _add(src.get(k))
        _add(src.get("charts"))
    return found


def _is_ltf_chart_path(path: Path) -> bool:
    name = path.name.lower()
    return "_ltf_" in name or name.startswith("ltf_")


def _needs_dual_charts(payload: dict, sig: dict | None = None) -> bool:
    kind = _kind_of(payload, sig)
    if kind in LTF_CHART_KINDS:
        return True
    try:
        import render_from_payload as RFP
        if RFP._needs_ltf_chart(sig or {}):
            return True
        if RFP._needs_ltf_chart(payload):
            return True
    except Exception:  # noqa: BLE001
        pass
    return False


def _maybe_render_charts(payload: dict, existing: list[Path]) -> list[Path]:
    if os.environ.get("PYTEST_CURRENT_TEST") and os.environ.get("HS_TELEGRAM_RENDER_CHARTS") != "1":
        return existing
    if os.environ.get("HS_TELEGRAM_RENDER_CHARTS", "1").strip() in {"0", "false", "no"}:
        return existing
    out_dir = HERE / "scan_out" / "telegram_charts"
    rendered: list[Path] = []
    seen: set[str] = set()

    def _add(path: Path | None) -> None:
        if path is None:
            return
        p = Path(path)
        if not p.is_file():
            return
        key = str(p.resolve())
        if key in seen:
            return
        seen.add(key)
        rendered.append(p)

    for p in existing:
        _add(p)
    has_main = any(not _is_ltf_chart_path(p) for p in rendered)
    has_ltf = any(_is_ltf_chart_path(p) for p in rendered)
    try:
        import render_from_payload as RFP
        payload_spec = payload.get("chart_spec") if isinstance(payload.get("chart_spec"), dict) else None
        for sig in _rows(payload):
            if not has_main:
                try:
                    p = RFP.render_one(sig, out_dir, payload_spec)
                    if p and Path(p).is_file():
                        _add(Path(p))
                        has_main = True
                except Exception:  # noqa: BLE001
                    pass
            if (not has_ltf) and _needs_dual_charts(payload, sig):
                try:
                    lp = RFP.render_ltf_status_for_signal(sig, out_dir, payload_spec)
                    if lp and Path(lp).is_file():
                        _add(Path(lp))
                        has_ltf = True
                except Exception:  # noqa: BLE001
                    pass
    except Exception:  # noqa: BLE001
        return rendered or existing
    return rendered or existing


_EXCHANGE_CN = {"binance": "币安", "okx": "欧易", "bn": "币安", "okex": "欧易"}
_TF_CN = {"15m": "15m", "1h": "1H", "4h": "4H", "1H": "1H", "4H": "4H"}
_PX_RE = re.compile(
    r"(官方入场|入场参考|入场|官方止损|止损|TP1|TP2|0\.50|0\.618)[^\d\-]*(-?\d+(?:\.\d+)?)"
)
_RR_RE = re.compile(r"盈亏比\s*([0-9]+(?:\.[0-9]+)?)")
_CAPTION_SOFT = 1024


def _canonical_display_texts(payload: dict) -> list[str]:
    """One body per signal. Never concatenate text/notify_body/notify_line/note copies."""
    out: list[str] = []
    seen: set[str] = set()

    def _add(v) -> None:
        if isinstance(v, str):
            t = v.strip()
            if t and t not in seen:
                seen.add(t)
                out.append(t)

    rows = [s for s in (payload.get("signals") or []) if isinstance(s, dict)]
    if rows:
        for sig in rows:
            picked = ""
            for k in ("notify_body", "text", "notify_line", "note", "body"):
                v = sig.get(k)
                if isinstance(v, str) and v.strip():
                    picked = v.strip()
                    break
            _add(picked)
        return out
    for k in ("notify_body", "text", "notify_line", "note", "body"):
        v = payload.get(k)
        if isinstance(v, str) and v.strip():
            _add(v)
            break
    if not out:
        lines = payload.get("notify_lines")
        if isinstance(lines, list):
            for item in lines:
                _add(item)
    return out


def _merged_row(payload: dict, sig: dict | None = None) -> dict:
    row = {}
    if isinstance(payload, dict):
        row.update({k: v for k, v in payload.items() if k != "signals"})
    if isinstance(sig, dict) and sig is not payload:
        row.update(sig)
        nested = sig.get("row") if isinstance(sig.get("row"), dict) else None
        if nested:
            for k, v in nested.items():
                row.setdefault(k, v)
    nested_p = payload.get("row") if isinstance(payload.get("row"), dict) else None
    if nested_p:
        for k, v in nested_p.items():
            row.setdefault(k, v)
    return row


def _fnum(v):
    try:
        if v is None or isinstance(v, bool):
            return None
        x = float(v)
        return x if x == x else None
    except (TypeError, ValueError):
        return None


def _px(v) -> str:
    x = _fnum(v)
    if x is None:
        return "—"
    a = abs(x)
    d = 2 if a >= 1000 else 5 if a >= 1 else 6 if a >= 0.01 else 8
    s = f"{x:.{d}f}"
    return s.rstrip("0").rstrip(".") if "." in s else s


def _blob_of(row: dict) -> str:
    parts = []
    for k in ("text", "notify_body", "notify_line", "note", "body"):
        v = row.get(k)
        if isinstance(v, str) and v.strip():
            parts.append(v)
            break
    return parts[0] if parts else ""


def _parse_prices_from_text(blob: str) -> dict:
    found: dict = {}
    for m in _PX_RE.finditer(blob or ""):
        key, val = m.group(1), m.group(2)
        found.setdefault(key, val)
    rr = _RR_RE.search(blob or "")
    if rr:
        found["rr"] = rr.group(1)
    return found


def _side_of(row: dict) -> str:
    side = str(row.get("side") or "").lower()
    sid = str(row.get("signal_id") or "")
    if side == "long" or str(row.get("pattern") or "").lower() == "ihs" or sid.startswith("ihs-long") or "|ihs-long|" in sid:
        return "long"
    blob = _blob_of(row)
    if "倒头肩" in blob or "做多" in blob:
        return "long"
    return "short"


def _exchange_cn(row: dict) -> str:
    if row.get("cross_exchange_label"):
        return str(row.get("cross_exchange_label"))
    if row.get("cross_exchange_merged") or row.get("cross_exchange_peers"):
        return "币安/欧易"
    ex = _norm_exchange(row.get("exchange") or row.get("venue") or "")
    if not ex:
        symbol = str(row.get("symbol") or "")
        ex = "okx" if symbol.upper().endswith("-SWAP") else "binance"
    return _EXCHANGE_CN.get(ex, ex or "币安")


def _tf_cn(row: dict) -> str:
    raw = str(row.get("timeframe") or row.get("tf") or row.get("timeframe_cn") or "").strip()
    key = raw.lower()
    if key in {"15m", "15", "15min"}:
        return "15m"
    if key in {"1h", "60", "60m", "h1"}:
        return "1H"
    if key in {"4h", "240", "240m", "h4"}:
        return "4H"
    return raw or "15m"


# Telegram stage ladder: first line must be unmistakable on a phone preview.
_STAGE_PREP_KINDS = frozenset({
    "first_break_prep", "signals", "ihs_long", "forming", "watch", "observe_only",
    "stage_reverse_incubating",
})
_STAGE_BREAK_KINDS = frozenset({
    "valid_break_confirm", "stage_first_entry_hint", "stage_three_close_left",
})
_STAGE_ENTRY_KINDS = frozenset({
    "stage_first_retest_entry", "stage_ltf_preentry_window",
    "stage_second_entry_hint", "stage_third_entry_hint", "stage_fourth_entry_hint",
    "stage_rebreak_third_entry", "stage_rs_reject_second_entry",
    "stage_rs_reject_third_entry", "stage_reverse_handover",
})
_STAGE_FIB_KINDS = frozenset({
    "stage_fib_1.0", "stage_fib_1.272", "stage_fib_1.618", "stage_tp1",
})
_STAGE_RECLAIM_KINDS = frozenset({
    "stage_ltf_neck_retest_start", "stage_ltf_rs_retest_start",
    "stage_ltf_neck_reclaim_success", "stage_ltf_rs_reclaim_success",
    "stage_high_vol_up_warn", "stage_ltf_rs_strong_vol_warn",
    "stage_neck_reclaim_warn", "stage_reclaim_warn_no_add",
    "stage_rs_intrabar_pierce_alert", "stage_intrabar_rs_pierce",
    "stage_retest_wick_only", "stage_retest_success_watch",
    "stage_retest_success_learn",
})
_STAGE_EARLY_KINDS = frozenset({
    "stage_reclaim_early_exit",
})
_STAGE_VOID_KINDS = frozenset({
    "missed_fib10_notice", "stage_ltf_preentry_cancel",
    "stage_retest_fail_nonideal", "stage_retest_fail_after_fib",
    "stage_retest_fail_after_second", "stage_retest_fail_no_pullback_confirm",
    "neckline_retest_failure", "stage_ltf_neck_reclaim_fail",
    "stage_ltf_rs_reclaim_fail", "stage_rs_reclaim_exit",
    "stage_retest_success_exit",
    "stage_rs_stop_exit", "stage_stop", "stage_sl",
    "stage_time_floor_exit", "stage_span_stall_exit",
    "stage_old_runner_force_exit",
})

_STAGE_CUES = {
    "prep": "只盯盘，先不要开仓。",
    "break": "已进视线，等小周期回踩；未回踩不追。",
    "entry": "回踩到位，按计划评估入场或加仓。",
    "fib": "若已持仓检查止盈或移损；空仓不要追。",
    "reclaim": "综合盘面量价与关键位研判，不凭单条预警机械撤单。",
    "warn": "综合盘面量价与关键位研判，不凭单条预警机械撤单。",
    "early": "评估是否提前离场；未破右肩则继续跟踪，不关票。",
    "void": "本票停止跟踪，不要再追。",
    "system": "这是系统告警，不是开仓信号。",
    "other": "先看阶段，再决定是否动手。",
}

_ENTRY_CUES = {
    "stage_first_retest_entry": "首次回踩到位，按计划评估轻仓入场。",
    "stage_ltf_preentry_window": "小周期回踩窗口打开，可按限价拆单评估。",
    "stage_second_entry_hint": "二次入场窗口，按计划评估加仓。",
    "stage_third_entry_hint": "第一加仓窗口，按计划评估加仓。",
    "stage_fourth_entry_hint": "第二次加仓窗口，按计划评估加仓。",
    "stage_rebreak_third_entry": "二次破颈，按计划评估加仓至正式仓。",
    "stage_rs_reject_second_entry": "反攻失败，按计划评估二次入场。",
    "stage_rs_reject_third_entry": "反攻右肩失败，按计划评估加仓。",
    "stage_reverse_handover": "反向交接节点，按提示处理旧仓与新方向。",
}

_VOID_CUES = {
    "missed_fib10_notice": "未入场已触 Fib 1.0，停止跟踪，不要追单。",
    "stage_ltf_preentry_cancel": "回踩窗口已撤销，拆单作废，不要再挂。",
    "stage_old_runner_force_exit": "旧票底仓强制离场提醒，按提示处理。",
}


def _side_cn(side: str) -> str:
    return "做多" if side == "long" else "做空"


def classify_telegram_stage(kind: str | None, payload: dict | None = None) -> str:
    k = str(kind or "").strip()
    if k in _STAGE_PREP_KINDS:
        return "prep"
    if k in _STAGE_BREAK_KINDS:
        return "break"
    if k in _STAGE_ENTRY_KINDS:
        return "entry"
    if k in _STAGE_FIB_KINDS or k.startswith("stage_fib_"):
        return "fib"
    if k in _STAGE_EARLY_KINDS:
        return "early"
    if (
        k in _STAGE_VOID_KINDS
        or k.endswith("_cancel")
        or k.endswith("_fail")
        or (k.endswith("_exit") and k not in _STAGE_EARLY_KINDS)
        or "retest_fail" in k
        or "missed" in k
    ):
        return "void"
    if k in _STAGE_RECLAIM_KINDS or "warn" in k or "retest_start" in k:
        return "reclaim"
    if isinstance(payload, dict) and is_observation(payload):
        return "prep"
    return "other"


def stage_banner_lines(payload: dict | None) -> list[str]:
    payload = payload if isinstance(payload, dict) else {}
    rows = _rows(payload)
    sig = rows[0] if rows else payload
    kind = _kind_of(payload, sig if isinstance(sig, dict) else None)
    family = classify_telegram_stage(kind, payload)
    side = _side_of(_merged_row(payload, sig if isinstance(sig, dict) else None))
    side_s = _side_cn(side)
    titles = {
        "prep": "🟡 🏷️ 【第1阶段｜预备观察】",
        "break": f"🔴 🏷️ 【第2阶段｜确认破颈｜{side_s}】",
        "entry": f"🎯 🏷️ 【第3阶段｜回踩到位·入场窗口｜{side_s}】",
        "fib": f"🚀 🏷️ 【第4阶段｜到达Fib·落袋/移损｜{side_s}】",
        "reclaim": "⚠️ 🏷️ 【回攻/防守预警】",
        "warn": "⚠️ 🏷️ 【回攻/防守预警】",
        "early": "🛡️ 🏷️ 【提前离场评估】",
        "void": "⛔ 🏷️ 【已错失/失效｜关票】",
        "system": "🛠️ 🏷️ 【系统｜扫描链路告警】",
        "other": "📌 🏷️ 【阶段跟踪】",
    }
    cue = _STAGE_CUES[family]
    if family == "entry":
        cue = _ENTRY_CUES.get(kind, cue)
    elif family == "early":
        cue = "评估是否提前离场；未破右肩则继续跟踪，不关票。"
        layer = {}
        row = _merged_row(payload, sig if isinstance(sig, dict) else None)
        if isinstance(row.get("t90_reclaim_layer"), dict):
            layer = row.get("t90_reclaim_layer")
        elif isinstance(payload.get("t90_reclaim_layer"), dict):
            layer = payload.get("t90_reclaim_layer")
        rule = str(layer.get("rule") or "")
        if rule in {"htf_close_beyond_rs", "ltf_vol_body_beyond_rs"}:
            cue = "已破右肩防线，按提示减仓或离场，不要加仓。"
    elif family == "void":
        cue = _VOID_CUES.get(kind, cue)
        if kind.endswith("_exit") or kind in {"stage_stop", "stage_sl"}:
            cue = "按提示离场或停止跟踪，不要加仓。"
    elif family == "break":
        cue = f"已进视线，等小周期回踩；未回踩不追{side_s[-1]}。"
    elif family == "prep" and kind == "first_break_prep":
        cue = "破颈预备，只盯盘，先不要开仓。"
    elif family in {"reclaim", "warn"}:
        cue = "综合盘面量价与关键位研判，不凭单条预警机械撤单。"
    return [titles[family], f"👉 决策提示：{cue}"]


def compose_telegram_text(payload: dict | None, stamp_header: str, body: str) -> str:
    banner = stage_banner_lines(payload)
    parts = list(banner)
    if stamp_header:
        parts.append(stamp_header)
    if body:
        parts.append(body)
    return "\n".join(parts).strip()


CANCEL_HEADLINE = "回踩窗口撤销，拆单作废"
CANCEL_REASON_CN = {
    "ltf_body_reclaim": "小周期放量实体收回颈线内侧",
    "fib10": "已触 fib 1.0，剩余未成交拆单作废",
    "window_timeout": "回踩窗口超时",
    "htf_close_reclaim": "大周期收盘收回颈内，未能站稳颈外",
    "plan_b_red": "方案 B 红牌，窗口撤销",
}


def is_cancel_kind(kind: str | None) -> bool:
    k = str(kind or "").strip()
    return bool(k) and k.endswith("_cancel")


def _cancel_reason_text(row: dict, payload: dict) -> str:
    raw = ""
    for src in (row, payload):
        if not isinstance(src, dict):
            continue
        for key in ("ltf_preentry_cancel_reason", "cancel_reason", "void_reason"):
            val = src.get(key)
            if isinstance(val, str) and val.strip():
                raw = val.strip()
                break
        if raw:
            break
    if not raw:
        blob = _blob_of(row) or str((payload or {}).get("text") or "")
        m = re.search(r"原因[:：]\s*(.+)", blob)
        if m:
            raw = m.group(1).strip().splitlines()[0].strip()
        else:
            m = re.search(r"撤销[（(]([^）)]+)[）)]", blob)
            if m:
                raw = m.group(1).strip()
    if not raw:
        return ""
    return CANCEL_REASON_CN.get(raw, raw)


def _cancel_card(payload: dict, sig: dict) -> str:
    row = _merged_row(payload, sig)
    side = _side_of(row)
    direction = "倒头肩做多" if side == "long" else "头肩顶做空"
    ident = f"{_exchange_cn(row)} {row.get('symbol') or '—'} · {_tf_cn(row)} · {direction}"
    lines = [ident, CANCEL_HEADLINE]
    reason = _cancel_reason_text(row, payload)
    if reason:
        lines.append(f"原因：{reason}")
    lines.append("只通知不下单")
    return "\n".join(lines)


def _score_line(row: dict, payload: dict) -> str:
    try:
        import symmetry_select_and_score100 as _S100
        kind = _kind_of(payload, row)
        if _S100.kind_needs_score_line(kind):
            line = _S100.notification_score_line(row, prefix=False) or _S100.notification_score_line(payload, prefix=False)
        else:
            line = _S100.public_score_line(row, prefix=False) or _S100.public_score_line(payload, prefix=False)
        if line:
            if line.startswith("100分评分"):
                line = line.split("：", 1)[-1].strip()
            return line
    except Exception:  # noqa: BLE001
        pass
    blob = _blob_of(row)
    m = re.search(
        r"形态\s*(?:\d+(?:\.\d+)?|—)/100\s*·\s*量能\s*(?:\d+(?:\.\d+)?|—)/100\s*·\s*"
        r"RSI\s*(?:\d+(?:\.\d+)?|—)/50\s*·\s*MACD\s*(?:\d+(?:\.\d+)?|—)/50",
        blob,
    )
    return m.group(0) if m else ""


def _lookup_text(row: dict, payload: dict, *keys) -> str:
    sources = [row, payload]
    nested = row.get("row") if isinstance(row.get("row"), dict) else None
    if nested:
        sources.append(nested)
    nested_p = payload.get("row") if isinstance(payload.get("row"), dict) else None
    if nested_p:
        sources.append(nested_p)
    for src in sources:
        if not isinstance(src, dict):
            continue
        for k in keys:
            v = src.get(k)
            if isinstance(v, str) and v.strip():
                return v.strip()
    return ""


def _lookup_lines(row: dict, payload: dict, *keys) -> list[str]:
    sources = [row, payload]
    nested = row.get("row") if isinstance(row.get("row"), dict) else None
    if nested:
        sources.append(nested)
    for src in sources:
        if not isinstance(src, dict):
            continue
        for k in keys:
            v = src.get(k)
            if isinstance(v, str) and v.strip():
                return [v.strip()]
            if isinstance(v, (list, tuple)):
                lines = [str(x).strip() for x in v if str(x).strip()]
                if lines:
                    return lines
    return []


def _blob_line_with(blob: str, *needles: str) -> str:
    for ln in str(blob or "").splitlines():
        s = ln.strip()
        if s and any(n in s for n in needles):
            return s
    return ""


def _cross_exchange_block(row: dict, payload: dict) -> list[str]:
    """Keep full dual-venue unit-diff text and both venues' official prices."""
    lines = _lookup_lines(row, payload, "cross_exchange_lines")
    unit = _lookup_text(row, payload, "cross_exchange_unit_diff_line")
    blob = _blob_of(row)
    out: list[str] = []
    seen: set[str] = set()

    def _add(text: str) -> None:
        t = str(text or "").strip()
        if t and t not in seen:
            seen.add(t)
            out.append(t)

    if unit:
        _add(unit)
    for ln in lines:
        _add(ln)
    if not out:
        recovered = _blob_line_with(blob, "计价单位差异", "计价倍数")
        if recovered:
            _add(recovered)
        for ln in str(blob or "").splitlines():
            s = ln.strip()
            if s.startswith("币安 ") or s.startswith("欧易 ") or s.startswith("对照 "):
                if "官方入场" in s or "入场" in s:
                    _add(s)
    return out


def _wave_status_line(row: dict, payload: dict) -> str:
    line = _lookup_text(
        row, payload,
        "wave_status_line", "five_wave_note", "five_wave_label",
        "wave_note", "five_wave_annotate",
    )
    if line:
        return line
    try:
        import notify_wave_score_text as _NWT
        if row.get("wave_case") or (isinstance(row.get("notify_structure_gate"), dict)
                                    and row["notify_structure_gate"].get("wave_case")):
            return _NWT.wave_line(row)
        if payload.get("wave_case"):
            return _NWT.wave_line(payload)
    except Exception:  # noqa: BLE001
        pass
    return _blob_line_with(_blob_of(row), "五浪")


def _cluster_line(row: dict, payload: dict) -> str:
    line = _lookup_text(row, payload, "batch_cluster_line", "cluster_line")
    if line:
        return line
    return _blob_line_with(_blob_of(row), "同批相关簇")


def _weak_structure_line(row: dict, payload: dict) -> str:
    bits: list[str] = []
    for key in ("weak_structure_line", "daily_headwind_yellow_text", "htf_strict_yellow_text"):
        line = _lookup_text(row, payload, key)
        if line and line not in bits and not any(line in b for b in bits):
            bits.append(line)
    if bits:
        return "；".join(bits)
    return _blob_line_with(_blob_of(row), "弱形慎试", "弱结构")


def _liq_warning_line(row: dict, payload: dict) -> str:
    line = _lookup_text(row, payload, "big_money_liq_warning")
    if line:
        return line
    return _blob_line_with(_blob_of(row), "插针")


def _short_tags(payload: dict, row: dict) -> str:
    bits: list[str] = []
    regime = (
        row.get("market_regime_state") or row.get("plan_b_regime") or row.get("market_regime")
        or payload.get("market_regime_state") or payload.get("plan_b_regime")
    )
    if regime:
        bits.append(f"大盘 {regime}")
    elif row.get("btc_line") or payload.get("btc_line"):
        bits.append(str(row.get("btc_line") or payload.get("btc_line")).strip())
    bm = payload.get("big_money_line") or row.get("big_money_line")
    if isinstance(bm, str) and bm.strip():
        bits.append(bm.strip())
    # de-dup while preserving order
    out: list[str] = []
    seen: set[str] = set()
    for b in bits:
        if b and b not in seen:
            seen.add(b)
            out.append(b)
    return "｜".join(out)


def _rr_value(row: dict, side: str, entry, stop, tp1):
    if row.get("rr") is not None:
        v = _fnum(row.get("rr"))
        if v is not None:
            return v
    if row.get("official_rr") is not None:
        v = _fnum(row.get("official_rr"))
        if v is not None:
            return v
    e, s, t = _fnum(entry), _fnum(stop), _fnum(tp1)
    if e is None or s is None or t is None:
        parsed = _parse_prices_from_text(_blob_of(row)).get("rr")
        return _fnum(parsed)
    risk = (e - s) if side == "long" else (s - e)
    rew = (t - e) if side == "long" else (e - t)
    if risk <= 0:
        return None
    return rew / risk


def _sizing_lines(row: dict, payload: dict, side: str, entry, stop) -> list[str]:
    kind = _kind_of(payload, row)
    try:
        import break_sizing_notify as _BSN
        needs = _BSN.kind_needs_entry_sizing(kind)
    except Exception:  # noqa: BLE001
        needs = False
    if not needs:
        return []
    lev = row.get("telegram_locked_leverage")
    if lev is None:
        lev = row.get("locked_leverage")
    skip = row.get("telegram_size_skip")
    err = row.get("telegram_sizing_error")
    try:
        import break_sizing_notify as _BSN
        cons = _BSN.conservative_safe_leverage(row, stop)
        if cons is not None:
            lev = int(cons) if lev is None else min(int(lev), int(cons))
        loss_lines = _BSN.allowed_loss_size_lines(row, entry, stop)
    except Exception:  # noqa: BLE001
        loss_lines = []
    fib_note = "（覆盖官方入场与0.382/0.50/0.618回踩档，强平缓冲≥1.25×）"
    lines = []
    if lev is not None:
        lines.append(f"开仓杠杆 {int(lev)}×｜最高安全整数杠杆 {int(lev)}×{fib_note}")
    else:
        lines.append(f"开仓杠杆 —｜最高安全整数杠杆 —{('｜' + str(err)) if err else ''}")
    if loss_lines:
        lines.extend(loss_lines)
    elif skip:
        lines.append(f"开仓数量 {skip}")
    else:
        size = row.get("telegram_size_display")
        if size:
            lines.append(f"开仓数量 {size}")
        else:
            reason = err or "未取到合约规格"
            lines.append(f"开仓数量 暂未取到（{reason}）")
    add = row.get("telegram_add_size_display")
    if add:
        lines.append(f"若前序已成交还需加 {add}")
    note = row.get("telegram_rounding_note")
    if note:
        lines.append(str(note)[:80])
    return lines


def _compact_card(payload: dict, sig: dict) -> str:
    row = _merged_row(payload, sig)
    blob = _blob_of(row)
    parsed = _parse_prices_from_text(blob)
    side = _side_of(row)
    kind = _kind_of(payload, row)
    if is_cancel_kind(kind):
        return _cancel_card(payload, sig)
    entry = row.get("official_entry")
    if entry is None:
        entry = row.get("entry")
    if entry is None:
        entry = row.get("neck")
    if entry is None:
        entry = parsed.get("官方入场") or parsed.get("入场参考") or parsed.get("入场")
    stop = row.get("stop") if row.get("stop") is not None else row.get("official_stop")
    if stop is None:
        stop = parsed.get("官方止损") or parsed.get("止损")
    tp1 = row.get("target_1h") if row.get("target_1h") is not None else row.get("tp1")
    if tp1 is None:
        tp1 = parsed.get("TP1")
    tp2 = row.get("target_15h") if row.get("target_15h") is not None else row.get("tp2")
    if tp2 is None:
        tp2 = parsed.get("TP2")
    f382 = row.get("wave1_fib382_entry")
    f50 = row.get("wave1_fib50_entry")
    f618 = row.get("wave1_fib618_entry")
    meta = row.get("wave1_fib618_meta") if isinstance(row.get("wave1_fib618_meta"), dict) else {}
    if f382 is None:
        f382 = meta.get("entry_382") or parsed.get("0.382")
    if f50 is None:
        f50 = meta.get("entry_50") or parsed.get("0.50")
    if f618 is None:
        f618 = meta.get("entry_618") or parsed.get("0.618")
    direction = "倒头肩做多" if side == "long" else "头肩顶做空"
    ident = f"{_exchange_cn(row)} {row.get('symbol') or '—'} · {_tf_cn(row)} · {direction}"
    lines = [
        ident,
        (
            f"入场 {_px(entry)}"
            + (f"｜0.382 {_px(f382)}" if f382 is not None else "")
            + (f"｜0.50 {_px(f50)}" if f50 is not None else "")
            + (f"｜0.618 {_px(f618)}" if f618 is not None else "")
        ),
        f"止损 {_px(stop)}｜TP1 {_px(tp1)}｜TP2 {_px(tp2)}｜盈亏比 "
        + (f"{_rr_value(row, side, entry, stop, tp1):.2f}" if _rr_value(row, side, entry, stop, tp1) is not None else "—"),
    ]
    lines.extend(_sizing_lines(row, payload, side, entry, stop))
    score = _score_line(row, payload)
    if score:
        lines.append(f"评分 {score}")
    tags = _short_tags(payload, row)
    if tags:
        lines.append(tags)
    extras: list[str] = []
    extras.extend(_cross_exchange_block(row, payload))
    if kind == "first_break_prep":
        try:
            import first_break_prep as _FBP
            extras.append(f"高周期顺逆风：{_FBP.wind_text(row, side)}")
        except Exception:  # noqa: BLE001
            extras.append("高周期顺逆风：顺逆风待核")
    for item in (
        _wave_status_line(row, payload),
        _cluster_line(row, payload),
        _weak_structure_line(row, payload),
        _liq_warning_line(row, payload),
    ):
        if item:
            extras.append(item)
    joined = "\n".join(lines)
    seen_extra: set[str] = set()
    for extra in extras:
        text = str(extra).strip()
        if not text or text in seen_extra or text in joined:
            continue
        seen_extra.add(text)
        lines.append(text)
        joined = joined + "\n" + text
    try:  # PR-1: ext 1.0 / 0.8H 与形态 TP1 / TP2 分列标注（纯展示，Telegram 实际卡片入口）
        import chart_payload_spec as _CPS_PR1
        for _ln in _CPS_PR1.ext_split_lines(row):
            if _ln not in lines:
                lines.append(_ln)
    except Exception:  # noqa: BLE001
        pass
    lines.append("只通知不下单")
    return "\n".join(lines)


def format_notification(payload: dict | None) -> dict:
    payload = payload if isinstance(payload, dict) else {}
    if str(payload.get("kind") or "") == "missed_fib10_notice":
        text = str(payload.get("text") or "")
        if not text:
            rows = [s for s in (payload.get("signals") or []) if isinstance(s, dict)]
            text = str((rows[0].get("text") if rows else "") or "")
        stamp = datetime.now(CST).strftime("%Y-%m-%d %H:%M:%S")
        return {"text": compose_telegram_text(payload, f"北京时间 {stamp}", text), "images": []}
    kind_early = _kind_of(payload, (_rows(payload) or [{}])[0])
    cancel_notice = is_cancel_kind(kind_early)
    if not cancel_notice:
        try:
            import symmetry_select_and_score100 as _S100
            for key in ("text", "notify_body", "notify_line", "note", "body"):
                if isinstance(payload.get(key), str) and payload.get(key):
                    payload[key] = _S100.strip_legacy_score_text(payload[key])
            for sig in _rows(payload):
                if isinstance(sig, dict):
                    _S100.sanitize_score_fields(sig)
            _S100.ensure_payload_score_line(payload)
            kind = _kind_of(payload, (_rows(payload) or [{}])[0])
            pub = payload.get("score100_display_line")
            if not pub:
                if _S100.kind_needs_score_line(kind):
                    pub = _S100.notification_score_line(payload, prefix=True)
                    if not pub:
                        rows = _rows(payload)
                        if rows:
                            pub = _S100.notification_score_line(rows[0], prefix=True)
                else:
                    pub = _S100.public_score_line(payload, prefix=True)
                    if not pub:
                        rows = _rows(payload)
                        if rows:
                            pub = _S100.public_score_line(rows[0], prefix=True)
            if pub:
                payload["score100_display_line"] = pub
        except Exception:  # noqa: BLE001
            pass
        try:
            import break_sizing_notify as _BSN
            _BSN.ensure_payload_sizing(payload)
        except Exception:  # noqa: BLE001
            pass
    stamp = datetime.now(CST).strftime("%Y-%m-%d %H:%M:%S")
    header = f"北京时间 {stamp}"
    rows = [s for s in (payload.get("signals") or []) if isinstance(s, dict)]
    cards: list[str] = []
    if rows and any(r.get("symbol") or payload.get("symbol") for r in rows):
        for sig in rows:
            cards.append(_compact_card(payload, sig))
    else:
        parts = _canonical_display_texts(payload)
        body_fallback = "\n".join(parts).strip()
        extras: list[str] = []
        score_line = payload.get("score100_display_line")
        if (
            isinstance(score_line, str)
            and score_line.strip()
            and score_line.strip() not in body_fallback
            and not (
                "形态" in body_fallback and "量能" in body_fallback and "RSI" in body_fallback
                and "MACD" in body_fallback and "/100" in body_fallback and "/50" in body_fallback
            )
        ):
            extras.append(score_line.strip())
        for key in ("big_money_line", "big_money_liq_warning", "freshness_line"):
            val = payload.get(key)
            if isinstance(val, str) and val.strip() and val.strip() not in body_fallback:
                extras.append(val.strip())
        if extras:
            body_fallback = (body_fallback + "\n" + "\n".join(extras)).strip() if body_fallback else "\n".join(extras)
        cards = [body_fallback] if body_fallback else []
    body = "\n\n".join(c for c in cards if c).strip()
    fresh = payload.get("freshness_line")
    if isinstance(fresh, str) and fresh.strip() and fresh.strip() not in body:
        body = (body + "\n" + fresh.strip()).strip() if body else fresh.strip()
    text = compose_telegram_text(payload, header, body)
    if len(text) > _CAPTION_SOFT and rows:
        # Keep trading-critical fields intact. Optional rounding/addenda may drop;
        # overflow itself is split by telegram_notifier (caption + follow-up text).
        trimmed = []
        for card in cards:
            keep = []
            for ln in card.splitlines():
                if ln.startswith("若前序已成交") or ln.startswith("风险偏差") or "取整" in ln:
                    continue
                keep.append(ln)
            trimmed.append("\n".join(keep))
        body = "\n\n".join(trimmed).strip()
        text = compose_telegram_text(payload, header, body)
    images = _maybe_render_charts(payload, _collect_existing_charts(payload))
    return {"text": text, "images": images}



# ---------------------------------------------------------------------------
# T-91: Three-tier routing (Telegram full radar / Signal Room curated / 1:1)
# + shared canonical signal_id across Telegram, Signal Room webhook & ledger.
# ---------------------------------------------------------------------------
SIGNAL_ROOM_CURATED_GATE_ENV = "HS_SIGNAL_ROOM_CURATED_GATE"
SIGNAL_ROOM_MIN_PATTERN_SCORE_ENV = "HS_SIGNAL_ROOM_MIN_PATTERN_SCORE"
SIGNAL_ROOM_EXTREME_B_ATR_ENV = "HS_SIGNAL_ROOM_EXTREME_B_ATR_MULT"
SIGNAL_ROOM_CLUSTER_MAX_ENV = "HS_SIGNAL_ROOM_CLUSTER_MAX"

DEFAULT_SIGNAL_ROOM_MIN_PATTERN_SCORE = 50.0
DEFAULT_SIGNAL_ROOM_EXTREME_B_ATR_MULT = 1.5
DEFAULT_SIGNAL_ROOM_CLUSTER_MAX = 2

# First-break prep / stage-1 observation stays in silent pool + Telegram ledger.
SILENT_POOL_KINDS = frozenset({
    "first_break_prep",
})

# In-position alerts, exit nodes, and TP/SL notices bypass the new-entry curated gate.
IN_POSITION_ALERT_KINDS = frozenset({
    "adverse_in_position_alert",
    "stage_rs_intrabar_pierce_alert",
    "stage_intrabar_rs_pierce",
    "stage_rs_reclaim_exit",
    "stage_reclaim_early_exit",
    "stage_retest_success_exit",
    "stage_rs_stop_exit",
    "stage_stop",
    "stage_sl",
    "stage_old_runner_force_exit",
    "stage_reverse_handover",
    "stage_fib_1.0",
    "stage_fib_1.272",
    "stage_fib_1.618",
    "stage_tp1",
    "stage_time_floor_exit",
    "stage_span_stall_exit",
    "stage_ltf_neck_reclaim_success",
    "stage_ltf_rs_reclaim_success",
    "stage_neck_reclaim_warn",
    "stage_reclaim_warn_no_add",
    "stage_ltf_rs_strong_vol_warn",
    "stage_high_vol_up_warn",
})

# H&S new-entry candidate kinds subject to the T-91 curated Signal Room gate.
# System / unknown / synthetic non-candidate kinds pass through untouched.
NEW_ENTRY_CURATED_KINDS = frozenset({
    "signals",
    "ihs_long",
    "valid_break_confirm",
    "stage_first_entry_hint",
    "stage_three_close_left",
    "stage_ltf_preentry_window",
    "stage_first_retest_entry",
    "stage_second_entry_hint",
    "stage_third_entry_hint",
    "stage_fourth_entry_hint",
    "stage_rebreak_third_entry",
    "stage_rs_reject_second_entry",
    "stage_rs_reject_third_entry",
})

# Stage kinds that already represent a confirmed pullback / retest entry window.
PULLBACK_WINDOW_STAGE_KINDS = frozenset({
    "stage_first_retest_entry",
    "stage_second_entry_hint",
    "stage_third_entry_hint",
    "stage_fourth_entry_hint",
    "stage_rebreak_third_entry",
    "stage_rs_reject_second_entry",
    "stage_rs_reject_third_entry",
})

_PATTERN_SCORE_TEXT_RE = re.compile(r"形态\s*([0-9]+(?:\.[0-9]+)?)\s*/\s*100")


def signal_room_curated_gate_enabled(env: dict | None = None) -> bool:
    src = env if env is not None else os.environ
    raw = str(src.get(SIGNAL_ROOM_CURATED_GATE_ENV, "1")).strip().lower()
    return raw not in {"0", "false", "no", "off"}


def signal_room_min_pattern_score(env: dict | None = None) -> float:
    src = env if env is not None else os.environ
    raw = str(src.get(SIGNAL_ROOM_MIN_PATTERN_SCORE_ENV, "")).strip()
    if raw:
        v = _fnum(raw)
        if v is not None and v >= 0:
            return float(v)
    return DEFAULT_SIGNAL_ROOM_MIN_PATTERN_SCORE


def signal_room_extreme_b_atr_mult(env: dict | None = None) -> float:
    src = env if env is not None else os.environ
    raw = str(src.get(SIGNAL_ROOM_EXTREME_B_ATR_ENV, "")).strip()
    if raw:
        v = _fnum(raw)
        if v is not None and v > 0:
            return float(v)
    return DEFAULT_SIGNAL_ROOM_EXTREME_B_ATR_MULT


def signal_room_cluster_max(env: dict | None = None) -> int:
    src = env if env is not None else os.environ
    raw = str(src.get(SIGNAL_ROOM_CLUSTER_MAX_ENV, "")).strip()
    if raw:
        try:
            n = int(raw)
            if n >= 1:
                return n
        except ValueError:
            pass
    return DEFAULT_SIGNAL_ROOM_CLUSTER_MAX


def _has_structural_anchor(row: dict) -> bool:
    nested = row.get("row") if isinstance(row.get("row"), dict) else {}
    spec = row.get("chart_spec") if isinstance(row.get("chart_spec"), dict) else {}
    idx = spec.get("idx_ms") if isinstance(spec.get("idx_ms"), dict) else {}
    for k in ("H_time", "H_ms", "H", "tb", "break_i", "break_bar_shanghai", "rs_t", "R_time", "R"):
        for src in (row, nested, idx):
            if isinstance(src, dict) and src.get(k) not in (None, ""):
                return True
    return False


def _unwrap_stage_signal_id(raw_sid: str, kind: str = "") -> str:
    s = str(raw_sid or "").strip()
    if not s:
        return ""
    parts = s.split("|")
    if len(parts) >= 2 and (parts[0] == kind or parts[0].startswith("stage_") or parts[0] == "missed_fib10_notice"):
        rest = parts[1:]
        # Stage emitter format: "{kind}|{base_signal_id}|{extra_key}"
        if len(rest) >= 2 and parts[0].startswith("stage_"):
            return "|".join(rest[:-1]).strip()
        return "|".join(rest).strip()
    return s


def canonical_signal_id(payload: dict | None, sig: dict | None = None) -> str:
    """Resolve one stable canonical signal_id shared across Telegram, Signal Room, and ledger."""
    if not isinstance(payload, dict) and not isinstance(sig, dict):
        return ""
    row = _merged_row(payload or {}, sig)
    for k in ("canonical_signal_id", "source_signal_id"):
        v = row.get(k)
        if isinstance(v, str) and v.strip():
            return v.strip()
    if row.get("symbol") and _has_structural_anchor(row):
        try:
            import notify_delivery as _ND
            pk = _ND.physical_pattern_key(row)
            if pk:
                return pk
        except Exception:  # noqa: BLE001
            pass
    kind = _kind_of(payload or {}, sig)
    for src in (sig or {}, payload or {}, row):
        raw = src.get("signal_id")
        if isinstance(raw, str) and raw.strip():
            unwrapped = _unwrap_stage_signal_id(raw, kind)
            if unwrapped:
                return unwrapped
    try:
        import notify_delivery as _ND
        fallback = _ND.sid(row)
        if fallback and fallback.strip("|"):
            return fallback
    except Exception:  # noqa: BLE001
        pass
    for k in ("pattern_id", "source_event_id", "event_id"):
        v = row.get(k)
        if isinstance(v, str) and v.strip():
            return v.strip()
    return ""


def ensure_shared_signal_id(payload: dict | None) -> str:
    """Stamp the shared canonical signal_id onto payload and each signal without breaking stage ids."""
    if not isinstance(payload, dict):
        return ""
    rows = [s for s in (payload.get("signals") or []) if isinstance(s, dict)]
    primary = canonical_signal_id(payload, rows[0] if rows else None)
    if primary:
        payload["canonical_signal_id"] = primary
        if not payload.get("signal_id"):
            payload["signal_id"] = primary
        elif _unwrap_stage_signal_id(str(payload.get("signal_id")), _kind_of(payload, rows[0] if rows else None)) == primary:
            payload["signal_id"] = primary
    for sig in rows:
        sid = canonical_signal_id(payload, sig) or primary
        if sid:
            sig["canonical_signal_id"] = sid
            if not sig.get("signal_id"):
                sig["signal_id"] = sid
    return primary


def is_in_position_alert(payload: dict | None, sig: dict | None = None) -> bool:
    if not isinstance(payload, dict):
        return False
    row = _merged_row(payload, sig)
    kind = _kind_of(payload, sig)
    if kind in IN_POSITION_ALERT_KINDS:
        return True
    for flag in ("in_position", "live_position", "has_live_position", "position_alert", "is_position_alert"):
        if row.get(flag) is True or payload.get(flag) is True:
            return True
    return False


def extract_pattern_score(row: dict) -> float | None:
    for k in ("score100_pattern", "pattern_score"):
        v = _fnum(row.get(k))
        if v is not None:
            return v
    for k in ("score100_display_line", "score100_summary_line", "text", "notify_body", "notify_line", "note", "body"):
        txt = row.get(k)
        if isinstance(txt, str) and txt:
            m = _PATTERN_SCORE_TEXT_RE.search(txt)
            if m:
                v = _fnum(m.group(1))
                if v is not None:
                    return v
    return None


def _extract_rr(row: dict) -> float | None:
    for k in ("rr_tp1", "rr", "rr_est", "official_rr", "score100_rr_val"):
        v = _fnum(row.get(k))
        if v is not None:
            return v
    entry = _fnum(row.get("official_entry") if row.get("official_entry") is not None else row.get("entry") or row.get("neck") or row.get("break_level"))
    stop = _fnum(row.get("official_stop") if row.get("official_stop") is not None else row.get("stop"))
    tp1 = _fnum(row.get("tp1") if row.get("tp1") is not None else row.get("target_1h"))
    if entry is not None and stop is not None and tp1 is not None:
        risk = abs(entry - stop)
        reward = abs(tp1 - entry)
        if risk > 0:
            return reward / risk
    parsed = _parse_prices_from_text(_blob_of(row))
    return _fnum(parsed.get("rr"))


def _is_red_card(row: dict) -> bool:
    if row.get("red_card") is True or row.get("market_regime_blocked") is True or row.get("risk_veto") is True:
        return True
    try:
        import ltf_preentry_split as _LPS
        if _LPS.plan_b_blocked(row):
            return True
    except Exception:  # noqa: BLE001
        if row.get("htf_strict_blocked") is True:
            return True
        audit = row.get("htf_strict_gate")
        if isinstance(audit, dict) and audit.get("blocked") is True:
            return True
    for k in ("risk_card", "regime_card", "gate_mode", "htf_strict_reason_code"):
        val = str(row.get(k) or "").strip().lower()
        if val in {"red", "red_card", "红牌"}:
            return True
    return False


def detect_extreme_b_pullback(
    bars: list | None,
    *,
    side: str,
    neck: float | None,
    atr14: float | None,
    min_atr_mult: float = DEFAULT_SIGNAL_ROOM_EXTREME_B_ATR_MULT,
) -> dict:
    """Detect >= 1.5*ATR effective extreme B away from neckline and entry into pullback window."""
    nk = _fnum(neck)
    atr = _fnum(atr14)
    side_s = "long" if str(side or "").lower() == "long" else "short"
    out = {"ok": False, "extreme_b": None, "atr_mult": None, "reclaimed": False}
    if not bars or nk is None or atr is None or atr <= 0:
        return out
    parsed = []
    for b in bars:
        if not b or len(b) < 5:
            continue
        parsed.append((int(b[0]), float(b[1]), float(b[2]), float(b[3]), float(b[4])))
    if not parsed:
        return out
    parsed.sort(key=lambda x: x[0])
    last_close = parsed[-1][4]
    reclaimed = (last_close <= nk) if side_s == "long" else (last_close >= nk)
    if side_s == "long":
        extreme = max(x[2] for x in parsed)
        move = extreme - nk
    else:
        extreme = min(x[3] for x in parsed)
        move = nk - extreme
    mult = move / atr
    out.update(
        ok=bool((not reclaimed) and mult + 1e-12 >= float(min_atr_mult)),
        extreme_b=extreme,
        atr_mult=round(mult, 4),
        reclaimed=reclaimed,
    )
    return out


def detect_two_bar_vol_break(
    bars: list | None,
    *,
    side: str,
    neck: float | None,
    start_ms: int | None = None,
) -> dict:
    """Detect 2 consecutive high-volume real-body closes outside neckline (mirror short/long)."""
    nk = _fnum(neck)
    if not bars or nk is None:
        return {"ok": False, "trigger": None}
    try:
        import ltf_preentry_split as _LPS
        hit = _LPS.find_ltf_two_bar_trigger(
            bars,
            side="long" if str(side or "").lower() == "long" else "short",
            neck_fn=nk,
            start_ms=start_ms,
        )
        if hit:
            return {"ok": True, "trigger": hit.get("trigger") or "ltf_two_bar_body", "detail": hit}
    except Exception:  # noqa: BLE001
        pass
    return {"ok": False, "trigger": None}


def _check_dual_channel(row: dict, kind: str, *, env: dict | None = None) -> tuple[bool, str]:
    """Return (passed, matched_channel) for Signal Room dual-channel entry gate."""
    min_atr = signal_room_extreme_b_atr_mult(env)
    side = _side_of(row)
    neck = _fnum(row.get("neck") if row.get("neck") is not None else row.get("official_entry") or row.get("entry") or row.get("break_level"))
    atr14 = _fnum(row.get("atr14") if row.get("atr14") is not None else row.get("atr") or row.get("atr_14"))

    # Channel 2 (fast lane): 2 consecutive high-volume real-body closes outside neckline
    if row.get("two_bar_vol_break") is True or row.get("fast_lane_break") is True:
        return True, "two_bar_vol_break"
    consec = _fnum(row.get("consecutive_vol_outside_bars"))
    if consec is not None and consec >= 2:
        return True, "two_bar_vol_break"
    triggers = [
        row.get("ltf_preentry_trigger"),
        (row.get("ltf_preentry") or {}).get("trigger") if isinstance(row.get("ltf_preentry"), dict) else None,
        (row.get("ltf_preentry_snapshot") or {}).get("trigger") if isinstance(row.get("ltf_preentry_snapshot"), dict) else None,
    ]
    if any(str(t or "").strip() == "ltf_two_bar_body" for t in triggers):
        return True, "two_bar_vol_break"

    # Channel 1 (standard pullback window): >= 1.5*ATR effective extreme B into pullback window
    if row.get("reclaimed_inside") is not True:
        if row.get("valid_extreme_b") is True or row.get("extreme_b_confirmed") is True or row.get("pullback_window_open") is True:
            b_mult = _fnum(row.get("extreme_b_atr_mult") if row.get("extreme_b_atr_mult") is not None else row.get("b_move_atr_mult"))
            if b_mult is None or b_mult + 1e-12 >= min_atr:
                return True, "extreme_b_pullback"
        b_mult = _fnum(row.get("extreme_b_atr_mult") if row.get("extreme_b_atr_mult") is not None else row.get("b_move_atr_mult"))
        if b_mult is not None and b_mult + 1e-12 >= min_atr:
            return True, "extreme_b_pullback"
        b_px = _fnum(row.get("extreme_b_price") if row.get("extreme_b_price") is not None else row.get("extreme_b"))
        if b_px is not None and neck is not None and atr14 is not None and atr14 > 0:
            move = (b_px - neck) if side == "long" else (neck - b_px)
            if (move / atr14) + 1e-12 >= min_atr:
                return True, "extreme_b_pullback"

    # Bar-level evaluation when caller supplies post-break / LTF bars
    bars = row.get("post_break_bars") or row.get("ltf_bars") or row.get("recent_bars")
    if isinstance(bars, list) and bars:
        b_res = detect_extreme_b_pullback(bars, side=side, neck=neck, atr14=atr14, min_atr_mult=min_atr)
        if b_res.get("ok"):
            return True, "extreme_b_pullback"
        v_res = detect_two_bar_vol_break(bars, side=side, neck=neck, start_ms=row.get("tb"))
        if v_res.get("ok"):
            return True, "two_bar_vol_break"

    # Confirmed pullback / retest stage kinds already passed neckline departure & pullback
    if kind in PULLBACK_WINDOW_STAGE_KINDS and row.get("valid_extreme_b") is not False:
        return True, "pullback_stage_kind"

    return False, ""



def _t95_hydrate_dual_channel_row(row: dict) -> None:
    """T-95: fill dual-channel facts for direct scan payloads when the row carries evidence.

    Only derives facts from data already on the row (post-break bars, post-neck extreme,
    independent ltf_two_bar). Never marks a channel without >=1.5xATR extreme B or a
    2-bar volume body break. Does not touch score / RR / angle / red-card gates.
    """
    if not isinstance(row, dict):
        return
    snap = row.get("ltf_preentry") if isinstance(row.get("ltf_preentry"), dict) else None
    snap2 = row.get("ltf_preentry_snapshot") if isinstance(row.get("ltf_preentry_snapshot"), dict) else None
    for src in (snap, snap2):
        if src is None:
            continue
        v = src.get("ltf_two_bar")
        if (v is True or (isinstance(v, dict) and v)) and row.get("two_bar_vol_break") is not True:
            row["two_bar_vol_break"] = True
    if row.get("ltf_two_bar") is True and row.get("two_bar_vol_break") is not True:
        row["two_bar_vol_break"] = True
    if row.get("extreme_b_atr_mult") is None and row.get("b_move_atr_mult") is None:
        side = _side_of(row)
        neck = _fnum(row.get("dynamic_neck") if row.get("dynamic_neck") is not None else (
            row.get("neck") if row.get("neck") is not None else row.get("official_entry") or row.get("entry") or row.get("break_level")))
        atr = _fnum(row.get("atr14") if row.get("atr14") is not None else row.get("atr") or row.get("atr_14"))
        ext = _fnum(row.get("post_neck_extreme"))
        if ext is not None and neck is not None and atr is not None and atr > 0:
            move = (ext - neck) if side == "long" else (neck - ext)
            row["extreme_b_atr_mult"] = round(move / atr, 4)
            if row.get("valid_extreme_b") is None:
                row["valid_extreme_b"] = bool(move / atr + 1e-12 >= signal_room_extreme_b_atr_mult() and row.get("reclaimed_inside") is not True)


def evaluate_signal_room_gate(payload: dict | None, *, env: dict | None = None) -> dict:
    """Evaluate T-91 curated Signal Room gate (Telegram full radar stays untouched)."""
    out = {
        "eligible": True,
        "block_reasons": [],
        "channel": "",
        "pattern_score": None,
        "rr": None,
        "in_position_alert": False,
        "rs_only_block": False,
    }
    if not isinstance(payload, dict):
        out.update(eligible=False, block_reasons=["invalid_payload"])
        return out
    rows = _rows(payload)
    sig0 = rows[0] if rows else {}
    row = _merged_row(payload, sig0)
    kind = _kind_of(payload, sig0)
    try:
        _t95_hydrate_dual_channel_row(row)
    except Exception:  # noqa: BLE001
        pass

    # (e) In-position alerts always bypass the new-entry curated gate.
    if is_in_position_alert(payload, sig0):
        out.update(eligible=True, in_position_alert=True, channel="in_position_alert")
        return out

    # First-break prep stays silent in backend observation pool (Telegram keeps full radar).
    if kind in SILENT_POOL_KINDS or (row.get("first_break_prep") is True and kind not in PULLBACK_WINDOW_STAGE_KINDS):
        out.update(eligible=False, block_reasons=["first_break_silent_pool"])
        return out

    # Non-candidate / system / empty-signal payloads bypass the H&S new-entry curated gate.
    has_candidate = bool(row.get("symbol") or (isinstance(payload.get("signals"), list) and len(payload.get("signals")) > 0))
    if (kind and kind not in NEW_ENTRY_CURATED_KINDS) or not has_candidate:
        out.update(eligible=True, channel="passthrough")
        return out

    reasons: list[str] = []

    # (a) Pattern score medium or above; weak structure blocked.
    min_score = signal_room_min_pattern_score(env)
    pscore = extract_pattern_score(row)
    out["pattern_score"] = pscore
    if row.get("rs_unqualified") is True or str(row.get("pattern_cull_scope") or "").strip().lower() == "rs_only":
        reasons.append("rs_unqualified_current_only")
        out["rs_only_block"] = True
    if pscore is not None and pscore < min_score:
        reasons.append(f"weak_pattern_score:{pscore:g}<{min_score:g}")
    try:
        import notify_display_policy as _NDP
        if _NDP.is_weak_pattern(row):
            reasons.append("weak_pattern_tier")
    except Exception:  # noqa: BLE001
        pass

    # (b) Hard risk gate: 1.0 <= RR < 3.0 (F1), angle (F2), non-red-card.
    rr = _extract_rr(row)
    out["rr"] = rr
    if row.get("f1_rr_blocked") is True or row.get("f1_passed") is False:
        reasons.append("f1_rr_failed")
    elif rr is not None:
        try:
            import same_hr_ls as _SHLS
            if rr < float(_SHLS.RR_MIN):
                reasons.append("rr_below_min")
            elif not _SHLS.rr_tp1_within_max(rr):
                reasons.append("rr_above_max")
        except Exception:  # noqa: BLE001
            if rr < 1.0:
                reasons.append("rr_below_min")
            elif rr >= 3.0:
                reasons.append("rr_above_max")

    if row.get("f2_angle_blocked") is True or row.get("f2_passed") is False:
        reasons.append("f2_angle_failed")
    elif row.get("neck_standard_angle_deg") is not None or row.get("neck_angle_deg") is not None:
        try:
            import same_hr_ls as _SHLS
            ang_why = _SHLS.angle_hard_gate_reason(row, side=_side_of(row))
            if ang_why:
                reasons.append(f"f2_angle_failed:{ang_why}")
        except Exception:  # noqa: BLE001
            pass

    if _is_red_card(row):
        reasons.append("red_card")

    # (c) Dual channel: >=1.5*ATR extreme B pullback window OR 2 consecutive vol real-body closes outside neck.
    dc_ok, dc_name = _check_dual_channel(row, kind, env=env)
    if dc_ok:
        out["channel"] = dc_name
    else:
        reasons.append("dual_channel_unmet")

    # (d) Same-batch correlation cluster cap (already ranked by select_signal_room_cluster_leaders).
    if row.get("signal_room_cluster_overflow") is True or row.get("signal_room_cluster_selected") is False:
        reasons.append("cluster_cap_overflow")

    out["block_reasons"] = reasons
    out["eligible"] = len(reasons) == 0
    out["extreme_b_atr_mult"] = _fnum(
        row.get("extreme_b_atr_mult") if row.get("extreme_b_atr_mult") is not None else row.get("b_move_atr_mult")
    )
    return out


def _cluster_sort_key(item: dict) -> tuple:
    """Sort candidates within a correlation cluster: pattern quality strictly before neck proximity."""
    rows = _rows(item)
    row = _merged_row(item, rows[0] if rows else None)
    pscore = extract_pattern_score(row)
    try:
        import notify_display_policy as _NDP
        q_rank = _NDP.quality_rank(row)
        a_rank = _NDP.action_rank(row)
        s_val = _NDP.score_value(row)
    except Exception:  # noqa: BLE001
        q_rank, a_rank, s_val = 2, 1, 0.0
    sym = str(row.get("symbol") or "")
    return (-q_rank, -(pscore if pscore is not None else -1.0), -a_rank, -s_val, sym)


def _cluster_group_key(item: dict) -> str | None:
    """Correlation cluster key for Signal Room cap. Majors (BTC/ETH) and in-position alerts are uncapped."""
    rows = _rows(item)
    sig0 = rows[0] if rows else {}
    row = _merged_row(item, sig0)
    if is_in_position_alert(item, sig0):
        return None
    sym = str(row.get("symbol") or "")
    ex = str(row.get("exchange") or "")
    try:
        import notify_display_policy as _NDP
        if sym and _NDP.is_major(sym, ex):
            return None
    except Exception:  # noqa: BLE001
        pass
    explicit = row.get("cluster_id")
    if isinstance(explicit, str) and explicit.strip():
        return f"cluster:{explicit.strip()}"
    side = _side_of(row)
    return f"alt:{side}"


def select_signal_room_cluster_leaders(
    items: list[dict],
    *,
    max_per_cluster: int | None = None,
    env: dict | None = None,
) -> list[dict]:
    """Rank same-batch correlated altcoin candidates by pattern quality and cap Signal Room leaders.

    All items remain in the returned list (Telegram still receives full radar);
    overflow items are tagged signal_room_cluster_overflow=True / signal_room_cluster_selected=False.
    """
    cap = max(1, int(max_per_cluster)) if max_per_cluster is not None else signal_room_cluster_max(env)
    valid = [x for x in (items or []) if isinstance(x, dict)]
    if not valid:
        return []

    buckets: dict[str, list[dict]] = {}
    for item in valid:
        ensure_shared_signal_id(item)
        gkey = _cluster_group_key(item)
        if gkey is None:
            continue
        # Only count curated-eligible candidates toward the cluster cap so weak/ineligible
        # signals never steal a leader slot from a qualified candidate.
        probe = dict(item)
        probe.pop("signal_room_cluster_overflow", None)
        probe.pop("signal_room_cluster_selected", None)
        try:
            import expired_signal_room_filter as _ESF
            if _ESF.evaluate(probe, env=env):
                continue
        except Exception:  # noqa: BLE001
            pass
        if not evaluate_signal_room_gate(probe, env=env).get("eligible"):
            continue
        buckets.setdefault(gkey, []).append(item)

    for gkey, members in buckets.items():
        ranked = sorted(members, key=_cluster_sort_key)
        for rank, item in enumerate(ranked, start=1):
            selected = rank <= cap
            item["signal_room_cluster_key"] = gkey
            item["signal_room_cluster_rank"] = rank
            item["signal_room_cluster_cap"] = cap
            item["signal_room_cluster_selected"] = selected
            item["signal_room_cluster_overflow"] = not selected
            for sig in (item.get("signals") or []):
                if isinstance(sig, dict):
                    sig["signal_room_cluster_key"] = gkey
                    sig["signal_room_cluster_rank"] = rank
                    sig["signal_room_cluster_cap"] = cap
                    sig["signal_room_cluster_selected"] = selected
                    sig["signal_room_cluster_overflow"] = not selected
    return valid


def _payload_rows_for_gate(payload: dict | None) -> list[dict]:
    if not isinstance(payload, dict):
        return []
    rows = [payload]
    rows.extend(s for s in _rows(payload) if isinstance(s, dict))
    return rows


def _flag_true(v) -> bool:
    if isinstance(v, str):
        return v.strip().lower() in ("1", "true", "yes", "y")
    return v is True


def is_stage_webhook_payload(payload: dict | None) -> bool:
    """True for stage-tracking notices that can wake the Grok webhook."""
    if not isinstance(payload, dict):
        return False
    kinds = {_kind_of(payload, s) for s in (_rows(payload) or [payload])}
    kinds.discard("")
    if not kinds:
        kinds.add(str(payload.get("kind") or ""))
    return any(k.startswith("stage_") or k == "neckline_retest_failure" for k in kinds)


def payload_valid_break_confirmed(payload: dict | None) -> bool:
    for row in _payload_rows_for_gate(payload):
        if _flag_true(row.get("valid_break_confirmed")):
            return True
        if _flag_true(row.get("first_entry_hinted")) or _flag_true(row.get("left_recorded")):
            return True
    return False


def payload_pending_valid_break_flag(payload: dict | None) -> bool:
    for row in _payload_rows_for_gate(payload):
        if _flag_true(row.get("pending_valid_break")):
            return True
        if str(row.get("delivery_status") or "").strip() == "pending_valid_break":
            return True
    return False


def _source_event_id_of(payload: dict | None) -> str:
    for row in _payload_rows_for_gate(payload):
        eid = row.get("source_event_id")
        if eid:
            return str(eid)
    return ""


def lookup_ticket_awaiting_valid_break(payload: dict | None) -> bool | None:
    """Best-effort stage-state lookup. None = unknown (fail-open)."""
    eid = _source_event_id_of(payload)
    if not eid:
        return None
    try:
        import stage_tracking_followup as _STF
        state = _STF._load_stage_state({"emitted": {}, "tickets": {}, "delivered_tickets": {}})
        ts = (state.get("tickets") or {}).get(eid)
        if isinstance(ts, dict):
            return bool(_STF.ticket_awaiting_valid_break(ts))
        snap = (state.get("delivered_tickets") or {}).get(eid)
        if isinstance(snap, dict) and "pending_valid_break" in str(snap.get("source") or ""):
            return True
    except Exception:  # noqa: BLE001
        return None
    return None


def payload_awaiting_valid_break(payload: dict | None) -> bool:
    """True when a stage notice belongs to a ticket that has not confirmed valid break."""
    if payload_valid_break_confirmed(payload):
        return False
    if payload_pending_valid_break_flag(payload):
        return True
    looked = lookup_ticket_awaiting_valid_break(payload)
    return bool(looked)


def pending_stage_blocks_grok(payload: dict | None) -> bool:
    """Pending valid-break tickets must not wake Grok via stage webhooks.

    Telegram routing is unchanged. Live-position / hang-order alerts stay eligible.
    first_break_prep is not a stage webhook and is left to the existing silent-pool rule.
    """
    if not isinstance(payload, dict):
        return False
    rows = _rows(payload) or [payload]
    sig0 = rows[0] if rows and isinstance(rows[0], dict) else payload
    if is_in_position_alert(payload, sig0):
        return False
    if not is_stage_webhook_payload(payload):
        return False
    return payload_awaiting_valid_break(payload)


def decide_channels(payload: dict | None, *, env: dict | None = None, log=None, deduplicated: bool = False) -> dict:
    decision = _decide_channels_base(payload, env=env, log=log, deduplicated=deduplicated)
    if decision.get("blocked") or not decision.get("send_grok"):
        return decision
    try:
        import expired_signal_room_filter as _ESF
        info = _ESF.evaluate(payload, env=env)
    except Exception as _esf_e:  # noqa: BLE001
        try:
            if log:
                log(f"[notify-filter] skip err={type(_esf_e).__name__}")
        except Exception:  # noqa: BLE001
            pass
        info = None
    if info:
        decision.update(
            send_grok=False,
            signal_room_eligible=False,
            reason=_ESF.REASON,
            signal_room_block_reasons=[_ESF.REASON],
            signal_room_channel="",
            signal_room_filter=info,
        )
        _ESF.log_filtered(info, decision, log=log)
        return decision
    if decision.get("send_grok") and pending_stage_blocks_grok(payload):
        decision.update(
            send_grok=False,
            signal_room_eligible=False,
            reason="pending_valid_break",
        )
        try:
            if log:
                log(
                    f"[notify-route] grok suppressed pending_valid_break "
                    f"kind={decision.get('kind') or '-'} telegram unchanged"
                )
        except Exception:  # noqa: BLE001
            pass
    return decision


def _decide_channels_base(payload: dict | None, *, env: dict | None = None, log=None, deduplicated: bool = False) -> dict:
    env = env if env is not None else os.environ
    shared_sid = ensure_shared_signal_id(payload) if isinstance(payload, dict) else ""
    decision = {
        "blocked": False,
        "send_telegram": False,
        "send_grok": False,
        "reason": "",
        "exchange": "binance" if involves_binance(payload or {}) else "okx",
        "kind": _kind_of(payload or {}, (_rows(payload or {}) or [{}])[0]),
        "mode": grok_webhook_mode(env),
        "signal_id": shared_sid,
        "curated_gate": signal_room_curated_gate_enabled(env),
        "signal_room_eligible": False,
        "signal_room_block_reasons": [],
        "signal_room_channel": "",
    }
    if deduplicated:
        decision.update(blocked=True, reason="deduplicated")
        return decision
    gate = pre_gate(payload, log=log)
    if gate.get("blocked"):
        decision.update(blocked=True, reason=gate.get("reason") or "blocked")
        return decision
    # T-132：形态淘汰全渠道兜底——Telegram 与主聊同时拦截。
    try:
        import notify_guard as _NG
        _cull_why = _NG.payload_cull_reason(payload)
    except Exception:  # noqa: BLE001
        _cull_why = ""
    if _cull_why:
        decision.update(blocked=True, send_telegram=False, send_grok=False, reason="pattern_cull")
        try:
            if log:
                log(f"[tg-cull-guard] router blocked kind={decision.get('kind')} reason={_cull_why}")
        except Exception:  # noqa: BLE001
            pass
        return decision

    import telegram_notifier as TN
    tg_ready = TN.telegram_enabled(env)
    decision["send_telegram"] = bool(tg_ready)

    mode = decision["mode"]
    if mode == "off":
        decision["send_grok"] = False
        decision["reason"] = "grok_mode_off"
        return decision
    if mode == "all":
        decision["send_grok"] = True
        decision["signal_room_eligible"] = True
        decision["reason"] = "grok_mode_all"
        return decision

    if mode == "binance_actionable_only":
        # Explicit opt-in: Binance / dual-including-Binance actionable only.
        if is_okx_only(payload):
            decision["send_grok"] = False
            decision["reason"] = "okx_only"
            return decision
        if is_observation(payload):
            decision["send_grok"] = False
            decision["reason"] = "observation"
            return decision
        if not (involves_binance(payload) and is_actionable_node(payload)):
            decision["send_grok"] = False
            decision["reason"] = "non_actionable"
            return decision
        base_reason = "binance_actionable"
    else:
        # Default iron rule: dual_actionable_only (Binance + OKX actionable nodes)
        if is_observation(payload):
            decision["send_grok"] = False
            decision["reason"] = "observation"
            return decision
        if not is_actionable_node(payload):
            decision["send_grok"] = False
            decision["reason"] = "non_actionable"
            return decision
        base_reason = "okx_actionable" if is_okx_only(payload) else "binance_actionable"

    # T-91: Curated Signal Room gate (HS_SIGNAL_ROOM_CURATED_GATE=1 by default; 0 reverts cleanly).
    if decision["curated_gate"]:
        sr = evaluate_signal_room_gate(payload, env=env)
        decision["signal_room_eligible"] = bool(sr.get("eligible"))
        decision["signal_room_block_reasons"] = list(sr.get("block_reasons") or [])
        decision["signal_room_channel"] = str(sr.get("channel") or "")
        decision["signal_room_pattern_score"] = sr.get("pattern_score")
        decision["signal_room_rr"] = sr.get("rr")
        decision["signal_room_b_atr"] = sr.get("extreme_b_atr_mult")
        if not sr.get("eligible"):
            decision["send_grok"] = False
            reasons = decision["signal_room_block_reasons"]
            if "first_break_silent_pool" in reasons:
                decision["reason"] = "signal_room_first_break_silent"
            elif "cluster_cap_overflow" in reasons:
                decision["reason"] = "signal_room_cluster_cap"
            else:
                decision["reason"] = f"signal_room_filtered:{reasons[0]}" if reasons else "signal_room_filtered"
            return decision

    decision["send_grok"] = True
    decision["signal_room_eligible"] = True
    decision["reason"] = base_reason
    return decision


def log_route(decision: dict, *, tg: str, grok: str, log=None) -> None:
    blocks = ",".join(str(x) for x in (decision.get("signal_room_block_reasons") or []))
    sid = decision.get("signal_id") or "-"
    line = (
        f"[notify-route] kind={decision.get('kind') or '-'} "
        f"exchange={decision.get('exchange') or '-'} "
        f"signal_id={sid} "
        f"tg={tg} grok={grok} reason={decision.get('reason') or '-'} "
        f"mode={decision.get('mode') or DEFAULT_GROK_MODE}"
    )
    if blocks:
        line += f" block={blocks}"
    # T-95 观测字段（追加在行尾，既有解析按 key=value 读取不受影响）
    if any(k in decision for k in ("signal_room_pattern_score", "signal_room_rr", "signal_room_b_atr", "signal_room_channel")):
        def _fmt(v):
            try:
                return f"{float(v):.4g}" if v is not None else "-"
            except (TypeError, ValueError):
                return "-"
        line += (
            f" score={_fmt(decision.get('signal_room_pattern_score'))}"
            f" rr={_fmt(decision.get('signal_room_rr'))}"
            f" b_atr={_fmt(decision.get('signal_room_b_atr'))}"
            f" channel={decision.get('signal_room_channel') or '-'}"
        )
    try:
        import telegram_notifier as TN
        line = TN.redact_secrets(line)
    except Exception:  # noqa: BLE001
        pass
    try:
        if log:
            log(line)
        else:
            print(line, flush=True)
    except Exception:  # noqa: BLE001
        pass


def send_telegram_for_payload(
    payload: dict,
    *,
    log=None,
    env: dict | None = None,
    http_post=None,
    route: dict | None = None,
) -> dict:
    # T-132：Telegram 出口前防呆，淘汰票据不格式化、不绘图、不发送。
    try:
        import notify_guard as _NG
        _cull_why = _NG.payload_cull_reason(payload) if isinstance(payload, dict) else ""
    except Exception:  # noqa: BLE001
        _cull_why = ""
    if _cull_why:
        if log:
            try:
                log(f"[tg-cull-guard] telegram payload blocked reason={_cull_why}")
            except Exception:  # noqa: BLE001
                pass
        return {"ok": False, "skipped": True, "method": "", "error": f"tg_cull_guard:{_cull_why}", "images": 0, "chunks": 0}
    ensure_shared_signal_id(payload)
    formatted = format_notification(payload)
    try:
        import telegram_notifier as TN
        _tg_result = TN.send_telegram_notification(
            formatted["text"],
            formatted["images"],
            env=env,
            http_post=http_post,
            log=log,
        )
        # PR-1 J5 + T-91: side-channel delivery receipt ledger with shared signal_id & route metadata.
        try:
            import review_ledger as _RL
            _RL.record_delivery(payload, _tg_result, env=env, log=log, route=route)
        except Exception as _rl_e:  # noqa: BLE001
            try:
                if log:
                    log(f"[review-ledger] skip err={type(_rl_e).__name__}")
            except Exception:  # noqa: BLE001
                pass
        return _tg_result
    except Exception as e:  # noqa: BLE001
        try:
            import telegram_notifier as TN
            err = TN.redact_secrets(type(e).__name__)
        except Exception:  # noqa: BLE001
            err = type(e).__name__
        if log:
            try:
                log(f"[telegram] send_failed method=unknown err={err}")
            except Exception:  # noqa: BLE001
                pass
        return {"ok": False, "skipped": False, "method": "", "error": err, "images": 0, "chunks": 0}
