"""Repo-side notify pre-gate, formatting, and dual-channel routing.

Single source of truth for outbound Telegram + Grok Bot webhook decisions.

Iron rule (HS_GROK_WEBHOOK_MODE, default binance_actionable_only):
- Telegram: every qualified signal (Binance + OKX) when Telegram is configured.
- Grok webhook: Binance / dual-exchange-including-Binance substantive actionable
  nodes continue in parallel. OKX-only and observation nodes are Telegram-only.
- Blocked / deduplicated / expired / delisted / disqualified tickets send neither.
"""
from __future__ import annotations

import os
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
CST = ZoneInfo("Asia/Shanghai")

GROK_MODES = frozenset({"binance_actionable_only", "all", "off"})
DEFAULT_GROK_MODE = "binance_actionable_only"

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
        if kind in OBSERVATION_KINDS or status in OBSERVATION_STATUSES:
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


def format_notification(payload: dict | None) -> dict:
    payload = payload if isinstance(payload, dict) else {}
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
    parts = _texts_of(payload)
    stamp = datetime.now(CST).strftime("%Y-%m-%d %H:%M:%S")
    header = f"北京时间 {stamp}"
    body = "\n\n".join(parts).strip()
    extras: list[str] = []
    score_line = payload.get("score100_display_line")
    if (
        isinstance(score_line, str)
        and score_line.strip()
        and score_line.strip() not in body
        and not (
            "形态" in body and "量能" in body and "RSI" in body and "MACD" in body
            and "/100" in body and "/50" in body
        )
    ):
        extras.append(score_line.strip())
    for key in ("big_money_line", "big_money_liq_warning", "freshness_line"):
        val = payload.get(key)
        if isinstance(val, str) and val.strip() and val.strip() not in body:
            extras.append(val.strip())
    if extras:
        body = (body + "\n" + "\n".join(extras)).strip() if body else "\n".join(extras)
    text = f"{header}\n{body}".strip() if body else header
    images = _maybe_render_charts(payload, _collect_existing_charts(payload))
    return {"text": text, "images": images}


def decide_channels(payload: dict | None, *, env: dict | None = None, log=None, deduplicated: bool = False) -> dict:
    env = env if env is not None else os.environ
    decision = {
        "blocked": False,
        "send_telegram": False,
        "send_grok": False,
        "reason": "",
        "exchange": "binance" if involves_binance(payload or {}) else "okx",
        "kind": _kind_of(payload or {}, (_rows(payload or {}) or [{}])[0]),
        "mode": grok_webhook_mode(env),
    }
    if deduplicated:
        decision.update(blocked=True, reason="deduplicated")
        return decision
    gate = pre_gate(payload, log=log)
    if gate.get("blocked"):
        decision.update(blocked=True, reason=gate.get("reason") or "blocked")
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
        decision["reason"] = "grok_mode_all"
        return decision

    # Default iron rule: binance_actionable_only
    if is_okx_only(payload):
        decision["send_grok"] = False
        decision["reason"] = "okx_only"
        return decision
    if is_observation(payload):
        decision["send_grok"] = False
        decision["reason"] = "observation"
        return decision
    if involves_binance(payload) and is_actionable_node(payload):
        decision["send_grok"] = True
        decision["reason"] = "binance_actionable"
        return decision
    decision["send_grok"] = False
    decision["reason"] = "non_actionable"
    return decision


def log_route(decision: dict, *, tg: str, grok: str, log=None) -> None:
    line = (
        f"[notify-route] kind={decision.get('kind') or '-'} "
        f"exchange={decision.get('exchange') or '-'} "
        f"tg={tg} grok={grok} reason={decision.get('reason') or '-'} "
        f"mode={decision.get('mode') or DEFAULT_GROK_MODE}"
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


def send_telegram_for_payload(payload: dict, *, log=None, env: dict | None = None, http_post=None) -> dict:
    formatted = format_notification(payload)
    try:
        import telegram_notifier as TN
        return TN.send_telegram_notification(
            formatted["text"],
            formatted["images"],
            env=env,
            http_post=http_post,
            log=log,
        )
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
