"""T-83 第二道防线：推送出口运行时硬拦截（Runtime Guard）。

接入点：scan_runner._post_webhook_http（所有外发的统一最后出口：主扫描收盘破颈、
倒头肩做多、盘中触线、阶段跟踪候选唤醒、stage watch）。其后由 notify_router 做
Telegram / Grok 双通道分流；本 guard 拦截的票据两条通道都不发。

分级设计（既拦住离谱错发，又绝不因次要文案瑕疵吞掉合法的过门破颈信号）：
1. 硬拦截（block，只拦这一条信号；同一批里其余合法信号照常外发）：
   - 时间托底 / 跨度滞留离场（stage_time_floor_exit / stage_span_stall_exit 或对应文案），
     且没有明确的实盘持仓标记 has_live_position=True；
   - 明确标记为「淘汰」的形态；
   - 结构硬错或资格「不合格」（hard_structure_unqualified）；
   - 按仓库内只读合约状态快照 contract_status_snapshot.json 明确为非可交易 / 已下架的合约
     （快照不可用或币种不在快照中 → 放行，不误杀；不访问网络）。
2. 文案红线审计 audit_notification_text：A/B/C/D 等级字母、缺具体数值盈亏比、加仓缺合并盈亏比、
   「第三次通知」、首次破颈含「保证金」、旧版 15/30/50 三档仓位文案。
   生产出口只记结构化日志（warning），不拦截；strict=True（测试 / preflight）时文案违规视为失败。

本模块不改任何形态判定、门槛、止损、盈亏比或仓位规则。任何内部异常一律放行（fail-open）。
"""
from __future__ import annotations

import json
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
SNAPSHOT_PATH = ROOT / "contract_status_snapshot.json"

EXIT_KINDS = frozenset({"stage_time_floor_exit", "stage_span_stall_exit"})
_EXIT_TEXT_RE = re.compile(r"时间托底|跨度滞留")
_EXIT_SUGGEST_RE = re.compile(r"建议离场|部分止盈并建议离场")
ADD_KINDS = frozenset({
    "stage_second_entry_hint", "stage_retest_fail_nonideal", "stage_rebreak_third_entry",
    "stage_third_entry_hint", "stage_rs_reject_third_entry", "stage_fourth_entry_hint",
    "stage_rs_reject_second_entry", "stage_retest_fail_after_fib", "stage_retest_fail_after_second",
})
FIRST_BREAK_KINDS = frozenset({"signals", "ihs_long"})
BLOCKED_KINDS = frozenset({"touch", "intrabar_touch"})

_GRADE_RES = (
    re.compile(r"(?<![A-Za-z0-9])[ABCD]\s*级"),
    re.compile(r"等级\s*[:：]?\s*[ABCD](?![A-Za-z0-9])"),
    re.compile(r"盈亏比\s*[:：]?\s*[ABCD](?![A-Za-z0-9+\-])"),
)
_RR_NUM_RE = re.compile(r"盈亏比\s*[:：]?\s*\d+(?:\.\d+)?")
_MERGED_RR_RE = re.compile(r"(合并|综合)盈亏比\s*[:：]?\s*\d+(?:\.\d+)?")
_LEGACY_TIER_RES = (
    re.compile(r"15\s*U?\s*/\s*30\s*U?\s*/\s*50\s*U?(?!\s*/\s*\d)"),
    re.compile(r"三档综合加仓核算"),
    re.compile(r"三档(综合)?(加仓|仓位)"),
)

_SNAP_CACHE: dict = {}


def _log(log, msg: str) -> None:
    try:
        if log:
            log(msg)
        else:
            print(msg, flush=True)
    except Exception:  # noqa: BLE001
        pass


def _texts_of(obj: dict) -> list[str]:
    out = []
    for k in ("text", "notify_body", "notify_line", "note", "body"):
        v = obj.get(k)
        if isinstance(v, str) and v:
            out.append(v)
    return out


def _truthy_flag(v):
    if v is None:
        return None
    if isinstance(v, str):
        return v.strip().lower() in ("1", "true", "yes", "y")
    return bool(v)


def _kind_of(payload: dict, sig: dict | None) -> str:
    for src in (sig or {}, payload or {}):
        k = src.get("kind")
        if isinstance(k, str) and k:
            return k
    sid = str((sig or {}).get("signal_id") or "")
    return sid.split("|", 1)[0] if sid.startswith("stage") else ""


def _is_exit_notice(kind: str, text: str) -> bool:
    if kind in EXIT_KINDS:
        return True
    return bool(_EXIT_TEXT_RE.search(text or "") and _EXIT_SUGGEST_RE.search(text or ""))


# T-132：形态淘汰全渠道单源判定。pattern_cull / notify_blocked_by_cull /
# pattern_cull_status 含「淘汰」此前未被出口 guard 识别（预备池票据 status 仍为「观望」）。
_ZERO_SCORE_TEXT_RE = re.compile(
    r"形态\s*0(?:\.0+)?\s*/\s*100\s*[·・]\s*量能\s*0(?:\.0+)?\s*/\s*100"
    r"\s*[·・]\s*RSI\s*0(?:\.0+)?\s*/\s*50\s*[·・]\s*MACD\s*0(?:\.0+)?\s*/\s*50"
)
_FOUR_SCORE_KEYS = ("score100_pattern", "score100_volume", "score100_rsi", "score100_macd")


def _flag_true(v) -> bool:
    if isinstance(v, str):
        return v.strip().lower() in ("1", "true", "yes", "y")
    return v is True


def four_scores_all_zero(sig: dict) -> bool:
    """True only when all four score100 fields are present and exactly 0.

    Rows without the four score fields (system / heartbeat / health alerts) never match.
    """
    if not isinstance(sig, dict):
        return False
    if any(k not in sig or sig.get(k) is None for k in _FOUR_SCORE_KEYS):
        return False
    try:
        return all(float(sig.get(k)) == 0.0 for k in _FOUR_SCORE_KEYS)
    except (TypeError, ValueError):
        return False


def cull_block_reason(sig: dict, text: str = "", *, check_scores: bool = True) -> str:
    """Single-source cull check shared by pool, chart, router and Telegram exit."""
    if not isinstance(sig, dict):
        sig = {}
    if _flag_true(sig.get("pattern_cull")):
        return "pattern_cull"
    if _flag_true(sig.get("notify_blocked_by_cull")):
        return "notify_blocked_by_cull"
    if sig.get("culled") is True or sig.get("cull") is True:
        return "culled"
    for k in ("status", "pattern_status", "sym_status", "pattern_cull_status", "decision", "verdict"):
        v = sig.get(k)
        if isinstance(v, str) and "淘汰" in v:
            return f"{k}_culled"
    if "形态淘汰" in (text or "")[:400]:
        return "text_culled"
    if check_scores:
        if four_scores_all_zero(sig):
            return "four_scores_all_zero"
        if sig.get("score100_passed") is False and any(k in sig for k in _FOUR_SCORE_KEYS):
            return "score100_not_passed"
        if text and _ZERO_SCORE_TEXT_RE.search(text):
            return "four_scores_all_zero_text"
    return ""


def payload_cull_reason(payload: dict, *, check_scores: bool = True) -> str:
    """Cull reason for a whole outgoing payload (payload-level fields or any signal)."""
    if not isinstance(payload, dict):
        return ""
    ptext = "\n".join(_texts_of(payload))
    why = cull_block_reason(payload, ptext, check_scores=check_scores)
    if why:
        return why
    sigs = payload.get("signals")
    if isinstance(sigs, list):
        for s in sigs:
            if not isinstance(s, dict):
                continue
            stext = "\n".join(_texts_of(s) + ([payload.get("text")] if isinstance(payload.get("text"), str) else []))
            why = cull_block_reason(s, stext, check_scores=check_scores)
            if why:
                return why
    return ""


def telegram_text_cull_reason(text: str) -> str:
    """Text-only fail-closed check for the final Telegram exit (no payload available)."""
    t = str(text or "")
    if "形态淘汰" in t:
        return "text_culled"
    if _ZERO_SCORE_TEXT_RE.search(t):
        return "four_scores_all_zero_text"
    return ""


def _is_culled(sig: dict, text: str) -> bool:
    if cull_block_reason(sig, text):
        return True
    if sig.get("culled") is True or sig.get("cull") is True:
        return True
    for k in ("status", "pattern_status", "sym_status", "decision", "verdict"):
        v = sig.get(k)
        if isinstance(v, str) and "淘汰" in v:
            return True
    # 文案首部状态行明确写「形态淘汰」
    head = (text or "")[:200]
    return "形态淘汰" in head


def _snapshot_status(exchange: str, symbol: str):
    """True tradable / False known non-tradable / None unknown or snapshot unavailable. Read-only."""
    try:
        if "data" not in _SNAP_CACHE:
            try:
                _SNAP_CACHE["data"] = json.loads(SNAPSHOT_PATH.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                _SNAP_CACHE["data"] = None
        snap = _SNAP_CACHE["data"]
        if not isinstance(snap, dict):
            return None
        ex = "okx" if str(exchange or "").lower() == "okx" or str(symbol).upper().endswith("-SWAP") else "binance"
        m = snap.get(ex)
        if not isinstance(m, dict) or m.get("tradable") is None:
            return None
        sym = str(symbol or "").strip()
        if not sym:
            return None
        if sym in set(m.get("not_tradable") or []):
            return False
        if sym in set(m.get("tradable") or []):
            return True
        return None
    except Exception:  # noqa: BLE001
        return None


def audit_notification_text(text: str, event_type: str | None = None, *, require_rr: bool = True) -> list[str]:
    """Return a list of text red-line violations (empty = clean). Pure check, no side effects."""
    text = text or ""
    et = str(event_type or "")
    v: list[str] = []
    for rx in _GRADE_RES:
        m = rx.search(text)
        if m:
            v.append(f"grade_letter:{m.group(0).strip()}")
            break
    if et == "missed_fib10_notice":
        require_rr = False
    if require_rr and not _RR_NUM_RE.search(text):
        v.append("missing_numeric_rr")
    if et in ADD_KINDS and not _MERGED_RR_RE.search(text) and "合并盈亏比" not in text and "综合盈亏比" not in text:
        v.append("add_missing_merged_rr")
    if "第三次通知" in text:
        v.append("third_notice_wording")
    is_stage = et.startswith("stage")
    if not is_stage and (et in FIRST_BREAK_KINDS or et == "" or "first" in et) and "保证金" in text:
        v.append("first_break_contains_margin")
    for rx in _LEGACY_TIER_RES:
        m = rx.search(text)
        if m:
            v.append(f"legacy_tier_text:{m.group(0).strip()}")
            break
    return v


def _live_position_known_true(payload: dict, sig: dict) -> bool:
    for src in (sig, payload):
        if isinstance(src, dict) and "has_live_position" in src:
            if _truthy_flag(src.get("has_live_position")):
                return True
    return False


def check_signal(payload: dict, sig: dict) -> list[str]:
    """Hard-block reasons for one signal (empty = allowed)."""
    reasons: list[str] = []
    text = "\n".join(_texts_of(sig) + ([payload.get("text")] if isinstance(payload.get("text"), str) else []))
    kind = _kind_of(payload, sig)
    if kind in BLOCKED_KINDS:
        reasons.append("intrabar_touch_disabled_t89")
    if _is_exit_notice(kind, text) and not _live_position_known_true(payload, sig):
        reasons.append("exit_without_declared_live_position")
    if _is_culled(sig, text):
        reasons.append("culled_pattern")
    try:
        import pattern_quality as _PQ
        probe = dict(payload or {})
        if isinstance(sig, dict):
            probe.update(sig)
        bad, _why = _PQ.is_hard_structure_unqualified(probe if probe else sig)
        if not bad and isinstance(sig, dict):
            bad, _why = _PQ.is_hard_structure_unqualified(sig)
        if bad:
            reasons.append("hard_structure_unqualified")
    except Exception:  # noqa: BLE001
        pass
    sym = sig.get("symbol") or payload.get("symbol")
    ex = sig.get("exchange") or payload.get("exchange") or ""
    if sym and _snapshot_status(str(ex), str(sym)) is False:
        reasons.append(f"non_tradable_contract:{ex}:{sym}")
    return reasons


def apply_runtime_guard(payload: dict, *, log=None, strict: bool = False) -> dict:
    """Inspect an outgoing payload in place. Returns report dict with 'blocked' True only when
    every signal (or a signal-less payload) is hard-blocked. Never raises."""
    report = {"blocked": False, "blocked_signals": [], "audit": [], "reason": ""}
    try:
        if not isinstance(payload, dict):
            return report
        sigs = payload.get("signals")
        kept = []
        if isinstance(sigs, list) and sigs:
            for s in sigs:
                if not isinstance(s, dict):
                    kept.append(s)
                    continue
                reasons = check_signal(payload, s)
                kind = _kind_of(payload, s)
                text = "\n".join(_texts_of(s))
                if isinstance(payload.get("text"), str) and payload.get("text") not in text:
                    text = (text + "\n" + payload["text"]).strip()
                viol = audit_notification_text(text, kind) if text else []
                if viol:
                    report["audit"].append({"kind": kind, "symbol": s.get("symbol"), "violations": viol})
                if reasons:
                    report["blocked_signals"].append({"kind": kind, "symbol": s.get("symbol"),
                                                     "exchange": s.get("exchange"), "reasons": reasons})
                else:
                    kept.append(s)
            if report["blocked_signals"]:
                if kept:
                    payload["signals"] = kept
                    if isinstance(payload.get("notify_lines"), list) and len(payload["notify_lines"]) == len(sigs):
                        payload["notify_lines"] = [ln for s, ln in zip(sigs, payload["notify_lines"]) if any(s is k for k in kept)]
                else:
                    report["blocked"] = True
        else:
            reasons = check_signal(payload, payload)
            text = "\n".join(_texts_of(payload) + [ln for ln in (payload.get("notify_lines") or []) if isinstance(ln, str)])
            viol = audit_notification_text(text, str(payload.get("kind") or "")) if text else []
            if viol:
                report["audit"].append({"kind": payload.get("kind"), "symbol": payload.get("symbol"), "violations": viol})
            if reasons:
                report["blocked"] = True
                report["blocked_signals"].append({"kind": payload.get("kind"), "symbol": payload.get("symbol"),
                                                 "reasons": reasons})
        if report["blocked_signals"]:
            report["reason"] = json.dumps(report["blocked_signals"], ensure_ascii=False, default=str)
            _log(log, "notify_guard BLOCK " + json.dumps(
                {"blocked_all": report["blocked"], "items": report["blocked_signals"],
                 "kind": payload.get("kind")}, ensure_ascii=False, default=str))
        if report["audit"]:
            _log(log, "notify_guard AUDIT(text, not blocked) " + json.dumps(
                {"kind": payload.get("kind"), "items": report["audit"]}, ensure_ascii=False, default=str))
        if strict and report["audit"]:
            report["strict_failed"] = True
    except Exception as e:  # noqa: BLE001
        _log(log, f"notify_guard error (fail-open, nothing blocked): {type(e).__name__}: {e}")
        report["blocked"] = False
    return report
