"""Signal Room-only noise filter for expired stage-tracking tickets without a declared position.

Read-only with respect to stage state. The scanner does not query exchange accounts;
only existing explicit position declarations are used.
"""
from __future__ import annotations

import json
import math
import os
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

ENV = "HS_MUTE_EXPIRED_NO_POS_SIGNAL_ROOM"
REASON = "expired_no_position_followup_muted"
CONTEXT = "stage_original_entry_window"
CST = ZoneInfo("Asia/Shanghai")

POSITION_FLAGS = (
    "in_position", "live_position", "has_live_position", "position_alert", "is_position_alert",
    "active_position", "has_position", "holding",
)
# Reverse handover opens a new reverse pattern; adverse alerts are dedicated position alerts.
EXEMPT_KINDS = frozenset({"adverse_in_position_alert", "stage_reverse_handover"})
ENDED_REASONS = frozenset({
    "horizon_expired", "horizon_expired_stale", "expired", "missed_reached_fib10", "tp1_hit",
})


def enabled(env=None) -> bool:
    src = env if env is not None else os.environ
    return str(src.get(ENV, "1")).strip().lower() not in {"0", "false", "no", "off"}


def _dict(v) -> dict:
    return v if isinstance(v, dict) else {}


def _sources(*items) -> list[dict]:
    out = []
    for item in items:
        if isinstance(item, dict):
            out.append(item)
            if isinstance(item.get("row"), dict):
                out.append(item["row"])
    return out


def _positive(v) -> bool:
    if v is True:
        return True
    if isinstance(v, str):
        return v.strip().lower() in {"1", "true", "yes", "y"}
    return isinstance(v, int) and not isinstance(v, bool) and v == 1


def has_declared_position(*items) -> bool:
    return any(_positive(src.get(flag)) for src in _sources(*items) for flag in POSITION_FLAGS)


def parse_time(value):
    if not value:
        return None
    try:
        d = datetime.fromisoformat(str(value).strip().replace("Z", "+00:00"))
        return d.replace(tzinfo=CST) if d.tzinfo is None else d
    except (ValueError, TypeError, OverflowError):
        return None


def _kind(payload: dict, sig: dict) -> str:
    for src in (sig, payload):
        k = src.get("kind")
        if isinstance(k, str) and k.strip():
            return k.strip()
    return ""


def is_followup(payload: dict, sig: dict | None = None) -> bool:
    sig = sig if isinstance(sig, dict) else payload
    kind = _kind(payload, sig)
    if kind in EXEMPT_KINDS:
        return False
    if kind.startswith("stage_") or kind in {"neckline_retest_failure", "missed_fib10_notice"}:
        return True
    if kind == "valid_break_confirm":
        return bool(
            payload.get("wake_reason") == "stage_tracking_candidate_registered"
            or any(isinstance(s.get(CONTEXT), dict) for s in (payload, sig))
        )
    return False


def _signal_rows(payload: dict) -> list[dict]:
    signals = payload.get("signals")
    if isinstance(signals, list):
        rows = [s for s in signals if isinstance(s, dict)]
        if rows:
            return rows
    return [payload]


def _context_ended(ctx: dict, now: datetime) -> str:
    deadline = parse_time(ctx.get("valid_until"))
    if deadline is not None and now >= deadline:
        return str(ctx.get("deadline_source") or "original_valid_until")
    ended = ctx.get("ended_reason")
    return str(ended) if ended else ""


def _row_context(payload: dict, sig: dict):
    ctx = sig.get(CONTEXT)
    if isinstance(ctx, dict):
        return ctx
    ctx = payload.get(CONTEXT)
    return ctx if isinstance(ctx, dict) else None


def evaluate(payload, *, env=None, now: datetime | None = None) -> dict | None:
    """Return audit details only when every row is an expired follow-up without a position."""
    if not enabled(env) or not isinstance(payload, dict):
        return None
    now = now or datetime.now(CST)
    rows = _signal_rows(payload)
    payload_kind = str(payload.get("kind") or "").strip()
    if payload_kind in EXEMPT_KINDS or has_declared_position(payload):
        return None
    top_ctx = _dict(payload.get(CONTEXT))
    if top_ctx.get("has_position") is True:
        return None

    details = []
    for sig in rows:
        if not is_followup(payload, sig):
            return None
        if has_declared_position(sig):
            return None
        ctx = _row_context(payload, sig)
        if ctx is None:
            # Only stage state attached by the follow-up pipeline identifies the original window.
            return None
        if ctx.get("has_position") is True:
            return None
        ended = _context_ended(ctx, now)
        if not ended:
            return None
        details.append({
            "kind": _kind(payload, sig),
            "symbol": sig.get("symbol") or payload.get("symbol"),
            "source_event_id": ctx.get("source_event_id") or sig.get("source_event_id"),
            "original_valid_until": ctx.get("valid_until"),
            "entry_window_end_reason": ended,
        })

    # A merged card still reaches Signal Room if any merged peer remains eligible.
    for peer in top_ctx.get("peers") or []:
        if not isinstance(peer, dict):
            return None
        if peer.get("has_position") is True or not _context_ended(peer, now):
            return None

    return {
        "reason": REASON,
        "signal_id": payload.get("canonical_signal_id") or payload.get("signal_id") or "",
        "has_declared_position": False,
        "tickets": details,
    }


def _resolve(eid, aliases: dict) -> str:
    cur = str(eid or "")
    seen = set()
    while cur in aliases and cur not in seen:
        seen.add(cur)
        nxt = aliases.get(cur)
        if not isinstance(nxt, str):
            break
        cur = nxt
    return cur


def _ticket_context(payload: dict, sig: dict, entry: dict, state: dict,
                    tracked: dict | None = None, horizon_bars: int = 24) -> dict:
    delivered = _dict(state.get("delivered_tickets"))
    tickets = _dict(state.get("tickets"))
    aliases = _dict(state.get("twin_ticket_aliases"))
    tracked = tracked or {}
    ids: list[str] = []

    def add(v):
        if v and str(v) not in ids:
            ids.append(str(v))

    for v in (entry.get("source_event_id"), sig.get("source_event_id"),
              payload.get("source_event_id"), entry.get("alias_source_event_id")):
        if v:
            add(_resolve(v, aliases))
            add(v)

    # Legacy candidates may lack source_event_id; match exact original signal IDs only.
    if not any(i in delivered or i in tickets or i in tracked for i in ids):
        wanted = {
            str(s.get(k))
            for s in (sig, payload)
            for k in ("source_signal_id", "canonical_signal_id", "signal_id")
            if s.get(k)
        }
        for eid, ticket in list(delivered.items()) + list(tracked.items()):
            if isinstance(ticket, dict) and ticket.get("signal_id") and str(ticket["signal_id"]) in wanted:
                add(_resolve(eid, aliases))
                add(eid)

    for alias, canon in aliases.items():
        if str(canon) in ids:
            add(alias)

    preferred = _sources(*[delivered.get(i) for i in ids], *[tracked.get(i) for i in ids])
    state_sources = _sources(*[tickets.get(i) for i in ids])
    previous = _dict(_row_context(payload, sig))

    deadline = None
    deadline_source = ""
    for src in preferred:
        for key in ("valid_until_shanghai", "valid_until"):
            if parse_time(src.get(key)) is not None:
                deadline = str(src[key])
                deadline_source = "original_" + key
                break
        if deadline:
            break
    if not deadline and parse_time(previous.get("valid_until")) is not None:
        deadline = previous["valid_until"]
        deadline_source = str(previous.get("deadline_source") or "original_valid_until")
    if not deadline:
        for src in preferred:
            tb, step = src.get("tb"), src.get("step")
            if tb is None or step is None:
                continue
            try:
                ms = float(tb) + (int(horizon_bars) + 2) * float(step)
                if not math.isfinite(ms) or float(tb) <= 0 or float(step) <= 0:
                    continue
                deadline = datetime.fromtimestamp(ms / 1000.0, CST).isoformat()
                deadline_source = "break_horizon"
                break
            except (TypeError, ValueError, OverflowError, OSError):
                continue

    ended = ""
    for src in state_sources:
        for key in ("closed_reason", "terminal_reason"):
            if str(src.get(key) or "") in ENDED_REASONS:
                ended = str(src[key])
                break
        if not ended and (src.get("reached_fib10") is True or src.get("missed_fib10_notice_emitted") is True):
            ended = "reached_fib10"
        if ended:
            break

    return {
        "source_event_id": ids[0] if ids else "",
        "valid_until": deadline,
        "deadline_source": deadline_source,
        "ended_reason": ended,
        "has_position": bool(has_declared_position(*preferred, *state_sources)),
    }


def attach(payload: dict, entry: dict, state: dict, *, tracked: dict | None = None,
           horizon_bars: int = 24) -> dict:
    """Attach separate routing metadata; never set expiry fields consumed by the shared pre-gate."""
    if not enabled() or not isinstance(payload, dict) or not isinstance(state, dict):
        return payload
    contexts = []
    for sig in _signal_rows(payload):
        kind = _kind(payload, sig)
        if not (kind.startswith("stage_") or kind in {
            "neckline_retest_failure", "missed_fib10_notice", "valid_break_confirm"
        }):
            continue
        ctx = _ticket_context(payload, sig, entry, state, tracked, horizon_bars)
        if sig is not payload:
            sig[CONTEXT] = ctx
        contexts.append(ctx)
    if contexts:
        top = dict(contexts[0])
        peers = []
        emitted = _dict(state.get("emitted"))
        for key in entry.get("xex_merged_peer_wake_keys") or []:
            peer_entry = _dict(emitted.get(key))
            peer_payload = {}
            try:
                if peer_entry.get("path"):
                    p = Path(peer_entry["path"])
                    if p.exists():
                        peer_payload = _dict(json.loads(p.read_text(encoding="utf-8")))
            except (OSError, ValueError, TypeError):
                peer_payload = {}
            peer_sig = _signal_rows(peer_payload)[0] if peer_payload else {}
            peer = _ticket_context(peer_payload, peer_sig, peer_entry, state, tracked, horizon_bars)
            if has_declared_position(peer_payload, peer_sig):
                peer["has_position"] = True
            peers.append(peer)
        if peers:
            top["peers"] = peers
        payload[CONTEXT] = top
    return payload


def log_filtered(info: dict, decision: dict, *, log=None) -> None:
    record = dict(info)
    record["signal_id"] = decision.get("signal_id") or info.get("signal_id") or ""
    record["event"] = REASON
    line = "[notify-filter] " + json.dumps(record, ensure_ascii=False, sort_keys=True)
    try:
        if log:
            log(line)
        else:
            print(line, flush=True)
    except Exception:
        pass
