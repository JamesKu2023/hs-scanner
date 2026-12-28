"""Package 4 / PR #29: 全周期反向接力（15m / 1H / 4H，多空严格镜像）。

单真源纯函数。旧票触及 fib 1.0 后，不得用池内/跟踪中的旧票压制同币同周期反向头肩。
反向形态破颈前只标注「反向孕育观察」，不是入场信号。
反向破颈确认后单向主权交接「关旧开新」：关闭旧票、发出「旧票 20% 底仓强制离场提醒」、
干净开启反向新票。只通知、不下单。候选规则一律标注「未验证候选参数」。
不改官方止损（RS ± 0.5×ATR）、RR_MIN=1.0、标准颈线夹角门、五浪只标注。
"""
from __future__ import annotations

import math
from typing import Any

TIMEFRAMES = ("15m", "1h", "4h")
TF_ALIASES = {
    "15m": "15m", "15min": "15m",
    "1h": "1h", "60m": "1h", "1hour": "1h",
    "4h": "4h", "240m": "4h",
}

LABEL_INCUBATING = "反向孕育观察"
LABEL_HANDOVER = "关旧开新"
LABEL_RUNNER_EXIT = "旧票 20% 底仓强制离场提醒"
PARAM_MARK = "未验证候选参数"
RUNNER_FRAC = 0.20  # 未验证候选参数：旧票剩余底仓比例口径

KIND_INCUBATING = "stage_reverse_incubating"
KIND_HANDOVER = "stage_reverse_handover"
KIND_RUNNER_EXIT = "stage_old_runner_force_exit"

AUDIT_KEY = "reverse_relay"
STATE_KEYS = (
    "reverse_relay_unlocked",
    "reverse_incubating_emitted",
    "reverse_handover_emitted",
    "old_runner_force_exit_emitted",
    "reverse_relay_closed",
    "reverse_peer_event_id",
)

BREAK_STATUSES = frozenset({"可入场", "已破位·等回踩", "观察"})
WATCH_STATUSES = frozenset({"观望", "反向孕育观察", "forming"})


def _f(v):
    try:
        if v is None or isinstance(v, bool):
            return None
        x = float(v)
        return x if math.isfinite(x) else None
    except (TypeError, ValueError):
        return None


def norm_tf(tf) -> str:
    s = str(tf or "15m").strip().lower().replace(" ", "")
    if s.startswith("nested-"):
        s = s[len("nested-"):]
    return TF_ALIASES.get(s, s or "15m")


def norm_side(side, pattern=None, signal_id=None) -> str:
    raw = str(side or "").strip().lower()
    if raw in {"long", "ihs", "buy", "做多"}:
        return "long"
    if raw in {"short", "hs", "sell", "做空"}:
        return "short"
    pat = str(pattern or "").strip().lower()
    if pat in {"ihs", "ihs_long"}:
        return "long"
    sid = str(signal_id or "")
    if sid.startswith("ihs-long"):
        return "long"
    return "short"


def reverse_side(side) -> str:
    return "long" if norm_side(side) == "short" else "short"


def coin_key(symbol, exchange=None) -> str:
    try:
        import okx_market
        ex = exchange or ("okx" if str(symbol or "").upper().endswith("-SWAP") else "binance")
        return str(okx_market.coin_key(str(symbol or ""), ex) or "").upper()
    except Exception:
        s = str(symbol or "").upper()
        if s.endswith("-SWAP"):
            s = s.split("-")[0]
        elif s.endswith("USDT"):
            s = s[:-4]
        return s


def same_symbol_tf(a: dict | None, b: dict | None) -> bool:
    if not isinstance(a, dict) or not isinstance(b, dict):
        return False
    a_tf = norm_tf(a.get("tf") or a.get("timeframe"))
    b_tf = norm_tf(b.get("tf") or b.get("timeframe"))
    if a_tf != b_tf or a_tf not in TIMEFRAMES:
        return False
    a_ex = str(a.get("exchange") or "binance")
    b_ex = str(b.get("exchange") or "binance")
    return coin_key(a.get("symbol"), a_ex) == coin_key(b.get("symbol"), b_ex)


def ticket_side(obj: dict | None) -> str:
    obj = obj if isinstance(obj, dict) else {}
    row = obj.get("row") if isinstance(obj.get("row"), dict) else {}
    return norm_side(
        obj.get("side") or row.get("side"),
        obj.get("pattern") or row.get("pattern"),
        obj.get("signal_id") or row.get("signal_id"),
    )


def _truthy(v) -> bool:
    if v is True:
        return True
    if isinstance(v, (int, float)) and v == 1:
        return True
    if isinstance(v, str) and v.strip().lower() in {"1", "true", "yes", "y"}:
        return True
    return False


def reached_fib10(ticket: dict | None, ticket_state: dict | None = None) -> bool:
    """True when the old ticket has tagged fib 1.0 (flag, fib_emitted, or path)."""
    for src in (ticket_state, ticket):
        if not isinstance(src, dict):
            continue
        if _truthy(src.get("reached_fib10")):
            return True
        emitted = src.get("fib_emitted") or []
        if isinstance(emitted, (list, tuple, set)) and any(str(x) in {"1.0", "1.00"} for x in emitted):
            return True
        row = src.get("row") if isinstance(src.get("row"), dict) else {}
        if _truthy(row.get("reached_fib10")):
            return True
    return False


def reverse_broke_neckline(row: dict | None) -> bool:
    if not isinstance(row, dict):
        return False
    if _truthy(row.get("neckline_broken")) or _truthy(row.get("valid_break_confirmed")):
        return True
    status = str(row.get("status") or "")
    if status in BREAK_STATUSES:
        return True
    kind = str(row.get("kind") or "")
    if kind in {"entry", "retest"}:
        return True
    return False


def reverse_is_forming(row: dict | None) -> bool:
    if not isinstance(row, dict):
        return False
    if reverse_broke_neckline(row):
        return False
    status = str(row.get("status") or "")
    kind = str(row.get("kind") or "")
    if status in WATCH_STATUSES or kind == "forming":
        return True
    if _truthy(row.get("reverse_incubating")):
        return True
    # Structure present, neck not yet broken.
    if row.get("H") is not None or row.get("H_ms") is not None or row.get("neck") is not None:
        return status not in BREAK_STATUSES
    return False


def old_ticket_masks_reverse(
    old_ticket: dict | None,
    reverse_row: dict | None,
    *,
    ticket_state: dict | None = None,
) -> bool:
    """After fib 1.0 the old ticket must not suppress a reverse pattern.

    Before fib 1.0 this helper does not invent a new suppress rule; it only
    reports whether the unlock condition is still closed.
    """
    if not same_symbol_tf(old_ticket, reverse_row):
        return False
    if ticket_side(old_ticket) == ticket_side(reverse_row):
        return False
    if reached_fib10(old_ticket, ticket_state):
        return False
    return True


def unlock_reverse_scan(
    old_ticket: dict | None,
    reverse_row: dict | None,
    *,
    ticket_state: dict | None = None,
) -> bool:
    if not same_symbol_tf(old_ticket, reverse_row):
        return False
    if ticket_side(old_ticket) == ticket_side(reverse_row):
        return False
    return reached_fib10(old_ticket, ticket_state)


def classify_reverse_relay(
    old_ticket: dict | None,
    reverse_row: dict | None,
    *,
    ticket_state: dict | None = None,
) -> dict:
    """Classify reverse observation vs handover. Mirror-invariant on side."""
    out = dict(
        unlocked=False,
        incubating=False,
        handover=False,
        observation_only=False,
        entry_signal=False,
        label=None,
        old_side=ticket_side(old_ticket) if isinstance(old_ticket, dict) else None,
        reverse_side=ticket_side(reverse_row) if isinstance(reverse_row, dict) else None,
        tf=norm_tf((old_ticket or {}).get("tf") or (old_ticket or {}).get("timeframe")
                   or (reverse_row or {}).get("tf") or (reverse_row or {}).get("timeframe")),
        param_mark=PARAM_MARK,
        runner_frac=RUNNER_FRAC,
        notify_only=True,
        places_orders=False,
    )
    if not unlock_reverse_scan(old_ticket, reverse_row, ticket_state=ticket_state):
        out["masked_by_old_ticket"] = old_ticket_masks_reverse(
            old_ticket, reverse_row, ticket_state=ticket_state,
        )
        return out
    out["unlocked"] = True
    out["masked_by_old_ticket"] = False
    if reverse_broke_neckline(reverse_row):
        out.update(
            handover=True,
            incubating=False,
            observation_only=False,
            entry_signal=True,
            label=LABEL_HANDOVER,
        )
        return out
    if reverse_is_forming(reverse_row) or isinstance(reverse_row, dict):
        out.update(
            incubating=True,
            handover=False,
            observation_only=True,
            entry_signal=False,
            label=LABEL_INCUBATING,
        )
    return out


def apply_observation_label(row: dict, decision: dict | None = None) -> dict:
    """Stamp 反向孕育观察. Never mutates frozen trade gates."""
    if not isinstance(row, dict):
        return row
    decision = decision if isinstance(decision, dict) else {}
    row[AUDIT_KEY] = dict(decision)
    row["reverse_relay_label"] = LABEL_INCUBATING
    row["status"] = LABEL_INCUBATING
    row["observation_only"] = True
    row["entry_signal"] = False
    row["notify_blocked_as_entry"] = True
    row["reverse_incubating"] = True
    note = str(row.get("note") or "")
    mark = f"{LABEL_INCUBATING}（观察-only，不是入场信号；{PARAM_MARK}）"
    if LABEL_INCUBATING not in note:
        row["note"] = (note + " " + mark).strip() if note else mark
    return row


def handover_plan(
    old_ticket: dict,
    reverse_row: dict,
    *,
    ticket_state: dict | None = None,
) -> dict:
    """One-way sovereignty handover 关旧开新. Idempotent keys included."""
    decision = classify_reverse_relay(old_ticket, reverse_row, ticket_state=ticket_state)
    old_eid = str((old_ticket or {}).get("event_id") or "")
    new_eid = str((reverse_row or {}).get("event_id") or (reverse_row or {}).get("signal_id") or "")
    already = bool(
        isinstance(ticket_state, dict)
        and (ticket_state.get("reverse_handover_emitted") or ticket_state.get("reverse_relay_closed"))
    )
    return dict(
        decision,
        close_old=bool(decision.get("handover")) and not already,
        open_new=bool(decision.get("handover")) and not already,
        emit_runner_exit=bool(decision.get("handover")) and not (
            isinstance(ticket_state, dict) and ticket_state.get("old_runner_force_exit_emitted")
        ),
        emit_handover=bool(decision.get("handover")) and not already,
        old_event_id=old_eid,
        new_event_id=new_eid,
        idempotent_skip=already,
        runner_exit_label=LABEL_RUNNER_EXIT,
        handover_label=LABEL_HANDOVER,
        close_reason="reverse_relay_handover",
    )


def apply_handover_to_old_state(ticket_state: dict, plan: dict, *, closed_at_ms: int | None = None) -> dict:
    if not isinstance(ticket_state, dict):
        ticket_state = {}
    if not isinstance(plan, dict) or not plan.get("handover"):
        return ticket_state
    ticket_state["reverse_handover_emitted"] = True
    ticket_state["old_runner_force_exit_emitted"] = True
    ticket_state["reverse_relay_closed"] = True
    ticket_state["reverse_peer_event_id"] = plan.get("new_event_id")
    ticket_state["closed"] = True
    ticket_state["closed_reason"] = plan.get("close_reason") or "reverse_relay_handover"
    ticket_state["terminal_reason"] = ticket_state["closed_reason"]
    ticket_state["no_more_entry"] = True
    if closed_at_ms is not None:
        prev = ticket_state.get("closed_at_ms")
        ticket_state["closed_at_ms"] = int(closed_at_ms) if prev is None else min(int(prev), int(closed_at_ms))
    return ticket_state


def _rr_text(ticket: dict) -> str:
    entry = _f(ticket.get("entry") or ticket.get("official_entry") or ticket.get("neck"))
    stop = _f(ticket.get("stop"))
    tp1 = _f(ticket.get("tp1") or ticket.get("target_1h"))
    if entry is None or stop is None or tp1 is None or stop == entry:
        return "盈亏比 1.00"
    return f"盈亏比 {abs(entry - tp1) / abs(stop - entry):.2f}"


def format_incubating_text(old_ticket: dict, reverse_row: dict) -> str:
    side_old = ticket_side(old_ticket)
    side_new = ticket_side(reverse_row)
    old_cn = "做空" if side_old == "short" else "做多"
    new_cn = "做多" if side_new == "long" else "做空"
    tf = norm_tf(old_ticket.get("tf") or old_ticket.get("timeframe") or reverse_row.get("tf"))
    return (
        f"{LABEL_INCUBATING}：{old_ticket.get('symbol')} {tf} 旧票（{old_cn}）已触 fib 1.0，"
        f"反向头肩（{new_cn}）正在孕育，尚未破颈。本条只观察，不是入场信号。"
        f"旧票不得压制反向形态。{_rr_text(old_ticket)}。{PARAM_MARK}。只通知不下单。"
    )


def format_handover_text(old_ticket: dict, reverse_row: dict) -> str:
    tf = norm_tf(old_ticket.get("tf") or old_ticket.get("timeframe") or reverse_row.get("tf"))
    return (
        f"{LABEL_HANDOVER}：{old_ticket.get('symbol')} {tf} 反向形态已确认破颈，"
        f"关闭旧票并开启反向新票。单向主权交接，幂等不重复刷屏。"
        f"{_rr_text(old_ticket)}。{PARAM_MARK}。只通知不下单。"
    )


def format_runner_exit_text(old_ticket: dict) -> str:
    tf = norm_tf(old_ticket.get("tf") or old_ticket.get("timeframe"))
    side_cn = "做空" if ticket_side(old_ticket) == "short" else "做多"
    return (
        f"{LABEL_RUNNER_EXIT}：{old_ticket.get('symbol')} {tf} 旧票（{side_cn}）"
        f"反向接力已确认，剩余约 {int(RUNNER_FRAC * 100)}% 底仓须强制离场。"
        f"{_rr_text(old_ticket)}。{PARAM_MARK}。只通知不下单。"
    )


def incubating_idempotency_key(old_ticket: dict, reverse_row: dict) -> str:
    return "|".join([
        "reverse_incubating",
        str(old_ticket.get("exchange") or "binance"),
        coin_key(old_ticket.get("symbol"), old_ticket.get("exchange")),
        norm_tf(old_ticket.get("tf") or old_ticket.get("timeframe")),
        ticket_side(reverse_row),
        str(reverse_row.get("H_ms") or reverse_row.get("H_time") or reverse_row.get("H") or ""),
    ])


def handover_idempotency_key(old_ticket: dict, reverse_row: dict) -> str:
    return "|".join([
        "reverse_handover",
        str(old_ticket.get("event_id") or ""),
        str(reverse_row.get("event_id") or reverse_row.get("signal_id") or ""),
    ])


def find_old_ticket_for_reverse(
    reverse_row: dict,
    active_tickets: list[dict] | None,
    ticket_states: dict | None = None,
) -> dict | None:
    """Pick the same-symbol/tf opposite-side ticket that has reached fib 1.0."""
    ticket_states = ticket_states if isinstance(ticket_states, dict) else {}
    hits = []
    for tk in active_tickets or []:
        if not isinstance(tk, dict):
            continue
        st = ticket_states.get(str(tk.get("event_id") or "")) or {}
        if unlock_reverse_scan(tk, reverse_row, ticket_state=st):
            hits.append(tk)
    if not hits:
        return None
    hits.sort(key=lambda t: int(t.get("delivered_ms") or t.get("tb") or 0), reverse=True)
    return hits[0]


def attach_reverse_relay_to_row(
    row: dict,
    *,
    active_tickets: list[dict] | None = None,
    ticket_states: dict | None = None,
) -> dict:
    """If an old fib-1.0 ticket exists, unlock and label the reverse row."""
    if not isinstance(row, dict):
        return row
    try:
        old = find_old_ticket_for_reverse(row, active_tickets, ticket_states)
        if old is None:
            return row
        st = (ticket_states or {}).get(str(old.get("event_id") or "")) or {}
        decision = classify_reverse_relay(old, row, ticket_state=st)
        row[AUDIT_KEY] = decision
        row["reverse_relay_unlocked"] = True
        row["old_ticket_event_id"] = old.get("event_id")
        if decision.get("incubating"):
            apply_observation_label(row, decision)
        elif decision.get("handover"):
            row["reverse_relay_label"] = LABEL_HANDOVER
            row["reverse_handover"] = True
            row["old_runner_force_exit"] = True
        return row
    except Exception:
        return row


def resolve_target_1h(row) -> float | None:
    """Canonical TP1 from target_1h / tp1 / t1 / target aliases. None if uncomputed."""
    if not isinstance(row, dict):
        return None
    for key in ("target_1h", "tp1", "t1", "target", "official_target"):
        v = _f(row.get(key))
        if v is not None:
            return v
    return None


def _compute_watch_trade_levels(row: dict, df, side: str) -> dict | None:
    """Forming-watch TP/SL from existing neck/height and RS ± 0.5×ATR. None if geometry missing."""
    try:
        H = int(row["H"])
        R = int(row["R"])
        lt = int(row["lt"])
        rt = int(row["rt"])
        y1 = float(row["y1"])
        y2 = float(row["y2"])
    except (KeyError, TypeError, ValueError):
        return None
    if df is None or not len(df):
        return None
    n = len(df)
    if min(H, R, lt, rt) < 0 or max(H, R, lt, rt) >= n:
        return None
    try:
        from hs_backtest import neck_at
        high = df["high"].to_numpy(dtype=float)
        low = df["low"].to_numpy(dtype=float)
        atrv = df["atr"].to_numpy(dtype=float) if "atr" in df.columns else None
        t_ref = n - 1
        nk_h = float(neck_at(lt, y1, rt, y2, H))
        nk = float(neck_at(lt, y1, rt, y2, t_ref))
        atr_r = float(atrv[R]) if atrv is not None and np_isfinite(atrv[R]) else None
        if atr_r is None and atrv is not None and np_isfinite(atrv[t_ref]):
            atr_r = float(atrv[t_ref])
        if side == "long":
            hgt = float(nk_h - low[H])
            if hgt <= 0:
                return None
            t1 = float(nk + hgt)
            t2 = float(nk + 1.5 * hgt)
            stop = float(low[R] - 0.5 * atr_r) if atr_r is not None and atr_r > 0 else None
        else:
            hgt = float(high[H] - nk_h)
            if hgt <= 0:
                return None
            t1 = float(nk - hgt)
            t2 = float(nk - 1.5 * hgt)
            stop = float(high[R] + 0.5 * atr_r) if atr_r is not None and atr_r > 0 else None
        return dict(neck=nk, target_1h=t1, target_15h=t2, stop=stop, height=hgt)
    except Exception:
        return None


def np_isfinite(x) -> bool:
    try:
        import math
        return math.isfinite(float(x))
    except (TypeError, ValueError):
        return False


def fill_missing_trade_levels(row, df=None) -> dict:
    """Fill missing target_1h (and aliases / stop / current) on a scan or watch row.

    Reverse-incubating watch structs are geometry-only; plotting them used to
    raise KeyError 'target_1h'. This copies aliases first, then computes the
    existing 1.0H / 1.5H / RS±0.5×ATR levels when df is present. Never raises
    and never changes RR_MIN or notify gates.
    """
    if not isinstance(row, dict):
        return row
    try:
        t1 = resolve_target_1h(row)
        t2 = _f(
            row.get("target_15h")
            if row.get("target_15h") is not None
            else (row.get("tp2") if row.get("tp2") is not None else row.get("t2"))
        )
        stop = _f(row.get("stop"))
        cur = _f(row.get("current"))
        side = norm_side(row.get("side"), row.get("pattern"), row.get("signal_id"))
        if df is not None and len(df):
            if cur is None and "close" in getattr(df, "columns", []):
                cur = _f(df["close"].iloc[-1])
            if t1 is None or t2 is None or stop is None:
                computed = _compute_watch_trade_levels(row, df, side)
                if computed:
                    if t1 is None:
                        t1 = _f(computed.get("target_1h"))
                    if t2 is None:
                        t2 = _f(computed.get("target_15h"))
                    if stop is None:
                        stop = _f(computed.get("stop"))
                    if row.get("neck") is None and computed.get("neck") is not None:
                        row["neck"] = computed["neck"]
        if t1 is not None:
            row["target_1h"] = t1
            if row.get("tp1") is None:
                row["tp1"] = t1
            if row.get("t1") is None:
                row["t1"] = t1
        if t2 is not None:
            row["target_15h"] = t2
            if row.get("tp2") is None:
                row["tp2"] = t2
            if row.get("t2") is None:
                row["t2"] = t2
        if stop is not None and row.get("stop") is None:
            row["stop"] = stop
        if cur is not None and row.get("current") is None:
            row["current"] = cur
    except Exception:
        return row
    return row


def watch_to_incubating_row(watch: dict, *, exchange: str, symbol: str, tf: str) -> dict:
    row = dict(watch or {})
    row.setdefault("exchange", exchange)
    row.setdefault("symbol", symbol)
    row.setdefault("tf", tf)
    row.setdefault("timeframe", tf)
    row["status"] = "观望"
    row["kind"] = row.get("kind") or "forming"
    return fill_missing_trade_levels(row)


def collect_reverse_observe_rows(
    *,
    exchange: str,
    symbol: str,
    tf: str,
    watch_structs: list[dict] | None,
    active_tickets: list[dict] | None,
    ticket_states: dict | None = None,
    side: str,
) -> list[dict]:
    """Turn forming reverse structures into 反向孕育观察 rows after fib 1.0 unlock."""
    out = []
    tf_s = norm_tf(tf)
    if tf_s not in TIMEFRAMES:
        return out
    for w in watch_structs or []:
        if not isinstance(w, dict):
            continue
        row = watch_to_incubating_row(w, exchange=exchange, symbol=symbol, tf=tf_s)
        row["side"] = norm_side(side or w.get("side"), w.get("pattern"))
        old = find_old_ticket_for_reverse(row, active_tickets, ticket_states)
        if old is None:
            continue
        st = (ticket_states or {}).get(str(old.get("event_id") or "")) or {}
        decision = classify_reverse_relay(old, row, ticket_state=st)
        if not decision.get("incubating"):
            continue
        apply_observation_label(row, decision)
        row["old_ticket_event_id"] = old.get("event_id")
        out.append(row)
    return out


def find_reverse_peer(
    old_ticket: dict,
    peers: list[dict] | None,
    *,
    ticket_state: dict | None = None,
) -> dict | None:
    """Opposite-side same-symbol/tf peer. Prefer a neckline-broken reverse ticket."""
    if not reached_fib10(old_ticket, ticket_state):
        return None
    broken = []
    forming = []
    for p in peers or []:
        if not isinstance(p, dict):
            continue
        if not same_symbol_tf(old_ticket, p):
            continue
        if ticket_side(old_ticket) == ticket_side(p):
            continue
        if reverse_broke_neckline(p):
            broken.append(p)
        else:
            forming.append(p)
    pool = broken or forming
    if not pool:
        return None
    pool.sort(key=lambda t: int(t.get("delivered_ms") or t.get("tb") or t.get("H_ms") or 0), reverse=True)
    return pool[0]


def attach_peer_onto_ticket(ticket: dict, state: dict | None) -> dict:
    """Fill reverse_peer from delivered tickets / reverse_incubating. Read-only on state."""
    if not isinstance(ticket, dict):
        return ticket
    state = state if isinstance(state, dict) else {}
    st = {}
    tickets_st = state.get("tickets") if isinstance(state.get("tickets"), dict) else {}
    st = tickets_st.get(str(ticket.get("event_id") or "")) or {}
    peers: list[dict] = []
    delivered = state.get("delivered_tickets") if isinstance(state.get("delivered_tickets"), dict) else {}
    for snap in delivered.values():
        if isinstance(snap, dict):
            peers.append(snap)
    incubating = state.get("reverse_incubating") if isinstance(state.get("reverse_incubating"), dict) else {}
    for snap in incubating.values():
        if isinstance(snap, dict):
            peers.append(snap)
    extra = ticket.get("reverse_peer")
    if isinstance(extra, dict):
        peers.append(extra)
    peer = find_reverse_peer(ticket, peers, ticket_state=st)
    if peer is not None:
        ticket["reverse_peer"] = peer
        ticket["reverse_relay_unlocked"] = True
    return ticket


def persist_reverse_incubating(rows: list[dict] | None) -> int:
    """Persist 反向孕育观察 snapshots for stage tracking. Never places orders."""
    added = 0
    try:
        import os
        import stage_tracking_followup as STF
        if os.environ.get("PYTEST_CURRENT_TEST") and not os.environ.get("HS_STAGE_TRACKING_STATE"):
            return 0
        # T-88: filter persistable rows before touching the multi-MB stage state file.
        pending = [
            row for row in (rows or [])
            if isinstance(row, dict)
            and (row.get("reverse_relay_label") == LABEL_INCUBATING or row.get("reverse_incubating"))
        ]
        if not pending:
            return 0
        state = STF._load_stage_state({"emitted": {}, "tickets": {}, "delivered_tickets": {}})
        bucket = state.setdefault("reverse_incubating", {})
        if not isinstance(bucket, dict):
            bucket = {}
            state["reverse_incubating"] = bucket
        for row in pending:
            key = incubating_idempotency_key(
                {"exchange": row.get("exchange"), "symbol": row.get("symbol"),
                 "tf": row.get("tf") or row.get("timeframe"), "side": reverse_side(ticket_side(row))},
                row,
            )
            bucket[key] = {
                "exchange": row.get("exchange"),
                "symbol": row.get("symbol"),
                "tf": norm_tf(row.get("tf") or row.get("timeframe")),
                "timeframe": norm_tf(row.get("tf") or row.get("timeframe")),
                "side": ticket_side(row),
                "pattern": row.get("pattern"),
                "status": LABEL_INCUBATING,
                "H": row.get("H"),
                "H_ms": row.get("H_ms"),
                "H_time": row.get("H_time"),
                "neck": row.get("neck"),
                "observation_only": True,
                "entry_signal": False,
                "reverse_incubating": True,
                "old_ticket_event_id": row.get("old_ticket_event_id"),
            }
            added += 1
        if added:
            STF._atomic_write(STF.STATE_PATH, state)
            reset_stage_tracking_cache()
        return added
    except Exception:
        return added


# T-88: process-local read-only cache of the parsed stage-tracking state.
# Key = (abspath, mtime_ns, size). A missing file or failed stat never serves a cached value.
_STAGE_STATE_CACHE: dict[str, Any] = {"key": None, "raw": None}


def reset_stage_tracking_cache() -> None:
    """Drop the cached stage-tracking state (after writes and in tests)."""
    _STAGE_STATE_CACHE["key"] = None
    _STAGE_STATE_CACHE["raw"] = None


def _stage_state_fingerprint(path) -> tuple[str, int, int] | None:
    import os
    try:
        st = os.stat(path)
    except OSError:
        return None
    return (os.path.abspath(str(path)), int(st.st_mtime_ns), int(st.st_size))


def _load_stage_state_cached(STF) -> dict:
    """Return the parsed stage state, reusing the cached parse while the file is unchanged.

    The cached object is internal; callers must hand out copies only.
    """
    key = _stage_state_fingerprint(STF.STATE_PATH)
    cached = _STAGE_STATE_CACHE.get("raw")
    if key is not None and _STAGE_STATE_CACHE.get("key") == key and isinstance(cached, dict):
        return cached
    reset_stage_tracking_cache()
    raw = STF._load_stage_state({"emitted": {}, "tickets": {}, "delivered_tickets": {}})
    if not isinstance(raw, dict):
        return raw
    # Re-stat after the read: if the file vanished or changed mid-read, do not cache.
    key_after = _stage_state_fingerprint(STF.STATE_PATH)
    if key is not None and key_after == key:
        _STAGE_STATE_CACHE["key"] = key_after
        _STAGE_STATE_CACHE["raw"] = raw
    return raw


def _protected_copy(tickets: list, states: dict) -> tuple[list[dict], dict]:
    """Shallow-copy the returned containers so callers cannot mutate cached objects."""
    t_out = [dict(t) if isinstance(t, dict) else t for t in (tickets or [])]
    s_out = {k: (dict(v) if isinstance(v, dict) else v) for k, v in states.items()} if isinstance(states, dict) else {}
    return t_out, s_out


def load_stage_tracking_readonly() -> tuple[list[dict], dict]:
    """Read active tickets + ticket states. Never writes state/."""
    tickets: list[dict] = []
    states: dict = {}
    try:
        import stage_tracking_followup as STF
        raw = _load_stage_state_cached(STF)
        # list_active_tickets() re-reads the same state file internally; serve it the cached parse.
        _orig_loader = STF._load_stage_state

        def _shared_loader(default=None):
            return raw

        STF._load_stage_state = _shared_loader
        try:
            tickets = list(STF.list_active_tickets() or [])
        finally:
            STF._load_stage_state = _orig_loader
        states = raw.get("tickets") if isinstance(raw.get("tickets"), dict) else {}
        # Include delivered snapshots that already tagged fib 1.0 even if still tracked.
        delivered = raw.get("delivered_tickets") if isinstance(raw.get("delivered_tickets"), dict) else {}
        seen = {str(t.get("event_id")) for t in tickets}
        for eid, snap in delivered.items():
            if str(eid) in seen or not isinstance(snap, dict):
                continue
            st = states.get(str(eid)) or {}
            if reached_fib10(snap, st) and not st.get("closed"):
                tickets.append(dict(snap))
    except Exception:
        return [], {}
    return _protected_copy(tickets, states)


def mirror_price(p, pivot: float) -> float:
    return float(pivot) - float(p)


def flip_relay_prices(obj: dict, pivot: float) -> dict:
    """Price-flip a ticket/row for long/short mirror checks."""
    out = dict(obj or {})
    for k in ("neck", "stop", "entry", "tp1", "tp2", "rs", "official_entry", "target_1h"):
        if out.get(k) is not None and _f(out.get(k)) is not None:
            out[k] = mirror_price(out[k], pivot)
    fib = dict(out.get("fib_ext") or {})
    for k, v in list(fib.items()):
        if _f(v) is not None:
            fib[k] = mirror_price(v, pivot)
    if fib:
        out["fib_ext"] = fib
    side = ticket_side(out)
    out["side"] = reverse_side(side)
    out["pattern"] = "ihs" if out["side"] == "long" else "hs"
    return out
