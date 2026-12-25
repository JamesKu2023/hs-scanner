#!/usr/bin/env python3
"""Track A + v2.2 live wall: official tickets into hs-review-hub.

Read-only consumer of ``state/stage_tracking/stage_tracking_followup_state.json``.
Never writes hs-scanner ``state/``, never touches scan/watch workflows, and never
changes frozen trading gates. Tests passing is not a profitability proof.

v2.2 three-step loop:
  1. qualified active tickets -> data/active_signals.json
  2. pre_trade_eval before any discretionary entry
  3. terminal delist + eval回流 review_ledger.json without double-counting OOS
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import importlib.util
import json
import re
import sys
from pathlib import Path
from typing import Any

CST = dt.timezone(dt.timedelta(hours=8))
SCHEMA_VERSION = "2.0"
LEDGER_TYPE = "official_oos"
OOS_TARGET_DEFAULT = 50
MAX_CHART_WIDTH = 1600

TP_REASONS = frozenset({
    "tp1_hit", "tp2_hit", "tp3_hit", "tp_hit", "take_profit",
    "tp1", "tp2", "tp3",
})
SL_REASONS = frozenset({
    "stop_hit", "stop_loss", "sl", "sl_hit", "rs_reclaim_failed",
})
IMPERFECT_REASONS = frozenset({
    "missed_reached_fib10", "expired", "horizon_expired", "horizon_expired_stale",
    "already_realized", "already_realized_skip",
})
PARTIAL_HINTS = (
    "breakeven", "break_even", "保本", "partial", "部分兑现", "回攻",
    "retrace", "be_lock", "moved_to_be",
)

SIDE_LABEL = {
    "short": "头肩顶做空",
    "hs": "头肩顶做空",
    "sell": "头肩顶做空",
    "long": "倒头肩做多",
    "ihs": "倒头肩做多",
    "buy": "倒头肩做多",
}

_SANITIZE_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"https?://[^\s\"']*(?:webhook|hook|hooks)[^\s\"']*", re.I), "[已脱敏URL]"),
    (re.compile(r"https?://(?:discord(?:app)?\.com|hooks\.slack\.com|api\.telegram\.org)[^\s\"']*", re.I), "[已脱敏URL]"),
    (re.compile(r"(?i)\b(?:api[_-]?key|api[_-]?secret|secret[_-]?key|access[_-]?token)\b\s*[:=]\s*\S+"), "[已脱敏密钥]"),
    (re.compile(r"\b(?:sk|pk|rk)-[A-Za-z0-9]{8,}\b"), "[已脱敏密钥]"),
    (re.compile(r"(?i)\b(?:uid|user[_-]?id|account[_-]?id|账户(?:UID|id)?)\b\s*[:=]?\s*[A-Za-z0-9_-]{4,}"), "[已脱敏UID]"),
    (re.compile(r"(?i)\b(?:order[_-]?id|client[_-]?oid|委托单号|订单号|ordId)\b\s*[:=]?\s*[A-Za-z0-9_-]{4,}"), "[已脱敏单号]"),
    (re.compile(r"(?i)(?:USDT\s*)?(?:账户)?(?:余额|保证金|可用余额|钱包余额|账户余额)\s*[:：]?\s*[+-]?\d+(?:\.\d+)?\s*(?:USDT|U)?"), "[已脱敏]"),
    (re.compile(r"(?i)(?:余额|保证金)\s*[:：]?\s*[+-]?\d+(?:\.\d+)?\s*[uU](?![A-Za-z])"), "[已脱敏]"),
    (re.compile(r"[+-]?\d+(?:\.\d+)?\s*U(?:SDT)?(?![A-Za-z])", re.I), "[已脱敏]"),
    (re.compile(r"[+-]?\d{1,3}(?:,\d{3})+(?:\.\d+)?\s*(?:USDT|U)\b", re.I), "[已脱敏]"),
    (re.compile(r"\b\d{1,3}(?:,\d{3})+\s*张"), "[已脱敏仓位]"),
)


def now_bj(now: dt.datetime | None = None) -> dt.datetime:
    if now is None:
        return dt.datetime.now(CST)
    if now.tzinfo is None:
        return now.replace(tzinfo=CST)
    return now.astimezone(CST)


def format_updated_at_bj(now: dt.datetime | None = None) -> str:
    return now_bj(now).strftime("%Y-%m-%d %H:%M (UTC+8)")


def sanitize_text(value: Any) -> str:
    text = "" if value is None else str(value)
    if not text:
        return ""
    for pat, repl in _SANITIZE_PATTERNS:
        text = pat.sub(repl, text)
    return text


def sanitize_obj(value: Any) -> Any:
    if isinstance(value, str):
        return sanitize_text(value)
    if isinstance(value, list):
        return [sanitize_obj(v) for v in value]
    if isinstance(value, dict):
        return {k: sanitize_obj(v) for k, v in value.items()}
    return value


def normalize_tf(tf: Any) -> str:
    raw = str(tf or "").strip()
    key = raw.lower().replace(" ", "")
    mapping = {"15m": "15m", "15min": "15m", "1h": "1H", "60m": "1H", "4h": "4H", "240m": "4H"}
    return mapping.get(key, raw)


def normalize_side(side: Any, pattern: Any = None) -> str:
    for token in (side, pattern):
        key = str(token or "").strip().lower()
        if key in SIDE_LABEL:
            return SIDE_LABEL[key]
        if "倒头肩" in str(token or "") or "做多" in str(token or ""):
            return "倒头肩做多"
        if "头肩顶" in str(token or "") or "做空" in str(token or ""):
            return "头肩顶做空"
    return "头肩顶做空"


def _base_asset(token: str) -> str:
    s = str(token or "").upper().strip()
    s = s.replace("/", " ").replace(",", " ")
    s = re.sub(r"[^A-Z0-9]+", " ", s)
    parts = [p for p in s.split() if p]
    bases: list[str] = []
    for part in parts:
        p = part
        if p.endswith("SWAP"):
            p = p[: -len("SWAP")]
        if p.endswith("USDT"):
            p = p[: -len("USDT")]
        p = p.replace("USDT", "")
        if p.startswith("1000") and len(p) > 4:
            p = p[4:]
        p = p.strip("-_ ")
        if p and p not in {"USDT", "SWAP"}:
            bases.append(p)
    return bases[0] if bases else ""


def normalize_symbol(symbol: Any) -> str:
    """Collapse 1000SHIB / SHIB-USDT-SWAP / combined ledger labels to one base."""
    text = str(symbol or "").strip()
    if not text:
        return ""
    # Combined ledger labels: "SHIB (1000SHIBUSDT / SHIB-USDT-SWAP)"
    chunks = re.split(r"[()/,|]", text)
    bases = []
    for chunk in chunks:
        base = _base_asset(chunk)
        if base and base not in bases:
            bases.append(base)
    if not bases:
        return _base_asset(text)
    # Prefer the shortest alphabetic base (SHIB over 1000SHIB leftovers).
    bases.sort(key=lambda b: (b.startswith("1000"), len(b), b))
    chosen = bases[0]
    if chosen.startswith("1000") and len(chosen) > 4:
        chosen = chosen[4:]
    return chosen


def symbol_aliases(symbol: Any) -> set[str]:
    text = str(symbol or "")
    aliases = {normalize_symbol(text)}
    for chunk in re.split(r"[()/,|]", text):
        base = _base_asset(chunk)
        if base:
            aliases.add(base[4:] if base.startswith("1000") and len(base) > 4 else base)
    aliases.discard("")
    return aliases


def is_terminal_ticket(ticket_state: dict | None) -> bool:
    if not isinstance(ticket_state, dict):
        return False
    if ticket_state.get("closed") is True or ticket_state.get("terminal") is True:
        return True
    reason = ticket_state.get("terminal_reason") or ticket_state.get("closed_reason")
    return bool(reason)


def terminal_reason_of(ticket_state: dict | None) -> str:
    if not isinstance(ticket_state, dict):
        return ""
    return str(ticket_state.get("closed_reason") or ticket_state.get("terminal_reason") or "").strip()


def _parse_bj_date(value: Any) -> str | None:
    if value is None or value == "":
        return None
    if isinstance(value, (int, float)):
        ms = int(value)
        if ms < 10_000_000_000:
            ms *= 1000
        return dt.datetime.fromtimestamp(ms / 1000, CST).date().isoformat()
    text = str(value).strip()
    if not text:
        return None
    if re.fullmatch(r"\d{4}-\d{2}-\d{2}", text):
        return text
    try:
        parsed = dt.datetime.fromisoformat(text.replace("Z", "+00:00"))
        if parsed.tzinfo is None:
            parsed = parsed.replace(tzinfo=CST)
        return parsed.astimezone(CST).date().isoformat()
    except ValueError:
        m = re.search(r"(\d{4}-\d{2}-\d{2})", text)
        return m.group(1) if m else None


def ticket_date(ticket_state: dict, delivered: dict) -> str:
    for key in ("terminal_at", "closed_at", "closed_at_ms", "delivered_ms"):
        src = ticket_state if key != "delivered_ms" else delivered
        parsed = _parse_bj_date(src.get(key) if isinstance(src, dict) else None)
        if parsed:
            return parsed
    parsed = _parse_bj_date(delivered.get("tb") if isinstance(delivered, dict) else None)
    if parsed:
        return parsed
    return now_bj().date().isoformat()


def iso_week_of(date_str: str) -> str:
    d = dt.date.fromisoformat(date_str)
    year, week, _ = d.isocalendar()
    return f"{year}-W{week:02d}"


def case_id_for(date_str: str, symbol_norm: str, tf: str, event_id: str) -> str:
    digest = hashlib.sha1(str(event_id).encode("utf-8")).hexdigest()[:6]
    ymd = date_str.replace("-", "")
    tf_token = tf.replace(" ", "")
    return f"OOS_{ymd}_{symbol_norm}_{tf_token}_{digest}"


def _reason_tokens(ticket_state: dict) -> set[str]:
    tokens = set()
    for key in ("closed_reason", "terminal_reason", "exit_reason", "close_reason"):
        val = ticket_state.get(key)
        if val:
            tokens.add(str(val).strip().lower())
    return tokens


def classify_category(ticket_state: dict) -> str:
    """Map terminal path to Schema v2.0 category. Never invents profit."""
    tokens = _reason_tokens(ticket_state)
    blob = " ".join(tokens)
    flags = " ".join(
        str(ticket_state.get(k) or "")
        for k in (
            "exit_path", "sl_move", "tp_path", "partial_exit", "be_locked",
            "moved_to_breakeven", "retrace_exit",
        )
    ).lower()
    hit_tp = bool(
        tokens & TP_REASONS
        or ticket_state.get("tp1_hit_recorded")
        or ticket_state.get("tp2_hit_recorded")
        or ticket_state.get("tp3_hit_recorded")
        or ticket_state.get("tp1_hit")
        or "tp1" in blob
        or "tp2" in blob
        or "tp3" in blob
        or "take_profit" in blob
    )
    hit_sl = bool(
        tokens & SL_REASONS
        or "stop_loss" in blob
        or blob in {"sl", "stop"}
        or "stop_hit" in blob
    )
    imperfect_hint = any(h in flags or h in blob for h in PARTIAL_HINTS)
    expired_like = bool(tokens & {"horizon_expired", "horizon_expired_stale", "expired"})
    # TP1 recorded then horizon close is incomplete, not a full take-profit.
    if expired_like and hit_tp and not hit_sl:
        return "good_imperfect"
    if hit_tp and not hit_sl:
        return "good_imperfect" if imperfect_hint else "good_practice"
    if hit_sl:
        return "failure_lesson"
    if tokens & IMPERFECT_REASONS or ticket_state.get("already_realized_skip"):
        return "good_imperfect"
    if ticket_state.get("reached_fib10") and not hit_tp:
        return "good_imperfect"
    # Remaining official terminals (cleanup / unconfirmed / expired-like) stay
    # in the imperfect bucket rather than fabricating a win or a live fill.
    return "good_imperfect"


def map_error_tags(ticket_state: dict, delivered: dict, whitelist: set[str]) -> list[str]:
    tags: list[str] = []
    reason = terminal_reason_of(ticket_state).lower()
    row = delivered.get("row") if isinstance(delivered.get("row"), dict) else {}
    blob_parts = [
        reason,
        str(ticket_state.get("cluster_tag") or ""),
        str(ticket_state.get("cluster_id") or ""),
        str(delivered.get("cluster_tag") or ""),
        str(delivered.get("cluster_id") or ""),
        str(row.get("cluster_tag") or ""),
        str(row.get("cull_decision") or ""),
        str(row.get("pattern_quality") or ""),
        str(delivered.get("downgrade_reason") or ""),
        str(ticket_state.get("downgrade_reason") or ""),
        " ".join(str(x) for x in (ticket_state.get("error_tags") or []) if x),
        " ".join(str(x) for x in (delivered.get("error_tags") or []) if x),
    ]
    blob = " ".join(blob_parts).lower()

    def add(tag: str) -> None:
        if tag in whitelist and tag not in tags:
            tags.append(tag)

    if any(k in blob for k in ("counter_trend", "逆大盘", "逆风同批", "counter-trend")):
        add("counter_trend_cluster")
    if any(k in blob for k in ("cluster_overexposure", "同批簇", "同源扎堆", "twin")):
        add("cluster_overexposure")
    if any(k in blob for k in ("weak_pattern", "弱形", "弱形态", "cull")):
        add("weak_pattern_chase")
    # missed_reached_fib10 / already_realized are system-rule skips, not chase errors.
    if reason not in {"missed_reached_fib10", "already_realized", "already_realized_skip"}:
        if "空间近尽" in blob or "tail_wave_chase" in blob:
            add("tail_wave_chase")
    if any(k in blob for k in ("fake_volume", "假量", "低量")):
        add("fake_volume_break")
    if any(k in blob for k in ("stale_neck", "夹角", "失效斜线")):
        add("stale_neckline_illusion")
    if any(k in blob for k in ("no_native_sl", "强平", "liq")):
        add("no_native_sl_liq_risk")
    if any(k in blob for k in ("missed_be", "漏移损")):
        add("missed_be_lock")
    # Pass through already-registered tags only.
    for raw in list(ticket_state.get("error_tags") or []) + list(delivered.get("error_tags") or []):
        add(str(raw).strip())
    return tags


def _fmt_px(value: Any) -> str:
    if value is None or value == "":
        return "未记录"
    try:
        num = float(value)
    except (TypeError, ValueError):
        return sanitize_text(value)
    text = f"{num:.8f}".rstrip("0").rstrip(".")
    return text


def build_script_vs_actual(ticket_state: dict, delivered: dict, category: str, reason: str) -> dict:
    entry = delivered.get("entry") or (delivered.get("row") or {}).get("official_entry")
    stop = delivered.get("stop") or (delivered.get("row") or {}).get("stop")
    tp1 = delivered.get("tp1") or (delivered.get("row") or {}).get("target_1h")
    tp2 = delivered.get("tp2")
    side = normalize_side(delivered.get("side"), delivered.get("pattern"))
    tf = normalize_tf(delivered.get("tf"))
    official_entry = (
        f"官方剧本：{tf} {side}，计划入场 {_fmt_px(entry)}，官方止损 {_fmt_px(stop)}，"
        f"TP1 {_fmt_px(tp1)}" + (f"，TP2 {_fmt_px(tp2)}" if tp2 is not None else "")
    )
    tp1_then_expired = (
        str(reason or "").lower() in {"horizon_expired", "horizon_expired_stale", "expired"}
        and bool(
            ticket_state.get("tp1_hit_recorded")
            or ticket_state.get("tp2_hit_recorded")
            or ticket_state.get("tp3_hit_recorded")
            or ticket_state.get("tp1_hit")
        )
    )
    if tp1_then_expired:
        imperfect_actual = f"终态路径：已触 TP1 后到期收口（{reason}），未按完整三段目标走完。"
    else:
        imperfect_actual = f"终态路径：{reason or '未完成最大化'}，信号结束但未按完整三段目标走完。"
    actual_map = {
        "good_practice": f"终态路径：命中止盈（{reason or 'tp'}），按官方目标兑现记录，不另计账户盈亏金额。",
        "good_imperfect": imperfect_actual,
        "failure_lesson": f"终态路径：命中止损/失效离场（{reason or 'stop'}），按官方止损纪律关闭。",
    }
    return {
        "entry": sanitize_text(official_entry),
        "sizing": sanitize_text("官方剧本：按四档仓位与单笔可亏上限核算；本条不记录真实保证金或余额。"),
        "sl_move": sanitize_text(
            "官方剧本：触及 TP1 后无空窗推含费保本，TP2 后推至锁正盈。"
            f" 实际：{reason or '终态关闭'}。"
        ),
        "tp_split": sanitize_text("官方剧本：50% / 30% / 20% 三段止盈。实际：" + actual_map[category]),
        "cleanup": sanitize_text("官方剧本：全平归零后双清普通单与条件单。本条仅归档信号终态，不含委托单号。"),
    }


def _load_json(path: Path, default: Any) -> Any:
    if not path.exists():
        return default
    return json.loads(path.read_text(encoding="utf-8"))


def load_followup_state(path: Path) -> dict:
    data = _load_json(path, {})
    if not isinstance(data, dict):
        raise ValueError(f"followup state is not an object: {path}")
    return data



def _ticket_pattern_culled(delivered: dict, ticket_state: dict) -> bool:
    """T-132：形态淘汰票据不同步思想库（含活跃墙）。"""
    try:
        import notify_guard as NG
    except Exception:
        return False
    for src in (delivered, ticket_state, (delivered or {}).get("row") if isinstance(delivered, dict) else None):
        if isinstance(src, dict) and NG.cull_block_reason(src, check_scores=True):
            # weak_pattern tags are not culls; cull_block_reason only matches cull flags/status/zero scores.
            return True
    return False

def iter_official_terminal_tickets(state: dict) -> list[dict]:
    tickets = state.get("tickets") if isinstance(state.get("tickets"), dict) else {}
    delivered = state.get("delivered_tickets") if isinstance(state.get("delivered_tickets"), dict) else {}
    out: list[dict] = []
    seen: set[str] = set()
    for tid, meta in delivered.items():
        if not isinstance(meta, dict):
            continue
        ticket_state = tickets.get(tid) if isinstance(tickets.get(tid), dict) else {}
        if not is_terminal_ticket(ticket_state):
            continue
        if ticket_is_hard_unqualified(meta, ticket_state):
            continue
        if _ticket_pattern_culled(meta, ticket_state):
            continue
        event_id = str(meta.get("event_id") or tid)
        if event_id in seen:
            continue
        seen.add(event_id)
        merged_meta = dict(meta)
        merged_meta.setdefault("event_id", event_id)
        out.append({"event_id": event_id, "ticket_id": tid, "state": ticket_state, "delivered": merged_meta})
    # Tickets that already carry identity fields but were stored only under tickets.
    for tid, ticket_state in tickets.items():
        if tid in delivered or not isinstance(ticket_state, dict):
            continue
        if not is_terminal_ticket(ticket_state):
            continue
        if not (ticket_state.get("symbol") and ticket_state.get("tf") and ticket_state.get("side")):
            continue
        if ticket_is_hard_unqualified(ticket_state, ticket_state):
            continue
        if _ticket_pattern_culled(ticket_state, ticket_state):
            continue
        event_id = str(ticket_state.get("event_id") or tid)
        if event_id in seen:
            continue
        seen.add(event_id)
        out.append({
            "event_id": event_id,
            "ticket_id": tid,
            "state": ticket_state,
            "delivered": {
                "event_id": event_id,
                "symbol": ticket_state.get("symbol"),
                "tf": ticket_state.get("tf"),
                "side": ticket_state.get("side"),
                "pattern": ticket_state.get("pattern"),
                "exchange": ticket_state.get("exchange"),
                "entry": ticket_state.get("entry"),
                "stop": ticket_state.get("stop"),
                "tp1": ticket_state.get("tp1"),
                "tp2": ticket_state.get("tp2"),
            },
        })
    return out


def existing_official_index(cases: list[dict]) -> dict[str, set]:
    event_ids: set[str] = set()
    tuples: set[tuple[str, str, str, str]] = set()
    nearby: list[tuple[str, str, str, str]] = []
    case_ids: set[str] = set()
    for case in cases:
        if not isinstance(case, dict):
            continue
        case_ids.add(str(case.get("case_id") or ""))
        if case.get("source_event_id"):
            event_ids.add(str(case["source_event_id"]))
        for eid in case.get("source_event_ids") or []:
            event_ids.add(str(eid))
        if str(case.get("ledger_type") or "") != LEDGER_TYPE:
            continue
        tf = normalize_tf(case.get("tf"))
        side = normalize_side(case.get("side"))
        date = str(case.get("date") or "")
        for alias in symbol_aliases(case.get("symbol")):
            tuples.add((alias, tf, side, date))
            nearby.append((alias, tf, side, date))
    return {"event_ids": event_ids, "tuples": tuples, "nearby": nearby, "case_ids": case_ids}


def _date_close(a: str, b: str, days: int = 1) -> bool:
    try:
        da = dt.date.fromisoformat(a)
        db = dt.date.fromisoformat(b)
    except ValueError:
        return a == b
    return abs((da - db).days) <= days


def is_duplicate_case(candidate: dict, index: dict[str, set]) -> bool:
    if candidate.get("case_id") in index["case_ids"]:
        return True
    eid = str(candidate.get("source_event_id") or "")
    if eid and eid in index["event_ids"]:
        return True
    for extra in candidate.get("source_event_ids") or []:
        if str(extra) in index["event_ids"]:
            return True
    key = (
        normalize_symbol(candidate.get("symbol")),
        normalize_tf(candidate.get("tf")),
        normalize_side(candidate.get("side")),
        str(candidate.get("date") or ""),
    )
    if key in index["tuples"]:
        return True
    alias, tf, side, date = key
    for ea, et, es, ed in index["nearby"]:
        if ea == alias and et == tf and es == side and _date_close(date, ed, 1):
            return True
    return False


def _chart_exchange_kind(filename: str) -> str:
    name = filename.lower()
    if "okx" in name or "-usdt-swap" in name or name.endswith("-swap.png") or "_swap" in name:
        return "okx"
    if "binance" in name:
        return "binance"
    return "binance_plain"


def chart_matches_exchange(filename: str, exchange: Any) -> bool:
    kind = _chart_exchange_kind(filename)
    ex = str(exchange or "").strip().lower()
    if ex == "okx":
        return kind == "okx"
    if ex == "binance":
        return kind in {"binance", "binance_plain"}
    return True


def chart_filename_timestamp(path: Path) -> tuple[str, str, str]:
    """Sort key from directory date + HHMM filename prefix, never filesystem mtime."""
    folder = path.parent.name
    date = folder if re.fullmatch(r"\d{4}-\d{2}-\d{2}", folder) else "0000-00-00"
    m = re.match(r"(\d{4})_", path.name)
    hhmm = m.group(1) if m else "0000"
    compact = re.match(r"(\d{8})_(\d{4})", path.name)
    if compact:
        raw = compact.group(1)
        date = f"{raw[:4]}-{raw[4:6]}-{raw[6:8]}"
        hhmm = compact.group(2)
    return (date, hhmm, path.name)


def find_chart(scanner_root: Path, delivered: dict, date_str: str) -> Path | None:
    charts_root = scanner_root / "charts"
    if not charts_root.is_dir():
        return None
    symbol = str(delivered.get("symbol") or "")
    tf = str(delivered.get("tf") or "").lower()
    exchange = delivered.get("exchange")
    aliases = {symbol, symbol.replace("-", ""), normalize_symbol(symbol)}
    aliases |= {a for a in symbol_aliases(symbol)}
    date_dirs = []
    try:
        base = dt.date.fromisoformat(date_str)
        for delta in (0, -1, 1):
            date_dirs.append((base + dt.timedelta(days=delta)).isoformat())
    except ValueError:
        date_dirs.append(date_str)
    candidates: list[Path] = []
    search_dirs = [charts_root / d for d in date_dirs if (charts_root / d).is_dir()]
    if not search_dirs:
        search_dirs = [charts_root]
    for folder in search_dirs:
        for path in folder.rglob("*"):
            if path.suffix.lower() not in {".png", ".jpg", ".jpeg", ".webp"}:
                continue
            if not chart_matches_exchange(path.name, exchange):
                continue
            name = path.name.upper()
            if tf and tf.upper() not in name and tf.replace("H", "H").upper() not in name:
                # filenames use 15m / 1h / 4h
                if tf.lower() not in path.name.lower():
                    continue
            if any(alias and alias.upper() in name for alias in aliases):
                candidates.append(path)
    if not candidates:
        return None
    candidates.sort(key=chart_filename_timestamp, reverse=True)
    return candidates[0]


def compress_chart(src: Path, dest: Path) -> bool:
    try:
        from PIL import Image
    except ImportError:
        return False
    try:
        dest.parent.mkdir(parents=True, exist_ok=True)
        with Image.open(src) as im:
            im = im.convert("RGB")
            if im.width > MAX_CHART_WIDTH:
                nh = max(1, int(im.height * (MAX_CHART_WIDTH / im.width)))
                im = im.resize((MAX_CHART_WIDTH, nh), Image.Resampling.LANCZOS)
            im.save(dest, "JPEG", quality=88, optimize=True)
        return dest.exists()
    except Exception:
        return False


def build_case(
    item: dict,
    whitelist: set[str],
) -> dict:
    """Build a ledger case without writing any chart files."""
    ticket_state = item["state"]
    delivered = item["delivered"]
    event_id = item["event_id"]
    symbol_raw = str(delivered.get("symbol") or "")
    symbol_norm = normalize_symbol(symbol_raw) or "UNKNOWN"
    tf = normalize_tf(delivered.get("tf"))
    side = normalize_side(delivered.get("side"), delivered.get("pattern"))
    date_str = ticket_date(ticket_state, delivered)
    reason = terminal_reason_of(ticket_state)
    category = classify_category(ticket_state)
    cid = case_id_for(date_str, symbol_norm, tf, event_id)
    title = f"{tf}{side} · {symbol_norm} · 官方终态 {reason or 'closed'}"
    summary = (
        f"官方信号 {symbol_raw} {tf} {side} 进入终态（{reason or 'closed'}）。"
        f"分类 {category}，仅记录信号路径，不含账户金额或委托单号。"
    )
    absorbed = "轨 A 自动入库：对照官方剧本与终态路径，持续跟踪样本外记录。测试通过不代表盈利验证。"
    case = {
        "case_id": cid,
        "category": category,
        "ledger_type": LEDGER_TYPE,
        "symbol": symbol_raw or symbol_norm,
        "tf": tf,
        "side": side,
        "date": date_str,
        "iso_week": iso_week_of(date_str),
        "month": date_str[:7],
        "title": title,
        "summary": summary,
        "absorbed": absorbed,
        "r_multiple": None,
        "cluster_id": delivered.get("cluster_id") or ticket_state.get("cluster_id"),
        "error_tags": map_error_tags(ticket_state, delivered, whitelist),
        "images": [],
        "source_event_id": event_id,
        "script_vs_actual": build_script_vs_actual(ticket_state, delivered, category, reason),
        "fib_hits": fib_hits_of(ticket_state, delivered),
        "plan_b_regime": plan_b_regime_of(ticket_state, delivered),
    }
    return sanitize_obj(case)


def attach_scan_chart(
    case: dict,
    item: dict,
    scanner_root: Path,
    hub_dir: Path | None,
    dry_run: bool,
) -> dict:
    """Write a scan-period snapshot chart only after the case is confirmed new."""
    chart = find_chart(scanner_root, item["delivered"], case["date"])
    if chart is None:
        return case
    rel = f"assets/charts/{case['case_id']}_01.jpg"
    wrote = False
    if dry_run:
        wrote = True
    elif hub_dir is not None:
        wrote = compress_chart(chart, hub_dir / rel)
    if not wrote:
        return case
    case["images"] = [rel]
    note = "配图为扫描期公开K线快照图，不是终态实时抓图。"
    if note not in str(case.get("summary") or ""):
        case["summary"] = sanitize_text(f"{case.get('summary') or ''} {note}".strip())
    return case


def collapse_twins(items: list[dict]) -> list[dict]:
    """Keep one official ticket per (normalized symbol, tf, side, date)."""
    groups: dict[tuple[str, str, str, str], dict] = {}
    extras: dict[tuple[str, str, str, str], list[str]] = {}
    for item in items:
        delivered = item["delivered"]
        key = (
            normalize_symbol(delivered.get("symbol")),
            normalize_tf(delivered.get("tf")),
            normalize_side(delivered.get("side"), delivered.get("pattern")),
            ticket_date(item["state"], delivered),
        )
        extras.setdefault(key, []).append(item["event_id"])
        prev = groups.get(key)
        if prev is None:
            groups[key] = item
            continue
        # Prefer the ticket with an explicit closed flag, then binance.
        prev_closed = bool(prev["state"].get("closed"))
        cur_closed = bool(item["state"].get("closed"))
        prev_ex = str(prev["delivered"].get("exchange") or "")
        cur_ex = str(item["delivered"].get("exchange") or "")
        if (cur_closed and not prev_closed) or (cur_closed == prev_closed and cur_ex == "binance" and prev_ex != "binance"):
            groups[key] = item
    out = []
    for key, item in groups.items():
        cloned = dict(item)
        cloned["twin_event_ids"] = extras.get(key) or [item["event_id"]]
        out.append(cloned)
    out.sort(key=lambda x: (ticket_date(x["state"], x["delivered"]), x["event_id"]))
    return out


def recalculate_rules(cases: list, rules_obj: dict, now_label: str) -> dict:
    # Chronological (date, id) order so a backfilled older case cannot jump the
    # queue and inflate zero_recurrence_streak for recent tags.
    chrono = sorted(
        cases,
        key=lambda x: (x.get("date") or "", x.get("case_id") or x.get("id") or ""),
    )
    latest_date = dt.date.fromisoformat(chrono[-1]["date"]) if chrono else now_bj().date()
    recent_10_ids = {c["case_id"] for c in chrono[-10:]}
    for rule in rules_obj.get("rules") or []:
        tag = rule["tag"]
        hits = [c for c in chrono if tag in (c.get("error_tags") or [])]
        rule["count"] = len(hits)
        rule["last_seen"] = hits[-1]["date"] if hits else None
        if hits:
            last_idx = max(i for i, c in enumerate(chrono) if tag in (c.get("error_tags") or []))
            streak = len(chrono) - 1 - last_idx
        else:
            streak = len(chrono)
        rule["zero_recurrence_streak"] = streak
        hits_7d = 0
        for case in hits:
            try:
                delta = (latest_date - dt.date.fromisoformat(case["date"])).days
            except (KeyError, ValueError):
                delta = 999
            if delta <= 7:
                hits_7d += 1
        rule["hits_7d"] = hits_7d
        in_recent_10 = any(c["case_id"] in recent_10_ids for c in hits)
        if rule["count"] == 0:
            rule["status"] = "green"
        elif in_recent_10 or hits_7d >= 2:
            rule["status"] = "red"
        elif streak >= 20:
            rule["status"] = "green"
        elif streak >= 10:
            rule["status"] = "yellow"
        else:
            rule["status"] = "red"
        rule["case_ids"] = [c["case_id"] for c in reversed(hits)]
    order_rank = {"red": 0, "yellow": 1, "green": 2}
    rules_obj["rules"] = sorted(
        rules_obj.get("rules") or [],
        key=lambda r: (order_rank.get(r.get("status"), 9), -int(r.get("count") or 0), int(r.get("zero_recurrence_streak") or 0)),
    )
    rules_obj["total_cases"] = len(cases)
    rules_obj["updated_at_bj"] = now_label
    rules_obj["schema_version"] = rules_obj.get("schema_version") or SCHEMA_VERSION
    return rules_obj


def fib_hits_of(ticket_state: dict | None, delivered: dict | None) -> dict:
    st = ticket_state if isinstance(ticket_state, dict) else {}
    d = delivered if isinstance(delivered, dict) else {}
    emitted = []
    for src in (st, d):
        raw = src.get("fib_emitted") or []
        if isinstance(raw, (list, tuple, set)):
            emitted.extend(str(x) for x in raw)
        hits = src.get("fib_hits")
        if isinstance(hits, dict):
            for k, v in hits.items():
                if v:
                    emitted.append(str(k))
    emitted_set = set(emitted)

    def hit(level: str, *flags: str) -> bool:
        if level in emitted_set:
            return True
        key = "fib_hit_" + level.replace(".", "_")
        for src in (st, d):
            if src.get(key) or src.get(f"reached_fib{level.replace('.', '')}"):
                return True
            for flag in flags:
                if src.get(flag):
                    return True
        return False

    return {
        "1.0": hit("1.0", "reached_fib10", "tp1_hit_recorded", "tp1_hit"),
        "1.272": hit("1.272", "tp2_hit_recorded", "tp2_hit"),
        "1.618": hit("1.618", "tp3_hit_recorded", "tp3_hit"),
    }


def plan_b_regime_of(ticket_state: dict | None, delivered: dict | None) -> str | None:
    raw = _ticket_field(
        delivered or {}, ticket_state or {},
        "plan_b_regime", "market_regime_state",
    )
    text = str(raw or "").strip()
    if text in {"单边空", "变盘过渡", "单边多"}:
        return text
    if text in {"过渡态", "transition"}:
        return "变盘过渡"
    return None


def compute_fib_tier_hit_rates(cases: list[dict]) -> dict:
    oos = [c for c in cases if isinstance(c, dict) and c.get("ledger_type") == LEDGER_TYPE]
    n = len(oos)
    out = {"n": n, "fib_1_0": {}, "fib_1_272": {}, "fib_1_618": {}}
    mapping = (("1.0", "fib_1_0"), ("1.272", "fib_1_272"), ("1.618", "fib_1_618"))
    for level, key in mapping:
        hits = 0
        for c in oos:
            fh = c.get("fib_hits") if isinstance(c.get("fib_hits"), dict) else {}
            if fh.get(level):
                hits += 1
        out[key] = {"hits": hits, "n": n, "rate": (round(hits / n, 4) if n else 0.0)}
    return out


def compute_regime_buckets(cases: list[dict]) -> dict:
    buckets = {
        "单边空": {"count": 0, "case_ids": []},
        "变盘过渡": {"count": 0, "case_ids": [], "label": "过渡态"},
        "单边多": {"count": 0, "case_ids": []},
        "过渡态": {"count": 0, "case_ids": [], "alias_of": "变盘过渡"},
        "unknown": {"count": 0, "case_ids": []},
    }
    for c in cases:
        if not isinstance(c, dict) or c.get("ledger_type") != LEDGER_TYPE:
            continue
        regime = str(c.get("plan_b_regime") or "")
        cid = str(c.get("case_id") or "")
        if regime in {"单边空", "变盘过渡", "单边多"}:
            buckets[regime]["count"] += 1
            buckets[regime]["case_ids"].append(cid)
            if regime == "变盘过渡":
                buckets["过渡态"]["count"] += 1
                buckets["过渡态"]["case_ids"].append(cid)
        else:
            buckets["unknown"]["count"] += 1
            buckets["unknown"]["case_ids"].append(cid)
    return buckets


def _period_stats(cases: list[dict], key: str, value: str, oos_target: int) -> dict:
    items = [c for c in cases if c.get(key) == value]
    oos = [c for c in cases if c.get("ledger_type") == LEDGER_TYPE]
    return {
        "new_cases": len(items),
        "good_practice": sum(1 for c in items if c.get("category") == "good_practice"),
        "good_imperfect": sum(1 for c in items if c.get("category") == "good_imperfect"),
        "failure_lesson": sum(1 for c in items if c.get("category") == "failure_lesson"),
        "official_oos_count": len(oos),
        "oos_target": oos_target,
    }


def update_periodic_summaries(periodic: dict, cases: list[dict], now_label: str, oos_target: int) -> dict:
    """Keep every existing manual weekly/monthly write-up; only add missing skeletons."""
    weekly = periodic.setdefault("weekly", {})
    monthly = periodic.setdefault("monthly", {})
    weeks = sorted({c.get("iso_week") for c in cases if c.get("iso_week")})
    months = sorted({c.get("month") for c in cases if c.get("month")})
    for week in weeks:
        if week in weekly:
            continue
        stats = _period_stats(cases, "iso_week", week, oos_target)
        weekly[week] = {
            "label": f"{week} 自动统计骨架",
            "biggest_lesson": "自动入库骨架，待人工补全本周最大教训。",
            "most_valuable_practice": "自动入库骨架，待人工补全本周最有价值做法。",
            "guards_shipped": [],
            "next_focus": (
                f"官方 OOS 累计 {stats['official_oos_count']} / {stats['oos_target']}。"
                "测试通过不代表盈利验证。"
            ),
            "auto_stats": stats,
        }
    for month in months:
        if month in monthly:
            continue
        stats = _period_stats(cases, "month", month, oos_target)
        monthly[month] = {
            "label": f"{month} 自动统计骨架",
            "biggest_lesson": "自动入库骨架，待人工补全本月最大教训。",
            "most_valuable_practice": "自动入库骨架，待人工补全本月最有价值做法。",
            "guards_shipped": [],
            "next_focus": (
                f"官方 OOS 累计 {stats['official_oos_count']} / {stats['oos_target']}。"
                "测试通过不代表盈利验证。"
            ),
            "auto_stats": stats,
        }
    periodic["updated_at_bj"] = now_label
    periodic["schema_version"] = periodic.get("schema_version") or SCHEMA_VERSION
    periodic["fib_tier_hit_rates"] = compute_fib_tier_hit_rates(cases)
    periodic["regime_buckets"] = compute_regime_buckets(cases)
    return periodic


def empty_ledger() -> dict:
    return {
        "schema_version": SCHEMA_VERSION,
        "updated_at_bj": format_updated_at_bj(),
        "privacy_sanitized": True,
        "oos_target": OOS_TARGET_DEFAULT,
        "cases": [],
        "fib_tier_hit_rates": {"n": 0, "fib_1_0": {"hits": 0, "n": 0, "rate": 0.0},
                               "fib_1_272": {"hits": 0, "n": 0, "rate": 0.0},
                               "fib_1_618": {"hits": 0, "n": 0, "rate": 0.0}},
        "regime_buckets": {},
    }


def empty_rules() -> dict:
    return {"schema_version": SCHEMA_VERSION, "updated_at_bj": format_updated_at_bj(), "total_cases": 0, "rules": []}


def empty_periodic() -> dict:
    return {
        "schema_version": SCHEMA_VERSION,
        "updated_at_bj": format_updated_at_bj(),
        "weekly": {},
        "monthly": {},
        "fib_tier_hit_rates": {"n": 0},
        "regime_buckets": {},
    }


# ---------------------------------------------------------------------------
# hs-review-hub Schema v2.2 — active wall / pre_trade_eval / terminal回流
# ---------------------------------------------------------------------------

ACTIVE_SCHEMA_VERSION = "2.2"
ACTIVE_STAGES = ("first_break_prep", "stage_first_entry_hint", "retest_ready")
ACTIVE_REGIMES = ("with_btc", "counter_btc", "neutral")
ACTIVE_DEFECTS = (
    "steep_neckline", "downtrend_bounce", "weak_pattern", "low_liquidity",
    "fake_volume", "chasing_away", "near_fib10",
)
ACTIVE_REQUIRED = (
    "signal_id", "symbol", "exchange", "tf", "direction", "stage",
    "entry_price", "stop_loss", "detected_at_bj", "pre_trade_eval",
)
ACTIVE_ALLOWED = set(ACTIVE_REQUIRED) | {
    "tp1", "rr", "neckline_angle_deg", "market_regime", "cluster_count",
    "remaining_to_fib10_pct", "defect_flags", "chart_path",
}
SIGNAL_ID_RE = re.compile(r"^[A-Za-z0-9_.:\-]{3,120}$")
EVAL_STABLE_KEYS = (
    "verdict", "verdict_label", "rr", "matched_rules", "reasons",
    "similar_case_ids", "engine",
)
RISK_MAP = {
    "weak_pattern": ("weak_pattern_chase", "弱形", True),
    "steep_neckline": ("weak_pattern_chase", "颈线明显斜", True),
    "downtrend_bounce": ("weak_pattern_chase", "下跌反弹伪头肩", True),
    "low_liquidity": ("fake_volume_break", "低成交量小币", False),
    "fake_volume": ("fake_volume_break", "无量突破", False),
    "chasing_away": ("tail_wave_chase", "偏离颈线追单", True),
}
VERDICT_LABEL = {"pass": "标准放行", "half_size": "减半慎试", "skip": "建议放弃"}
DEFECT_FLAGS = ACTIVE_DEFECTS


def format_iso_bj(now: dt.datetime | None = None) -> str:
    return now_bj(now).replace(microsecond=0).isoformat()


def empty_active(now: dt.datetime | None = None) -> dict:
    return {
        "schema_version": ACTIVE_SCHEMA_VERSION,
        "updated_at_bj": format_iso_bj(now),
        "signals": [],
    }


def _as_positive_float(value: Any) -> float | None:
    try:
        if value is None or value == "":
            return None
        num = float(value)
    except (TypeError, ValueError):
        return None
    if num != num or num <= 0:
        return None
    return num


def _as_float(value: Any) -> float | None:
    try:
        if value is None or value == "":
            return None
        num = float(value)
    except (TypeError, ValueError):
        return None
    if num != num:
        return None
    return num


def calc_rr_abs(entry: Any, stop: Any, tp1: Any) -> float | None:
    """Default RR: |entry-tp1| / |entry-stop|."""
    e, s, t = _as_positive_float(entry), _as_positive_float(stop), _as_positive_float(tp1)
    if e is None or s is None or t is None:
        return None
    risk = abs(e - s)
    if risk <= 0:
        return None
    return round(abs(e - t) / risk, 2)


def calc_rr(direction: Any, entry: Any, stop: Any, tp1: Any) -> float | None:
    """Hub-identical directional RR; falls back to the absolute formula."""
    e, s, t = _as_positive_float(entry), _as_positive_float(stop), _as_positive_float(tp1)
    if e is None or s is None or t is None:
        return None
    if str(direction or "") == "short":
        risk, reward = s - e, e - t
    else:
        risk, reward = e - s, t - e
    if risk <= 0 or reward <= 0:
        return calc_rr_abs(e, s, t)
    return round(reward / risk, 2)


def normalize_direction(side: Any, pattern: Any = None) -> str:
    label = normalize_side(side, pattern)
    return "long" if "做多" in label else "short"


def normalize_exchange(exchange: Any, symbol: Any = None) -> str:
    ex = str(exchange or "").strip().lower()
    if ex in {"binance", "okx"}:
        return ex
    sym = str(symbol or "").upper()
    if "SWAP" in sym or "-USDT-" in sym:
        return "okx"
    return "binance"


def sanitize_signal_id(raw: Any) -> str:
    text = str(raw or "").strip()
    if SIGNAL_ID_RE.fullmatch(text):
        return text
    cleaned = re.sub(r"[^A-Za-z0-9_.:\-]", "_", text)
    cleaned = cleaned.strip("._:-")
    if len(cleaned) < 3:
        digest = hashlib.sha1(text.encode("utf-8")).hexdigest()[:12]
        cleaned = f"sig_{digest}"
    return cleaned[:120]


def ms_to_iso_bj(value: Any) -> str | None:
    if value is None or value == "":
        return None
    if isinstance(value, (int, float)):
        ms = int(value)
        if ms < 10_000_000_000:
            ms *= 1000
        return dt.datetime.fromtimestamp(ms / 1000, CST).replace(microsecond=0).isoformat()
    text = str(value).strip()
    if not text:
        return None
    try:
        parsed = dt.datetime.fromisoformat(text.replace("Z", "+00:00"))
        if parsed.tzinfo is None:
            parsed = parsed.replace(tzinfo=CST)
        return parsed.astimezone(CST).replace(microsecond=0).isoformat()
    except ValueError:
        return None


def _ticket_field(delivered: dict, ticket_state: dict, *keys: str) -> Any:
    row = delivered.get("row") if isinstance(delivered.get("row"), dict) else {}
    for key in keys:
        for src in (delivered, ticket_state, row):
            if isinstance(src, dict) and src.get(key) not in (None, ""):
                return src.get(key)
    return None


def map_hub_stage(ticket_state: dict, delivered: dict) -> str:
    st = ticket_state if isinstance(ticket_state, dict) else {}
    d = delivered if isinstance(delivered, dict) else {}

    def flag(*keys: str) -> bool:
        for src in (st, d):
            for key in keys:
                if src.get(key):
                    return True
        raw_stage = str(src.get("stage") or src.get("kind") or "").strip()
        if raw_stage in keys:
            return True
        return False

    if flag(
        "retest_success_open", "retest_started", "second_entry_hinted",
        "third_entry_hinted", "neck_reclaim_confirmed", "ltf_neck_reclaim_confirmed",
        "retest_ready", "stage_first_retest_entry",
    ):
        return "retest_ready"
    if flag("first_entry_hinted", "valid_break_confirmed", "stage_first_entry_hint"):
        return "stage_first_entry_hint"
    return "first_break_prep"


def map_market_regime(delivered: dict, ticket_state: dict) -> str:
    raw = _ticket_field(
        delivered, ticket_state,
        "market_regime", "btc_regime", "regime", "htf_regime",
    )
    text = str(raw or "").strip().lower()
    if text in ACTIVE_REGIMES:
        return text
    if any(k in text for k in ("counter", "逆", "against")):
        return "counter_btc"
    if any(k in text for k in ("with", "顺", "align")):
        return "with_btc"
    return "neutral"


def map_defect_flags(delivered: dict, ticket_state: dict, angle: float | None, remaining: float | None) -> list[str]:
    flags: list[str] = []
    blob_parts = []
    row = delivered.get("row") if isinstance(delivered.get("row"), dict) else {}
    for src in (delivered, ticket_state, row):
        if not isinstance(src, dict):
            continue
        for key in (
            "defect_flags", "error_tags", "pattern_quality", "cull_decision",
            "downgrade_reason", "pattern_quality_eligibility", "cluster_tag",
        ):
            val = src.get(key)
            if isinstance(val, list):
                blob_parts.extend(str(x) for x in val if x)
            elif val:
                blob_parts.append(str(val))
    blob = " ".join(blob_parts).lower()

    def add(flag: str) -> None:
        if flag in ACTIVE_DEFECTS and flag not in flags:
            flags.append(flag)

    for raw in list(delivered.get("defect_flags") or []) + list(ticket_state.get("defect_flags") or []):
        add(str(raw).strip())
    if angle is not None and abs(angle) >= 15:
        add("steep_neckline")
    if remaining is not None and remaining < 20:
        add("near_fib10")
    if any(k in blob for k in ("weak_pattern", "弱形", "弱形态")):
        add("weak_pattern")
    if any(k in blob for k in ("downtrend_bounce", "下跌反弹", "伪头肩")):
        add("downtrend_bounce")
    if any(k in blob for k in ("low_liquidity", "低流动", "低量小币")):
        add("low_liquidity")
    if any(k in blob for k in ("fake_volume", "假量", "无量突破")):
        add("fake_volume")
    if any(k in blob for k in ("chasing_away", "偏离颈线", "追单")):
        add("chasing_away")
    return flags


def remaining_fib_pct(delivered: dict, ticket_state: dict) -> float | None:
    raw = _ticket_field(
        delivered, ticket_state,
        "remaining_to_fib10_pct", "fib10_remain_pct", "remain_fib10_pct",
    )
    num = _as_float(raw)
    if num is not None:
        return num
    return None


def neckline_angle_of(delivered: dict, ticket_state: dict) -> float | None:
    return _as_float(_ticket_field(
        delivered, ticket_state,
        "neckline_angle_deg", "neck_standard_angle_deg", "neck_angle_deg",
    ))


def _pq_unqualified(obj: Any) -> bool:
    if not isinstance(obj, dict):
        return False
    try:
        import pattern_quality as PQ
    except ImportError:
        from backtest import pattern_quality as PQ  # type: ignore
    bad, _reasons = PQ.is_hard_structure_unqualified(obj)
    return bool(bad)


def ticket_is_hard_unqualified(delivered: dict, ticket_state: dict) -> bool:
    merged: dict[str, Any] = {}
    if isinstance(delivered, dict):
        merged.update(delivered)
        row = delivered.get("row")
        if isinstance(row, dict):
            for key, val in row.items():
                merged.setdefault(key, val)
    if isinstance(ticket_state, dict):
        for key, val in ticket_state.items():
            merged.setdefault(key, val)
    for obj in (delivered, ticket_state, merged, delivered.get("row") if isinstance(delivered, dict) else None):
        if _pq_unqualified(obj):
            return True
    return False


def iter_followup_tickets(state: dict) -> list[dict]:
    tickets = state.get("tickets") if isinstance(state.get("tickets"), dict) else {}
    delivered = state.get("delivered_tickets") if isinstance(state.get("delivered_tickets"), dict) else {}
    out: list[dict] = []
    seen: set[str] = set()
    for tid, meta in delivered.items():
        if not isinstance(meta, dict):
            continue
        ticket_state = tickets.get(tid) if isinstance(tickets.get(tid), dict) else {}
        event_id = str(meta.get("event_id") or tid)
        if event_id in seen:
            continue
        seen.add(event_id)
        merged_meta = dict(meta)
        merged_meta.setdefault("event_id", event_id)
        out.append({"event_id": event_id, "ticket_id": tid, "state": ticket_state, "delivered": merged_meta})
    for tid, ticket_state in tickets.items():
        if tid in delivered or not isinstance(ticket_state, dict):
            continue
        if not (ticket_state.get("symbol") and ticket_state.get("tf") and ticket_state.get("side")):
            continue
        event_id = str(ticket_state.get("event_id") or tid)
        if event_id in seen:
            continue
        seen.add(event_id)
        out.append({
            "event_id": event_id,
            "ticket_id": tid,
            "state": ticket_state,
            "delivered": {
                "event_id": event_id,
                "symbol": ticket_state.get("symbol"),
                "tf": ticket_state.get("tf"),
                "side": ticket_state.get("side"),
                "pattern": ticket_state.get("pattern"),
                "exchange": ticket_state.get("exchange"),
                "entry": ticket_state.get("entry"),
                "stop": ticket_state.get("stop"),
                "tp1": ticket_state.get("tp1"),
                "tp2": ticket_state.get("tp2"),
                "delivered_ms": ticket_state.get("delivered_ms"),
            },
        })
    return out


def _parse_deadline_ms(value: Any) -> int | None:
    if value is None or value == "":
        return None
    if isinstance(value, (int, float)):
        ms = int(value)
        if ms < 10_000_000_000:
            ms *= 1000
        return ms
    text = str(value).strip()
    if not text:
        return None
    for fmt in ("%Y-%m-%d %H:%M", "%Y-%m-%d %H:%M:%S"):
        try:
            parsed = dt.datetime.strptime(text, fmt).replace(tzinfo=CST)
            return int(parsed.timestamp() * 1000)
        except ValueError:
            pass
    try:
        parsed = dt.datetime.fromisoformat(text.replace("Z", "+00:00"))
        if parsed.tzinfo is None:
            parsed = parsed.replace(tzinfo=CST)
        return int(parsed.timestamp() * 1000)
    except ValueError:
        return None


def ticket_is_inactive_zombie(delivered: dict, ticket_state: dict, now: dt.datetime | None = None) -> bool:
    """True when a non-terminal ticket is no longer a live pre-trade opportunity."""
    if _ticket_field(delivered, ticket_state, "time_exit_emitted") is True:
        return True
    if _ticket_field(delivered, ticket_state, "reached_fib10") is True:
        return True
    retest_final = str(_ticket_field(delivered, ticket_state, "retest_final") or "")
    if "失效" in retest_final or "作废" in retest_final:
        return True
    now_ms = int(now_bj(now).timestamp() * 1000)
    for key in ("expire_ms", "valid_until_ms", "valid_until_shanghai", "valid_until"):
        deadline = _parse_deadline_ms(_ticket_field(delivered, ticket_state, key))
        if deadline is not None and deadline < now_ms:
            return True
    return False


def iter_active_qualified_tickets(state: dict, now: dt.datetime | None = None) -> list[dict]:
    out = []
    for item in iter_followup_tickets(state):
        if is_terminal_ticket(item["state"]):
            continue
        if ticket_is_hard_unqualified(item["delivered"], item["state"]):
            continue
        if _ticket_pattern_culled(item["delivered"], item["state"]):
            continue
        if ticket_is_inactive_zombie(item["delivered"], item["state"], now=now):
            continue
        out.append(item)
    return out


def detected_at_of(delivered: dict, ticket_state: dict, now: dt.datetime | None = None) -> str:
    for key in ("delivered_ms", "tb", "detected_at_bj", "first_entry_close_ms"):
        iso = ms_to_iso_bj(_ticket_field(delivered, ticket_state, key))
        if iso:
            return iso
    return format_iso_bj(now)


def _detected_date(iso_text: str) -> str:
    parsed = _parse_bj_date(iso_text)
    return parsed or now_bj().date().isoformat()


def cluster_count_for(item: dict, peers: list[dict]) -> int:
    raw = _ticket_field(item["delivered"], item["state"], "cluster_count")
    try:
        if raw is not None and int(raw) >= 1:
            counted = int(raw)
        else:
            counted = None
    except (TypeError, ValueError):
        counted = None
    direction = normalize_direction(item["delivered"].get("side"), item["delivered"].get("pattern"))
    date = _detected_date(detected_at_of(item["delivered"], item["state"]))
    same = 0
    for peer in peers:
        pdir = normalize_direction(peer["delivered"].get("side"), peer["delivered"].get("pattern"))
        pdate = _detected_date(detected_at_of(peer["delivered"], peer["state"]))
        if pdir == direction and pdate == date:
            same += 1
    auto = max(1, same)
    if counted is None:
        return auto
    return max(counted, auto)


def whitelist_signal(sig: dict) -> dict:
    return {k: sig[k] for k in sig if k in ACTIVE_ALLOWED}


def build_active_signal_stub(item: dict, peers: list[dict], now: dt.datetime | None = None) -> dict | None:
    delivered = item["delivered"]
    ticket_state = item["state"]
    symbol = str(delivered.get("symbol") or ticket_state.get("symbol") or "").strip()
    entry = _as_positive_float(_ticket_field(delivered, ticket_state, "entry", "official_entry", "entry_price"))
    stop = _as_positive_float(_ticket_field(delivered, ticket_state, "stop", "stop_loss"))
    if not symbol or entry is None or stop is None:
        return None
    tf = normalize_tf(delivered.get("tf") or ticket_state.get("tf"))
    if tf not in {"15m", "1H", "4H"}:
        return None
    direction = normalize_direction(delivered.get("side") or ticket_state.get("side"), delivered.get("pattern"))
    tp1 = _as_positive_float(_ticket_field(delivered, ticket_state, "tp1", "target_1h"))
    rr = _as_float(_ticket_field(delivered, ticket_state, "rr"))
    if rr is None:
        rr = calc_rr_abs(entry, stop, tp1)
    angle = neckline_angle_of(delivered, ticket_state)
    remaining = remaining_fib_pct(delivered, ticket_state)
    detected = detected_at_of(delivered, ticket_state, now)
    sig = {
        "signal_id": sanitize_signal_id(item["event_id"]),
        "symbol": symbol,
        "exchange": normalize_exchange(delivered.get("exchange") or ticket_state.get("exchange"), symbol),
        "tf": tf,
        "direction": direction,
        "stage": map_hub_stage(ticket_state, delivered),
        "entry_price": entry,
        "stop_loss": stop,
        "tp1": tp1,
        "rr": rr,
        "neckline_angle_deg": angle,
        "market_regime": map_market_regime(delivered, ticket_state),
        "cluster_count": cluster_count_for(item, peers),
        "remaining_to_fib10_pct": remaining,
        "defect_flags": map_defect_flags(delivered, ticket_state, angle, remaining),
        "chart_path": None,
        "detected_at_bj": detected,
    }
    # Drop optional nulls that privacy_check allows as absent, but keep chart_path.
    for key in ("tp1", "rr", "neckline_angle_deg", "remaining_to_fib10_pct"):
        if sig.get(key) is None:
            sig.pop(key, None)
    if not sig.get("defect_flags"):
        sig["defect_flags"] = []
    return whitelist_signal(sig)


def _case_dir(side: Any) -> str:
    text = str(side or "")
    if "做空" in text or str(side or "").lower() in {"short", "hs", "sell"}:
        return "short"
    if "做多" in text or str(side or "").lower() in {"long", "ihs", "buy"}:
        return "long"
    return ""


def _self_case_ids(sig: dict) -> set[str]:
    ids = {
        str(sig.get("case_id") or ""),
        str(sig.get("signal_id") or ""),
        str(sig.get("source_signal_id") or ""),
        str(sig.get("source_event_id") or ""),
    }
    ids.discard("")
    return ids


def _case_is_self(sig: dict, case: dict) -> bool:
    self_ids = _self_case_ids(sig)
    if not self_ids or not isinstance(case, dict):
        return False
    case_ids = {
        str(case.get("case_id") or ""),
        str(case.get("source_signal_id") or ""),
        str(case.get("source_event_id") or ""),
    }
    for extra in case.get("source_event_ids") or []:
        case_ids.add(str(extra))
    case_ids.discard("")
    return bool(self_ids & case_ids)


def similar_cases(sig: dict, cases: list, matched_tags: list, limit: int = 3) -> list[str]:
    base_sym = re.sub(r"[^A-Z0-9]", "", str(sig.get("symbol", "")).upper()).replace("SWAP", "")
    scored = []
    for idx, case in enumerate(cases):
        if _case_is_self(sig, case):
            continue
        score = 0
        if _case_dir(case.get("side")) == sig.get("direction"):
            score += 3
        tags = set(case.get("error_tags") or [])
        score += 2 * len(tags & set(matched_tags))
        if sig.get("tf") and sig["tf"] in str(case.get("tf", "")):
            score += 1
        if base_sym and base_sym[:4] and base_sym[:4] in re.sub(r"[^A-Z0-9]", "", str(case.get("symbol", "")).upper()):
            score += 1
        if not matched_tags and not tags and case.get("category") == "good_practice":
            score += 1
        scored.append((-score, idx, case.get("case_id")))
    scored.sort()
    return [cid for neg, _, cid in scored[:limit] if -neg > 0 and cid]


def exclude_self_similar_ids(sig: dict, ev: dict, ledger_obj: dict) -> dict:
    if not isinstance(ev, dict):
        return ev
    cases = (ledger_obj or {}).get("cases", [])
    blocked = set()
    for case in cases:
        if _case_is_self(sig, case) and case.get("case_id"):
            blocked.add(str(case["case_id"]))
    kept = [cid for cid in (ev.get("similar_case_ids") or []) if cid and str(cid) not in blocked]
    if len(kept) < 3:
        for cid in similar_cases(sig, cases, ev.get("matched_rules") or []):
            if cid not in kept and str(cid) not in blocked:
                kept.append(cid)
            if len(kept) >= 3:
                break
    out = dict(ev)
    out["similar_case_ids"] = kept[:3]
    return out


def builtin_evaluate(sig: dict, rules_obj: dict, ledger_obj: dict, now: dt.datetime | None = None) -> dict:
    """Byte-for-byte口径 of hs-review-hub/scripts/sync_active_signal.evaluate."""
    rules = {r["tag"]: r for r in (rules_obj or {}).get("rules", []) if isinstance(r, dict) and r.get("tag")}
    cases = (ledger_obj or {}).get("cases", [])
    reasons: list[str] = []
    matched: list[str] = []
    core_red = 0

    def add_rule(tag: str) -> None:
        if tag in rules and tag not in matched:
            matched.append(tag)

    rr = sig.get("rr")
    if rr is None:
        rr = calc_rr(sig.get("direction"), sig.get("entry_price"), sig.get("stop_loss"), sig.get("tp1"))
    flags = list(sig.get("defect_flags") or [])
    angle = sig.get("neckline_angle_deg")
    if isinstance(angle, (int, float)) and abs(angle) >= 15 and "steep_neckline" not in flags:
        flags.append("steep_neckline")
    remaining = sig.get("remaining_to_fib10_pct")
    if isinstance(remaining, (int, float)) and remaining < 20 and "near_fib10" not in flags:
        flags.append("near_fib10")

    skip, half = False, False
    if rr is None:
        reasons.append("盈亏比无法计算（缺入场/止损/TP1 或方向不符），按不放行处理")
        half = True
    elif rr < 1.0:
        reasons.append(f"盈亏比 {rr:.2f} < 1.0，低于硬门")
        skip = True
    if "near_fib10" in flags:
        txt = f"距 fib 1.0 剩余空间 {remaining:g}% < 20%，已兑现放弃" if isinstance(remaining, (int, float)) else "距 fib 1.0 剩余空间不足 20%，已兑现放弃"
        reasons.append(txt)
        skip = True

    seen_core: set[str] = set()
    for flag in DEFECT_FLAGS:
        if flag not in flags or flag not in RISK_MAP:
            continue
        tag, label, core = RISK_MAP[flag]
        rule = rules.get(tag, {})
        status = rule.get("status", "green")
        add_rule(tag)
        light = {"red": "红灯", "yellow": "黄灯", "green": "绿灯"}.get(status, status)
        reasons.append(f"{label} → #{rule.get('name', tag)}（{light}，历史 {rule.get('count', 0)} 次）")
        if status == "red" and core:
            if flag not in seen_core:
                seen_core.add(flag)
                core_red += 1
        elif status == "red":
            half = True
        elif status == "yellow":
            half = True

    regime = sig.get("market_regime", "neutral")
    cluster = sig.get("cluster_count") or 1
    if regime == "counter_btc":
        add_rule("counter_trend_cluster")
        status = rules.get("counter_trend_cluster", {}).get("status", "red")
        reasons.append(
            f"逆大盘（逆 BTC/ETH）→ #逆大盘同源扎堆（历史 {rules.get('counter_trend_cluster', {}).get('count', 0)} 次）"
        )
        if status == "red":
            core_red += 1
        else:
            half = True
    if cluster >= 2:
        add_rule("cluster_overexposure")
        reasons.append(f"同向同批 {cluster} 笔 → #同源批簇/跨所叠加，全组最多选 1 笔")
        if cluster >= 3 or regime == "counter_btc":
            half = True
    if sig.get("stage") == "first_break_prep":
        reasons.append("15m 首破预备：尚未满有效突破确认根数，仅预备观察")
        half = True

    if core_red >= 2:
        reasons.append(f"命中 {core_red} 条红灯核心结构缺陷")
        skip = True
    elif core_red == 1:
        half = True

    verdict = "skip" if skip else ("half_size" if half else "pass")
    if verdict == "pass":
        reasons.append(f"无红/黄灯踩雷，盈亏比 {rr:.2f} ≥ 1.0")
    return {
        "verdict": verdict,
        "verdict_label": VERDICT_LABEL[verdict],
        "rr": rr,
        "matched_rules": matched,
        "reasons": [sanitize_text(x) for x in reasons],
        "similar_case_ids": similar_cases(sig, cases, matched),
        "evaluated_at_bj": format_iso_bj(now),
        "engine": "v2.2",
    }


def load_hub_evaluate(hub_dir: Path):
    path = Path(hub_dir) / "scripts" / "sync_active_signal.py"
    if not path.is_file():
        return None
    try:
        spec = importlib.util.spec_from_file_location("hs_review_hub_sync_active_signal", path)
        if spec is None or spec.loader is None:
            return None
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        fn = getattr(mod, "evaluate", None)
        return fn if callable(fn) else None
    except Exception:
        return None


def evaluate_signal(
    sig: dict,
    rules_obj: dict,
    ledger_obj: dict,
    hub_dir: Path | None = None,
    now: dt.datetime | None = None,
    evaluate_fn=None,
) -> dict:
    fn = evaluate_fn
    if fn is None and hub_dir is not None:
        fn = load_hub_evaluate(hub_dir)
    if fn is not None:
        try:
            ev = fn(sig, rules_obj, ledger_obj)
            if isinstance(ev, dict) and ev.get("verdict") in VERDICT_LABEL:
                ev = dict(ev)
                ev["reasons"] = [sanitize_text(x) for x in (ev.get("reasons") or [])]
                if now is not None:
                    ev["evaluated_at_bj"] = format_iso_bj(now)
                return exclude_self_similar_ids(sig, ev, ledger_obj)
        except Exception:
            pass
    return exclude_self_similar_ids(sig, builtin_evaluate(sig, rules_obj, ledger_obj, now=now), ledger_obj)


def stabilize_eval(new_eval: dict, old_eval: dict | None) -> dict:
    if not isinstance(old_eval, dict):
        return new_eval
    if all(new_eval.get(k) == old_eval.get(k) for k in EVAL_STABLE_KEYS) and old_eval.get("evaluated_at_bj"):
        kept = dict(new_eval)
        kept["evaluated_at_bj"] = old_eval["evaluated_at_bj"]
        return kept
    return new_eval


def map_outcome(ticket_state: dict) -> str:
    reason = terminal_reason_of(ticket_state).lower()
    tokens = _reason_tokens(ticket_state)
    if tokens & TP_REASONS or any(k in reason for k in ("tp1", "tp2", "tp3", "take_profit")):
        return "tp1"
    if tokens & SL_REASONS or "stop" in reason or reason in {"sl", "sl_hit"}:
        return "stop_loss"
    if "rs_reclaim" in reason or "broken_rs" in reason or reason == "rs_reclaim_failed":
        return "broken_rs"
    if "missed_reached_fib10" in reason:
        return "missed_reached_fib10"
    if tokens & {"horizon_expired", "horizon_expired_stale", "expired"} or "expir" in reason:
        return "horizon_expired"
    return reason or "horizon_expired"


def attach_active_chart(
    sig: dict,
    item: dict,
    scanner_root: Path,
    hub_dir: Path | None,
    dry_run: bool,
) -> dict:
    date_str = _detected_date(str(sig.get("detected_at_bj") or ""))
    chart = find_chart(scanner_root, item["delivered"], date_str)
    if chart is None:
        sig["chart_path"] = None
        return sig
    rel = f"assets/charts/active_{sig['signal_id']}.jpg"
    wrote = False
    dest = (hub_dir / rel) if hub_dir is not None else None
    if dest is not None and dest.is_file() and dest.stat().st_size >= 1024:
        wrote = True
    elif dry_run:
        # Dry-run must not claim a path that does not exist on disk.
        sig["chart_path"] = None
        return sig
    elif dest is not None:
        wrote = compress_chart(chart, dest)
    if wrote:
        sig["chart_path"] = rel
    else:
        sig["chart_path"] = None
    return sig


def active_compare_payload(obj: dict | None) -> dict:
    data = obj if isinstance(obj, dict) else {}
    signals = []
    for sig in data.get("signals") or []:
        if isinstance(sig, dict):
            signals.append(whitelist_signal(sig))
    signals.sort(key=lambda s: str(s.get("signal_id") or ""))
    return {"schema_version": data.get("schema_version"), "signals": signals}


def find_existing_case(cases: list[dict], candidate: dict) -> dict | None:
    cid = str(candidate.get("case_id") or "")
    eid = str(candidate.get("source_event_id") or "")
    sid = str(candidate.get("source_signal_id") or "")
    extras = {str(x) for x in (candidate.get("source_event_ids") or [])}
    key = (
        normalize_symbol(candidate.get("symbol")),
        normalize_tf(candidate.get("tf")),
        normalize_side(candidate.get("side")),
        str(candidate.get("date") or ""),
    )
    nearby_hit = None
    for case in cases:
        if not isinstance(case, dict):
            continue
        if cid and str(case.get("case_id") or "") == cid:
            return case
        if eid and str(case.get("source_event_id") or "") == eid:
            return case
        if sid and str(case.get("source_signal_id") or "") == sid:
            return case
        case_eids = {str(case.get("source_event_id") or "")} | {str(x) for x in (case.get("source_event_ids") or [])}
        if extras & case_eids or (eid and eid in case_eids):
            return case
        if str(case.get("ledger_type") or "") != LEDGER_TYPE:
            continue
        aliases = symbol_aliases(case.get("symbol"))
        tf = normalize_tf(case.get("tf"))
        side = normalize_side(case.get("side"))
        date = str(case.get("date") or "")
        for alias in aliases:
            if (alias, tf, side, date) == key:
                return case
            if alias == key[0] and tf == key[1] and side == key[2] and _date_close(key[3], date, 1):
                nearby_hit = case
    return nearby_hit


def eval_for_terminal_item(
    item: dict,
    wall_by_id: dict[str, dict],
    rules: dict | None = None,
    ledger: dict | None = None,
    hub_dir: Path | None = None,
    now: dt.datetime | None = None,
    evaluate_fn=None,
) -> dict | None:
    """Only回流 a real pre-trade eval captured while the ticket was on the wall."""
    del rules, ledger, hub_dir, now, evaluate_fn
    sid = sanitize_signal_id(item["event_id"])
    wall = wall_by_id.get(sid) or wall_by_id.get(item["event_id"])
    if isinstance(wall, dict) and isinstance(wall.get("pre_trade_eval"), dict):
        return wall["pre_trade_eval"]
    return None


def attach_terminal_eval_fields(case: dict, item: dict, ev: dict | None) -> dict:
    case["source_signal_id"] = sanitize_signal_id(item["event_id"])
    case["outcome"] = map_outcome(item["state"])
    if ev:
        case["pre_trade_eval"] = ev
    return case


def dump_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def cleanup_orphan_active_charts(hub_dir: Path, active_obj: dict, ledger_obj: dict) -> list[str]:
    """Delete unreferenced assets/charts/active_*.jpg leftovers after delist."""
    charts = Path(hub_dir) / "assets" / "charts"
    if not charts.is_dir():
        return []
    referenced: set[str] = set()
    for sig in (active_obj or {}).get("signals") or []:
        if isinstance(sig, dict) and sig.get("chart_path"):
            referenced.add(str(sig["chart_path"]))
    for case in (ledger_obj or {}).get("cases") or []:
        if not isinstance(case, dict):
            continue
        for img in case.get("images") or []:
            referenced.add(str(img))
    removed: list[str] = []
    for path in sorted(charts.glob("active_*.jpg")):
        rel = f"assets/charts/{path.name}"
        if rel in referenced:
            continue
        try:
            path.unlink()
            removed.append(rel)
        except OSError:
            continue
    return removed


def sync_review_hub(
    *,
    scanner_root: Path,
    hub_dir: Path,
    state_path: Path | None = None,
    dry_run: bool = False,
    since_date: str | None = None,
    now: dt.datetime | None = None,
) -> dict:
    scanner_root = Path(scanner_root)
    hub_dir = Path(hub_dir)
    state_path = Path(state_path) if state_path else (
        scanner_root / "state" / "stage_tracking" / "stage_tracking_followup_state.json"
    )
    state_bytes_before = state_path.read_bytes() if state_path.exists() else b""
    followup = load_followup_state(state_path)

    ledger_path = hub_dir / "data" / "review_ledger.json"
    rules_path = hub_dir / "data" / "lesson_rules.json"
    periodic_path = hub_dir / "data" / "periodic_summaries.json"
    active_path = hub_dir / "data" / "active_signals.json"
    ledger = _load_json(ledger_path, empty_ledger())
    rules = _load_json(rules_path, empty_rules())
    periodic = _load_json(periodic_path, empty_periodic())
    prev_active = _load_json(active_path, None)
    cases = list(ledger.get("cases") or [])
    whitelist = {str(r.get("tag")) for r in (rules.get("rules") or []) if r.get("tag")}
    oos_target = int(ledger.get("oos_target") or OOS_TARGET_DEFAULT)
    stamp = format_updated_at_bj(now)
    iso_stamp = format_iso_bj(now)
    evaluate_fn = load_hub_evaluate(hub_dir)

    prev_signals = []
    if isinstance(prev_active, dict):
        prev_signals = [s for s in (prev_active.get("signals") or []) if isinstance(s, dict)]
    wall_by_id = {str(s.get("signal_id")): s for s in prev_signals if s.get("signal_id")}

    active_items = iter_active_qualified_tickets(followup, now=now)
    new_signals: list[dict] = []
    for item in active_items:
        stub = build_active_signal_stub(item, active_items, now=now)
        if stub is None:
            continue
        prev = wall_by_id.get(stub["signal_id"])
        if isinstance(prev, dict) and prev.get("detected_at_bj"):
            stub["detected_at_bj"] = prev["detected_at_bj"]
        attach_active_chart(stub, item, scanner_root, None if dry_run else hub_dir, dry_run=dry_run)
        ev = evaluate_signal(stub, rules, ledger, hub_dir=hub_dir, now=now, evaluate_fn=evaluate_fn)
        if isinstance(prev, dict):
            ev = stabilize_eval(ev, prev.get("pre_trade_eval") if isinstance(prev.get("pre_trade_eval"), dict) else None)
        stub["pre_trade_eval"] = ev
        new_signals.append(whitelist_signal(stub))
    new_signals.sort(key=lambda s: str(s.get("signal_id") or ""))
    new_ids = {s["signal_id"] for s in new_signals}
    delisted = [s for s in prev_signals if str(s.get("signal_id") or "") not in new_ids]
    delisted_eval = {
        str(s.get("signal_id")): s.get("pre_trade_eval")
        for s in delisted
        if isinstance(s.get("pre_trade_eval"), dict)
    }
    for sid, ev in delisted_eval.items():
        wall_by_id[sid] = {"signal_id": sid, "pre_trade_eval": ev}

    extracted = collapse_twins(iter_official_terminal_tickets(followup))
    if since_date:
        extracted = [
            item for item in extracted
            if ticket_date(item["state"], item["delivered"]) >= since_date
        ]
    index = existing_official_index(cases)
    added: list[dict] = []
    skipped: list[dict] = []
    backfilled: list[str] = []
    ledger_dirty = False
    for item in extracted:
        if ticket_is_hard_unqualified(item["delivered"], item["state"]):
            skipped.append({
                "case_id": None,
                "source_event_id": item["event_id"],
                "reason": "hard_structure_unqualified",
            })
            continue
        case = build_case(item, whitelist)
        twins = item.get("twin_event_ids") or [item["event_id"]]
        case["source_event_ids"] = list(dict.fromkeys(twins))
        ev = eval_for_terminal_item(item, wall_by_id)
        attach_terminal_eval_fields(case, item, ev)
        if is_duplicate_case(case, index):
            existing = find_existing_case(cases, case)
            # Only回流 a real wall eval. Never reconstruct one for tickets that
            # never appeared on active_signals.json (T02–T06 and older OOS_*).
            if (
                existing is not None
                and not existing.get("pre_trade_eval")
                and isinstance(ev, dict)
            ):
                existing["pre_trade_eval"] = ev
                backfilled.append(str(existing.get("case_id") or case["case_id"]))
                ledger_dirty = True
            skipped.append({"case_id": case["case_id"], "source_event_id": case["source_event_id"], "reason": "duplicate"})
            continue
        attach_scan_chart(case, item, scanner_root, hub_dir if not dry_run else None, dry_run=dry_run)
        added.append(case)
        cases.append(case)
        index["case_ids"].add(case["case_id"])
        index["event_ids"].add(case["source_event_id"])
        for eid in case.get("source_event_ids") or []:
            index["event_ids"].add(str(eid))
        key = (
            normalize_symbol(case["symbol"]),
            normalize_tf(case["tf"]),
            normalize_side(case["side"]),
            case["date"],
        )
        index["tuples"].add(key)
        index["nearby"].append(key)

    next_active = {
        "schema_version": ACTIVE_SCHEMA_VERSION,
        "updated_at_bj": (
            prev_active.get("updated_at_bj")
            if isinstance(prev_active, dict) and prev_active.get("updated_at_bj")
            else iso_stamp
        ),
        "signals": new_signals,
    }
    active_changed = (not isinstance(prev_active, dict)) or (
        active_compare_payload(prev_active) != active_compare_payload(next_active)
    )
    if active_changed:
        next_active["updated_at_bj"] = iso_stamp

    report = {
        "dry_run": dry_run,
        "since_date": since_date,
        "extracted": len(extracted),
        "added": [c["case_id"] for c in added],
        "skipped": skipped,
        "backfilled_eval": backfilled,
        "active_signals": [s["signal_id"] for s in new_signals],
        "delisted": [str(s.get("signal_id")) for s in delisted],
        "total_cases": len(cases),
        "official_oos": sum(1 for c in cases if c.get("ledger_type") == LEDGER_TYPE),
        "state_path": str(state_path),
        "wrote": False,
    }

    if not dry_run and (added or ledger_dirty or active_changed):
        ledger_path.parent.mkdir(parents=True, exist_ok=True)
        (hub_dir / "assets" / "charts").mkdir(parents=True, exist_ok=True)
        if added or ledger_dirty:
            if added:
                cases.sort(key=lambda x: (x.get("date") or "", x.get("case_id") or ""), reverse=True)
            ledger["cases"] = cases
            ledger["updated_at_bj"] = stamp
            ledger["schema_version"] = ledger.get("schema_version") or SCHEMA_VERSION
            ledger["privacy_sanitized"] = True
            ledger["fib_tier_hit_rates"] = compute_fib_tier_hit_rates(cases)
            ledger["regime_buckets"] = compute_regime_buckets(cases)
            dump_json(ledger_path, ledger)
            if added:
                rules = recalculate_rules(cases, rules, stamp)
                periodic = update_periodic_summaries(periodic, cases, stamp, oos_target)
                dump_json(rules_path, rules)
                dump_json(periodic_path, periodic)
        if active_changed:
            dump_json(active_path, next_active)
        report["wrote"] = True
        report["total_cases"] = len(cases)
        report["official_oos"] = sum(1 for c in cases if c.get("ledger_type") == LEDGER_TYPE)

    if not dry_run:
        active_now = _load_json(active_path, next_active if active_path.exists() else empty_active(now))
        ledger_now = _load_json(ledger_path, ledger)
        removed = cleanup_orphan_active_charts(hub_dir, active_now, ledger_now)
        if removed:
            report["wrote"] = True
            report["removed_orphan_charts"] = removed

    state_bytes_after = state_path.read_bytes() if state_path.exists() else b""
    if state_bytes_after != state_bytes_before:
        raise RuntimeError("review_hub_sync mutated hs-scanner state; aborting")
    report["state_untouched"] = True
    return report


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Track A + v2.2: sync official tickets and active wall into hs-review-hub")
    p.add_argument("--scanner-root", default=str(Path(__file__).resolve().parents[1]))
    p.add_argument("--hub-dir", required=True, help="Local checkout of JamesKu2023/hs-review-hub")
    p.add_argument("--state-path", default=None)
    p.add_argument("--dry-run", action="store_true", help="Compute only; do not write hub files")
    p.add_argument("--since-date", default=None, help="Only ingest tickets on/after YYYY-MM-DD (Beijing)")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    report = sync_review_hub(
        scanner_root=Path(args.scanner_root),
        hub_dir=Path(args.hub_dir),
        state_path=Path(args.state_path) if args.state_path else None,
        dry_run=bool(args.dry_run),
        since_date=args.since_date,
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))
    if args.dry_run:
        print("::notice::review-hub-sync dry-run complete; hs-review-hub files were not modified.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
