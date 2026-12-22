#!/usr/bin/env python3
"""Track A: ingest official terminal tickets into hs-review-hub.

Read-only consumer of ``state/stage_tracking/stage_tracking_followup_state.json``.
Never writes hs-scanner ``state/``, never touches scan/watch workflows, and never
changes frozen trading gates. Tests passing is not a profitability proof.
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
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
    return periodic


def empty_ledger() -> dict:
    return {
        "schema_version": SCHEMA_VERSION,
        "updated_at_bj": format_updated_at_bj(),
        "privacy_sanitized": True,
        "oos_target": OOS_TARGET_DEFAULT,
        "cases": [],
    }


def empty_rules() -> dict:
    return {"schema_version": SCHEMA_VERSION, "updated_at_bj": format_updated_at_bj(), "total_cases": 0, "rules": []}


def empty_periodic() -> dict:
    return {"schema_version": SCHEMA_VERSION, "updated_at_bj": format_updated_at_bj(), "weekly": {}, "monthly": {}}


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
    ledger = _load_json(ledger_path, empty_ledger())
    rules = _load_json(rules_path, empty_rules())
    periodic = _load_json(periodic_path, empty_periodic())
    cases = list(ledger.get("cases") or [])
    whitelist = {str(r.get("tag")) for r in (rules.get("rules") or []) if r.get("tag")}
    oos_target = int(ledger.get("oos_target") or OOS_TARGET_DEFAULT)
    stamp = format_updated_at_bj(now)

    extracted = collapse_twins(iter_official_terminal_tickets(followup))
    if since_date:
        extracted = [
            item for item in extracted
            if ticket_date(item["state"], item["delivered"]) >= since_date
        ]
    index = existing_official_index(cases)
    added: list[dict] = []
    skipped: list[dict] = []
    for item in extracted:
        case = build_case(item, whitelist)
        twins = item.get("twin_event_ids") or [item["event_id"]]
        case["source_event_ids"] = list(dict.fromkeys(twins))
        if is_duplicate_case(case, index):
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

    report = {
        "dry_run": dry_run,
        "since_date": since_date,
        "extracted": len(extracted),
        "added": [c["case_id"] for c in added],
        "skipped": skipped,
        "total_cases": len(cases),
        "official_oos": sum(1 for c in cases if c.get("ledger_type") == LEDGER_TYPE),
        "state_path": str(state_path),
        "wrote": False,
    }

    if added and not dry_run:
        cases.sort(key=lambda x: (x.get("date") or "", x.get("case_id") or ""), reverse=True)
        ledger["cases"] = cases
        ledger["updated_at_bj"] = stamp
        ledger["schema_version"] = ledger.get("schema_version") or SCHEMA_VERSION
        ledger["privacy_sanitized"] = True
        rules = recalculate_rules(cases, rules, stamp)
        periodic = update_periodic_summaries(periodic, cases, stamp, oos_target)
        ledger_path.parent.mkdir(parents=True, exist_ok=True)
        (hub_dir / "assets" / "charts").mkdir(parents=True, exist_ok=True)
        ledger_path.write_text(json.dumps(ledger, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        rules_path.write_text(json.dumps(rules, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        periodic_path.write_text(json.dumps(periodic, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        report["wrote"] = True
        report["total_cases"] = len(cases)
        report["official_oos"] = sum(1 for c in cases if c.get("ledger_type") == LEDGER_TYPE)

    state_bytes_after = state_path.read_bytes() if state_path.exists() else b""
    if state_bytes_after != state_bytes_before:
        raise RuntimeError("review_hub_sync mutated hs-scanner state; aborting")
    report["state_untouched"] = True
    return report


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Track A: sync official terminal tickets into hs-review-hub")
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
