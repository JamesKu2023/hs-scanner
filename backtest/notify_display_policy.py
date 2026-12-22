"""PR #17 display / sort / downgrade / cluster labels.

三栋 2026-12-22 11:53（t790u）与 12:04（t792u）：
  1. 同源高相关簇标注（通知 + 复盘账本）
  2. 形态质量优先于贴颈（弱形慎试 + 同批排序）
  3. 空间近尽改为「已兑现放弃」并降级不主推
  4. 跨所计价单位差异由 cross_exchange_merge 处理

只改展示、排序与主推降级；不改官方止损、RR_MIN、夹角门、有效破颈确认、
四档仓位、五浪纯标注、只通知不下单。测试通过不是盈利验证。
"""
from __future__ import annotations

import json
import os
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
CLUSTER_WINDOW_MS = 30 * 60 * 1000
CLUSTER_MARK = "同批相关簇"
WEAK_MARK = "弱形慎试"
REALIZED_MARK = "已兑现放弃"
REALIZED_REASON = "already_realized_skip"
CLUSTER_RISK = "逆风期同批相关簇全组最多只选 1 笔，封顶 5U（减半档）。"
MAJORS = frozenset({"BTC", "ETH"})
LEDGER_ENV = "HS_DISPLAY_REVIEW_LEDGER"
DEFAULT_LEDGER = HERE / "notify_runtime" / "display_review_ledger.json"

_QUALITY_HIGH = frozenset({"优质", "强", "优", "high", "strong"})
_QUALITY_LOW = frozenset({"一般", "弱", "弱形态", "弱结构", "low", "weak"})


def ledger_path() -> Path:
    raw = os.environ.get(LEDGER_ENV)
    return Path(raw) if raw else DEFAULT_LEDGER


def _f(v):
    try:
        if v is None or isinstance(v, bool):
            return None
        return float(v)
    except (TypeError, ValueError):
        return None


def _now_ms(now_ms=None) -> int:
    if now_ms is not None:
        return int(now_ms)
    return int(time.time() * 1000)


def coin_key(symbol: str, exchange: str | None = None) -> str:
    try:
        import okx_market
        ex = exchange or ("okx" if str(symbol or "").upper().endswith("-SWAP") else "binance")
        return okx_market.coin_key(str(symbol or ""), ex)
    except Exception:
        s = str(symbol or "").upper()
        if s.endswith("-SWAP"):
            s = s.split("-")[0]
        elif s.endswith("USDT"):
            s = s[:-4]
        for pre in ("1000000", "1000", "1M"):
            if s.startswith(pre) and len(s) > len(pre) + 1:
                s = s[len(pre):]
                break
        return s


def is_major(symbol: str, exchange: str | None = None) -> bool:
    return coin_key(symbol, exchange) in MAJORS


def side_of(row: dict | None) -> str:
    row = row or {}
    side = str(row.get("side") or "").lower()
    if side in ("long", "short"):
        return side
    if str(row.get("signal_id") or "").startswith("ihs-long") or str(row.get("pattern") or "").lower() in (
        "ihs", "ihs_long",
    ):
        return "long"
    nested = row.get("row") if isinstance(row.get("row"), dict) else {}
    side = str(nested.get("side") or "").lower()
    if side in ("long", "short"):
        return side
    return "short"


def _nested(row: dict) -> dict:
    return row.get("row") if isinstance(row.get("row"), dict) else {}


def _get(row: dict, *keys):
    nested = _nested(row)
    sigs = row.get("signals") if isinstance(row.get("signals"), list) else []
    sig0 = sigs[0] if sigs and isinstance(sigs[0], dict) else {}
    for k in keys:
        for src in (row, sig0, nested):
            if isinstance(src, dict) and src.get(k) not in (None, ""):
                return src.get(k)
    return None


def market_wind_label(row: dict | None) -> str:
    """顺大盘 / 逆大盘 / 大盘方向未明. Uses existing BTC / HTF fields only."""
    row = row or {}
    side = side_of(row)
    nested = _nested(row)
    t97 = _get(row, "t97_btc_context")
    if isinstance(t97, dict):
        rel = str(t97.get("relation") or "")
        if rel == "with":
            return "顺大盘"
        if rel == "counter":
            return "逆大盘"
    try:
        import neck_proximity_action as npa
        src = dict(nested)
        src.update({k: row.get(k) for k in row if k != "row"})
        wind = npa.wind_label(src, side)
        if wind == "顺风":
            return "顺大盘"
        if wind == "逆风":
            return "逆大盘"
    except Exception:
        pass
    btc = str(_get(row, "btc_wind", "btc_line") or "")
    if "逆" in btc:
        return "逆大盘"
    if "顺" in btc:
        return "顺大盘"
    if side == "long":
        flag = _get(row, "htf_supports_long")
    else:
        flag = _get(row, "htf_supports_short")
    if flag is True:
        return "顺大盘"
    if flag is False:
        return "逆大盘"
    return "大盘方向未明"


def is_weak_pattern(row: dict | None) -> bool:
    """Reuse existing quality / weak-structure / pattern-score fields. No new cuts."""
    row = row or {}
    nested = _nested(row)
    tier = str(_get(row, "pattern_quality_tier") or "").strip()
    if tier in _QUALITY_LOW:
        return True
    t97 = _get(row, "t97_weak_structure")
    if isinstance(t97, dict) and t97.get("weak"):
        return True
    if row.get("weak_structure") is True or nested.get("weak_structure") is True:
        return True
    label = str(_get(row, "pattern_quality_label", "quality_label", "morph_grade") or "")
    if any(tok in label for tok in ("弱形态", "弱结构", "一般")):
        return True
    return False


def quality_rank(row: dict | None) -> int:
    """Higher is better. Strong / 优质 before weak. Unknown sits in the middle."""
    row = row or {}
    if is_weak_pattern(row):
        return 0
    tier = str(_get(row, "pattern_quality_tier") or "").strip()
    if tier in _QUALITY_HIGH:
        return 3
    if tier in ("中等", "mid"):
        return 2
    return 2


def action_rank(row: dict | None) -> int:
    row = row or {}
    act = str(_get(row, "neck_action", "break_action") or "")
    text = str(row.get("text") or "")
    if act == "neck_ok" or "贴颈可入" in text:
        return 3
    if act == "left" or "已离开" in text or "首次回踩" in text:
        return 2
    if act == "space_exhausted" or REALIZED_MARK in text:
        return 0
    return 1


def score_value(row: dict | None) -> float:
    row = row or {}
    for k in ("score100", "score100_total", "score"):
        v = _f(_get(row, k))
        if v is not None:
            return v
    return 0.0


def sort_key(row: dict | None) -> tuple:
    """形态质量优先于贴颈；同等质量再按贴颈/行动优先级与评分。"""
    row = row or {}
    return (-quality_rank(row), -action_rank(row), -score_value(row), str(_get(row, "symbol") or ""))


def sort_batch(rows: list) -> list:
    items = [r for r in (rows or []) if isinstance(r, dict)]
    return sorted(items, key=sort_key)


def _append_text(obj: dict, line: str) -> None:
    if not line:
        return
    text = str(obj.get("text") or "")
    if line in text:
        return
    obj["text"] = (text.rstrip() + "\n" + line).strip() if text else line
    for s in obj.get("signals") or []:
        if isinstance(s, dict):
            st = str(s.get("text") or "")
            if line not in st:
                s["text"] = (st.rstrip() + "\n" + line).strip() if st else line


def apply_weak_label(row: dict) -> dict:
    if not isinstance(row, dict):
        return row
    if not is_weak_pattern(row):
        return row
    text = str(row.get("text") or "")
    neckish = ("贴颈可入" in text) or str(_get(row, "neck_action") or "") == "neck_ok"
    # Force the caution tag on weak patterns; especially mandatory when 贴颈可入.
    if WEAK_MARK not in text or neckish:
        _append_text(row, f"⚠️ {WEAK_MARK}：形态偏弱，即使贴颈也只宜谨慎试错，不改硬门放行结论。")
    row["weak_pattern_caution"] = True
    for s in row.get("signals") or []:
        if isinstance(s, dict):
            s["weak_pattern_caution"] = True
    return row


def _event_ts(row: dict, fallback_ms: int) -> int:
    for k in ("confirm_close_ms", "bar_open_ms", "tb", "delivered_ms", "ts_ms"):
        v = _get(row, k)
        try:
            if v is not None and str(v).isdigit():
                n = int(v)
                if n > 10_000_000_000:
                    return n
        except (TypeError, ValueError):
            continue
    return fallback_ms


def _cluster_members(rows: list[dict], *, now_ms: int, window_ms: int, history: list[dict] | None) -> dict[str, list[str]]:
    pool = []
    for src in history or []:
        if not isinstance(src, dict):
            continue
        ts = int(src.get("ts_ms") or _event_ts(src, now_ms))
        if now_ms - ts > window_ms:
            continue
        pool.append(src)
    for src in rows or []:
        if isinstance(src, dict):
            pool.append(src)
    by_side: dict[str, list[str]] = {"short": [], "long": []}
    seen: dict[str, set[str]] = {"short": set(), "long": set()}
    for src in pool:
        sym = str(_get(src, "symbol") or "")
        ex = str(_get(src, "exchange") or "")
        if not sym or is_major(sym, ex):
            continue
        side = side_of(src)
        key = coin_key(sym, ex)
        if not key or key in seen[side]:
            continue
        seen[side].add(key)
        by_side[side].append(key)
    return by_side


def cluster_line(side: str, coins: list[str], wind: str) -> str:
    names = "、".join(coins)
    n = len(coins)
    direction = "做多" if side == "long" else "做空"
    return (
        f"{CLUSTER_MARK}（本批 {n} 个同向山寨：{names}） + {wind}"
        f"｜方向 {direction}。{CLUSTER_RISK}"
    )


def apply_cluster_labels(
    rows: list[dict],
    *,
    now_ms: int | None = None,
    window_ms: int = CLUSTER_WINDOW_MS,
    history: list[dict] | None = None,
) -> list[dict]:
    now = _now_ms(now_ms)
    members = _cluster_members(rows, now_ms=now, window_ms=window_ms, history=history)
    out = []
    for row in rows or []:
        if not isinstance(row, dict):
            continue
        side = side_of(row)
        coins = members.get(side) or []
        sym = str(_get(row, "symbol") or "")
        if len(coins) >= 2 and not is_major(sym, str(_get(row, "exchange") or "")):
            wind = market_wind_label(row)
            line = cluster_line(side, coins, wind)
            _append_text(row, line)
            row["cluster_related"] = True
            row["cluster_coins"] = list(coins)
            row["cluster_wind"] = wind
            row["cluster_line"] = line
            for s in row.get("signals") or []:
                if isinstance(s, dict):
                    s["cluster_related"] = True
                    s["cluster_coins"] = list(coins)
                    s["cluster_wind"] = wind
                    s["cluster_line"] = line
        out.append(row)
    return out


def load_ledger(path: Path | None = None) -> dict:
    p = path or ledger_path()
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
        if isinstance(data, dict):
            data.setdefault("events", [])
            data.setdefault("recent_signals", [])
            return data
    except Exception:
        pass
    return {"events": [], "recent_signals": []}


def save_ledger(data: dict, path: Path | None = None) -> None:
    p = path or ledger_path()
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + ".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    tmp.replace(p)


def record_review_event(event: dict, *, path: Path | None = None) -> dict:
    data = load_ledger(path)
    ev = dict(event or {})
    ev.setdefault("at_ms", _now_ms())
    data["events"].append(ev)
    save_ledger(data, path)
    return ev


def remember_batch_signals(rows: list[dict], *, now_ms: int | None = None, path: Path | None = None) -> None:
    now = _now_ms(now_ms)
    data = load_ledger(path)
    recent = [r for r in (data.get("recent_signals") or []) if isinstance(r, dict)]
    cutoff = now - CLUSTER_WINDOW_MS
    recent = [r for r in recent if int(r.get("ts_ms") or 0) >= cutoff]
    for row in rows or []:
        if not isinstance(row, dict):
            continue
        recent.append({
            "symbol": _get(row, "symbol"),
            "exchange": _get(row, "exchange") or "binance",
            "side": side_of(row),
            "tf": _get(row, "timeframe", "tf") or "15m",
            "ts_ms": _event_ts(row, now),
            "kind": row.get("kind"),
        })
    data["recent_signals"] = recent[-200:]
    save_ledger(data, path)


def recent_history(*, now_ms: int | None = None, path: Path | None = None) -> list[dict]:
    now = _now_ms(now_ms)
    data = load_ledger(path)
    cutoff = now - CLUSTER_WINDOW_MS
    out = []
    for r in data.get("recent_signals") or []:
        if isinstance(r, dict) and int(r.get("ts_ms") or 0) >= cutoff:
            out.append(r)
    return out


def prepare_push_batch(
    rows: list[dict],
    *,
    now_ms: int | None = None,
    record: bool = True,
    path: Path | None = None,
) -> list[dict]:
    """Label weak patterns, mark clusters, then sort by quality before neck proximity."""
    now = _now_ms(now_ms)
    hist = recent_history(now_ms=now, path=path)
    labeled = []
    for row in rows or []:
        if isinstance(row, dict):
            labeled.append(apply_weak_label(dict(row) if not row.get("signals") else row))
    labeled = apply_cluster_labels(labeled, now_ms=now, history=hist)
    ordered = sort_batch(labeled)
    if record:
        remember_batch_signals(ordered, now_ms=now, path=path)
        for row in ordered:
            if row.get("cluster_related"):
                record_review_event({
                    "kind": "cluster_related",
                    "symbol": _get(row, "symbol"),
                    "exchange": _get(row, "exchange"),
                    "side": side_of(row),
                    "cluster_line": row.get("cluster_line"),
                    "cluster_coins": row.get("cluster_coins"),
                    "cluster_wind": row.get("cluster_wind"),
                    "text": row.get("text"),
                }, path=path)
    return ordered


def already_realized_fields() -> dict:
    return {
        "already_realized_skip": True,
        "downgrade_reason": REALIZED_REASON,
        "downgrade_reason_cn": REALIZED_MARK,
        "push": False,
    }


def mark_already_realized(cand: dict) -> dict:
    if not isinstance(cand, dict):
        return cand
    fields = already_realized_fields()
    cand.update(fields)
    cand["_push"] = False
    text = str(cand.get("text") or "")
    if REALIZED_MARK not in text:
        _append_text(cand, f"{REALIZED_MARK}（already_realized_skip）：距 fib 1.0 剩余空间不足 20%，降级不主推，仅记账复盘。")
    for s in cand.get("signals") or []:
        if isinstance(s, dict):
            s.update(fields)
    return cand


def record_already_realized(cand: dict, *, path: Path | None = None) -> None:
    record_review_event({
        "kind": "already_realized_skip",
        "downgrade_reason": REALIZED_REASON,
        "downgrade_reason_cn": REALIZED_MARK,
        "symbol": _get(cand, "symbol"),
        "exchange": _get(cand, "exchange"),
        "side": side_of(cand),
        "tf": _get(cand, "timeframe", "tf"),
        "stage_kind": cand.get("kind"),
        "text": cand.get("text"),
        "push": False,
    }, path=path)


CONFIRMED_FLAGS = (
    "first_entry_hinted",
    "first_retest_entry_hinted",
    "left_recorded",
    "valid_break_confirmed",
)


def ticket_already_confirmed(ticket_state: dict | None) -> bool:
    st = ticket_state or {}
    return any(bool(st.get(k)) for k in CONFIRMED_FLAGS)


def _stage_state_paths() -> list[Path]:
    paths = []
    env = os.environ.get("HS_STAGE_TRACKING_STATE")
    if env:
        paths.append(Path(env))
    paths.append(HERE / "notify_runtime" / "stage_tracking_followup_state.json")
    paths.append(HERE.parent / "state" / "stage_tracking" / "stage_tracking_followup_state.json")
    return paths


def load_stage_tracking_state() -> dict:
    for p in _stage_state_paths():
        try:
            if p.exists():
                data = json.loads(p.read_text(encoding="utf-8"))
                if isinstance(data, dict):
                    return data
        except Exception:
            continue
    return {}


def _ticket_matches_row(ticket: dict, row: dict) -> bool:
    if not isinstance(ticket, dict) or not isinstance(row, dict):
        return False
    r_sym = str(_get(row, "symbol") or "").upper()
    t_sym = str(ticket.get("symbol") or "").upper()
    if not r_sym or not t_sym:
        return False
    r_ex = str(_get(row, "exchange") or "binance").lower()
    t_ex = str(ticket.get("exchange") or "binance").lower()
    r_tf = str(_get(row, "timeframe", "tf") or "15m").lower()
    t_tf = str(ticket.get("tf") or ticket.get("timeframe") or "15m").lower()
    if r_tf != t_tf:
        return False
    same_sym = r_sym == t_sym or coin_key(r_sym, r_ex) == coin_key(t_sym, t_ex)
    if not same_sym:
        return False
    if r_ex and t_ex and r_ex != t_ex:
        # Cross-exchange peers of a confirmed coin still count as the same ticket family.
        if coin_key(r_sym, r_ex) != coin_key(t_sym, t_ex):
            return False
    r_side = side_of(row)
    t_side = side_of(ticket)
    return r_side == t_side


def row_already_valid_break(row: dict, state: dict | None = None) -> bool:
    """True when this coin already reached valid-break confirmation. Used to block prep rollback."""
    if not isinstance(row, dict):
        return False
    if ticket_already_confirmed(row):
        return True
    st = state if isinstance(state, dict) else load_stage_tracking_state()
    tickets = st.get("tickets") if isinstance(st.get("tickets"), dict) else {}
    delivered = st.get("delivered_tickets") if isinstance(st.get("delivered_tickets"), dict) else {}
    for eid, snap in delivered.items():
        if not _ticket_matches_row(snap if isinstance(snap, dict) else {}, row):
            continue
        ts = tickets.get(eid) if isinstance(tickets.get(eid), dict) else {}
        if ticket_already_confirmed(ts) or ticket_already_confirmed(snap if isinstance(snap, dict) else {}):
            return True
    for eid, ts in tickets.items():
        if not isinstance(ts, dict) or not ticket_already_confirmed(ts):
            continue
        snap = delivered.get(eid) if isinstance(delivered.get(eid), dict) else {"event_id": eid, **ts}
        if _ticket_matches_row(snap, row) or _ticket_matches_row(ts, row):
            return True
    return False
