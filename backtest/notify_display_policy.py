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
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

HERE = Path(__file__).resolve().parent
CLUSTER_WINDOW_MS = 30 * 60 * 1000
CLUSTER_MARK = "同批相关簇"
WEAK_MARK = "弱形慎试"
REALIZED_MARK = "已兑现放弃"
REALIZED_REASON = "already_realized_skip"
CLUSTER_RISK = "逆风期同批相关簇全组最多只选 1 笔，封顶逆风黄牌 4%（双所账户总净值，减半档）。"
MAJORS = frozenset({"BTC", "ETH"})
LEDGER_ENV = "HS_DISPLAY_REVIEW_LEDGER"
DEFAULT_LEDGER = HERE / "notify_runtime" / "display_review_ledger.json"
REVIEW_STATE_KEY = "display_review"
REVIEW_EVENT_CAP = 300
REVIEW_SIGNAL_CAP = 200
REVIEW_EVENT_TTL_MS = 7 * 24 * 3600 * 1000
BREAK_MATCH_WINDOW_MS = 2 * 3600 * 1000
FIRST_BREAK_PREP_MAX_AGE_ENV = "HS_FIRST_BREAK_PREP_MAX_AGE_SEC"
DEFAULT_FIRST_BREAK_PREP_MAX_AGE_SEC = 45 * 60

_QUALITY_HIGH = frozenset({"优质", "强", "优", "high", "strong"})
_QUALITY_LOW = frozenset({"一般", "弱", "弱形态", "弱结构", "low", "weak"})
_BOUND_STATE: dict | None = None
_LOADED_STATE_PATH: Path | None = None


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


def _sig0(row: dict | None) -> dict:
    row = row or {}
    sigs = row.get("signals") if isinstance(row.get("signals"), list) else []
    return sigs[0] if sigs and isinstance(sigs[0], dict) else {}


def _side_from_mapping(src: dict | None) -> str | None:
    if not isinstance(src, dict):
        return None
    side = str(src.get("side") or "").strip().lower()
    if side in ("long", "short"):
        return side
    sid = str(src.get("signal_id") or "")
    pattern = str(src.get("pattern") or "").lower()
    direction = str(src.get("direction") or "").lower()
    if sid.startswith("ihs-long") or "|ihs-long|" in sid or sid.endswith("|long") or pattern in ("ihs", "ihs_long") or direction == "long":
        return "long"
    if pattern in ("hs", "hs_short") or direction == "short":
        return "short"
    return None


def _side_from_text(text: str) -> str | None:
    blob = str(text or "")
    if not blob:
        return None
    long_hit = ("倒头肩" in blob) or ("做多" in blob)
    short_hit = ("头肩顶" in blob) or ("做空" in blob)
    if long_hit and not short_hit:
        return "long"
    if short_hit and not long_hit:
        return "short"
    if "倒头肩" in blob:
        return "long"
    if "头肩顶" in blob:
        return "short"
    return None


def side_of(row: dict | None) -> str:
    """Resolve long/short from top-level fields, then signals[0], then text fallbacks."""
    row = row or {}
    for src in (row, _sig0(row), row.get("row") if isinstance(row.get("row"), dict) else {}):
        hit = _side_from_mapping(src if isinstance(src, dict) else None)
        if hit:
            return hit
    for blob in (row.get("text"), _sig0(row).get("text"), row.get("note"), row.get("notify_body")):
        hit = _side_from_text(str(blob or ""))
        if hit:
            return hit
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


def bind_stage_state(state: dict | None) -> None:
    global _BOUND_STATE
    _BOUND_STATE = state if isinstance(state, dict) else None


def _trim_review(bucket: dict, *, now_ms: int | None = None) -> dict:
    now = _now_ms(now_ms)
    events = [e for e in (bucket.get("events") or []) if isinstance(e, dict)]
    recent = [r for r in (bucket.get("recent_signals") or []) if isinstance(r, dict)]
    event_cut = now - REVIEW_EVENT_TTL_MS
    sig_cut = now - CLUSTER_WINDOW_MS
    events = [e for e in events if int(e.get("at_ms") or 0) >= event_cut][-REVIEW_EVENT_CAP:]
    recent = [r for r in recent if int(r.get("ts_ms") or 0) >= sig_cut][-REVIEW_SIGNAL_CAP:]
    return {"events": events, "recent_signals": recent}


def _empty_review() -> dict:
    return {"events": [], "recent_signals": []}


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
    return _empty_review()


def save_ledger(data: dict, path: Path | None = None) -> None:
    p = path or ledger_path()
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + ".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    tmp.replace(p)


def _state_review(state: dict | None) -> dict:
    if not isinstance(state, dict):
        return _empty_review()
    bucket = state.get(REVIEW_STATE_KEY)
    if not isinstance(bucket, dict):
        bucket = _empty_review()
        state[REVIEW_STATE_KEY] = bucket
    bucket.setdefault("events", [])
    bucket.setdefault("recent_signals", [])
    return bucket


def _merge_review_buckets(*buckets: dict) -> dict:
    events = []
    recent = []
    seen_e = set()
    seen_s = set()
    for bucket in buckets:
        if not isinstance(bucket, dict):
            continue
        for e in bucket.get("events") or []:
            if not isinstance(e, dict):
                continue
            key = (e.get("kind"), e.get("symbol"), e.get("side"), e.get("at_ms"), e.get("downgrade_reason"), e.get("cluster_line"))
            if key in seen_e:
                continue
            seen_e.add(key)
            events.append(e)
        for r in bucket.get("recent_signals") or []:
            if not isinstance(r, dict):
                continue
            key = (r.get("symbol"), r.get("exchange"), r.get("side"), r.get("ts_ms"), r.get("kind"))
            if key in seen_s:
                continue
            seen_s.add(key)
            recent.append(r)
    return _trim_review({"events": events, "recent_signals": recent})


def _ledger_isolated(path: Path | None) -> bool:
    return path is not None or bool(os.environ.get(LEDGER_ENV))


def load_persisted_review(*, path: Path | None = None, state: dict | None = None) -> dict:
    buckets = [load_ledger(path)]
    if isinstance(state, dict):
        buckets.append(_state_review(state))
    elif not _ledger_isolated(path):
        if isinstance(_BOUND_STATE, dict):
            buckets.append(_state_review(_BOUND_STATE))
        else:
            buckets.append(_state_review(load_stage_tracking_state()))
    return _merge_review_buckets(*buckets)


def persist_review(data: dict, *, path: Path | None = None, state: dict | None = None) -> dict:
    trimmed = _trim_review(data)
    save_ledger(trimmed, path)
    if isinstance(state, dict):
        state[REVIEW_STATE_KEY] = trimmed
        state["display_review_recent_signals"] = list(trimmed.get("recent_signals") or [])
        state["display_review_events"] = list(trimmed.get("events") or [])
        if not _ledger_isolated(path):
            save_stage_tracking_state(state)
        return trimmed
    if _ledger_isolated(path):
        return trimmed
    target = _BOUND_STATE
    if isinstance(target, dict):
        target[REVIEW_STATE_KEY] = trimmed
        target["display_review_recent_signals"] = list(trimmed.get("recent_signals") or [])
        target["display_review_events"] = list(trimmed.get("events") or [])
        save_stage_tracking_state(target)
        return trimmed
    disk = load_stage_tracking_state()
    if not isinstance(disk, dict):
        disk = {}
    disk[REVIEW_STATE_KEY] = trimmed
    disk["display_review_recent_signals"] = list(trimmed.get("recent_signals") or [])
    disk["display_review_events"] = list(trimmed.get("events") or [])
    save_stage_tracking_state(disk)
    return trimmed


def record_review_event(event: dict, *, path: Path | None = None, state: dict | None = None) -> dict:
    data = load_persisted_review(path=path, state=state)
    ev = dict(event or {})
    ev.setdefault("at_ms", _now_ms())
    data["events"].append(ev)
    persist_review(data, path=path, state=state)
    return ev


def remember_batch_signals(
    rows: list[dict],
    *,
    now_ms: int | None = None,
    path: Path | None = None,
    state: dict | None = None,
) -> None:
    now = _now_ms(now_ms)
    data = load_persisted_review(path=path, state=state)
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
    data["recent_signals"] = recent[-REVIEW_SIGNAL_CAP:]
    persist_review(data, path=path, state=state)


def recent_history(*, now_ms: int | None = None, path: Path | None = None, state: dict | None = None) -> list[dict]:
    now = _now_ms(now_ms)
    data = load_persisted_review(path=path, state=state)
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
    state: dict | None = None,
) -> list[dict]:
    """Label weak patterns, mark clusters, then sort by quality before neck proximity."""
    now = _now_ms(now_ms)
    hist = recent_history(now_ms=now, path=path, state=state)
    labeled = []
    for row in rows or []:
        if isinstance(row, dict):
            labeled.append(apply_weak_label(dict(row) if not row.get("signals") else row))
    labeled = apply_cluster_labels(labeled, now_ms=now, history=hist)
    ordered = sort_batch(labeled)
    if record:
        remember_batch_signals(ordered, now_ms=now, path=path, state=state)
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
                }, path=path, state=state)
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


def record_already_realized(cand: dict, *, path: Path | None = None, state: dict | None = None) -> None:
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
    }, path=path, state=state)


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
    global _LOADED_STATE_PATH
    for p in _stage_state_paths():
        try:
            if p.exists():
                data = json.loads(p.read_text(encoding="utf-8"))
                if isinstance(data, dict):
                    _LOADED_STATE_PATH = p
                    return data
        except Exception:
            continue
    return {}


def _committed_state_path() -> Path:
    return (HERE.parent / "state" / "stage_tracking" / "stage_tracking_followup_state.json").resolve()


def _writable_stage_state_path(path: Path | None = None) -> Path | None:
    """Runtime / explicit override only. Never rewrite the committed state/ snapshot."""
    if path is not None:
        p = Path(path)
    elif os.environ.get("HS_STAGE_TRACKING_STATE"):
        p = Path(os.environ["HS_STAGE_TRACKING_STATE"])
    else:
        p = HERE / "notify_runtime" / "stage_tracking_followup_state.json"
    try:
        if p.resolve() == _committed_state_path():
            return None
    except Exception:
        return None
    return p


def save_stage_tracking_state(state: dict, path: Path | None = None) -> None:
    p = _writable_stage_state_path(path)
    if p is None or not isinstance(state, dict):
        return
    # Unit tests must not persist into the process runtime unless they opt in.
    if os.environ.get("PYTEST_CURRENT_TEST") and not os.environ.get("HS_STAGE_TRACKING_STATE") and path is None:
        return
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + ".tmp")
    tmp.write_text(json.dumps(state, ensure_ascii=False, indent=1, default=str) + "\n", encoding="utf-8")
    tmp.replace(p)


def ticket_is_terminal(ticket_state: dict | None, snap: dict | None = None) -> bool:
    for src in (ticket_state, snap):
        if not isinstance(src, dict):
            continue
        if src.get("closed") or src.get("terminal") or src.get("invalidated"):
            return True
        reason = str(src.get("terminal_reason") or src.get("closed_reason") or src.get("status") or "")
        if reason and reason.lower() not in ("", "none"):
            if any(tok in reason.lower() for tok in (
                "missed_reached_fib10", "terminal", "closed", "expired", "invalidat",
                "horizon", "contract_not_tradable",
            )):
                return True
            if src.get("terminal_reason") or src.get("closed_reason"):
                return True
    return False


def _ms_of(v) -> int | None:
    try:
        if v is None or v == "":
            return None
        if isinstance(v, (int, float)) and int(v) > 10_000_000_000:
            return int(v)
        s = str(v).strip()
        if s.isdigit() and int(s) > 10_000_000_000:
            return int(s)
    except (TypeError, ValueError):
        return None
    return None


def _shanghai_ms(v) -> int | None:
    s = str(v or "").strip()
    if not s:
        return None
    for fmt in ("%Y-%m-%d %H:%M", "%Y-%m-%d %H:%M:%S"):
        try:
            d = datetime.strptime(s, fmt).replace(tzinfo=ZoneInfo("Asia/Shanghai"))
            return int(d.timestamp() * 1000)
        except ValueError:
            continue
    try:
        d = datetime.fromisoformat(s)
        if d.tzinfo is None:
            d = d.replace(tzinfo=ZoneInfo("Asia/Shanghai"))
        return int(d.timestamp() * 1000)
    except Exception:
        return None


def _break_stamp_ms(v) -> int | None:
    n = _ms_of(v)
    if n is not None:
        return n
    return _shanghai_ms(v)


def _ticket_break_ms(ticket: dict | None) -> int | None:
    ticket = ticket or {}
    for k in ("tb", "break_ms", "break_i", "valid_break_confirm_ms", "first_entry_close_ms"):
        n = _break_stamp_ms(ticket.get(k))
        if n is not None:
            return n
    row = ticket.get("row") if isinstance(ticket.get("row"), dict) else {}
    for k in ("tb", "break_ms", "break_i"):
        n = _break_stamp_ms(row.get(k))
        if n is not None:
            return n
    for src in (ticket, row, _sig0(ticket)):
        if not isinstance(src, dict):
            continue
        n = _shanghai_ms(src.get("break_bar_shanghai"))
        if n is not None:
            return n
    n = _shanghai_ms(_get(ticket, "break_bar_shanghai"))
    return n


def _h_time_key(src: dict | None) -> str:
    if not isinstance(src, dict):
        return ""
    v = src.get("H_time")
    if v in (None, ""):
        v = _get(src, "H_time")
    return str(v or "").strip()


def _same_pattern_confirmed(ticket: dict, row: dict) -> bool:
    """True only when break stamps or H_time identify the same pattern window.

    Missing timestamps must not fall back to a coin-only match. Terminal tickets
    use this so a closed old shape cannot suppress a later new shape, and a
    rescan of the same closed shape cannot sneak through.
    """
    row_tb = _ticket_break_ms(row)
    t_tb = _ticket_break_ms(ticket)
    if row_tb is not None and t_tb is not None:
        return abs(int(row_tb) - int(t_tb)) <= BREAK_MATCH_WINDOW_MS
    r_h = _h_time_key(row)
    t_h = _h_time_key(ticket)
    return bool(r_h and t_h and r_h == t_h)


def _terminal_same_pattern_blocks(ticket: dict, row: dict) -> bool:
    if not _ticket_matches_row(ticket, row):
        return False
    return _same_pattern_confirmed(ticket, row)


def first_break_prep_max_age_sec(max_age_sec=None) -> int:
    if max_age_sec is not None:
        try:
            n = int(max_age_sec)
            if n > 0:
                return n
        except (TypeError, ValueError):
            pass
    raw = os.environ.get(FIRST_BREAK_PREP_MAX_AGE_ENV)
    if raw not in (None, ""):
        try:
            n = int(str(raw).strip())
            if n > 0:
                return n
        except (TypeError, ValueError):
            pass
    return DEFAULT_FIRST_BREAK_PREP_MAX_AGE_SEC


def prep_break_ms(row: dict | None) -> int | None:
    """Break-bar timestamp for first_break_prep freshness. tb / break_ms / break_bar_shanghai."""
    row = row or {}
    for k in ("tb", "break_ms"):
        n = _break_stamp_ms(_get(row, k))
        if n is not None:
            return n
    n = _shanghai_ms(_get(row, "break_bar_shanghai"))
    if n is not None:
        return n
    nested = _nested(row)
    for src in (nested, _sig0(row)):
        if not isinstance(src, dict):
            continue
        for k in ("tb", "break_ms"):
            n = _break_stamp_ms(src.get(k))
            if n is not None:
                return n
        n = _shanghai_ms(src.get("break_bar_shanghai"))
        if n is not None:
            return n
    return None


def is_first_break_prep_stale(row: dict | None, now_ms=None, max_age_sec=None) -> bool:
    """True when the 15m first-break bar is older than the freshness window.

    Missing break stamps are not treated as stale, so historical fixtures that
    omit tb / break_bar_shanghai keep their original send path.
    """
    if not isinstance(row, dict):
        return False
    break_ms = prep_break_ms(row)
    if break_ms is None:
        return False
    age_ms = _now_ms(now_ms) - int(break_ms)
    return age_ms > first_break_prep_max_age_sec(max_age_sec) * 1000


def _same_pattern_window(ticket: dict, row: dict) -> bool:
    """Prefer same-pattern / nearby break_ms. If either side lacks a break stamp, keep coin match."""
    row_tb = _ticket_break_ms(row)
    t_tb = _ticket_break_ms(ticket)
    if row_tb is None or t_tb is None:
        r_h = str(_get(row, "H_time", "H_ms", "H") or "")
        t_h = str(ticket.get("H_time") or ticket.get("H_ms") or ticket.get("H") or "")
        if r_h and t_h and r_h != t_h:
            return False
        return True
    return abs(int(row_tb) - int(t_tb)) <= BREAK_MATCH_WINDOW_MS


def _ticket_matches_row(ticket: dict, row: dict) -> bool:
    if not isinstance(ticket, dict) or not isinstance(row, dict):
        return False
    r_sym = str(_get(row, "symbol") or "").upper()
    t_sym = str(ticket.get("symbol") or _get(ticket, "symbol") or "").upper()
    if not r_sym or not t_sym:
        return False
    r_ex = str(_get(row, "exchange") or "binance").lower()
    t_ex = str(ticket.get("exchange") or _get(ticket, "exchange") or "binance").lower()
    r_tf = str(_get(row, "timeframe", "tf") or "15m").lower()
    t_tf = str(ticket.get("tf") or ticket.get("timeframe") or _get(ticket, "tf", "timeframe") or "15m").lower()
    if r_tf != t_tf:
        return False
    same_sym = r_sym == t_sym or coin_key(r_sym, r_ex) == coin_key(t_sym, t_ex)
    if not same_sym:
        return False
    if r_ex and t_ex and r_ex != t_ex:
        # Cross-exchange peers of a confirmed coin still count as the same ticket family.
        if coin_key(r_sym, r_ex) != coin_key(t_sym, t_ex):
            return False
    if side_of(row) != side_of(ticket):
        return False
    return _same_pattern_window(ticket, row)


def row_already_valid_break(row: dict, state: dict | None = None) -> bool:
    """True when first_break_prep must not be sent for this row.

    Active confirmed tickets still block the same pattern. Terminal tickets no
    longer get a free pass: the same closed shape is blocked, while a later
    different pattern window (or an unconfirmed coin-only fallback) is not.
    """
    if not isinstance(row, dict):
        return False
    if ticket_already_confirmed(row) and not ticket_is_terminal(row):
        # Direct flags on the prep row itself still count.
        if row.get("first_entry_hinted") or row.get("valid_break_confirmed") or row.get("left_recorded"):
            return True
    st = state if isinstance(state, dict) else load_stage_tracking_state()
    tickets = st.get("tickets") if isinstance(st.get("tickets"), dict) else {}
    delivered = st.get("delivered_tickets") if isinstance(st.get("delivered_tickets"), dict) else {}
    for eid, snap in delivered.items():
        snap_d = snap if isinstance(snap, dict) else {}
        ts = tickets.get(eid) if isinstance(tickets.get(eid), dict) else {}
        merged = dict(ts)
        merged.update(snap_d)
        if ticket_is_terminal(ts, snap_d):
            # Same closed shape must never roll back into first_break_prep.
            if (
                _terminal_same_pattern_blocks(snap_d, row)
                or _terminal_same_pattern_blocks(merged, row)
                or _terminal_same_pattern_blocks(ts, row)
            ):
                return True
            continue
        if not _ticket_matches_row(snap_d, row):
            continue
        if ticket_already_confirmed(ts) or ticket_already_confirmed(snap_d):
            return True
    for eid, ts in tickets.items():
        if not isinstance(ts, dict):
            continue
        snap = delivered.get(eid) if isinstance(delivered.get(eid), dict) else {"event_id": eid, **ts}
        if ticket_is_terminal(ts, snap if isinstance(snap, dict) else None):
            if _terminal_same_pattern_blocks(snap, row) or _terminal_same_pattern_blocks(ts, row):
                return True
            continue
        if not ticket_already_confirmed(ts):
            continue
        if _ticket_matches_row(snap, row) or _ticket_matches_row(ts, row):
            return True
    return False
