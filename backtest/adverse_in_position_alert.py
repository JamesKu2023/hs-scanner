"""已入场不利警报候选（只产出候选，不推送、不否决、不下单）。

规格第 6 节、第 8.7 节。权威：2026-12-01 23:27 CST t365u。

- 只在均量结论为「警惕延续反扑上涨」时考虑。加分或未结束不发。
- 须已按既有协议实际送达（HTTP 200 / accepted 不是送达），且未撤回、未否决、未过期作废。
- 送达后须已出现官方入场回踩碰到的已收盘 1m（送达后第一根触及官方入场的已收盘 1m；不用更有利价，不追空）。
- 完整第一波顶点已确认，且反扑后下降低点已确认。
- 同一票同一结论只一次。已否决/撤回/作废票（含 12-01 欧易 WIF 官方大浪）与历史已发通知不补做。
- 本模块不调用 volume_vetoes_notify 或任何破颈通知否决函数，不向用户推送，不伪造送达。
- 不是新入场、不是补发破颈通知、不是自动平仓、不改官方止损。
"""
from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

import volume_score_annotate as VSA

SH = ZoneInfo("Asia/Shanghai")
WARN = VSA.WARN_CONTINUE_REB
NIGHT_START_HOUR = 0
NIGHT_END_HOUR = 9  # [00:00, 09:00) Beijing

# Historical / vetoed tickets that must never be backfilled by this feature.
# The 2026-12-01 OKX WIF official large-wave ticket was already vetoed.
KNOWN_VETOED_MARKERS = (
    "WIF",
    "WIF-USDT-SWAP",
    "WIFUSDT",
    "官方大浪",
)

# Delivery states that are not "actually delivered and still valid".
BLOCKING_DELIVERY_STATES = {
    "withdrawn", "withdraw", "撤回",
    "vetoed", "veto", "否决",
    "void", "voided", "expired", "作废", "过期作废", "过期",
    "rejected", "cancelled", "canceled",
}
DELIVERED_STATES = {"delivered", "已送达"}


def _finite(x):
    return VSA._finite(x)


def shanghai(ts) -> datetime | None:
    if ts is None:
        return None
    if isinstance(ts, datetime):
        if ts.tzinfo is None:
            return ts.replace(tzinfo=SH)
        return ts.astimezone(SH)
    if isinstance(ts, pd.Timestamp):
        t = ts.to_pydatetime()
        if t.tzinfo is None:
            return t.replace(tzinfo=SH)
        return t.astimezone(SH)
    s = str(ts).strip()
    if not s:
        return None
    # Accept "YYYY-MM-DD HH:MM[:SS]" as Beijing, or ISO with offset / Z.
    try:
        if s.endswith("Z"):
            t = datetime.fromisoformat(s.replace("Z", "+00:00"))
            return t.astimezone(SH)
        t = datetime.fromisoformat(s)
        if t.tzinfo is None:
            return t.replace(tzinfo=SH)
        return t.astimezone(SH)
    except ValueError:
        return None


def is_night(now) -> bool:
    t = shanghai(now)
    if t is None:
        return False
    return NIGHT_START_HOUR <= t.hour < NIGHT_END_HOUR


def ticket_id(row: dict | None) -> str | None:
    if not row:
        return None
    for key in ("ticket_id", "notification_id", "delivery_id", "event_id", "sid"):
        v = row.get(key)
        if v:
            return str(v)
    # Stable fallback from venue + symbol + official structure, not a delivery forge.
    parts = [
        str(row.get("exchange") or ""),
        str(row.get("symbol") or ""),
        str(row.get("L") or ""),
        str(row.get("H") or ""),
        str(row.get("R") or ""),
        str(row.get("break_bar_shanghai") or row.get("break_i") or ""),
    ]
    if not (parts[1] and parts[2] and parts[3] and parts[4]):
        return None
    return "|".join(parts)


def delivery_is_valid(delivery: dict | None) -> tuple[bool, str]:
    """Actual delivery under the existing protocol; not HTTP 200 / accepted alone."""
    if not delivery:
        return False, "no_delivery_record"
    if delivery.get("historical_notice") or delivery.get("backfill") or delivery.get("forbid_backfill"):
        return False, "historical_or_backfill_forbidden"
    state = str(delivery.get("state") or delivery.get("status") or "").strip()
    if state in BLOCKING_DELIVERY_STATES:
        return False, f"blocked_state:{state}"
    if delivery.get("withdrawn") or delivery.get("vetoed") or delivery.get("voided") or delivery.get("expired"):
        return False, "flagged_withdrawn_vetoed_or_voided"
    if delivery.get("http_200_only") or delivery.get("scan_accepted_only"):
        return False, "http_200_is_not_delivered"
    # Must be actually delivered. "accepted" / HTTP 200 is not enough.
    delivered = bool(delivery.get("delivered")) or state in DELIVERED_STATES
    if not delivered:
        return False, "not_actually_delivered"
    # Explicit evidence of protocol delivery (ack / observed send), not a forge.
    if delivery.get("forged_delivery") or delivery.get("forged"):
        return False, "forged_delivery_rejected"
    return True, "ok"


def looks_like_known_vetoed(row: dict | None, delivery: dict | None) -> bool:
    blob = " ".join(
        str(x or "") for x in (
            (row or {}).get("symbol"),
            (row or {}).get("wave_label"),
            (row or {}).get("same_hr_ls_preferred_wave_label"),
            (row or {}).get("note"),
            (delivery or {}).get("symbol"),
            (delivery or {}).get("ticket_id"),
            (delivery or {}).get("reason"),
            (delivery or {}).get("state"),
        )
    )
    if (delivery or {}).get("vetoed") or str((delivery or {}).get("state") or "") in BLOCKING_DELIVERY_STATES:
        return True
    # Special case named in the spec: 12-01 OKX WIF official large-wave, if marked vetoed.
    # Do not auto-alert any WIF; only skip when vetoed/withdrawn/voided or explicitly flagged.
    if (delivery or {}).get("okx_wif_official_large_wave_vetoed"):
        return True
    return False


def official_entry_retest_touched(
    df1: pd.DataFrame | None,
    delivery_ts,
    official_entry,
    last_closed=None,
) -> dict:
    """First closed 1m after delivery whose range touches the official entry.

    Same口径 as the paper official path described in the spec: the first closed
    1m after delivery that touches the official entry; not a more-favorable price;
    no chasing. Touch = the closed bar's [low, high] includes official_entry.
    """
    out = {
        "touched": False,
        "bar_i": None,
        "bar_time": None,
        "reason": "no_data",
    }
    entry = _finite(official_entry)
    t0 = shanghai(delivery_ts)
    if entry is None:
        out["reason"] = "no_official_entry"
        return out
    if t0 is None:
        out["reason"] = "no_delivery_ts"
        return out
    if df1 is None or len(df1) == 0:
        out["reason"] = "no_1m_bars"
        return out
    n = len(df1)
    last = n - 1 if last_closed is None else min(int(last_closed), n - 1)
    if "dt" in df1.columns:
        dts = pd.to_datetime(df1["dt"], utc=True, errors="coerce")
    elif "open_time" in df1.columns:
        dts = pd.to_datetime(df1["open_time"], unit="ms", utc=True, errors="coerce")
    else:
        out["reason"] = "no_1m_timestamps"
        return out
    low = df1["low"].to_numpy(dtype=float)
    high = df1["high"].to_numpy(dtype=float)
    # Prefer a close_time column; else a 1m bar is closed at open+1m.
    if "close_time" in df1.columns:
        closes_at = pd.to_datetime(df1["close_time"], utc=True, unit="ms", errors="coerce")
        if getattr(closes_at.dt, "tz", None) is None and not np.issubdtype(getattr(closes_at, "dtype", None), np.datetime64):
            closes_at = pd.to_datetime(df1["close_time"], utc=True, errors="coerce")
    else:
        closes_at = dts + pd.Timedelta(minutes=1)

    t0_utc = t0.astimezone(ZoneInfo("UTC"))
    for i in range(0, last + 1):
        end = closes_at.iloc[i]
        if pd.isna(end):
            continue
        end = pd.Timestamp(end)
        if end.tzinfo is None:
            end = end.tz_localize("UTC")
        else:
            end = end.tz_convert("UTC")
        # Only closed bars whose close time is at or after delivery.
        if end.to_pydatetime() < t0_utc:
            continue
        lo, hi = _finite(low[i]), _finite(high[i])
        if lo is None or hi is None:
            continue
        if lo <= entry <= hi:
            ts = dts.iloc[i]
            out.update(
                touched=True,
                bar_i=int(i),
                bar_time=str(shanghai(ts) or ts),
                reason="touched_official_entry",
            )
            return out
    out["reason"] = "no_retest_touch"
    return out


def _averages_from_adv(adv: dict | None) -> dict:
    adv = adv or {}
    return {
        "bar_v_reb_dn": adv.get("vreb_dn_mean"),
        "bar_v_reb": adv.get("vreb_mean"),
        "bar_v_rd": adv.get("vrd_mean"),
    }


def format_alert_text(row: dict, averages: dict, *, night: bool, stop=None) -> str:
    exch = row.get("exchange_cn") or {"okx": "欧易", "binance": "币安"}.get(row.get("exchange") or "", "")
    sym = row.get("symbol") or ""
    tf = row.get("tf_label") or row.get("timeframe") or "15m"
    dn = VSA.fmt_wan_per_bar(averages.get("bar_v_reb_dn"))
    reb = VSA.fmt_wan_per_bar(averages.get("bar_v_reb"))
    rd = VSA.fmt_wan_per_bar(averages.get("bar_v_rd"))
    name = f"{exch + ' ' if exch else ''}{sym}  {tf}".strip()
    stop_s = ""
    st = _finite(stop if stop is not None else row.get("stop"))
    if st is not None:
        stop_s = f"  官方止损 {st}"
    if night:
        # Night: still fire immediately, mark as night signal, even shorter.
        return f"夜间信号  {name}  警惕延续反扑上涨  ↓{dn} / ↑{reb} / 右↓{rd}{stop_s}"
    return (
        f"{name}  已入场风险提醒：反扑后↓{dn}  反扑↑{reb}  右肩↓{rd}"
        f"  结论：警惕延续反扑上涨{stop_s}"
    )


def already_emitted(ledger, tid: str, conclusion: str) -> bool:
    if not ledger or not tid:
        return False
    if isinstance(ledger, dict):
        keys = ledger.get("emitted") or ledger.get("keys") or []
        return f"{tid}|{conclusion}" in keys or (tid, conclusion) in keys
    path = Path(ledger)
    if not path.exists():
        return False
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return False
    keys = data.get("emitted") or []
    return f"{tid}|{conclusion}" in keys


def record_emitted(ledger, tid: str, conclusion: str, payload: dict | None = None) -> None:
    """Persist dedup only when an explicit isolated ledger path/dict is provided.

    Never writes to production notify_runtime unless the caller passed that path
    (this candidate does not).
    """
    if ledger is None or not tid:
        return
    key = f"{tid}|{conclusion}"
    if isinstance(ledger, dict):
        ledger.setdefault("emitted", [])
        if key not in ledger["emitted"]:
            ledger["emitted"].append(key)
        return
    path = Path(ledger)
    if not is_isolated_ledger_path(path):
        raise RuntimeError(f"refuse to write adverse-alert dedup into official delivery ledger: {path}")
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    data = {"emitted": []}
    if path.exists():
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            data.setdefault("emitted", [])
        except (OSError, json.JSONDecodeError):
            data = {"emitted": []}
    if key not in data["emitted"]:
        data["emitted"].append(key)
    if payload:
        data.setdefault("candidates", []).append(payload)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    try:
        path.chmod(0o600)
    except OSError:
        pass


def evaluate_adverse_alert(
    *,
    row: dict,
    adv: dict | None,
    delivery: dict | None,
    df1: pd.DataFrame | None = None,
    now=None,
    ledger=None,
    historical_backfill: bool = False,
) -> dict | None:
    """Return a short alert candidate dict, or None. Never pushes, never vetoes.

    The caller (scan/observe) may attach this to a row. This function does not
    import or call volume_vetoes_notify, and does not send to the user.
    """
    if historical_backfill:
        return None
    if looks_like_known_vetoed(row, delivery):
        ok, _reason = delivery_is_valid(delivery)
        if not ok:
            return None
        # Even a "valid" delivery must not backfill a flagged vetoed ticket.
        if (delivery or {}).get("vetoed") or (delivery or {}).get("okx_wif_official_large_wave_vetoed"):
            return None

    ok, reason = delivery_is_valid(delivery)
    if not ok:
        return None

    comps = (adv or {}).get("comparisons") or (VSA.five_comparisons(adv) if adv else None)
    if not comps:
        return None
    if comps.get("unfinished") or comps.get("down_bonus"):
        return None
    if not comps.get("alert_caution"):
        return None
    if comps.get("row5", {}).get("verdict") != WARN:
        return None

    # Retest touch after delivery, official 1m path.
    delivery_ts = (delivery or {}).get("delivered_at") or (delivery or {}).get("delivered_ts")
    touch = official_entry_retest_touched(
        df1, delivery_ts, row.get("official_entry") or (delivery or {}).get("official_entry"),
    )
    if not touch.get("touched"):
        return None

    # Both segments must be confirmed (already implied by a completed 警惕 verdict,
    # but keep an explicit guard so an unfinished segment cannot yield a completed alert).
    if (adv or {}).get("reb_status") != "confirmed" or (adv or {}).get("reb_dn_status") != "confirmed":
        return None

    tid = ticket_id(row) or ticket_id(delivery or {})
    if not tid:
        return None
    if already_emitted(ledger, tid, WARN):
        return None

    night = is_night(now)
    averages = _averages_from_adv(adv)
    text = format_alert_text(row, averages, night=night, stop=row.get("stop"))
    cand = {
        "kind": "adverse_in_position_alert",
        "ticket_id": tid,
        "conclusion": WARN,
        "text": text,
        "night_signal": night,
        "averages": averages,
        "official_stop": row.get("stop"),
        "symbol": row.get("symbol"),
        "timeframe": row.get("tf_label") or row.get("timeframe") or "15m",
        "retest_touch": touch,
        "push": False,  # candidate only; do not push
        "auto_close": False,
        "stop_change": False,
        "new_entry": False,
        "not_a_break_neck_reissue": True,
        "unverified": True,
    }
    record_emitted(ledger, tid, WARN, payload=cand)
    return cand



# ---------------------------------------------------------------------------
# Isolated ledger + cycle hook (gap 3). Candidate only; no push, no official write.
# ---------------------------------------------------------------------------

# Official break-neck delivery db (read-only for "was this ticket actually delivered?").
# After a later cutover this is still /workspace/trading/backtest/notify_runtime.
# The hook must never Store() or otherwise write this path.
PROD_OFFICIAL_DELIVERY_ROOT = Path("/workspace/trading/backtest/notify_runtime")
ADVERSE_ALERT_LEDGER_ENV = "HS_ADVERSE_ALERT_LEDGER"
# Default isolated ledger lives beside backtest, never inside notify_runtime.
DEFAULT_ADVERSE_ALERT_LEDGER = Path("/workspace/trading/notify_runtime_adverse_alert")


def _resolve(path) -> Path | None:
    if path is None:
        return None
    try:
        return Path(path).expanduser().resolve()
    except OSError:
        return Path(path)


def official_delivery_roots(*extras) -> set[Path]:
    roots: set[Path] = set()
    for raw in (PROD_OFFICIAL_DELIVERY_ROOT, *extras):
        p = _resolve(raw)
        if p is not None:
            roots.add(p)
            if p.name == "delivery.sqlite":
                roots.add(p.parent)
    try:
        import notify_delivery as notify
        roots.add(_resolve(notify.HERE / "notify_runtime") or Path("."))
        roots.add(_resolve(notify.DEFAULT_ROOT) or Path("."))
    except Exception:
        pass
    try:
        import scan_runner
        roots.add(_resolve(scan_runner.DELIVERY_ROOT) or Path("."))
    except Exception:
        pass
    return {p for p in roots if p is not None}


def is_isolated_ledger_path(path, official_root=None) -> bool:
    """False if path is (or is inside) an official break-neck delivery ledger."""
    p = _resolve(path)
    if p is None:
        return False
    for root in official_delivery_roots(official_root):
        if p == root or p == (root / "delivery.sqlite"):
            return False
        try:
            p.relative_to(root)
            return False
        except ValueError:
            pass
    return True


def isolated_ledger_root(explicit=None, official_root=None) -> Path | None:
    """Resolve the isolated adverse-alert ledger. Refuse the official delivery db.

    Preference: explicit argument, then $HS_ADVERSE_ALERT_LEDGER, then
    /workspace/trading/notify_runtime_adverse_alert. Returns None if the
    resolved path would be the official break-neck notify_runtime.
    Does not create the directory.
    """
    import os
    raw = explicit
    if raw is None:
        raw = os.environ.get(ADVERSE_ALERT_LEDGER_ENV) or DEFAULT_ADVERSE_ALERT_LEDGER
    path = _resolve(raw)
    if path is None or not is_isolated_ledger_path(path, official_root=official_root):
        return None
    return path


def emitted_ledger_file(isolated_root) -> Path:
    return Path(isolated_root) / "adverse_emitted.json"


def open_official_delivery_readonly(root):
    """Open official delivery.sqlite read-only. Never mkdir, never Store(), never write."""
    import sqlite3
    root = Path(root)
    db = root / "delivery.sqlite" if root.is_dir() or root.suffix != ".sqlite" else root
    if not db.is_file():
        return None
    uri = f"file:{db.resolve()}?mode=ro"
    conn = sqlite3.connect(uri, uri=True, timeout=10)
    conn.execute("PRAGMA query_only=ON")
    return conn


def load_official_events(official_root) -> list[dict]:
    """Read official events and batches without writing. Empty if the db is absent."""
    import json
    import sqlite3
    conn = open_official_delivery_readonly(official_root)
    if conn is None:
        return []
    out = []
    try:
        batches = {}
        try:
            for raw in conn.execute("SELECT body FROM batches"):
                b = json.loads(raw[0])
                batches[b.get("id")] = b
        except sqlite3.Error:
            batches = {}
        try:
            rows = conn.execute("SELECT body FROM events").fetchall()
        except sqlite3.Error:
            return []
        for raw in rows:
            ev = json.loads(raw[0])
            bid = ev.get("batch_id")
            ev["_batch"] = batches.get(bid) if bid else None
            out.append(ev)
    finally:
        conn.close()
    return out


def delivery_from_official_event(event: dict) -> dict:
    """Map an official ledger event to the delivery dict evaluate_adverse_alert expects.

    delivered_at is the attested receipt observed_at only. No timestamp is invented.
    """
    batch = event.get("_batch") or {}
    receipt = event.get("receipt") or batch.get("receipt") or {}
    state = str(event.get("state") or batch.get("state") or "").strip()
    row = event.get("row") or {}
    observed = receipt.get("observed_at") or receipt.get("observedAt")
    delivered = state in DELIVERED_STATES
    return {
        "state": state,
        "delivered": delivered,
        "delivered_at": observed,
        "receipt": receipt or None,
        "official_entry": row.get("official_entry"),
        "event_id": event.get("id"),
        "signal_id": event.get("signal_id") or row.get("signal_id"),
        "symbol": row.get("symbol") or event.get("symbol"),
        "ticket_id": row.get("ticket_id") or event.get("signal_id") or event.get("id"),
        "http_200_only": (state in {"accepted"} and not delivered),
        "scan_accepted_only": (state in {"accepted"} and not delivered),
        "withdrawn": state in {"withdrawn", "撤回"} or bool(event.get("withdrawn")),
        "vetoed": state in {"vetoed", "否决", "rejected"} or bool(event.get("vetoed")),
        "voided": state in {"void", "voided", "expired", "作废", "过期作废"} or bool(event.get("voided")),
        "historical_notice": bool(event.get("historical_notice") or row.get("historical_notice") or batch.get("historical_notice")),
        "backfill": bool(event.get("backfill") or batch.get("backfill")),
        "forbid_backfill": bool(event.get("forbid_backfill") or batch.get("forbid_backfill")),
        "okx_wif_official_large_wave_vetoed": bool(
            event.get("okx_wif_official_large_wave_vetoed") or row.get("okx_wif_official_large_wave_vetoed")
        ),
    }


def _norm(v) -> str:
    return str(v or "").strip()


def event_matches_row(event: dict, row: dict) -> bool:
    if not event or not row:
        return False
    erow = event.get("row") or {}
    try:
        import notify_delivery as notify
        if row.get("symbol") and event.get("id") == notify.eid(row):
            return True
        if row.get("signal_id") and _norm(row.get("signal_id")) == _norm(event.get("signal_id") or erow.get("signal_id")):
            return True
    except Exception:
        pass
    if _norm(row.get("event_id")) and _norm(row.get("event_id")) == _norm(event.get("id")):
        return True
    # Structure match (eid includes status and can change after delivery).
    keys = ("exchange", "symbol", "H_time", "L_time", "R_time")
    if _norm(row.get("symbol")) and all(_norm(row.get(k)) for k in ("symbol", "H_time")):
        if all(_norm(row.get(k)) == _norm(erow.get(k)) for k in keys if _norm(row.get(k)) and _norm(erow.get(k))):
            if _norm(row.get("symbol")) == _norm(erow.get("symbol")) and _norm(row.get("H_time")) == _norm(erow.get("H_time")):
                return True
    # Index-level structure when times are absent.
    if row.get("symbol") and erow.get("symbol") == row.get("symbol"):
        for k in ("L", "H", "R", "break_i"):
            if row.get(k) is None or erow.get(k) is None:
                continue
            if str(row.get(k)) != str(erow.get(k)):
                return False
        if row.get("H") is not None and str(row.get("H")) == str(erow.get("H")):
            return True
    return False


def default_fetch_1m(symbol: str, start_utc=None) -> pd.DataFrame:
    """Closed 1m bars via existing public fetchers. No secrets, no new venue API."""
    start_ms = None
    if start_utc is not None:
        t = pd.Timestamp(start_utc)
        if t.tzinfo is None:
            t = t.tz_localize("UTC")
        start_ms = int(t.timestamp() * 1000)
    try:
        import paper_journal as PJ
        exch = PJ.exchange_of(symbol)
    except Exception:
        exch = "okx" if "SWAP" in str(symbol).upper() else "binance"
    try:
        if exch == "okx":
            import okx_market
            return okx_market.fetch_okx_klines(symbol, "1m", 1500, start_ms=start_ms)
        import scan_15m as SC
        df = SC.fetch_klines(symbol, "1m", 1500)
        if df is None or not len(df):
            return pd.DataFrame()
        if start_ms is not None and "open_time" in df.columns:
            df = df[df["open_time"] >= start_ms].copy()
        return df.reset_index(drop=True)
    except Exception:
        return pd.DataFrame()


def default_fetch_15m(symbol: str, start_utc=None) -> pd.DataFrame:
    try:
        import paper_journal as PJ
        return PJ.default_fetch_klines(symbol, start_utc)
    except Exception:
        return pd.DataFrame()


def _row_for_event(event: dict, rows: list[dict]) -> dict | None:
    for row in rows or []:
        if event_matches_row(event, row):
            return row
    # Fall back to the structure stored at delivery time.
    erow = event.get("row") or {}
    if erow.get("symbol") and (erow.get("L") is not None or erow.get("H") is not None):
        return dict(erow)
    return None


def _adv_for_row(row: dict, fetch_15m_fn=None):
    adv = row.get("volume_score_adv")
    if isinstance(adv, dict) and (adv.get("comparisons") or adv.get("vreb") is not None or adv.get("reb_status")):
        if not adv.get("comparisons"):
            adv = dict(adv)
            adv["comparisons"] = VSA.five_comparisons(adv)
        return adv
    if fetch_15m_fn is None:
        return None
    try:
        start = None
        if row.get("L_time") or row.get("official_entry_time"):
            start = pd.Timestamp(str(row.get("L_time") or row.get("official_entry_time")))
            if start.tzinfo is None:
                start = start.tz_localize("Asia/Shanghai")
            start = start.tz_convert("UTC")
        df = fetch_15m_fn(row.get("symbol"), start)
        if df is None or not len(df):
            return None
        sets = VSA.volumes_for_row(df, row)
        if not sets:
            return None
        pref = next((s for s in sets if s.get("preferred_ref")), sets[0])
        return pref
    except Exception:
        return None


def handoff_alert_candidate(cand: dict, isolated_root, log=None) -> dict | None:
    """Hand a candidate to the existing review -> send-intent -> ack protocol.

    Uses notify.Store.enqueue_candidate on the isolated ledger only.
    Does not POST, does not SendToUser, does not ack, does not forge delivered_at.
    """
    import notify_delivery as notify
    root = isolated_ledger_root(isolated_root)
    if root is None:
        if log:
            log("adverse alert handoff refused: isolated ledger would be the official delivery db")
        return None
    root.mkdir(mode=0o700, parents=True, exist_ok=True)
    if root.stat().st_mode & 0o777 != 0o700:
        try:
            root.chmod(0o700)
        except OSError:
            pass
    store = notify.Store(root)
    # Distinct identity so this is not a re-issue of the break-neck notice.
    signal = {
        "kind": "adverse_in_position_alert",
        "status": "已入场风险提醒",
        "symbol": cand.get("symbol"),
        "exchange": cand.get("exchange") or "okx",
        "timeframe": cand.get("timeframe") or "15m",
        "H_time": cand.get("ticket_id"),
        "signal_id": f"adverse|{cand.get('ticket_id')}|{cand.get('conclusion')}",
        "ticket_id": cand.get("ticket_id"),
        "conclusion": cand.get("conclusion"),
        "text": cand.get("text"),
        "night_signal": cand.get("night_signal"),
        "official_stop": cand.get("official_stop"),
        "averages": cand.get("averages"),
        "push": False,
        "new_entry": False,
        "auto_close": False,
        "stop_change": False,
        "not_a_break_neck_reissue": True,
        "unverified": True,
    }
    payload = {
        "kind": "adverse_in_position_alert",
        "signals": [signal],
        "text": cand.get("text"),
        "delivery_ack_required": True,
        "delivery_status": "candidate_review_not_delivery",
        "parent_bot": notify.PARENT_BOT,
        "receipt_protocol": "local_operator_v2; review -> send-intent -> actual SendToUser -> ack",
        "push": False,
        "send_performed": False,
        "transport": "none",
        "unverified": True,
    }
    batch = store.enqueue_candidate(payload)
    if batch is None:
        return None
    cand = dict(cand)
    cand["notification_id"] = batch["id"]
    cand["delivery_event_ids"] = batch["event_ids"]
    cand["delivery_status"] = "candidate_review_not_delivery"
    cand["receipt_protocol"] = payload["receipt_protocol"]
    cand["handoff"] = "enqueue_candidate"
    cand["isolated_ledger"] = str(root)
    cand["push"] = False
    return cand


def run_cycle_hook(
    *,
    rows: list[dict] | None,
    official_delivery_root,
    isolated_ledger_root_path,
    now=None,
    dry_run: bool = False,
    fetch_1m_fn=None,
    fetch_15m_fn=None,
    log=None,
) -> list[dict]:
    """Evaluate already-delivered tickets on a live scan/observe cycle.

    official_delivery_root is opened read-only (never Store()).
    Dedup and send-intent handoff use isolated_ledger_root_path only.
    dry_run still evaluates and records isolated candidates (that is not a push)
    but still refuses the official delivery db.
    """
    produced: list[dict] = []
    official = _resolve(official_delivery_root)
    isolated = isolated_ledger_root(isolated_ledger_root_path, official_root=official)
    if isolated is None:
        if log:
            log("adverse alert hook skipped: isolated ledger path refused (would write official delivery db)")
        return produced
    if official is not None and _resolve(isolated) == official:
        if log:
            log("adverse alert hook skipped: isolated ledger equals official delivery root")
        return produced

    events = load_official_events(official) if official is not None else []
    delivered = [e for e in events if str(e.get("state") or "") in DELIVERED_STATES]
    ledger_file = emitted_ledger_file(isolated)
    get1 = fetch_1m_fn or default_fetch_1m
    get15 = fetch_15m_fn  # optional; current scan rows usually already carry volume_score_adv

    for ev in delivered:
        delivery = delivery_from_official_event(ev)
        row = _row_for_event(ev, rows or [])
        if not row:
            continue
        adv = _adv_for_row(row, fetch_15m_fn=get15)
        if not adv:
            continue
        comps = adv.get("comparisons") or {}
        # Skip 1m fetch when the volume verdict cannot produce an alert.
        if comps.get("unfinished") or comps.get("down_bonus") or not comps.get("alert_caution"):
            # Still run evaluate so negative cases stay consistent (no fetch needed
            # when unfinished/bonus already blocks). 1m is required only for caution.
            if not comps.get("alert_caution") or comps.get("unfinished") or comps.get("down_bonus"):
                a = evaluate_adverse_alert(
                    row=row, adv=adv, delivery=delivery, df1=None, now=now,
                    ledger=ledger_file, historical_backfill=bool(delivery.get("backfill") or delivery.get("historical_notice")),
                )
                if a is not None:
                    # Should not happen; keep the guard.
                    pass
                continue
        start_utc = None
        if delivery.get("delivered_at"):
            t0 = shanghai(delivery["delivered_at"])
            if t0 is not None:
                start_utc = t0.astimezone(__import__("zoneinfo").ZoneInfo("UTC"))
        try:
            df1 = get1(row.get("symbol"), start_utc)
        except Exception:
            df1 = pd.DataFrame()
        a = evaluate_adverse_alert(
            row=row, adv=adv, delivery=delivery, df1=df1, now=now,
            ledger=ledger_file,
            historical_backfill=bool(delivery.get("backfill") or delivery.get("historical_notice")),
        )
        if a is None:
            continue
        handed = handoff_alert_candidate(a, isolated, log=log)
        if handed is None:
            continue
        produced.append(handed)
        if log:
            log(
                f"adverse alert candidate recorded (not delivered) "
                f"notification_id={handed.get('notification_id')} "
                f"ticket={handed.get('ticket_id')} isolated_ledger={isolated}"
            )
    return produced


# Explicitly do not provide a notify-veto hook.
def must_not_veto_break_neck(*_a, **_k) -> bool:
    """Always False. This alert is not a break-neck notify veto."""
    return False
