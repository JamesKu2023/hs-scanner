"""PR-1 (J5 + N1): Telegram delivery receipt side ledger + cached coin-age shadow tag.

Audit / display only. Never filters, never changes any gate, stop, target or sizing.

- Appends one JSON line per delivered signal to state/review_ledger.jsonl.
- Switch HS_REVIEW_LEDGER_ENABLE (default "1"; "0" disables all writes).
- Every failure is swallowed with a warning log; the notification path is never interrupted.
- Coin age (N1) is read ONLY from already-persisted caches on disk
  (core_pool.json onboard_date_utc/age_days, okx_pool.json age_days,
  position_calc/spec_cache/binance_exchange_info.json onboardDate). No HTTP.
  Missing cache -> coin_age_days=None, shadow_newcoin_90d=False.
"""
from __future__ import annotations

import json
import logging
import os
from datetime import datetime, timedelta, timezone
from pathlib import Path

_LOG = logging.getLogger("review_ledger")
HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
LEDGER_REL = "state/review_ledger.jsonl"
UTC = timezone.utc
BJ = timezone(timedelta(hours=8))
NEWCOIN_DAYS = 90.0

AUDIT_FIELDS = (
    "signal_id", "stage_signal_id", "symbol", "exchange", "tf", "side", "kind",
    "tg_sent", "grok_sent", "signal_room_eligible", "signal_room_block_reasons",
    "tg_message_id", "tg_message_ids", "delivered_bj", "delivered_utc", "notify_sent_ts",
    "listing_ts_utc", "listing_source", "coin_age_days", "shadow_newcoin_90d",
    "rs_price", "ls_price", "atr14", "atr_pct_14", "sl_buffer_atr", "entry_mode",
    "notification_id",
)

_POOL_CACHE: dict = {}


class _EnvView(dict):
    """Caller env (e.g. Telegram credentials dict) with process env as fallback for HS_* switches."""

    def __init__(self, env):
        super().__init__(os.environ)
        if env is not None:
            self.update({k: v for k, v in env.items() if k in ("HS_REVIEW_LEDGER_ENABLE", "HS_REVIEW_LEDGER_PATH")})


def _envsrc(env):
    return _EnvView(env)


def ledger_enabled(env=None) -> bool:
    flag = str(_envsrc(env).get("HS_REVIEW_LEDGER_ENABLE", "1")).strip().lower()
    return flag not in {"0", "false", "no", "off"}


def ledger_path(env=None):
    src = _envsrc(env)
    override = str(src.get("HS_REVIEW_LEDGER_PATH", "") or "").strip()
    if override:
        return Path(override)
    # Unit tests must never touch the production state/ directory.
    if os.environ.get("PYTEST_CURRENT_TEST"):
        return None
    return ROOT / LEDGER_REL


def _warn(log, msg: str) -> None:
    try:
        if log:
            log(msg)
        else:
            _LOG.warning(msg)
    except Exception:  # noqa: BLE001
        pass


def append_records(records, *, path=None, log=None) -> bool:
    """Append JSON lines with one O_APPEND write (atomic for small lines). Never raises."""
    try:
        if not records or path is None:
            return False
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        blob = "".join(json.dumps(r, ensure_ascii=False, default=str) + "\n" for r in records).encode("utf-8")
        fd = os.open(str(path), os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o644)
        try:
            os.write(fd, blob)
        finally:
            os.close(fd)
        return True
    except Exception as e:  # noqa: BLE001
        _warn(log, f"[review-ledger] append skipped err={type(e).__name__}")
        return False


def _read_json_cached(path: Path):
    try:
        st = path.stat()
    except OSError:
        return None
    key = str(path)
    hit = _POOL_CACHE.get(key)
    if hit and hit[0] == st.st_mtime:
        return hit[1]
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except Exception:  # noqa: BLE001
        return None
    _POOL_CACHE[key] = (st.st_mtime, data)
    return data


def _parse_iso(v):
    if not v:
        return None
    try:
        s = str(v).strip().replace("Z", "+00:00")
        dt = datetime.fromisoformat(s)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=UTC)
        return dt.astimezone(UTC)
    except Exception:  # noqa: BLE001
        return None


def _fnum(v):
    if v is None or isinstance(v, bool):
        return None
    try:
        x = float(v)
    except (TypeError, ValueError):
        return None
    if x != x or x in (float("inf"), float("-inf")):
        return None
    return x


def _norm_exchange(v, symbol: str = "") -> str:
    s = str(v or "").strip().lower()
    if s in {"okx", "okex", "欧易"}:
        return "okx"
    if s in {"binance", "bn", "币安"}:
        return "binance"
    if "SWAP" in str(symbol or "").upper():
        return "okx"
    return "binance" if symbol else ""


def _iso(dt):
    return dt.astimezone(UTC).strftime("%Y-%m-%dT%H:%M:%SZ") if dt else None


def coin_age_from_cache(symbol, exchange=None, *, now=None, root=None) -> dict:
    """listing_ts_utc / listing_source / coin_age_days / shadow_newcoin_90d from disk caches only."""
    missing = {"listing_ts_utc": None, "listing_source": None, "coin_age_days": None, "shadow_newcoin_90d": False}
    try:
        sym = str(symbol or "").strip()
        if not sym:
            return dict(missing)
        base_root = Path(root) if root is not None else ROOT
        now = now or datetime.now(UTC)
        exch = _norm_exchange(exchange, sym)
        listing = None
        source = None
        if exch == "okx":
            pool = _read_json_cached(base_root / "okx_pool.json")
            if isinstance(pool, dict):
                asof = _parse_iso(pool.get("asof_utc"))
                for row in pool.get("symbols") or []:
                    if isinstance(row, dict) and str(row.get("symbol") or row.get("instId") or "") == sym:
                        age = _fnum(row.get("age_days"))
                        if age is not None and asof is not None:
                            listing = asof - timedelta(days=age)
                            source = "okx_pool.json:listTime(age_days@asof)"
                        break
        else:
            spec = _read_json_cached(base_root / "position_calc" / "spec_cache" / "binance_exchange_info.json")
            if isinstance(spec, dict):
                for row in spec.get("symbols") or []:
                    if isinstance(row, dict) and str(row.get("symbol") or "") == sym:
                        ms = _fnum(row.get("onboardDate"))
                        if ms and ms > 0:
                            listing = datetime.fromtimestamp(ms / 1000.0, tz=UTC)
                            source = "binance_exchange_info.json:onboardDate"
                        break
            if listing is None:
                pool = _read_json_cached(base_root / "core_pool.json")
                if isinstance(pool, dict):
                    asof = _parse_iso(pool.get("asof_utc"))
                    for row in pool.get("symbols") or []:
                        if isinstance(row, dict) and str(row.get("symbol") or "") == sym:
                            d = str(row.get("onboard_date_utc") or "").strip()
                            if d:
                                listing = _parse_iso(d + "T00:00:00Z")
                                source = "core_pool.json:onboard_date_utc"
                            elif _fnum(row.get("age_days")) is not None and asof is not None:
                                listing = asof - timedelta(days=float(row["age_days"]))
                                source = "core_pool.json:age_days"
                            break
        if listing is None:
            return dict(missing)
        age_days = (now - listing).total_seconds() / 86400.0
        return {
            "listing_ts_utc": _iso(listing),
            "listing_source": source,
            "coin_age_days": round(age_days, 2),
            "shadow_newcoin_90d": bool(age_days < NEWCOIN_DAYS),
        }
    except Exception:  # noqa: BLE001
        return dict(missing)


def _rows_of(payload: dict) -> list:
    rows = [s for s in (payload.get("signals") or []) if isinstance(s, dict)]
    return rows or [payload]


def _merged(payload: dict, sig: dict) -> dict:
    row: dict = {}
    if sig is not payload:
        row.update({k: v for k, v in payload.items() if k != "signals" and not isinstance(v, (list, dict))})
    row.update(sig)
    for nest_src in (sig, payload):
        nested = nest_src.get("row") if isinstance(nest_src, dict) else None
        if isinstance(nested, dict):
            for k, v in nested.items():
                row.setdefault(k, v)
    return row


def _first(row: dict, *keys):
    for k in keys:
        v = row.get(k)
        if v is not None and v != "":
            return v
    return None


def _price_of(v):
    if isinstance(v, dict):
        v = v.get("price")
    return _fnum(v)


def _shoulder(row: dict, which: str, side: str):
    hi_first = side != "long"
    if which == "rs":
        cands = ("rs_price", "rs_px", "rs_high" if hi_first else "rs_low", "rs", "RS",
                 "rs_low" if hi_first else "rs_high")
    else:
        cands = ("ls_price", "ls_px", "ls_high" if hi_first else "ls_low", "ls", "LS",
                 "ls_low" if hi_first else "ls_high")
    for k in cands:
        p = _price_of(row.get(k))
        if p is not None:
            return p
    return None


def build_records(payload, tg_result, *, now=None, root=None, route=None) -> list:
    payload = payload if isinstance(payload, dict) else {}
    tg_result = tg_result if isinstance(tg_result, dict) else {}
    now = now or datetime.now(UTC)
    ids = tg_result.get("message_ids")
    ids = [i for i in ids if i is not None] if isinstance(ids, list) else []
    first_id = tg_result.get("message_id")
    if first_id is None and ids:
        first_id = ids[0]
    d_dt = _parse_iso(tg_result.get("delivered_utc")) or now
    out = []
    for sig in _rows_of(payload):
        row = _merged(payload, sig)
        symbol = _first(row, "symbol", "instId")
        exchange = _norm_exchange(_first(row, "exchange", "market"), str(symbol or ""))
        side = str(_first(row, "side") or "").lower()
        if side not in {"long", "short"}:
            side = "long" if str(row.get("pattern") or "").lower() == "ihs" else (side or None)
        rs = _shoulder(row, "rs", side or "short")
        ls = _shoulder(row, "ls", side or "short")
        atr = _fnum(_first(row, "atr14", "atr", "atr_14"))
        stop = _fnum(_first(row, "stop", "official_stop"))
        ref = _fnum(_first(row, "official_entry", "entry", "neck", "break_level"))
        raw_stage_sid = _first(sig, "signal_id")
        shared_sid = _first(row, "canonical_signal_id", "source_signal_id") or (
            route.get("signal_id") if isinstance(route, dict) and route.get("signal_id") else None
        ) or _first(row, "signal_id", "pattern_id", "event_id", "source_event_id")
        route_d = route if isinstance(route, dict) else {}
        grok_sent_val = route_d.get("grok_sent")
        if grok_sent_val is None and "send_grok" in route_d:
            grok_sent_val = False if route_d.get("send_grok") is False else True
        sr_elig = route_d.get("signal_room_eligible") if "signal_room_eligible" in route_d else None
        sr_blocks = list(route_d.get("signal_room_block_reasons") or []) if "signal_room_block_reasons" in route_d else None
        rec = {k: None for k in AUDIT_FIELDS}
        rec.update({
            "signal_id": shared_sid,
            "stage_signal_id": raw_stage_sid if raw_stage_sid and raw_stage_sid != shared_sid else None,
            "symbol": symbol,
            "exchange": exchange or None,
            "tf": _first(row, "tf", "timeframe"),
            "side": side,
            "kind": _first(sig, "kind") or payload.get("kind"),
            "tg_sent": bool(tg_result.get("ok")),
            "grok_sent": grok_sent_val,
            "signal_room_eligible": sr_elig,
            "signal_room_block_reasons": sr_blocks,
            "tg_message_id": first_id,
            "tg_message_ids": ids or ([first_id] if first_id is not None else None),
            "delivered_bj": d_dt.astimezone(BJ).strftime("%Y-%m-%d %H:%M:%S"),
            "delivered_utc": _iso(d_dt),
            "notify_sent_ts": _iso(d_dt),
            "rs_price": rs,
            "ls_price": ls,
            "atr14": atr,
            "atr_pct_14": round(atr / ref * 100.0, 4) if atr is not None and ref else None,
            "sl_buffer_atr": round(abs(stop - rs) / atr, 4) if atr and stop is not None and rs is not None else None,
            "entry_mode": _first(row, "entry_mode"),
            "notification_id": payload.get("notification_id"),
        })
        rec.update(coin_age_from_cache(symbol, exchange, now=d_dt, root=root))
        # PR-3: carry M1-M4a/b shadow fields from the scan row into the delivery receipt.
        try:
            import shadow_m_gates as SMG
            if SMG.shadow_enabled() or SMG.hard_enabled():
                sid_keep = rec.get("signal_id")
                SMG.copy_fields(rec, row)
                if sid_keep:
                    rec["signal_id"] = sid_keep
                if rec.get("coin_age_days") is not None:
                    rec["n1_status"] = "newcoin_lt_90d" if rec.get("shadow_newcoin_90d") else "seasoned"
                elif "shadow_m_version" in row:
                    rec["n1_status"] = "pending"
        except Exception:  # noqa: BLE001
            pass
        out.append(rec)
    return out


def record_delivery(payload, tg_result, *, env=None, log=None, path=None, route=None) -> bool:
    """Side-channel hook after a successful Telegram send. Never raises."""
    try:
        if not ledger_enabled(env):
            return False
        if not isinstance(tg_result, dict) or not tg_result.get("ok"):
            return False
        target = Path(path) if path is not None else ledger_path(env)
        if target is None:
            return False
        return append_records(build_records(payload, tg_result, route=route), path=target, log=log)
    except Exception as e:  # noqa: BLE001
        _warn(log, f"[review-ledger] record skipped err={type(e).__name__}")
        return False
