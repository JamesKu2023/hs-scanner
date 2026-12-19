"""T-76: runtime guard against delisted / settling contracts.

Binance: only USDT-margined contractType == PERPETUAL and status == TRADING may be scanned.
OKX:     only USDT-settled SWAP with state == live may be scanned.

Status source: Binance USDT-M exchangeInfo (fapi; GitHub runners get HTTP 451 there, so the
committed snapshot contract_status_snapshot.json is used as fallback), OKX public instruments.
When a status cannot be determined at all, the symbol is left unchanged (fail-open) so a
network hiccup never silences live contracts. Known non-trading symbols are rejected.

Does not change any notify gate, stop, RR or angle rule.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import requests

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
SNAPSHOT_PATH = ROOT / "contract_status_snapshot.json"
BINANCE_INFO_URLS = (
    "https://fapi.binance.com/fapi/v1/exchangeInfo",
    "https://www.binance.com/fapi/v1/exchangeInfo",
)
OKX_INSTRUMENTS_URL = "https://www.okx.com/api/v5/public/instruments?instType=SWAP"
CACHE_TTL_SEC = 900

_CACHE: dict = {"binance": None, "binance_at": 0.0, "okx": None, "okx_at": 0.0}
REJECTED: dict = {"binance": set(), "okx": set()}


def _snapshot() -> dict:
    try:
        return json.loads(SNAPSHOT_PATH.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def _binance_live_map() -> dict[str, bool] | None:
    for url in BINANCE_INFO_URLS:
        try:
            r = requests.get(url, timeout=(6, 20))
            if r.status_code != 200:
                continue
            data = r.json()
            out = {}
            for s in data.get("symbols") or []:
                if s.get("quoteAsset") != "USDT":
                    continue
                out[str(s.get("symbol"))] = (
                    s.get("contractType") == "PERPETUAL" and s.get("status") == "TRADING"
                )
            if out:
                return out
        except Exception:  # noqa: BLE001
            continue
    return None


def _okx_live_map() -> dict[str, bool] | None:
    try:
        r = requests.get(OKX_INSTRUMENTS_URL, timeout=(6, 20))
        if r.status_code != 200:
            return None
        out = {}
        for s in r.json().get("data") or []:
            out[str(s.get("instId"))] = (s.get("state") == "live" and s.get("settleCcy") == "USDT")
        return out or None
    except Exception:  # noqa: BLE001
        return None


def _status_map(exchange: str) -> tuple[dict | None, bool]:
    """Return (map symbol->tradable, from_live_api). Falls back to committed snapshot."""
    now = time.time()
    if _CACHE.get(exchange) is not None and now - _CACHE.get(exchange + "_at", 0) < CACHE_TTL_SEC:
        return _CACHE[exchange], _CACHE.get(exchange + "_live", False)
    live = _binance_live_map() if exchange == "binance" else _okx_live_map()
    if live is not None:
        _CACHE[exchange] = live
        _CACHE[exchange + "_at"] = now
        _CACHE[exchange + "_live"] = True
        return live, True
    snap = _snapshot().get(exchange)
    if isinstance(snap, dict) and snap.get("tradable") is not None:
        m = {s: True for s in snap.get("tradable") or []}
        for s in snap.get("not_tradable") or []:
            m[s] = False
        _CACHE[exchange] = m
        _CACHE[exchange + "_at"] = now
        _CACHE[exchange + "_live"] = False
        return m, False
    return None, False


def is_tradable(exchange: str, symbol: str) -> bool:
    """False only when the contract is known to be non-TRADING / non-live (or absent from a live list)."""
    exchange = "okx" if exchange == "okx" else "binance"
    m, from_live = _status_map(exchange)
    if m is None:
        return True
    if symbol in m:
        ok = bool(m[symbol])
    else:
        # Not listed in the status map (unknown / synthetic symbol): leave unchanged.
        ok = True
    if not ok:
        REJECTED[exchange].add(symbol)
    return ok


def filter_symbols(exchange: str, symbols: list) -> list:
    """Drop known non-tradable symbols from a pool list (dict entries or plain strings)."""
    out = []
    for s in symbols or []:
        sym = s.get("symbol") if isinstance(s, dict) else s
        if isinstance(s, dict) and not sym:
            sym = s.get("instId")
        if sym and not is_tradable(exchange, str(sym)):
            continue
        out.append(s)
    return out
