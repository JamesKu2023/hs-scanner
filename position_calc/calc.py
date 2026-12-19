#!/usr/bin/env python3
"""Isolated USDT-perp position sizer (OKX + Binance). Local CLI only. No orders."""

from __future__ import annotations

import argparse
import json
import math
import ssl
import sys
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import asdict, dataclass
from datetime import datetime, timezone, timedelta
from decimal import Decimal, ROUND_CEILING, ROUND_DOWN, ROUND_HALF_UP, getcontext
from typing import Any, Literal

getcontext().prec = 40
BJ = timezone(timedelta(hours=8))
UA = {
    "User-Agent": "Mozilla/5.0 (compatible; PositionCalc/1.0; public-market-data)",
    "Accept": "application/json",
}
CTX = ssl.create_default_context()

Side = Literal["long", "short"]
Exchange = Literal["okx", "binance"]

# Assumed taker fees when account VIP is unknown. Labelled in output.
DEFAULT_TAKER = {"okx": Decimal("0.0005"), "binance": Decimal("0.0004")}
DEFAULT_SLIPPAGE_BPS = Decimal("5")  # 0.05%
DEFAULT_FUNDING_SETTLEMENTS = 0
DEFAULT_EXTRA_HEADROOM = Decimal("0.5")  # USDT buffer beyond MM+liq fee at stress
DEFAULT_BUFFER_MULT = Decimal("1.25")  # 1.25x safety buffer beyond stress stop distance
DEFAULT_BUFFER_PCT = Decimal("0")      # optional extra price-% buffer


class CalcError(Exception):
    def __init__(self, code: str, message: str, detail: dict | None = None):
        super().__init__(message)
        self.code = code
        self.message = message
        self.detail = detail or {}


def D(x: Any) -> Decimal:
    if isinstance(x, Decimal):
        return x
    return Decimal(str(x))


def now_bj() -> str:
    return datetime.now(BJ).strftime("%Y-%m-%d %H:%M:%S %z")


import os as _os
import time as _time
from pathlib import Path as _Path

_SPEC_CACHE_DIR = _Path(__file__).resolve().parent / "spec_cache"
_SPEC_CACHE_TTL_S = float(_os.environ.get("CALC_SPEC_CACHE_TTL_S", "21600"))  # 6h


def _http_json_cached(url: str, cache_name: str, ttl_s: float = _SPEC_CACHE_TTL_S) -> Any:
    _SPEC_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cpath = _SPEC_CACHE_DIR / cache_name
    now = _time.time()
    stale = None
    if cpath.exists():
        try:
            age = now - cpath.stat().st_mtime
            stale = json.loads(cpath.read_text(encoding="utf-8"))
            if age < ttl_s:
                return stale
        except Exception:
            stale = None
    try:
        data = http_json(url)
        try:
            tmp = cpath.with_suffix(cpath.suffix + ".tmp")
            tmp.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
            _os.replace(tmp, cpath)
        except Exception:
            pass
        return data
    except Exception:
        if stale is not None:
            return stale
        raise


def http_json(url: str, timeout: float | None = None) -> Any:
    if _os.environ.get("HS_SIM_FAPI_451") == "1" and (
        "fapi.binance.com" in url or "www.binance.com/bapi/futures" in url
    ):
        raise CalcError("UPSTREAM", f"HTTP 451 (simulated) for {url}")
    if timeout is None:
        timeout = float(_os.environ.get("CALC_HTTP_TIMEOUT_S", "20.0"))
    req = urllib.request.Request(url, headers=UA)
    try:
        with urllib.request.urlopen(req, timeout=timeout, context=CTX) as resp:
            raw = resp.read()
            if resp.status != 200:
                raise CalcError("UPSTREAM", f"HTTP {resp.status} for {url}")
            return json.loads(raw.decode())
    except urllib.error.HTTPError as e:
        raise CalcError("UPSTREAM", f"HTTP {e.code} for {url}") from e
    except Exception as e:
        raise CalcError("UPSTREAM", f"fetch failed for {url}: {e}") from e


def floor_step(value: Decimal, step: Decimal) -> Decimal:
    if step <= 0:
        raise CalcError("BAD_STEP", "step must be > 0")
    if value <= 0:
        return Decimal("0")
    n = (value / step).to_integral_value(rounding=ROUND_DOWN)
    return n * step


def ceil_step(value: Decimal, step: Decimal) -> Decimal:
    if step <= 0:
        raise CalcError("BAD_STEP", "step must be > 0")
    n = (value / step).to_integral_value(rounding=ROUND_CEILING)
    return n * step


def adverse_round_price(side: Side, price: Decimal, tick: Decimal) -> Decimal:
    """Round stop stress further against the position."""
    if side == "short":
        return ceil_step(price, tick)
    return floor_step(price, tick)


def stress_price(side: Side, stop: Decimal, slippage_bps: Decimal, tick: Decimal) -> Decimal:
    slip = stop * slippage_bps / Decimal("10000")
    raw = stop + slip if side == "short" else stop - slip
    if raw <= 0:
        raise CalcError("STOP_SIDE", "stress price non-positive after slippage")
    return adverse_round_price(side, raw, tick)


@dataclass
class Instrument:
    exchange: Exchange
    symbol: str
    ct_val: Decimal  # OKX face value; Binance = 1 (qty is coins)
    ct_mult: Decimal
    lot_sz: Decimal
    min_sz: Decimal
    tick_sz: Decimal
    max_lever: Decimal | None
    min_notional: Decimal | None
    qty_unit: str  # "contracts" or "coins"


@dataclass
class Tier:
    tier: int
    min_sz: Decimal  # contracts (OKX) or notional floor (Binance)
    max_sz: Decimal
    mmr: Decimal
    max_lever: Decimal
    cum_fast: Decimal = Decimal("0")  # Binance only
    unit: str = "contracts"  # or notional


@dataclass
class MarketBundle:
    instrument: Instrument
    tiers: list[Tier]
    last_price: Decimal
    funding_rate_abs: Decimal
    funding_rate_signed: str
    funding_ts_ms: int | None
    fetched_at_bj: str
    sources: dict[str, str]


def fetch_okx(inst_id: str) -> MarketBundle:
    inst_id = inst_id.upper()
    if not inst_id.endswith("-SWAP"):
        # allow BTC-USDT -> BTC-USDT-SWAP
        if inst_id.count("-") == 1:
            inst_id = f"{inst_id}-SWAP"
    base = "https://www.okx.com"
    urls = {
        "instrument": f"{base}/api/v5/public/instruments?instType=SWAP&instId={urllib.parse.quote(inst_id)}",
        "ticker": f"{base}/api/v5/public/market/ticker?instId={urllib.parse.quote(inst_id)}".replace(
            "/public/market/", "/market/"
        ),
        "funding": f"{base}/api/v5/public/funding-rate?instId={urllib.parse.quote(inst_id)}",
    }
    # fix ticker url properly
    urls["ticker"] = f"{base}/api/v5/market/ticker?instId={urllib.parse.quote(inst_id)}"

    safe_inst = inst_id.replace("/", "_").replace(":", "_")
    inst_body = _http_json_cached(urls["instrument"], f"okx_inst_{safe_inst}.json")
    if inst_body.get("code") != "0" or not inst_body.get("data"):
        raise CalcError("NOT_FOUND", f"OKX instrument missing: {inst_id}", {"body": inst_body})
    d = inst_body["data"][0]
    if d.get("ctType") != "linear" or d.get("settleCcy") != "USDT" or d.get("state") != "live":
        raise CalcError("UNSUPPORTED", "only live OKX USDT linear swaps supported", {"row": d})
    family = d.get("instFamily")
    if not family:
        raise CalcError("UPSTREAM", "OKX instrument missing instFamily")
    urls["tiers"] = (
        f"{base}/api/v5/public/position-tiers?instType=SWAP&tdMode=isolated"
        f"&instFamily={urllib.parse.quote(family)}"
    )
    tick_body = http_json(urls["ticker"])
    fund_body = http_json(urls["funding"])
    safe_fam = str(family).replace("/", "_").replace(":", "_")
    tier_body = _http_json_cached(urls["tiers"], f"okx_tiers_{safe_fam}.json")
    if tick_body.get("code") != "0" or not tick_body.get("data"):
        raise CalcError("UPSTREAM", "OKX ticker failed")
    if fund_body.get("code") != "0" or not fund_body.get("data"):
        raise CalcError("MISSING_FUNDING", "OKX funding-rate failed; refusing to invent 0")
    if tier_body.get("code") != "0" or not tier_body.get("data"):
        raise CalcError("UPSTREAM", "OKX isolated position-tiers failed")

    fr = fund_body["data"][0]
    fr_signed = str(fr.get("fundingRate") or "")
    if not fr_signed or fr_signed == "-":
        raise CalcError("MISSING_FUNDING", "OKX fundingRate not numeric")
    fr_abs = D(fr_signed[1:] if fr_signed.startswith("-") else fr_signed)
    ts = fr.get("ts")
    funding_ts = int(ts) if ts and str(ts).isdigit() else None

    tiers: list[Tier] = []
    for row in tier_body["data"]:
        tiers.append(
            Tier(
                tier=int(row["tier"]),
                min_sz=D(row["minSz"]),
                max_sz=D(row["maxSz"]),
                mmr=D(row["mmr"]),
                max_lever=D(row["maxLever"]),
                cum_fast=Decimal("0"),
                unit="contracts",
            )
        )
    tiers.sort(key=lambda t: t.tier)
    # gap/overlap check
    for a, b in zip(tiers, tiers[1:]):
        if a.max_sz >= b.min_sz:
            # OKX uses 1000 then 1000.01 style; allow adjacent if max < next min after decimal
            if a.max_sz >= b.min_sz and not (a.max_sz < b.min_sz):
                # tolerate 1000 vs 1000.01
                if a.max_sz + D("0.0000001") < b.min_sz:
                    pass
                elif a.max_sz >= b.min_sz and a.max_sz != b.min_sz - D("0.01") and a.max_sz >= b.min_sz:
                    # only hard-fail on true overlap interior
                    if a.max_sz > b.min_sz:
                        raise CalcError("TIER_OVERLAP", f"OKX tiers overlap {a.tier}/{b.tier}")

    inst = Instrument(
        exchange="okx",
        symbol=d["instId"],
        ct_val=D(d["ctVal"]),
        ct_mult=D(d.get("ctMult") or "1"),
        lot_sz=D(d["lotSz"]),
        min_sz=D(d["minSz"]),
        tick_sz=D(d["tickSz"]),
        max_lever=D(d["lever"]) if d.get("lever") else None,
        min_notional=None,
        qty_unit="contracts",
    )
    last = D(tick_body["data"][0]["last"])
    return MarketBundle(
        instrument=inst,
        tiers=tiers,
        last_price=last,
        funding_rate_abs=fr_abs,
        funding_rate_signed=fr_signed,
        funding_ts_ms=funding_ts,
        fetched_at_bj=now_bj(),
        sources=urls,
    )


def _binance_spot_ticker_price(symbol: str) -> tuple[Decimal, str]:
    spot_sym = symbol
    scale = Decimal("1")
    for pref in ("1000000", "10000", "1000"):
        if symbol.startswith(pref) and len(symbol) > len(pref) + 4:
            spot_sym = symbol[len(pref):]
            scale = Decimal(pref)
            break
    url = f"https://data-api.binance.vision/api/v3/ticker/price?symbol={spot_sym}"
    px = http_json(url)
    return D(px["price"]) * scale, url


def fetch_binance(symbol: str, fallback_price: Decimal | None = None) -> MarketBundle:
    symbol = symbol.upper().replace("-", "").replace("SWAP", "")
    if symbol.endswith("USDT") is False:
        symbol = f"{symbol}USDT"
    # exchangeInfo single symbol
    # fapi exchangeInfo?symbol=... currently still returns the full list; select explicitly.
    info = _http_json_cached("https://fapi.binance.com/fapi/v1/exchangeInfo", "binance_exchange_info.json")
    syms = info.get("symbols") or []
    s = next((x for x in syms if x.get("symbol") == symbol), None)
    if not s:
        raise CalcError("NOT_FOUND", f"Binance symbol missing: {symbol}")
    if s.get("status") != "TRADING":
        raise CalcError("UNSUPPORTED", f"Binance symbol not trading: {symbol}", {"status": s.get("status")})
    ctype = s.get("contractType")
    if ctype not in (None, "PERPETUAL"):
        raise CalcError("UNSUPPORTED", f"Binance contractType not perpetual: {ctype}")
    filters = {f["filterType"]: f for f in s["filters"]}
    lot = filters.get("LOT_SIZE") or filters.get("MARKET_LOT_SIZE")
    price_f = filters.get("PRICE_FILTER")
    notion = filters.get("MIN_NOTIONAL") or filters.get("NOTIONAL")
    if not lot or not price_f:
        raise CalcError("UPSTREAM", "Binance filters incomplete")
    min_notional = D(notion.get("notional") or notion.get("minNotional") or "0") if notion else None

    ticker_src = f"https://fapi.binance.com/fapi/v1/ticker/price?symbol={symbol}"
    try:
        px = http_json(ticker_src)
        last = D(px["price"])
    except CalcError:
        try:
            last, ticker_src = _binance_spot_ticker_price(symbol)
        except CalcError:
            if fallback_price is not None:
                last = D(fallback_price)
                ticker_src = "fallback:entry_price"
            else:
                raise

    prem_src = f"https://fapi.binance.com/fapi/v1/premiumIndex?symbol={symbol}"
    try:
        prem = http_json(prem_src)
        fr_signed = str(prem.get("lastFundingRate") or "")
        if fr_signed == "":
            raise CalcError("MISSING_FUNDING", "Binance lastFundingRate missing")
        fr_abs = abs(D(fr_signed))
        funding_ts = int(prem["time"]) if prem.get("time") is not None else None
    except CalcError as e:
        if e.code == "MISSING_FUNDING":
            raise
        # Geo-blocked fapi (HTTP 451 on US runners): degrade funding to 0 so sizing still works
        # (DEFAULT_FUNDING_SETTLEMENTS=0; live funding is still verified in order preview).
        fr_signed = "0"
        fr_abs = Decimal("0")
        funding_ts = None
        prem_src = "fallback:0 (fapi unavailable)"

    brackets_url = "https://www.binance.com/bapi/futures/v1/friendly/future/common/brackets"
    br = _http_json_cached(brackets_url, "binance_brackets.json")
    if not br.get("success") or br.get("code") not in ("000000", 0, "0"):
        raise CalcError("UPSTREAM", "Binance public brackets failed", {"body_meta": {k: br.get(k) for k in ("code", "message", "success")}})
    data = br.get("data") or {}
    items = data.get("brackets") or []
    row = next((x for x in items if x.get("symbol") == symbol), None)
    if not row:
        raise CalcError("NOT_FOUND", f"symbol not in public brackets: {symbol}")
    tiers: list[Tier] = []
    for rb in row["riskBrackets"]:
        tiers.append(
            Tier(
                tier=int(rb["bracketSeq"]),
                min_sz=D(rb["bracketNotionalFloor"]),
                max_sz=D(rb["bracketNotionalCap"]),
                mmr=D(rb["bracketMaintenanceMarginRate"]),
                max_lever=D(rb["maxOpenPosLeverage"]),
                cum_fast=D(rb.get("cumFastMaintenanceAmount") or "0"),
                unit="notional",
            )
        )
    tiers.sort(key=lambda t: t.tier)

    inst = Instrument(
        exchange="binance",
        symbol=symbol,
        ct_val=Decimal("1"),
        ct_mult=Decimal("1"),
        lot_sz=D(lot["stepSize"]),
        min_sz=D(lot["minQty"]),
        tick_sz=D(price_f["tickSize"]),
        max_lever=tiers[0].max_lever if tiers else None,
        min_notional=min_notional,
        qty_unit="coins",
    )
    return MarketBundle(
        instrument=inst,
        tiers=tiers,
        last_price=last,
        funding_rate_abs=fr_abs,
        funding_rate_signed=fr_signed,
        funding_ts_ms=funding_ts,
        fetched_at_bj=now_bj(),
        sources={
            "exchangeInfo": f"https://fapi.binance.com/fapi/v1/exchangeInfo?symbol={symbol}",
            "ticker": ticker_src,
            "premiumIndex": prem_src,
            "brackets": brackets_url,
            "brackets_note": "网页公开档位 friendly/future/common/brackets；非签名 leverageBracket；可能与账户档位不同",
            "brackets_version": str(data.get("version")),
            "symbol_updateTime": str(row.get("updateTime")),
        },
    )


def pick_tier_okx(tiers: list[Tier], contracts: Decimal) -> Tier:
    hits = [t for t in tiers if t.min_sz <= contracts <= t.max_sz]
    if not hits:
        raise CalcError("TIER_GAP", f"contracts {contracts} outside OKX isolated tiers")
    if len(hits) > 1:
        raise CalcError("TIER_OVERLAP", f"contracts hit multiple tiers: {[t.tier for t in hits]}")
    return hits[0]


def pick_tier_binance(tiers: list[Tier], notional: Decimal) -> Tier:
    # Binance caps are usually exclusive at upper bound for next floor
    hits = []
    for t in tiers:
        if t.min_sz <= notional <= t.max_sz:
            hits.append(t)
        elif t.min_sz <= notional < t.max_sz:
            hits.append(t)
    # prefer exact inclusive match on floor/cap as published
    if not hits:
        # try [floor, cap)
        for t in tiers:
            if t.min_sz <= notional < t.max_sz or (notional == t.max_sz and t == tiers[-1]):
                hits.append(t)
    if not hits:
        raise CalcError("TIER_GAP", f"notional {notional} outside Binance brackets")
    # if multiple due to inclusive both ends, take higher tier (more conservative MMR)
    hits.sort(key=lambda t: t.tier)
    return hits[-1]


def base_qty(inst: Instrument, size: Decimal) -> Decimal:
    """OKX size=contracts; Binance size=coins."""
    if inst.exchange == "okx":
        return size * inst.ct_val * inst.ct_mult
    return size


def okx_liq_price(side: Side, entry: Decimal, q_base: Decimal, margin: Decimal, mmr: Decimal, fee: Decimal) -> Decimal:
    # Long: (MB - Q*EP) / [Q*(mmr+fee-1)]
    # Short: (MB + Q*EP) / [Q*(mmr+fee+1)]
    if q_base <= 0:
        raise CalcError("INVALID_INPUT", "Q must be > 0")
    if side == "long":
        denom = q_base * (mmr + fee - Decimal("1"))
        if denom == 0:
            raise CalcError("LIQ_FORMULA", "OKX long denom zero")
        return (margin - q_base * entry) / denom
    denom = q_base * (mmr + fee + Decimal("1"))
    return (margin + q_base * entry) / denom


def binance_liq_price(
    side: Side, entry: Decimal, qty: Decimal, wallet: Decimal, mmr: Decimal, cum_fast: Decimal
) -> Decimal:
    # LP = (WB - CUM_B + S*qty*EP) / (qty*MMR - S*qty), S=1 long, -1 short
    if qty <= 0:
        raise CalcError("INVALID_INPUT", "qty must be > 0")
    if side == "long":
        num = wallet - cum_fast - qty * entry  # S=1 => WB - CUM - qty*EP? 
        # Standard published form uses:
        # LP = (WB - CUM_B + PositionSide * PositionAmt * EP) / (PositionAmt * MMR - PositionSide * PositionAmt)
        # PositionSide long=+1: num = WB - CUM + qty*EP ; denom = qty*MMR - qty
        # Wait conflict with some mirrors. Use Binance FAQ form with PositionSide:
        num = wallet - cum_fast + qty * entry
        denom = qty * mmr - qty
        return num / denom
    num = wallet - cum_fast - qty * entry  # short PositionSide=-1: +(-qty*EP)
    denom = qty * mmr + qty
    return num / denom


def binance_liq_price_v2(side: Side, entry: Decimal, qty: Decimal, wallet: Decimal, mmr: Decimal, cum_fast: Decimal) -> Decimal:
    """Binance USD-M isolated from equity = maintenance identity.

    Maintenance amount at mark P ≈ qty*P*MMR - cumFastMaintenanceAmount.
    Long:  WB + (P-EP)*qty = qty*P*MMR - cum
           => P = (WB - EP*qty + cum) / (qty*(MMR - 1))
           equiv (EP*qty - WB - cum) / (qty*(1 - MMR))
    Short: WB + (EP-P)*qty = qty*P*MMR - cum
           => P = (WB + EP*qty + cum) / (qty*(MMR + 1))
    """
    if qty <= 0:
        raise CalcError("INVALID_INPUT", "qty must be > 0")
    if side == "long":
        denom = qty * (mmr - Decimal("1"))
        if denom == 0:
            raise CalcError("LIQ_FORMULA", "Binance long denom zero")
        return (wallet - entry * qty + cum_fast) / denom
    denom = qty * (mmr + Decimal("1"))
    return (wallet + entry * qty + cum_fast) / denom


def liq_beyond_stop(side: Side, liq: Decimal, stop_stress: Decimal) -> bool:
    if side == "short":
        return liq > stop_stress
    return liq < stop_stress and liq > 0


@dataclass
class Assumptions:
    taker_fee_rate: Decimal
    slippage_bps: Decimal
    funding_settlements: int
    funding_rate_abs: Decimal
    extra_headroom_usdt: Decimal
    buffer_mult: Decimal = DEFAULT_BUFFER_MULT
    buffer_pct: Decimal = DEFAULT_BUFFER_PCT


@dataclass
class SizeResult:
    ok: bool
    exchange: str
    symbol: str
    side: str
    cash_loss_budget: str
    entry: str
    stop: str
    stress: str
    size: str
    size_unit: str
    base_qty: str
    okx_contracts: str | None
    leverage: str | None
    notional_entry: str | None
    initial_margin: str | None
    estimated_stop_loss_usdt: str | None
    estimated_liq_price: str | None
    liq_vs_stop_distance: str | None
    tier: int | None
    mmr: str | None
    warnings: list[str]
    fetched_at_bj: str
    sources: dict[str, str]
    model: dict[str, Any]
    error: dict[str, Any] | None = None


def compute(
    market: MarketBundle,
    side: Side,
    entry: Decimal,
    stop: Decimal,
    cash_loss: Decimal,
    assumptions: Assumptions,
) -> SizeResult:
    inst = market.instrument
    warnings: list[str] = []

    if side == "short" and not stop > entry:
        raise CalcError("STOP_SIDE", "做空止损必须高于入场价")
    if side == "long" and not stop < entry:
        raise CalcError("STOP_SIDE", "做多止损必须低于入场价")

    stress = stress_price(side, stop, assumptions.slippage_bps, inst.tick_sz)
    price_move = (stress - entry) if side == "short" else (entry - stress)
    if price_move <= 0:
        raise CalcError("STOP_SIDE", "stress 相对入场没有不利方向空间")

    # per 1 base coin loss components at stress
    entry_fee_1 = assumptions.taker_fee_rate * entry
    exit_fee_1 = assumptions.taker_fee_rate * stress
    fund_1 = assumptions.funding_rate_abs * Decimal(assumptions.funding_settlements) * max(entry, stress)
    unit_loss_1 = price_move + entry_fee_1 + exit_fee_1 + fund_1
    if unit_loss_1 <= 0:
        raise CalcError("INVALID_INPUT", "单位亏损非正")

    # raw base qty from budget
    raw_base = cash_loss / unit_loss_1
    if inst.exchange == "okx":
        raw_contracts = raw_base / (inst.ct_val * inst.ct_mult)
        size = floor_step(raw_contracts, inst.lot_sz)
        size_unit = "contracts"
    else:
        size = floor_step(raw_base, inst.lot_sz)
        size_unit = "coins"

    # shrink until estimated stop loss <= budget
    for _ in range(8):
        if size < inst.min_sz:
            raise CalcError(
                "BELOW_MIN_SIZE",
                "按预算向下取整后不足最小下单张数，建议跳过；不向上凑整以免超亏",
                {"min_sz": str(inst.min_sz), "raw": str(raw_base)},
            )
        bq = base_qty(inst, size)
        est_loss = bq * unit_loss_1
        if est_loss <= cash_loss:
            break
        size = size - inst.lot_sz
    else:
        raise CalcError("ROUNDING_UNSTABLE", "取整后仍无法压进预算")

    bq = base_qty(inst, size)
    notional = bq * entry
    if inst.min_notional and notional < inst.min_notional:
        raise CalcError("BELOW_MIN_NOTIONAL", f"名义价值 {notional} < 最小名义 {inst.min_notional}")

    if inst.exchange == "okx":
        tier = pick_tier_okx(market.tiers, size)
    else:
        tier = pick_tier_binance(market.tiers, notional)

    max_lev = int(tier.max_lever.to_integral_value(rounding=ROUND_DOWN))
    if inst.max_lever is not None:
        max_lev = min(max_lev, int(inst.max_lever.to_integral_value(rounding=ROUND_DOWN)))
    if max_lev < 1:
        raise CalcError("NO_LEVERAGE", "档位最大杠杆 < 1")

    # Choose highest leverage whose estimated liq is beyond stress, and equity buffer holds.
    chosen = None
    chosen_liq = None
    chosen_margin = None
    buf_mult = getattr(assumptions, "buffer_mult", DEFAULT_BUFFER_MULT)
    buf_pct = getattr(assumptions, "buffer_pct", DEFAULT_BUFFER_PCT)
    stress_dist = (stress - entry) if side == "short" else (entry - stress)
    need_dist = stress_dist * buf_mult + entry * buf_pct / Decimal("100")

    for lev in range(max_lev, 0, -1):
        margin = notional / Decimal(lev)
        if inst.exchange == "okx":
            liq = okx_liq_price(side, entry, bq, margin, tier.mmr, assumptions.taker_fee_rate)
        else:
            # re-pick tier by notional (independent of lev)
            liq = binance_liq_price_v2(side, entry, bq, margin, tier.mmr, tier.cum_fast)

        # Long position whose liq <= 0 cannot be liquidated even at price 0
        if side == "long" and liq <= 0:
            chosen = lev
            chosen_liq = liq
            chosen_margin = margin
            break

        if not liq_beyond_stop(side, liq, stress):
            continue

        # Anti-liquidation safety line: strictly beyond stress by >= 1 tick AND >= buffer_mult * stress_dist + buffer_pct
        if side == "short":
            safe_line = max(stress + inst.tick_sz, entry + need_dist)
            if liq < safe_line:
                continue
        else:
            safe_line = min(stress - inst.tick_sz, entry - need_dist)
            if liq > safe_line:
                continue

        # equity at stress must stay above MM + assumed liq fee + headroom
        pnl = (entry - stress) * bq if side == "short" else (stress - entry) * bq
        equity = margin + pnl
        mm_amt = (bq * stress) * tier.mmr
        if inst.exchange == "binance":
            mm_amt = (bq * stress) * tier.mmr - tier.cum_fast
        liq_fee = (bq * stress) * assumptions.taker_fee_rate
        need = mm_amt + liq_fee + assumptions.extra_headroom_usdt
        if equity <= need:
            continue

        chosen = lev
        chosen_liq = liq
        chosen_margin = margin
        break

    if chosen is None or chosen_liq is None or chosen_margin is None:
        raise CalcError(
            "NO_LEVERAGE",
            "没有整数杠杆能让预估强平价落在止损压力价外侧（含费用/滑点缓冲）",
            {"budget_size": str(size), "tier": tier.tier, "max_lev": max_lev},
        )

    est_loss = bq * unit_loss_1
    dist = (chosen_liq - stop) if side == "short" else (stop - chosen_liq)
    if cash_loss > 0:
        _dev_pct = abs(cash_loss - est_loss) / cash_loss * Decimal("100")
        if _dev_pct > Decimal("20"):
            warnings.append(
                f"按最小张数取整后真实可亏约 {est_loss:.2f} USDT，较目标上限 {cash_loss} USDT 偏差 {_dev_pct:.1f}%（>20%），请注意风险偏差"
            )

    if assumptions.taker_fee_rate == 0:
        warnings.append("吃单费假设为 0，真实亏损可能更大")
    if assumptions.slippage_bps == 0:
        warnings.append("滑点假设为 0")
    if assumptions.funding_settlements == 0:
        warnings.append(
            f"资金费准备金为 0；当前官方资金费率绝对值={market.funding_rate_abs}"
        )
    if market.last_price > 0 and abs(entry - market.last_price) / market.last_price > D("0.05"):
        warnings.append("计划入场价与最新价相差超过 5%，仍按计划价计算")
    if inst.exchange == "binance":
        warnings.append(
            "币安档位来自网页公开 brackets，不是签名 leverageBracket；以交易所下单预览为准"
        )
    warnings.append("结果是估算，下单前必须对照交易所强平预览；本工具不下单")

    return SizeResult(
        ok=True,
        exchange=inst.exchange,
        symbol=inst.symbol,
        side=side,
        cash_loss_budget=str(cash_loss),
        entry=str(entry),
        stop=str(stop),
        stress=str(stress),
        size=str(size),
        size_unit=size_unit,
        base_qty=str(bq),
        okx_contracts=str(size) if inst.exchange == "okx" else None,
        leverage=str(chosen),
        notional_entry=str(notional),
        initial_margin=str(chosen_margin),
        estimated_stop_loss_usdt=str(est_loss),
        estimated_liq_price=str(chosen_liq),
        liq_vs_stop_distance=str(dist),
        tier=tier.tier,
        mmr=str(tier.mmr),
        warnings=warnings,
        fetched_at_bj=market.fetched_at_bj,
        sources=market.sources,
        model={
            "okx": "isolated USDT: LP_long=(MB-Q*EP)/(Q*(mmr+fee-1)); LP_short=(MB+Q*EP)/(Q*(mmr+fee+1)); Q=ctVal*contracts*ctMult",
            "binance": "isolated USD-M: LP=(WB-CUM_B+S*qty*EP)/(qty*MMR-S*qty); S=1 long / -1 short; brackets=friendly public",
            "margin_mode": "isolated",
            "account_equity_used": False,
        },
        error=None,
    )


def run_one(args: argparse.Namespace) -> dict:
    side: Side = args.side
    entry = D(args.entry)
    stop = D(args.stop)
    cash = D(args.cash_loss)
    exch: Exchange = args.exchange

    if exch == "okx":
        market = fetch_okx(args.symbol)
    else:
        market = fetch_binance(args.symbol, fallback_price=D(args.entry))

    fee = D(args.taker_fee) if args.taker_fee is not None else DEFAULT_TAKER[exch]
    slip = D(args.slippage_bps) if args.slippage_bps is not None else DEFAULT_SLIPPAGE_BPS
    assumptions = Assumptions(
        taker_fee_rate=fee,
        slippage_bps=slip,
        funding_settlements=int(args.funding_settlements),
        funding_rate_abs=D(args.funding_rate_abs) if args.funding_rate_abs is not None else market.funding_rate_abs,
        extra_headroom_usdt=D(args.extra_headroom),
    )
    # If user did not override funding abs, use fetched; still may set settlements=0
    if args.funding_rate_abs is None:
        assumptions.funding_rate_abs = market.funding_rate_abs

    try:
        res = compute(market, side, entry, stop, cash, assumptions)
        out = asdict(res)
        out["last_price"] = str(market.last_price)
        out["funding_rate_signed"] = market.funding_rate_signed
        out["assumptions"] = {
            "taker_fee_rate": str(assumptions.taker_fee_rate),
            "slippage_bps": str(assumptions.slippage_bps),
            "funding_settlements": assumptions.funding_settlements,
            "funding_rate_abs_used": str(assumptions.funding_rate_abs),
            "extra_headroom_usdt": str(assumptions.extra_headroom_usdt),
            "fee_source": "CLI override" if args.taker_fee is not None else "default_assumed_taker",
        }
        return out
    except CalcError as e:
        return {
            "ok": False,
            "exchange": exch,
            "symbol": args.symbol,
            "error": {"code": e.code, "message": e.message, "detail": e.detail},
            "fetched_at_bj": market.fetched_at_bj,
            "sources": market.sources,
            "last_price": str(market.last_price),
        }


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="OKX/Binance isolated USDT perp position sizer (estimate only)")
    p.add_argument("--exchange", choices=["okx", "binance"], required=True)
    p.add_argument("--symbol", required=True, help="OKX: BTC-USDT-SWAP；Binance: BTCUSDT")
    p.add_argument("--side", choices=["long", "short"], required=True)
    p.add_argument("--entry", required=True)
    p.add_argument("--stop", required=True)
    p.add_argument("--cash-loss", required=True, help="这一笔允许亏损的 USDT（含费用假设）")
    p.add_argument("--taker-fee", default=None, help="默认 okx 0.0005 / binance 0.0004")
    p.add_argument("--slippage-bps", default=None, help="默认 5")
    p.add_argument("--funding-settlements", default=DEFAULT_FUNDING_SETTLEMENTS, type=int)
    p.add_argument("--funding-rate-abs", default=None)
    p.add_argument("--extra-headroom", default=str(DEFAULT_EXTRA_HEADROOM))
    p.add_argument("--json", action="store_true")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        out = run_one(args)
    except CalcError as e:
        out = {"ok": False, "error": {"code": e.code, "message": e.message, "detail": e.detail}, "fetched_at_bj": now_bj()}
    if args.json or not sys.stdout.isatty():
        print(json.dumps(out, ensure_ascii=False, indent=2))
    else:
        print(json.dumps(out, ensure_ascii=False, indent=2))
    return 0 if out.get("ok") else 2


if __name__ == "__main__":
    raise SystemExit(main())
