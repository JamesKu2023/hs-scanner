"""Merge Binance and OKX notices for the same coin, timeframe and side.

One webhook goes out. The venue with the better neck-break volume is the main
card; a tie or an incomparable pair prefers Binance. The other venue is one
comparison line. Both venues are marked in the idempotency ledger by the caller.
"""
from __future__ import annotations


def coin_key(symbol: str, exchange: str) -> str:
    try:
        import okx_market
        return okx_market.coin_key(symbol, exchange)
    except Exception:
        s = str(symbol or "").upper()
        if str(exchange).lower() == "okx":
            return s.split("-")[0]
        return s[:-4] if s.endswith("USDT") else s


def _vol_score(row: dict) -> float | None:
    for k in ("break_vol_ratio", "neck_break_vol_ratio", "vol_ratio", "break_volume_ratio"):
        v = row.get(k)
        if v is None and isinstance(row.get("row"), dict):
            v = row["row"].get(k)
        try:
            if v is not None:
                return float(v)
        except (TypeError, ValueError):
            continue
    return None


def _side_of(row: dict) -> str:
    side = str(row.get("side") or "").lower()
    if side in ("long", "short"):
        return side
    if str(row.get("signal_id") or "").startswith("ihs-long") or str(row.get("pattern") or "").lower() in ("ihs", "ihs_long"):
        return "long"
    return "short"


def _tf_of(row: dict) -> str:
    return str(row.get("timeframe") or row.get("tf") or "15m").lower()


def group_key(row: dict) -> tuple[str, str, str]:
    ex = str(row.get("exchange") or "binance")
    return (coin_key(str(row.get("symbol") or ""), ex), _tf_of(row), _side_of(row))


def pick_primary(rows: list[dict]) -> dict:
    def rank(r: dict):
        vol = _vol_score(r)
        ex = str(r.get("exchange") or "binance").lower()
        # Higher volume first; missing volume sorts last. Binance wins ties.
        vol_rank = vol if vol is not None else -1.0
        ex_rank = 1 if ex == "binance" else 0
        return (vol_rank, ex_rank)

    return sorted(rows, key=rank, reverse=True)[0]


def comparison_line(other: dict) -> str:
    px = other.get("current") or other.get("close") or other.get("price")
    entry = other.get("official_entry") or other.get("entry")
    stop = other.get("stop")
    ex = other.get("exchange") or ""
    sym = other.get("symbol") or ""
    def fmt(v):
        try:
            return f"{float(v):.8g}"
        except (TypeError, ValueError):
            return "—"
    return f"对照 {ex} {sym}：现价 {fmt(px)} / 入场 {fmt(entry)} / 止损 {fmt(stop)}"


def merge_same_coin(rows: list[dict]) -> list[dict]:
    """Return one row per coin/tf/side. Suppressed peers are listed on the primary."""
    groups: dict[tuple, list[dict]] = {}
    order: list[tuple] = []
    for row in rows or []:
        if not isinstance(row, dict):
            continue
        key = group_key(row)
        if key not in groups:
            groups[key] = []
            order.append(key)
        groups[key].append(row)
    out = []
    for key in order:
        items = groups[key]
        exchanges = {str(r.get("exchange") or "binance").lower() for r in items}
        if len(items) == 1 or len(exchanges) < 2:
            out.extend(items)
            continue
        primary = dict(pick_primary(items))
        others = [r for r in items if r is not pick_primary(items) and r != pick_primary(items)]
        # pick_primary returns one of the original dicts; compare by identity of exchange+symbol
        prim_id = (str(primary.get("exchange")), str(primary.get("symbol")))
        others = [r for r in items if (str(r.get("exchange")), str(r.get("symbol"))) != prim_id]
        primary["cross_exchange_peers"] = others
        primary["cross_exchange_lines"] = [comparison_line(r) for r in others]
        primary["cross_exchange_merged"] = True
        out.append(primary)
    return out
