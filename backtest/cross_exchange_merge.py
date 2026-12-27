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
    try:
        import notify_display_policy as NDP
        return NDP.side_of(row)
    except Exception:
        side = str(row.get("side") or "").lower()
        if side in ("long", "short"):
            return side
        sigs = row.get("signals") if isinstance(row.get("signals"), list) else []
        sig0 = sigs[0] if sigs and isinstance(sigs[0], dict) else {}
        side = str(sig0.get("side") or "").lower()
        if side in ("long", "short"):
            return side
        sid = str(row.get("signal_id") or sig0.get("signal_id") or "")
        pattern = str(row.get("pattern") or sig0.get("pattern") or "").lower()
        if sid.startswith("ihs-long") or pattern in ("ihs", "ihs_long"):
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


_MULT_PREFIXES = ("1000000", "1000", "1M")
_RATIO_BUCKETS = (10.0, 100.0, 1000.0, 1_000_000.0)


def fmt_px(v) -> str:
    """Keep enough decimals so tiny prices such as 0.00000751 are not rounded to 0.0000."""
    try:
        x = float(v)
    except (TypeError, ValueError):
        return "—"
    if x == 0:
        return "0"
    ax = abs(x)
    if ax >= 1000:
        d = 2
    elif ax >= 1:
        d = 6
    elif ax >= 0.01:
        d = 8
    elif ax >= 0.0001:
        d = 10
    else:
        d = 12
    s = f"{x:.{d}f}".rstrip("0").rstrip(".")
    if x != 0 and (s in ("0", "-0", "") or float(s) == 0.0):
        return f"{x:.12g}"
    return s


def _base_symbol(symbol: str, exchange: str) -> str:
    s = str(symbol or "").upper()
    if str(exchange).lower() == "okx":
        return s.split("-")[0]
    return s[:-4] if s.endswith("USDT") else s


def prefix_multiplier(symbol: str, exchange: str) -> int:
    base = _base_symbol(symbol, exchange)
    for pre in _MULT_PREFIXES:
        if base.startswith(pre) and len(base) > len(pre) + 1:
            try:
                return int(pre) if pre != "1M" else 1_000_000
            except ValueError:
                return 1
    return 1


def _ref_price(row: dict):
    for k in ("official_entry", "entry", "current", "close", "price", "stop"):
        v = row.get(k)
        if v is None and isinstance(row.get("row"), dict):
            v = row["row"].get(k)
        try:
            if v is not None:
                x = float(v)
                if x != 0:
                    return x
        except (TypeError, ValueError):
            continue
    return None


def _nearest_ratio_bucket(ratio: float) -> float | None:
    if ratio <= 0:
        return None
    r = ratio if ratio >= 1 else 1.0 / ratio
    for b in _RATIO_BUCKETS:
        if abs(r - b) / b <= 0.25:
            return b
    return None


def unit_diff_info(a: dict, b: dict) -> dict | None:
    """Return multiplier metadata when two venues quote different contract units."""
    if not isinstance(a, dict) or not isinstance(b, dict):
        return None
    ma = prefix_multiplier(str(a.get("symbol") or ""), str(a.get("exchange") or "binance"))
    mb = prefix_multiplier(str(b.get("symbol") or ""), str(b.get("exchange") or "binance"))
    prefix_mult = None
    if ma != mb and max(ma, mb) / max(min(ma, mb), 1) in (10, 100, 1000, 1_000_000):
        prefix_mult = max(ma, mb) / max(min(ma, mb), 1)
    pa, pb = _ref_price(a), _ref_price(b)
    ratio_mult = None
    if pa and pb:
        ratio_mult = _nearest_ratio_bucket(pa / pb)
    mult = prefix_mult or ratio_mult
    if not mult or abs(float(mult) - 1.0) < 1e-9:
        return None
    # Same-unit coins can have small venue spreads; require prefix or ~Nx ratio.
    if prefix_mult is None and ratio_mult is None:
        return None
    bn = a if str(a.get("exchange") or "").lower() == "binance" else (
        b if str(b.get("exchange") or "").lower() == "binance" else a
    )
    ok = b if bn is a else a
    bn_m = prefix_multiplier(str(bn.get("symbol") or ""), str(bn.get("exchange") or "binance"))
    ok_m = prefix_multiplier(str(ok.get("symbol") or ""), str(ok.get("exchange") or "okx"))
    if bn_m == 1 and ok_m == 1 and pa and pb:
        # Infer from prices: the venue with the larger quote is the bundled unit.
        if pa >= pb:
            bn_m = int(mult) if str(bn.get("exchange") or "").lower() == "binance" else 1
            ok_m = 1 if bn_m != 1 else int(mult)
        else:
            ok_m = int(mult) if str(ok.get("exchange") or "").lower() == "okx" else 1
            bn_m = 1 if ok_m != 1 else int(mult)
    return {
        "multiplier": int(mult) if float(mult).is_integer() else float(mult),
        "binance_mult": int(bn_m) if bn_m else 1,
        "okx_mult": int(ok_m) if ok_m else 1,
        "binance": bn,
        "okx": ok,
    }


def unit_diff_lines(primary: dict, others: list[dict]) -> list[str]:
    lines = []
    bn = primary if str(primary.get("exchange") or "").lower() == "binance" else None
    ok = primary if str(primary.get("exchange") or "").lower() == "okx" else None
    for o in others or []:
        if str(o.get("exchange") or "").lower() == "binance":
            bn = bn or o
        elif str(o.get("exchange") or "").lower() == "okx":
            ok = ok or o
    if bn is None or ok is None:
        return lines
    info = unit_diff_info(bn, ok)
    if not info:
        return lines
    bn_m = int(info.get("binance_mult") or 1)
    ok_m = int(info.get("okx_mult") or 1)
    mult = info.get("multiplier")
    lines.append(
        f"⚠️ 计价单位差异：币安按 {bn_m} 枚计价，欧易按 {ok_m} 枚计价，差 {mult} 倍，下单前务必核对"
    )
    def _lvl(row, *keys):
        nested = row.get("row") if isinstance(row.get("row"), dict) else {}
        sigs = row.get("signals") if isinstance(row.get("signals"), list) else []
        sig0 = sigs[0] if sigs and isinstance(sigs[0], dict) else {}
        cand = row.get("_cand") if isinstance(row.get("_cand"), dict) else {}
        for k in keys:
            for src in (row, sig0, nested, cand):
                if isinstance(src, dict) and src.get(k) is not None:
                    return src.get(k)
        return None
    for label, row in (("币安", bn), ("欧易", ok)):
        entry = _lvl(row, "official_entry", "entry")
        stop = _lvl(row, "stop")
        tp1 = _lvl(row, "tp1", "target_1h")
        lines.append(
            f"{label} {row.get('symbol') or ''}：官方入场 {fmt_px(entry)}｜"
            f"官方止损 {fmt_px(stop)}｜TP1 {fmt_px(tp1)}"
        )
    return lines


def comparison_line(other: dict) -> str:
    px = other.get("current") or other.get("close") or other.get("price")
    entry = other.get("official_entry") or other.get("entry")
    stop = other.get("stop")
    ex = other.get("exchange") or ""
    sym = other.get("symbol") or ""
    return f"对照 {ex} {sym}：现价 {fmt_px(px)} / 入场 {fmt_px(entry)} / 止损 {fmt_px(stop)}"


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
        unit_lines = unit_diff_lines(primary, others)
        if unit_lines:
            primary["cross_exchange_unit_diff"] = True
            primary["cross_exchange_lines"] = unit_lines
        else:
            primary["cross_exchange_lines"] = [comparison_line(r) for r in others]
        primary["cross_exchange_merged"] = True
        venues = []
        for r in items:
            ex = str(r.get("exchange") or "binance").lower()
            label = "欧易" if ex == "okx" else "币安"
            if label not in venues:
                venues.append(label)
        primary["cross_exchange_label"] = "/".join(venues) if len(venues) > 1 else (venues[0] if venues else "")
        out.append(primary)
    return out
