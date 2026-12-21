#!/usr/bin/env python3
"""Build the USDT-M core symbol pool from public Binance futures APIs.

Uses unified dynamic liquidity & market-behavior health filter (pool_health_filter.py)
paired with Layer-2 7d 15m kline microstructure anomaly filter (pool_anomaly_filter.py).

Dependencies: requests
Idempotent: overwrites /workspace/trading/core_pool.json and core_pool.md
Does not place orders.

Usage:
    python3 build_core_pool.py
"""
from __future__ import annotations

import json
import time
from datetime import datetime, timezone, timedelta
from pathlib import Path

import requests

from pool_health_filter import (
    BINANCE_CONFIG,
    CandidateMetrics,
    GOLD_OR_RWA_BASES,
    PoolFilterConfig,
    STABLE_BASES,
    filter_candidates,
    format_filter_summary,
)

_HERE = Path(__file__).resolve().parent
# 隔离候选：写到本候选 pools/，绝不覆盖生产 /workspace/trading/core_pool.json
if "candidates" in _HERE.parts:
    ROOT = _HERE.parent
    OUT_JSON = ROOT / "pools" / "core_pool.json"
    OUT_MD = ROOT / "pools" / "core_pool.md"
else:
    ROOT = _HERE.parent
    OUT_JSON = ROOT / "core_pool.json"
    OUT_MD = ROOT / "core_pool.md"

FAPI = "https://fapi.binance.com"
FAPI_FALLBACK = "https://www.binance.com"
_FAPI_HOST = {"base": FAPI}
UA = {"User-Agent": "hs-core-pool/2.0"}
SH = timezone(timedelta(hours=8))

# Backwards-compatible constants backed by BINANCE_CONFIG
TOP_N = BINANCE_CONFIG.max_pool_size
MAX_ABS_FUNDING = BINANCE_CONFIG.max_abs_funding
MIN_HISTORY_DAYS = BINANCE_CONFIG.min_list_days
MIN_QUOTE_VOLUME_24H = BINANCE_CONFIG.min_quote_volume_24h
MAX_SPREAD_BPS = BINANCE_CONFIG.max_spread_bps
MAX_24H_RANGE_RATIO = BINANCE_CONFIG.max_24h_range_ratio
REQUIRE_UNDERLYING_TYPE = "COIN"

MAJORS = {"BTCUSDT", "ETHUSDT"}

def anomaly_cache_file() -> Path:
    """Binance anomaly cache: HS_KLINE_CACHE_DIR/anomaly when set, else scan_out."""
    from pool_anomaly_filter import anomaly_cache_path

    path = anomaly_cache_path("binance")
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def _fetch_bn_15m(symbol: str):
    """Closed 15m bars for anomaly filter (~7d)."""
    import time as _time
    import pandas as pd
    last_err = None
    r = None
    for base in (_FAPI_HOST["base"], FAPI, FAPI_FALLBACK):
        try:
            r = requests.get(
                f"{base}/fapi/v1/klines",
                params={"symbol": symbol, "interval": "15m", "limit": 700},
                headers=UA,
                timeout=(8, 30),
            )
            if r.status_code in (451, 403):
                last_err = requests.HTTPError(f"{r.status_code} for {base}")
                continue
            r.raise_for_status()
            _FAPI_HOST["base"] = base
            break
        except requests.RequestException as e:
            last_err = e
            r = None
    if r is None or r.status_code != 200:
        raise last_err or RuntimeError("binance futures klines unavailable")
    rows = r.json()
    if not rows:
        return pd.DataFrame()
    df = pd.DataFrame(rows, columns=[
        "open_time", "open", "high", "low", "close", "volume",
        "close_time", "quote_volume", "n", "taker_buy_base", "taker_buy_quote", "ignore",
    ])
    for c in ("open", "high", "low", "close", "volume"):
        df[c] = df[c].astype(float)
    df["open_time"] = df["open_time"].astype(int)
    now_ms = int(_time.time() * 1000)
    df = df[df["close_time"].astype(int) < now_ms].copy()
    return df.reset_index(drop=True)


def get_json(path: str, params=None):
    last_err = None
    for base in (_FAPI_HOST["base"], FAPI, FAPI_FALLBACK):
        try:
            r = requests.get(f"{base}{path}", params=params, headers=UA, timeout=(8, 30))
            if r.status_code in (451, 403):
                last_err = requests.HTTPError(f"{r.status_code} for {base}{path}")
                continue
            r.raise_for_status()
            _FAPI_HOST["base"] = base
            return r.json()
        except requests.RequestException as e:
            last_err = e
    raise last_err or RuntimeError(f"binance futures GET failed: {path}")


def slippage_bps(symbol: str) -> int:
    return 2 if symbol in MAJORS else 5


def _safe_float(v) -> float | None:
    if v is None or v == "":
        return None
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def _safe_int(v) -> int:
    if v is None or v == "":
        return 0
    try:
        return int(v)
    except (TypeError, ValueError):
        return 0


def build_binance_candidates(
    info: dict,
    tickers: dict[str, dict],
    book_tickers: dict[str, dict],
    prem: dict[str, dict],
) -> list[CandidateMetrics]:
    """Convert raw Binance exchangeInfo + 24hr + bookTicker + premiumIndex into CandidateMetrics."""
    out: list[CandidateMetrics] = []
    for s in info.get("symbols", []):
        symbol = str(s.get("symbol") or "")
        ctype = str(s.get("contractType") or "")
        is_usdt_perp = (s.get("quoteAsset") == "USDT") and (ctype == "PERPETUAL")
        is_trading = s.get("status") == "TRADING"
        base = str(s.get("baseAsset") or "")
        ut = str(s.get("underlyingType") or "")
        is_crypto = (ut == REQUIRE_UNDERLYING_TYPE)
        onboard_ms = _safe_int(s.get("onboardDate"))
        delivery_ms = _safe_int(s.get("deliveryDate"))

        tk = tickers.get(symbol)
        bk = book_tickers.get(symbol) or {}
        pm = prem.get(symbol) or {}

        qvol = _safe_float(tk.get("quoteVolume")) if tk else 0.0
        bid = _safe_float(bk.get("bidPrice"))
        ask = _safe_float(bk.get("askPrice"))
        hi = _safe_float(tk.get("highPrice")) if tk else None
        lo = _safe_float(tk.get("lowPrice")) if tk else None
        last = _safe_float(tk.get("lastPrice")) if tk else None
        funding = _safe_float(pm.get("lastFundingRate"))

        onboard_str = (
            datetime.fromtimestamp(onboard_ms / 1000, tz=timezone.utc).strftime("%Y-%m-%d")
            if onboard_ms > 0
            else ""
        )
        out.append(CandidateMetrics(
            symbol=symbol,
            base_asset=base,
            is_usdt_perp=is_usdt_perp,
            is_trading=is_trading,
            is_crypto=is_crypto,
            quote_volume_24h=qvol or 0.0,
            bid=bid,
            ask=ask,
            high_24h=hi,
            low_24h=lo,
            last=last,
            funding_rate=funding,
            list_time_ms=onboard_ms,
            delist_time_ms=delivery_ms if delivery_ms > 0 else None,
            has_ticker=bool(tk),
            extra={
                "underlying_type": ut,
                "underlying_sub_type": s.get("underlyingSubType"),
                "contract_type": ctype,
                "funding_rate_pct_8h": (funding * 100.0) if funding is not None else 0.0,
                "slippage_bps": slippage_bps(symbol),
                "onboard_date_utc": onboard_str,
            },
        ))
    return out


def main(config: PoolFilterConfig = BINANCE_CONFIG) -> int:
    t0 = time.time()
    now = datetime.now(timezone.utc)
    info = get_json("/fapi/v1/exchangeInfo")
    tickers = {t["symbol"]: t for t in get_json("/fapi/v1/ticker/24hr")}
    book_tickers = {b["symbol"]: b for b in get_json("/fapi/v1/ticker/bookTicker")}
    prem = {p["symbol"]: p for p in get_json("/fapi/v1/premiumIndex")}

    cands = build_binance_candidates(info, tickers, book_tickers, prem)
    res = filter_candidates(cands, config=config, now_ms=int(now.timestamp() * 1000), require_funding=True)
    picked = list(res.passed)
    print(format_filter_summary(res))

    # Layer-2: 7d 15m kline microstructure anomaly filter (6h cached, no backfill)
    anomaly_meta = {"n_kicked": 0, "kicked": [], "no_backfill": True}
    try:
        from pool_anomaly_filter import apply_anomaly_to_top_n
        anomaly_cache = anomaly_cache_file()
        vols = {r["symbol"]: float(r["quote_volume_24h"]) for r in picked}
        ordered = [r["symbol"] for r in picked]
        kept_syms, kicked_rows, _payload = apply_anomaly_to_top_n(
            exchange="binance",
            ordered_symbols=ordered,
            volumes=vols,
            fetch_fn=_fetch_bn_15m,
            cache_path=anomaly_cache,
            log=print,
        )
        kept_set = set(kept_syms)
        picked = [r for r in picked if r["symbol"] in kept_set]
        anomaly_meta = {
            "n_kicked": len(kicked_rows),
            "kicked": [
                {
                    "symbol": k["symbol"],
                    "reasons": k.get("reasons"),
                    "quote_volume_24h": k.get("quote_volume_24h"),
                }
                for k in kicked_rows
            ],
            "no_backfill": True,
        }
        print(f"anomaly filter binance: kept={len(picked)} kicked={len(kicked_rows)}")
    except Exception as e:  # noqa: BLE001
        print(f"anomaly filter binance skipped: {type(e).__name__}: {e}")

    for i, row in enumerate(picked, 1):
        row["rank"] = i

    elapsed_s = round(time.time() - t0, 2)
    payload = {
        "asof_utc": now.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "asof_shanghai": now.astimezone(SH).strftime("%Y-%m-%d %H:%M"),
        "elapsed_sec": elapsed_s,
        "rules": {
            "market": "Binance USDT-M perpetual",
            "mode": "dynamic_liquidity_and_market_health",
            "min_quote_volume_24h": config.min_quote_volume_24h,
            "max_abs_funding_per_8h": config.max_abs_funding,
            "max_spread_bps": config.max_spread_bps,
            "max_24h_range_ratio": config.max_24h_range_ratio,
            "min_history_days": config.min_list_days,
            "max_pool_size": config.max_pool_size,
            "exclude_stable_bases": sorted(STABLE_BASES),
            "exclude_gold_rwa_bases": sorted(GOLD_OR_RWA_BASES),
            "require_underlying_type": REQUIRE_UNDERLYING_TYPE,
            "exclude_contract_types": ["TRADIFI_PERPETUAL"],
            "slippage_bps": {"BTCUSDT": 2, "ETHUSDT": 2, "others": 5},
            "t513_anomaly_filter": "Layer-2 7d 15m kline AEON/pump-dump/spike/flat kick; no backfill",
            "anomaly_cache": str(anomaly_cache_file()),
        },
        "anomaly_excluded": anomaly_meta,
        "excluded_counts": res.excluded_counts,
        "excluded_samples": res.excluded_samples,
        "n_eligible_before_anomaly": len(res.passed),
        "n": len(picked),
        "symbols": picked,
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(payload, ensure_ascii=False, indent=2, default=str), encoding="utf-8")

    lines = [
        "# 头肩扫描核心池（动态流动性与市场健康度筛选）",
        "",
        f"生成时间：{payload['asof_shanghai']}（北京时间，Asia/Shanghai），耗时 {elapsed_s}s",
        "数据来源：币安公开接口 exchangeInfo、ticker/24hr、ticker/bookTicker、premiumIndex（USDT-M）。",
        "",
        "## 动态筛选标准",
        "",
        f"- 基础流动性：24h 成交额 **≥ {config.min_quote_volume_24h/1e6:.0f}M USDT**（不卡死固定 100 名额，符合健康标准即动态入池）。",
        f"- 极端资金费率：**|lastFundingRate| ≤ {config.max_abs_funding*100:.2f}% / 8h**，避开逼空与控盘失衡。",
        f"- 盘口价差质量：买一卖一相对价差 **≤ {config.max_spread_bps:.0f} bps ({config.max_spread_bps/100:.2f}%)**。",
        f"- 双层异常画门过滤：24h 振幅 **≤ {config.max_24h_range_ratio*100:.0f}%** + 7 天 15m K 线微结构异动过滤（剔除大盘共振）。",
        f"- 上市时长与合约健康：上线 **≥ {config.min_list_days} 天**，纯加密 USDT 永续，排除稳定币、黄金/RWA 与临近下架合约；单所弹性上限 **{config.max_pool_size}**。",
        "- 滑点档与回测一致：BTC/ETH **2 bps**，其他 **5 bps**。",
        "",
        f"共扫描 {res.total_seen} 个合约，通过健康门槛 {len(res.passed)} 个，经 K 线异动复筛后最终入选 **{len(picked)}** 个。",
        "",
        "## 当前名单",
        "",
        "| 排名 | 合约 | 24h 成交额 (USDT) | 资金费率 (/8h) | 盘口价差 | 24h振幅 | 上市日期 (UTC) |",
        "|---:|---|---:|---:|---:|---:|---|",
    ]
    for row in picked:
        amp_s = f"{row['range_24h_pct']:.1f}%" if row.get("range_24h_pct") is not None else "-"
        lines.append(
            f"| {row['rank']} | {row['symbol']} | {row['quote_volume_24h']:,.0f} | "
            f"{row['funding_rate_pct_8h']:+.4f}% | {row.get('spread_bps', 0):.2f} bps | {amp_s} | {row['onboard_date_utc']} |"
        )
    lines.extend([
        "",
        "机器可读文件：/workspace/trading/core_pool.json。",
        "本文件每次运行 build_core_pool.py 都会覆盖重写，适合定时任务。不自动下单。",
        "",
    ])
    OUT_MD.write_text("\n".join(lines), encoding="utf-8")
    print(f"wrote {OUT_JSON} n={len(picked)} passed_health={len(res.passed)} elapsed={elapsed_s}s")
    for row in picked[:5]:
        print(f"  #{row['rank']} {row['symbol']:16s} vol={row['quote_volume_24h']/1e6:.1f}M "
              f"fr={row['funding_rate_pct_8h']:+.4f}% sp={row.get('spread_bps',0):.2f}bps")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
