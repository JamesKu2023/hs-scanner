#!/usr/bin/env python3
"""OKX public market data for the 15m H&S scanner (USDT-margined perpetual swaps).

Public endpoints only. No API keys, no orders.
  - /api/v5/market/candles          (recent bars, limit<=300, 40 req/2s)
  - /api/v5/market/history-candles  (older bars, limit<=100, 20 req/2s)
  - /api/v5/market/tickers?instType=SWAP  (24h volume ranking)
  - /api/v5/public/instruments?instType=SWAP  (state, listTime)
  - /api/v5/public/funding-rate     (extreme funding filter, pool build only)

Candles come back newest first as
  [ts, o, h, l, c, vol(contracts), volCcy(base coin), volCcyQuote, confirm].
We return the same frame shape the Binance fetcher returns
(open_time, open, high, low, close, volume, close_time, quote_volume, dt),
using volCcy (base-coin volume) as `volume`; the rule only uses volume ratios,
so the unit does not change any decision. Unconfirmed (still-open) bars are dropped.
"""
from __future__ import annotations

import json
import os
import threading
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd
import requests

HERE = Path(__file__).resolve().parent
# 隔离候选：池文件写本候选 pools/；每次扫描前重选（max_age=0）
ROOT = HERE.parent
# 池文件路径：候选写 pools/，生产写根目录（切产后自然落到生产路径）
if "candidates" in HERE.parts:
    OKX_POOL_PATH = ROOT / "pools" / "okx_pool.json"
else:
    OKX_POOL_PATH = ROOT / "okx_pool.json"
# 池龄不依赖路径。2026-12-15 生产快照曾改为每次扫描前按当前成交额重选（0）。
# T-85：改为 30 分钟短周期缓存复用，省去每个 15m 轮约 20s 的全量重建；
# 可用环境变量 HS_OKX_POOL_MAX_AGE_SEC 覆盖（0 = 恢复每轮重建）。池筛选规则不变。
OKX_POOL_MAX_AGE_DEFAULT_SEC = 1800


def _okx_pool_max_age_from_env() -> float:
    raw = os.environ.get("HS_OKX_POOL_MAX_AGE_SEC")
    if raw is None or not str(raw).strip():
        return float(OKX_POOL_MAX_AGE_DEFAULT_SEC)
    try:
        val = float(str(raw).strip())
    except ValueError:
        return float(OKX_POOL_MAX_AGE_DEFAULT_SEC)
    return val if val >= 0 else float(OKX_POOL_MAX_AGE_DEFAULT_SEC)


OKX_POOL_MAX_AGE_SEC = _okx_pool_max_age_from_env()
OKX_BASE = "https://www.okx.com"
OKX_POOL_TOP_N = 100
MIN_LIST_DAYS = 14
MAX_ABS_FUNDING = 0.001
UA = {"User-Agent": "hs-scan-15m/1.0 (+okx public)"}
BAR_MS = {"1m": 60 * 1000, "3m": 3 * 60 * 1000, "5m": 5 * 60 * 1000,
          "15m": 15 * 60 * 1000, "1H": 60 * 60 * 1000, "4H": 4 * 60 * 60 * 1000,
          "1Dutc": 24 * 60 * 60 * 1000}  # 5m/3m: native OKX LTF bars; 1m: official-entry retest; 4H/1Dutc: 1H/4H scan

# Same stable / fiat exclusion as the Binance core pool.
try:
    from build_core_pool import STABLE_BASES, GOLD_OR_RWA_BASES  # type: ignore
except Exception:  # pragma: no cover
    STABLE_BASES = {"USDC", "USDT", "DAI", "FDUSD", "TUSD", "BUSD", "USDE", "USD1", "PYUSD", "EUR"}
    GOLD_OR_RWA_BASES = {"PAXG", "XAUT"}


class OkxError(RuntimeError):
    pass


class RateLimiter:
    """Sliding window: at most `n` calls per `per` seconds (thread-safe)."""

    def __init__(self, n: int, per: float):
        self.n, self.per = n, per
        self.calls: deque[float] = deque()
        self.lock = threading.Lock()

    def wait(self) -> None:
        while True:
            with self.lock:
                now = time.monotonic()
                while self.calls and now - self.calls[0] >= self.per:
                    self.calls.popleft()
                if len(self.calls) < self.n:
                    self.calls.append(now)
                    return
                sleep_for = self.per - (now - self.calls[0]) + 0.01
            time.sleep(max(0.01, sleep_for))


# Stay well under OKX limits: candles 40/2s, history-candles 20/2s -> use 15/2s and 8/2s.
LIMIT_CANDLES = RateLimiter(15, 2.0)
LIMIT_HISTORY = RateLimiter(8, 2.0)
LIMIT_PUBLIC = RateLimiter(8, 2.0)

SESSION = requests.Session()
SESSION.headers.update(UA)


def _get(path: str, params: dict, limiter: RateLimiter, retries: int = 2) -> list:
    last: Exception | None = None
    for attempt in range(retries + 1):
        limiter.wait()
        try:
            r = SESSION.get(OKX_BASE + path, params=params, timeout=(8, 20))
            if r.status_code == 429:
                last = OkxError("HTTP 429 rate limited")
                time.sleep(1.0 + attempt)
                continue
            r.raise_for_status()
            body = r.json()
        except (requests.RequestException, ValueError) as e:
            last = e
            time.sleep(0.5 + attempt)
            continue
        code = str(body.get("code"))
        if code == "50011":  # too many requests
            last = OkxError("OKX 50011 rate limited")
            time.sleep(1.0 + attempt)
            continue
        if code != "0":
            raise OkxError(f"OKX code={code} msg={body.get('msg')!r}")
        return body.get("data") or []
    raise OkxError(f"OKX request failed: {type(last).__name__}: {last}")


# ---------------------------------------------------------------------------
# naming helpers


def okx_base(inst_id: str) -> str:
    return inst_id.split("-")[0].upper()


def coin_key(symbol: str, exchange: str) -> str:
    """Normalize to a coin key so the same coin matches across exchanges.

    binance '1000PEPEUSDT' -> 'PEPE', 'BTCUSDT' -> 'BTC'; okx 'PEPE-USDT-SWAP' -> 'PEPE'.
    """
    s = (symbol or "").upper()
    if exchange == "okx":
        b = okx_base(s)
    else:
        b = s[:-4] if s.endswith("USDT") else s
    for pre in ("1000000", "1000", "1M"):
        if b.startswith(pre) and len(b) > len(pre) + 1:
            b = b[len(pre):]
            break
    return b


def binance_equiv(inst_id: str) -> str:
    """'BTC-USDT-SWAP' -> 'BTCUSDT' (used only for cost tables such as slippage majors)."""
    return okx_base(inst_id) + "USDT"


def is_okx_symbol(symbol: str) -> bool:
    return str(symbol or "").upper().endswith("-SWAP")


# ---------------------------------------------------------------------------
# candles


def _frame(rows: list) -> pd.DataFrame:
    if not rows:
        return pd.DataFrame(columns=["open_time", "open", "high", "low", "close", "volume",
                                     "close_time", "quote_volume", "dt"])
    df = pd.DataFrame([r[:9] for r in rows], columns=[
        "open_time", "open", "high", "low", "close", "vol_contracts", "volume", "quote_volume", "confirm",
    ])
    for c in ("open", "high", "low", "close", "vol_contracts", "volume", "quote_volume"):
        df[c] = df[c].astype("float64")
    df["open_time"] = df["open_time"].astype("int64")
    return df


def fetch_okx_klines(inst_id: str, bar: str, limit: int, start_ms: int | None = None) -> pd.DataFrame:
    """Most recent `limit` closed bars (or all closed bars since start_ms), oldest first."""
    # T-76：非 live 的欧易永续不取数。
    try:
        import contract_trading_filter as CTF
        if not CTF.is_tradable("okx", inst_id):
            raise OkxError(f"{inst_id}: OKX swap not live")
    except OkxError:
        raise
    except Exception:  # noqa: BLE001
        pass
    if bar not in BAR_MS:
        raise ValueError(f"unsupported bar {bar}")
    step = BAR_MS[bar]
    frames: list[pd.DataFrame] = []
    got = 0
    after: int | None = None
    use_history = False
    for _ in range(200):  # hard page cap
        if use_history:
            params = {"instId": inst_id, "bar": bar, "limit": 100}
            path, lim = "/api/v5/market/history-candles", LIMIT_HISTORY
        else:
            params = {"instId": inst_id, "bar": bar, "limit": 300}
            path, lim = "/api/v5/market/candles", LIMIT_CANDLES
        if after is not None:
            params["after"] = str(after)
        rows = _get(path, params, lim)
        if not rows:
            if not use_history:
                use_history = True  # candles only covers recent bars; continue with history
                continue
            break
        df = _frame(rows)
        frames.append(df)
        got += len(df)
        oldest = int(df["open_time"].min())
        after = oldest
        if start_ms is not None:
            if oldest <= start_ms:
                break
        elif got >= limit + 2:
            break
    if not frames:
        return _frame([])
    df = pd.concat(frames, ignore_index=True)
    # OKX returns newest first. Always sort ascending and drop duplicate opens before any indicator use.
    df = df.drop_duplicates("open_time", keep="last").sort_values("open_time").reset_index(drop=True)
    df = df[df["confirm"].astype(str) == "1"].copy()
    df["close_time"] = df["open_time"] + step - 1
    now_ms = int(pd.Timestamp.now(tz="UTC").timestamp() * 1000)
    df = df[df["close_time"] < now_ms]
    if start_ms is not None:
        df = df[df["open_time"] >= start_ms]
    else:
        df = df.tail(limit)
    df = df.drop(columns=["confirm", "vol_contracts"]).copy()
    df["dt"] = pd.to_datetime(df["open_time"], unit="ms", utc=True)
    return df.reset_index(drop=True)


def fetch_okx_journal_klines(inst_id: str, start_utc: pd.Timestamp | None = None) -> pd.DataFrame:
    """Paper-journal fetcher: closed 15m bars since start_utc (or the latest 300)."""
    if start_utc is None:
        return fetch_okx_klines(inst_id, "15m", 300)
    t = pd.Timestamp(start_utc)
    if t.tzinfo is None:
        t = t.tz_localize("UTC")
    return fetch_okx_klines(inst_id, "15m", 0, start_ms=int(t.timestamp() * 1000))


# ---------------------------------------------------------------------------
# pool


def _safe_float_okx(v) -> float | None:
    if v is None or v == "":
        return None
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def _safe_int_okx(v) -> int:
    if v is None or v == "":
        return 0
    try:
        return int(v)
    except (TypeError, ValueError):
        return 0


def build_okx_candidates(tickers: list[dict], insts: list[dict]):
    """Convert OKX /market/tickers + /public/instruments into CandidateMetrics."""
    from pool_health_filter import CandidateMetrics

    meta = {i["instId"]: i for i in insts}
    out = []
    for t in tickers:
        iid = str(t.get("instId") or "")
        is_usdt_perp = iid.endswith("-USDT-SWAP")
        base = okx_base(iid)
        m = meta.get(iid) or {}
        is_crypto = str(m.get("instCategory") or "1") == "1"
        is_trading = (m.get("state") == "live") and (m.get("settleCcy") == "USDT")
        list_ms = _safe_int_okx(m.get("listTime"))
        exp_ms = _safe_int_okx(m.get("expTime"))
        last = _safe_float_okx(t.get("last")) or 0.0
        vol_ccy = _safe_float_okx(t.get("volCcy24h")) or 0.0
        qvol = vol_ccy * last
        bid = _safe_float_okx(t.get("bidPx"))
        ask = _safe_float_okx(t.get("askPx"))
        hi = _safe_float_okx(t.get("high24h"))
        lo = _safe_float_okx(t.get("low24h"))
        out.append(CandidateMetrics(
            symbol=iid,
            base_asset=base,
            is_usdt_perp=is_usdt_perp,
            is_trading=is_trading,
            is_crypto=is_crypto,
            quote_volume_24h=qvol,
            bid=bid,
            ask=ask,
            high_24h=hi,
            low_24h=lo,
            last=last,
            funding_rate=None,
            list_time_ms=list_ms,
            delist_time_ms=exp_ms if exp_ms > 0 else None,
            has_ticker=True,
            extra={"instId": iid, "base": base, "last": last},
        ))
    return out


def build_okx_pool(top_n: int | None = None, check_funding: bool = True) -> dict:
    from dataclasses import replace
    from pool_health_filter import OKX_CONFIG, filter_candidates, format_filter_summary

    t0 = time.time()
    cfg = OKX_CONFIG if top_n is None else replace(OKX_CONFIG, max_pool_size=int(top_n))
    tickers = _get("/api/v5/market/tickers", {"instType": "SWAP"}, LIMIT_PUBLIC)
    insts = _get("/api/v5/public/instruments", {"instType": "SWAP"}, LIMIT_PUBLIC)
    now_ms = int(time.time() * 1000)

    cands = build_okx_candidates(tickers, insts)
    # Pre-funding dynamic health filter (volume, spread, 24h range, age, contract hygiene)
    res = filter_candidates(cands, config=cfg, now_ms=now_ms, require_funding=False)

    chosen = []
    funding_excl_samples = res.excluded_samples.setdefault("extreme_funding", [])
    passed = list(res.passed)
    funding_rows: list[tuple[str, float | None]] = []
    if check_funding and passed:
        def _fetch_funding(c: dict) -> tuple[str, float | None]:
            try:
                fr = _get("/api/v5/public/funding-rate", {"instId": c["instId"]}, LIMIT_PUBLIC)
                rate = float((fr[0] if fr else {}).get("fundingRate") or 0)
                return "ok", rate
            except Exception:  # funding is a soft filter; never block the pool on transient errors
                return "soft", None

        with ThreadPoolExecutor(max_workers=5) as pool:
            funding_rows = list(pool.map(_fetch_funding, passed))

    for i, c in enumerate(passed):
        if check_funding:
            status, rate = funding_rows[i]
            if status == "soft":
                c["funding_rate"] = None
            else:
                funded = float(rate)
                c["funding_rate"] = funded
                if abs(funded) > cfg.max_abs_funding:
                    res.excluded_counts["extreme_funding"] = res.excluded_counts.get("extreme_funding", 0) + 1
                    if len(funding_excl_samples) < 8:
                        funding_excl_samples.append(f"{c['instId']}({rate*100:.3f}%)")
                    continue
        chosen.append(c)

    res.passed = chosen
    print(format_filter_summary(res))

    anomaly_meta = {"n_kicked": 0, "kicked": [], "no_backfill": True}
    try:
        from pool_anomaly_filter import anomaly_cache_path, apply_anomaly_to_top_n
        cache = anomaly_cache_path("okx")
        cache.parent.mkdir(parents=True, exist_ok=True)

        def _fetch(inst_id: str):
            return fetch_okx_klines(inst_id, "15m", 700)

        vols = {c["instId"]: float(c["quote_volume_24h"]) for c in chosen}
        ordered = [c["instId"] for c in chosen]
        kept_syms, kicked_rows, _payload = apply_anomaly_to_top_n(
            exchange="okx",
            ordered_symbols=ordered,
            volumes=vols,
            fetch_fn=_fetch,
            cache_path=cache,
            log=print,
        )
        kept_set = set(kept_syms)
        chosen = [c for c in chosen if c["instId"] in kept_set]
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
        print(f"anomaly filter okx: kept={len(chosen)} kicked={len(kicked_rows)}")
    except Exception as e:  # noqa: BLE001
        print(f"anomaly filter okx skipped: {type(e).__name__}: {e}")

    now = pd.Timestamp.now(tz="UTC")
    elapsed_s = round(time.time() - t0, 2)
    return {
        "asof_utc": now.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "asof_shanghai": now.tz_convert("Asia/Shanghai").strftime("%Y-%m-%d %H:%M"),
        "elapsed_sec": elapsed_s,
        "rules": {
            "market": "OKX USDT-margined perpetual swap (instType=SWAP, *-USDT-SWAP)",
            "mode": "dynamic_liquidity_and_market_health",
            "min_quote_volume_24h": cfg.min_quote_volume_24h,
            "max_abs_funding": cfg.max_abs_funding,
            "max_spread_bps": cfg.max_spread_bps,
            "max_24h_range_ratio": cfg.max_24h_range_ratio,
            "min_list_days": cfg.min_list_days,
            "max_pool_size": cfg.max_pool_size,
            "quote_volume": "volCcy24h * last",
            "exclude_stable_bases": True,
            "crypto_only": "instCategory == 1 (drops tokenized stocks/ETFs and commodities)",
            "exclude_gold_rwa_bases": sorted(GOLD_OR_RWA_BASES),
            "t513_anomaly_filter": "Layer-2 7d 15m kline AEON/pump-dump/spike/flat kick; no backfill",
        },
        "anomaly_excluded": anomaly_meta,
        "excluded_counts": res.excluded_counts,
        "excluded_samples": res.excluded_samples,
        "symbols": chosen,
    }

def _pool_file_usable(path: Path) -> bool:
    """False when the cached pool is unreadable, corrupt, or has no symbols (then rebuild)."""
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    return isinstance(data, dict) and bool(data.get("symbols"))


def _pool_age(path: Path) -> float:
    """Age from asof_utc (git checkouts reset mtimes), else mtime."""
    try:
        asof = json.loads(path.read_text(encoding="utf-8")).get("asof_utc")
        if asof:
            t = pd.Timestamp(str(asof)[:19]).tz_localize("UTC")
            return max(0.0, time.time() - t.timestamp())
    except (OSError, ValueError, AttributeError, TypeError):
        pass
    return time.time() - path.stat().st_mtime


_POOL_MEMO: dict = {"key": None, "syms": None}


def load_okx_pool(path: Path = OKX_POOL_PATH, max_age: float = OKX_POOL_MAX_AGE_SEC,
                  log=print) -> list[str]:
    """Return OKX instIds. Rebuild daily; on failure fall back to a stale cache; else []."""
    memo_key = (str(path), float(max_age))
    if _POOL_MEMO.get("key") == memo_key and _POOL_MEMO.get("syms") is not None:
        return list(_POOL_MEMO["syms"])
    # Same scan round: 15m child already rebuilt; HTF child must not rebuild again.
    same_round = os.environ.get("HS_OKX_POOL_READY") == "1" and path.exists()
    fresh = same_round or (path.exists() and _pool_age(path) <= max_age and _pool_file_usable(path))
    if not fresh:
        try:
            pool = build_okx_pool()
            if pool["symbols"]:
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(json.dumps(pool, ensure_ascii=False, indent=2, default=str) + "\n", encoding="utf-8")
                log(f"okx pool rebuilt: {len(pool['symbols'])} symbols")
                os.environ["HS_OKX_POOL_READY"] = "1"
        except Exception as e:
            log(f"okx pool rebuild failed: {type(e).__name__}: {e}")
    elif not same_round:
        log(f"okx pool cache hit: age={_pool_age(path):.0f}s max_age={float(max_age):.0f}s")
    if not path.exists():
        return []
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        syms = [s["instId"] if isinstance(s, dict) else str(s) for s in data.get("symbols") or []]
    except (OSError, ValueError, KeyError):
        return []
    try:  # T-76：剔除非 live 的欧易永续
        import contract_trading_filter as CTF
        syms = CTF.filter_symbols("okx", syms)
    except Exception:  # noqa: BLE001
        pass
    _POOL_MEMO["key"] = memo_key
    _POOL_MEMO["syms"] = list(syms)
    return syms
