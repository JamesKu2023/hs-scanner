"""Incremental closed-kline cache for full-market scans.

Persists recent closed bars per (exchange, symbol, interval). The next scan only
asks the exchange for bars after the last cached close, then splices them into a
window identical to a fresh full pull. Cache is for screening speed only.

Safety:
- missing / corrupt / gapped / interval-mismatched cache falls back to a full pull
- unclosed bars are never written
- Binance BTCUSDT and OKX BTC-USDT-SWAP never share a key
- disk writes are atomic; a failed write never leaves a half cache
- live verification bypasses this cache entirely
"""
from __future__ import annotations

import fcntl
import hashlib
import json
import os
import pickle
import sys
import threading
import time
from contextlib import contextmanager
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent

CACHE_VERSION = 2
SRC_SPOT = "binance_spot"
SRC_OKX_SWAP = "okx_swap"
DEFAULT_BINANCE_SOURCE = "binance_fapi"
INTERVAL_MS = {
    "3m": 3 * 60_000,
    "5m": 5 * 60_000,
    "15m": 15 * 60_000,
    "1h": 3_600_000,
    "4h": 4 * 3_600_000,
    "1d": 86_400_000,
}
STORE_LIMIT = {"3m": 800, "5m": 800, "15m": 800, "1h": 600, "4h": 500, "1d": 200}
MAX_AGE_SEC = 7 * 24 * 3600
MAX_CACHE_BYTES = 200 * 1024 * 1024
REQUIRED_COLS = ("open_time", "open", "high", "low", "close", "volume")

_LOCKS: dict[str, threading.Lock] = {}
_LOCKS_GUARD = threading.Lock()
_MEM: dict[tuple, pd.DataFrame] = {}
_MEM_SOURCE: dict[tuple, str] = {}
_MEM_LOCK = threading.Lock()
_LIVE = threading.local()
_STATS = {
    "hits": 0, "incremental": 0, "full": 0, "fallback": 0,
    "write_fail": 0, "live": 0,
}
_SOURCE_STATS: dict[str, int] = {}
_STATS_LOCK = threading.Lock()
_STATS_NAME = "_stats.json"
_ERROR_LOGGED = {"n": 0}


def cache_enabled() -> bool:
    flag = os.environ.get("HS_KLINE_CACHE", "1").strip().lower()
    return flag not in {"0", "false", "off", "no"}


def cache_dir() -> Path:
    """Resolve the cache directory against the repo root, never the process cwd.

    scan_runner launches scan_15m.py / scan_htf.py with cwd=backtest/. A relative
    HS_KLINE_CACHE_DIR such as data/kline_cache must still land in <repo>/data/kline_cache
    so GitHub Actions restore/save and later rounds see the same files.
    """
    raw = os.environ.get("HS_KLINE_CACHE_DIR", "").strip()
    path = Path(raw) if raw else (ROOT / "data" / "kline_cache")
    if not path.is_absolute():
        path = ROOT / path
    return path.resolve()


def ensure_cache_dir() -> Path:
    path = cache_dir()
    path.mkdir(parents=True, exist_ok=True)
    return path


def note_error(where: str, exc: BaseException) -> None:
    """Never swallow cache failures silently; keep scan going after a loud log."""
    _ERROR_LOGGED["n"] = int(_ERROR_LOGGED.get("n") or 0) + 1
    n = _ERROR_LOGGED["n"]
    if n <= 8 or n % 50 == 0:
        print(
            f"  kline_cache error #{n} in {where}: {type(exc).__name__}: {exc}",
            file=sys.stderr,
            flush=True,
        )


def live_bypass() -> bool:
    return bool(getattr(_LIVE, "on", False))


@contextmanager
def live_mode():
    prev = getattr(_LIVE, "on", False)
    _LIVE.on = True
    try:
        yield
    finally:
        _LIVE.on = prev


def _stats_path() -> Path:
    return cache_dir() / _STATS_NAME


def _empty_stats() -> dict:
    out = {k: 0 for k in _STATS}
    out["sources"] = {}
    return out


def _normalize_sources(raw) -> dict[str, int]:
    out: dict[str, int] = {}
    if not isinstance(raw, dict):
        return out
    for key, val in raw.items():
        name = str(key or "").strip()
        if not name:
            continue
        try:
            n = int(val or 0)
        except (TypeError, ValueError):
            n = 0
        if n:
            out[name] = n
    return out


def _read_stats_file() -> dict:
    path = _stats_path()
    if not path.exists():
        return _empty_stats()
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return _empty_stats()
    out = _empty_stats()
    if isinstance(data, dict):
        for k in _STATS:
            try:
                out[k] = int(data.get(k) or 0)
            except (TypeError, ValueError):
                out[k] = 0
        out["sources"] = _normalize_sources(data.get("sources"))
    return out


def _write_stats_file(data: dict) -> None:
    path = _stats_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2, default=str) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def reset_runtime() -> None:
    with _MEM_LOCK:
        _MEM.clear()
        _MEM_SOURCE.clear()
    with _STATS_LOCK:
        for k in _STATS:
            _STATS[k] = 0
        _SOURCE_STATS.clear()
        try:
            path = _stats_path()
            if path.exists():
                path.unlink()
        except OSError:
            pass


def _mem_stats_snapshot() -> dict:
    mem = dict(_STATS)
    mem["sources"] = dict(_SOURCE_STATS)
    return mem


def stats() -> dict:
    """Return cross-process cache counters persisted next to the cache files."""
    file_stats = _read_stats_file()
    with _STATS_LOCK:
        mem = _mem_stats_snapshot()
    # File is the source of truth across scan_15m / scan_htf subprocesses.
    if _stats_path().exists():
        return file_stats
    if any(int(file_stats.get(k) or 0) for k in _STATS) or file_stats.get("sources"):
        return file_stats
    return mem


def _bump(key: str) -> None:
    with _STATS_LOCK:
        _STATS[key] = int(_STATS.get(key) or 0) + 1
        path = _stats_path()
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            lock_path = path.with_suffix(path.suffix + ".lock")
            with open(lock_path, "a+", encoding="utf-8") as lf:
                fcntl.flock(lf.fileno(), fcntl.LOCK_EX)
                try:
                    data = _read_stats_file()
                    data[key] = int(data.get(key) or 0) + 1
                    data["sources"] = _normalize_sources(data.get("sources"))
                    _write_stats_file(data)
                finally:
                    fcntl.flock(lf.fileno(), fcntl.LOCK_UN)
        except OSError as e:
            note_error("stats", e)


def _bump_source(source: str | None) -> None:
    src = str(source or "").strip()
    if not src:
        return
    with _STATS_LOCK:
        _SOURCE_STATS[src] = int(_SOURCE_STATS.get(src) or 0) + 1
        path = _stats_path()
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            lock_path = path.with_suffix(path.suffix + ".lock")
            with open(lock_path, "a+", encoding="utf-8") as lf:
                fcntl.flock(lf.fileno(), fcntl.LOCK_EX)
                try:
                    data = _read_stats_file()
                    sources = _normalize_sources(data.get("sources"))
                    sources[src] = int(sources.get(src) or 0) + 1
                    data["sources"] = sources
                    _write_stats_file(data)
                finally:
                    fcntl.flock(lf.fileno(), fcntl.LOCK_UN)
        except OSError as e:
            note_error("stats_source", e)


def resolve_source(exchange: str, symbol: str, explicit: str | None = None) -> str:
    src = str(explicit or "").strip()
    if src:
        return src
    if str(exchange or "").strip().lower() == "okx":
        return SRC_OKX_SWAP
    try:
        import binance_data
        return str(binance_data.source_of(symbol) or DEFAULT_BINANCE_SOURCE)
    except Exception:
        return DEFAULT_BINANCE_SOURCE


def cached_source(exchange: str, symbol: str, interval: str) -> str | None:
    key = cache_key(exchange, symbol, interval)
    with _MEM_LOCK:
        src = _MEM_SOURCE.get(key)
    return src


def normalize_interval(interval: str) -> str:
    raw = str(interval or "").strip()
    mapping = {
        "3m": "3m",
        "5m": "5m",
        "15m": "15m",
        "1h": "1h", "1H": "1h",
        "4h": "4h", "4H": "4h",
        "1d": "1d", "1D": "1d", "1Dutc": "1d", "1dutc": "1d",
    }
    if raw not in mapping:
        raise ValueError(f"unsupported interval {interval!r}")
    return mapping[raw]


def okx_bar(interval: str) -> str:
    iv = normalize_interval(interval)
    return {"3m": "3m", "5m": "5m", "15m": "15m", "1h": "1H", "4h": "4H", "1d": "1Dutc"}[iv]


def cache_key(exchange: str, symbol: str, interval: str) -> tuple[str, str, str]:
    ex = str(exchange or "").strip().lower()
    sym = str(symbol or "").strip()
    if ex not in {"binance", "okx"}:
        raise ValueError(f"unsupported exchange {exchange!r}")
    if not sym:
        raise ValueError("empty symbol")
    # Keep native names: BTCUSDT and BTC-USDT-SWAP must never collide.
    if ex == "binance" and sym.endswith("-SWAP"):
        raise ValueError(f"binance cache key refuses OKX instId {sym}")
    if ex == "okx" and not sym.endswith("-SWAP"):
        raise ValueError(f"okx cache key refuses Binance symbol {sym}")
    return ex, sym, normalize_interval(interval)


def _file_lock(path: Path) -> threading.Lock:
    key = str(path)
    with _LOCKS_GUARD:
        lock = _LOCKS.get(key)
        if lock is None:
            lock = threading.Lock()
            _LOCKS[key] = lock
        return lock


def _path_for(exchange: str, symbol: str, interval: str) -> Path:
    ex, sym, iv = cache_key(exchange, symbol, interval)
    safe = "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in sym)
    digest = hashlib.sha1(f"{ex}|{sym}|{iv}".encode("utf-8")).hexdigest()[:10]
    return cache_dir() / ex / iv / f"{safe}__{digest}.pkl"


def _now_ms() -> int:
    return int(time.time() * 1000)


def expected_latest_closed_open_ms(interval: str, now_ms: int | None = None) -> int:
    """Open time of the latest fully closed bar. A few seconds of clock skew
    around the boundary still maps to the previous closed bar until close_time."""
    iv = normalize_interval(interval)
    step = INTERVAL_MS[iv]
    now_ms = _now_ms() if now_ms is None else int(now_ms)
    current_open = (now_ms // step) * step
    return current_open - step


def _closed_only(df: pd.DataFrame, interval: str, now_ms: int | None = None) -> pd.DataFrame:
    if df is None or not len(df):
        return pd.DataFrame()
    out = df.copy()
    now_ms = _now_ms() if now_ms is None else int(now_ms)
    step = INTERVAL_MS[normalize_interval(interval)]
    if "close_time" in out.columns:
        out = out[out["close_time"].astype("int64") < now_ms]
    elif "open_time" in out.columns:
        out = out[out["open_time"].astype("int64") + step <= now_ms]
    return out.reset_index(drop=True)


def _ensure_dt(df: pd.DataFrame) -> pd.DataFrame:
    if df is None or not len(df):
        return pd.DataFrame() if df is None else df
    out = df.copy()
    if "dt" not in out.columns and "open_time" in out.columns:
        out["dt"] = pd.to_datetime(out["open_time"].astype("int64"), unit="ms", utc=True)
    return out.reset_index(drop=True)


def sanitize_bars(df: pd.DataFrame, interval: str, *, now_ms: int | None = None) -> pd.DataFrame:
    """Drop unclosed bars, coerce types, dedupe timestamps, sort ascending."""
    if df is None or not isinstance(df, pd.DataFrame) or not len(df):
        return pd.DataFrame()
    missing = [c for c in REQUIRED_COLS if c not in df.columns]
    if missing:
        raise ValueError(f"missing columns {missing}")
    out = df.copy()
    out["open_time"] = pd.to_numeric(out["open_time"], errors="raise").astype("int64")
    for c in ("open", "high", "low", "close", "volume"):
        out[c] = pd.to_numeric(out[c], errors="raise").astype("float64")
    if "close_time" in out.columns:
        out["close_time"] = pd.to_numeric(out["close_time"], errors="coerce")
    out = _closed_only(out, interval, now_ms=now_ms)
    if not len(out):
        return pd.DataFrame()
    out = out.drop_duplicates("open_time", keep="last").sort_values("open_time")
    return _ensure_dt(out.reset_index(drop=True))


def has_gap(df: pd.DataFrame, interval: str) -> bool:
    if df is None or len(df) < 2:
        return False
    step = INTERVAL_MS[normalize_interval(interval)]
    opens = df["open_time"].astype("int64").to_numpy()
    diffs = opens[1:] - opens[:-1]
    return bool((diffs != step).any())


def _checksum(df: pd.DataFrame) -> str:
    opens = df["open_time"].astype("int64").tolist() if len(df) else []
    blob = json.dumps(opens, separators=(",", ":")).encode("utf-8")
    return hashlib.sha1(blob).hexdigest()


def _validate_payload(payload, exchange: str, symbol: str, interval: str) -> tuple[pd.DataFrame, str]:
    if not isinstance(payload, dict):
        raise ValueError("cache payload is not a dict")
    if int(payload.get("v") or 0) != CACHE_VERSION:
        raise ValueError("cache version mismatch")
    ex, sym, iv = cache_key(exchange, symbol, interval)
    if payload.get("exchange") != ex or payload.get("symbol") != sym or payload.get("interval") != iv:
        raise ValueError("cache key mismatch")
    source = str(payload.get("source") or "").strip()
    if not source:
        raise ValueError("cache missing source")
    if source == SRC_SPOT:
        raise ValueError("cache source binance_spot rejected")
    bars = payload.get("bars")
    if not isinstance(bars, pd.DataFrame):
        raise ValueError("cache bars missing")
    clean = sanitize_bars(bars, iv)
    if not len(clean):
        raise ValueError("cache has no closed bars")
    if has_gap(clean, iv):
        raise ValueError("cache has a time gap")
    if payload.get("checksum") and payload.get("checksum") != _checksum(clean):
        raise ValueError("cache checksum mismatch")
    saved_at = float(payload.get("saved_at") or 0)
    if saved_at and time.time() - saved_at > MAX_AGE_SEC:
        raise ValueError("cache expired")
    return clean, source


def load_cached(exchange: str, symbol: str, interval: str) -> pd.DataFrame | None:
    path = _path_for(exchange, symbol, interval)
    if not path.exists():
        return None
    try:
        raw = path.read_bytes()
        if not raw:
            raise ValueError("empty cache file")
        payload = pickle.loads(raw)
        clean, source = _validate_payload(payload, exchange, symbol, interval)
        with _MEM_LOCK:
            _MEM_SOURCE[cache_key(exchange, symbol, interval)] = source
        return clean
    except Exception as e:
        if "binance_spot" in str(e):
            note_error("load_cached_spot", e)
        try:
            path.unlink(missing_ok=True)
        except OSError:
            pass
        return None


def save_cached(exchange: str, symbol: str, interval: str, df: pd.DataFrame,
                *, now_ms: int | None = None, source: str | None = None) -> bool:
    try:
        src = resolve_source(exchange, symbol, source)
        if src == SRC_SPOT:
            note_error("save_cached_spot", ValueError("refuse to persist binance_spot klines"))
            return False
        clean = sanitize_bars(df, interval, now_ms=now_ms)
        if not len(clean) or has_gap(clean, interval):
            return False
        path = _path_for(exchange, symbol, interval)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "v": CACHE_VERSION,
            "exchange": cache_key(exchange, symbol, interval)[0],
            "symbol": cache_key(exchange, symbol, interval)[1],
            "interval": cache_key(exchange, symbol, interval)[2],
            "saved_at": time.time(),
            "checksum": _checksum(clean),
            "source": src,
            "bars": clean,
        }
        tmp = path.with_suffix(path.suffix + f".{os.getpid()}.{threading.get_ident()}.tmp")
        lock = _file_lock(path)
        with lock:
            with open(tmp, "wb") as f:
                pickle.dump(payload, f, protocol=pickle.HIGHEST_PROTOCOL)
                f.flush()
                os.fsync(f.fileno())
            os.replace(tmp, path)
        with _MEM_LOCK:
            key = cache_key(exchange, symbol, interval)
            _MEM[key] = clean
            _MEM_SOURCE[key] = src
        return True
    except Exception as e:
        note_error("save_cached", e)
        _bump("write_fail")
        try:
            if "tmp" in locals() and tmp.exists():
                tmp.unlink(missing_ok=True)
        except OSError:
            pass
        return False


def cleanup_cache(now: float | None = None) -> dict:
    root = cache_dir()
    removed = 0
    kept_bytes = 0
    now = time.time() if now is None else float(now)
    if not root.exists():
        return {"removed": 0, "bytes": 0}
    files = [p for p in root.rglob("*.pkl") if p.is_file()]
    files.sort(key=lambda p: p.stat().st_mtime)
    for p in list(files):
        try:
            age = now - p.stat().st_mtime
            if age > MAX_AGE_SEC:
                p.unlink(missing_ok=True)
                removed += 1
                files.remove(p)
        except OSError:
            pass
    total = 0
    sized = []
    for p in files:
        try:
            sz = p.stat().st_size
        except OSError:
            continue
        sized.append((p, sz))
        total += sz
    for p, sz in sized:
        if total <= MAX_CACHE_BYTES:
            break
        try:
            p.unlink(missing_ok=True)
            removed += 1
            total -= sz
        except OSError:
            pass
    kept_bytes = max(0, total)
    return {"removed": removed, "bytes": kept_bytes}


def _tail(df: pd.DataFrame, limit: int) -> pd.DataFrame:
    if df is None or not len(df):
        return pd.DataFrame()
    n = max(1, int(limit))
    return df.tail(n).reset_index(drop=True)


def _splice(cached: pd.DataFrame, fresh: pd.DataFrame, interval: str) -> pd.DataFrame:
    parts = [x for x in (cached, fresh) if x is not None and len(x)]
    if not parts:
        return pd.DataFrame()
    merged = pd.concat(parts, ignore_index=True)
    return sanitize_bars(merged, interval)


def fetch_closed(
    exchange: str,
    symbol: str,
    interval: str,
    limit: int,
    *,
    full_fetch,
    incremental_fetch=None,
    now_ms: int | None = None,
) -> pd.DataFrame:
    """Return the latest `limit` closed bars, using incremental cache when safe."""
    iv = normalize_interval(interval)
    want = max(int(limit), 1)
    store_n = max(want, STORE_LIMIT.get(iv, want))
    now_ms = _now_ms() if now_ms is None else int(now_ms)

    def _source_now() -> str:
        return resolve_source(exchange, symbol)

    def _reject_spot(src: str) -> None:
        if src == SRC_SPOT:
            raise RuntimeError(f"{exchange} {symbol} {iv}: binance_spot klines refused")

    def _full() -> pd.DataFrame:
        df = full_fetch(store_n)
        src = _source_now()
        _reject_spot(src)
        _bump_source(src)
        clean = sanitize_bars(df, iv, now_ms=now_ms)
        if cache_enabled() and not live_bypass() and len(clean) and not has_gap(clean, iv):
            save_cached(exchange, symbol, iv, clean, now_ms=now_ms, source=src)
        return _tail(clean, want)

    if live_bypass() or not cache_enabled():
        if live_bypass():
            _bump("live")
        df = full_fetch(want)
        src = _source_now()
        _reject_spot(src)
        _bump_source(src)
        return _tail(sanitize_bars(df, iv, now_ms=now_ms), want)

    mem_key = cache_key(exchange, symbol, iv)
    with _MEM_LOCK:
        mem = _MEM.get(mem_key)
    cached = None
    if mem is not None and len(mem):
        try:
            cached = sanitize_bars(mem, iv, now_ms=now_ms)
            if has_gap(cached, iv):
                cached = None
            elif cached_source(exchange, symbol, iv) == SRC_SPOT:
                cached = None
        except Exception:
            cached = None
    if cached is None:
        cached = load_cached(exchange, symbol, iv)

    if cached is None or len(cached) < 2:
        _bump("full")
        return _full()

    expected = expected_latest_closed_open_ms(iv, now_ms=now_ms)
    last_open = int(cached["open_time"].iloc[-1])
    if last_open > expected:
        # Cached a bar that should still be open / clock jumped backward.
        _bump("fallback")
        return _full()

    if last_open == expected and len(cached) >= want:
        src = cached_source(exchange, symbol, iv) or _source_now()
        if src == SRC_SPOT:
            _bump("fallback")
            return _full()
        _bump("hits")
        _bump_source(src)
        with _MEM_LOCK:
            _MEM[mem_key] = cached
            _MEM_SOURCE[mem_key] = src
        return _tail(cached, want)

    # Need new bars, or cache shorter than requested window.
    try:
        start_ms = last_open  # overlap last closed bar to absorb late revisions
        if incremental_fetch is None:
            raise RuntimeError("no incremental fetcher")
        fresh = incremental_fetch(start_ms, store_n)
        fresh = sanitize_bars(fresh, iv, now_ms=now_ms)
        if fresh is None or not len(fresh):
            # Exchange has not published the just-closed bar yet: retry a full pull once.
            if last_open < expected:
                _bump("fallback")
                return _full()
            src = cached_source(exchange, symbol, iv) or _source_now()
            if src == SRC_SPOT:
                _bump("fallback")
                return _full()
            _bump("hits")
            _bump_source(src)
            return _tail(cached, want)
        spliced = _splice(cached, fresh, iv)
        if not len(spliced) or has_gap(spliced, iv):
            _bump("fallback")
            return _full()
        new_last = int(spliced["open_time"].iloc[-1])
        if new_last < expected:
            # Still missing the just-closed bar after incremental: full pull once.
            _bump("fallback")
            return _full()
        if len(spliced) < want and len(spliced) <= len(cached):
            _bump("fallback")
            return _full()
        src = _source_now()
        _reject_spot(src)
        save_cached(exchange, symbol, iv, spliced, now_ms=now_ms, source=src)
        _bump("incremental")
        _bump_source(src)
        return _tail(spliced, want)
    except Exception:
        _bump("fallback")
        return _full()


def fetch_binance_closed(symbol: str, interval: str, limit: int, *, live: bool = False) -> pd.DataFrame:
    import binance_data

    iv = normalize_interval(interval)

    def full(n: int) -> pd.DataFrame:
        df = binance_data.fetch(symbol, iv, n)
        src = binance_data.source_of(symbol)
        if src == binance_data.SRC_SPOT:
            raise RuntimeError(f"{symbol} {iv}: binance_spot klines refused")
        return df

    def incr(start_ms: int, n: int) -> pd.DataFrame:
        df = binance_data.fetch(symbol, iv, n, start_ms=int(start_ms))
        src = binance_data.source_of(symbol)
        if src == binance_data.SRC_SPOT:
            raise RuntimeError(f"{symbol} {iv}: binance_spot klines refused")
        return df

    if live:
        with live_mode():
            return fetch_closed("binance", symbol, iv, limit, full_fetch=full, incremental_fetch=incr)
    return fetch_closed("binance", symbol, iv, limit, full_fetch=full, incremental_fetch=incr)


def fetch_okx_closed(inst_id: str, interval: str, limit: int, *, live: bool = False) -> pd.DataFrame:
    import okx_market

    iv = normalize_interval(interval)
    bar = okx_bar(iv)

    def full(n: int) -> pd.DataFrame:
        return okx_market.fetch_okx_klines(inst_id, bar, n)

    def incr(start_ms: int, n: int) -> pd.DataFrame:
        return okx_market.fetch_okx_klines(inst_id, bar, n, start_ms=int(start_ms))

    if live:
        with live_mode():
            return fetch_closed("okx", inst_id, iv, limit, full_fetch=full, incremental_fetch=incr)
    return fetch_closed("okx", inst_id, iv, limit, full_fetch=full, incremental_fetch=incr)
