"""Structured end-of-scan health check.

A failed check is reported after state has been saved. The GitHub chain must
already have dispatched the next run, and state commit / cache save must still
happen, before the workflow is marked red.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

HERE = Path(__file__).resolve().parent
HEALTH_PATH = HERE / "scan_out" / "health_check.json"

# After the www.binance.com futures fallback, a handful of misses can still be
# delisted / unpublished symbols. A large miss rate means the source path broke.
FETCH_FAIL_COUNT_MAX = 12
FETCH_FAIL_RATE_MAX = 0.12
# Pure scan step (not queue / not 15m wait). 15m-only rounds stay strict.
# Combined 1h/4h rounds, especially a cold cache that must build the library,
# get a wider cap so a healthy first fill is not marked red, while a hung scan
# still fails.
SCAN_SEC_15M_MAX = 180.0
SCAN_SEC_HTF_MAX = 360.0


def _read_json(path: Path) -> dict:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def _exchange_coverage(data: dict) -> dict:
    return {
        "okx_ok": data.get("okx_ok"),
        "okx_scanned": data.get("okx_scanned"),
        "binance_scanned": data.get("binance_scanned"),
        "okx_error": data.get("okx_error") or "",
    }


def coverage_warnings(coverage: dict | None) -> list[str]:
    """Non-fatal warnings when a core exchange side is skipped or scanned 0.

    These never enter `reasons` and never flip `ok`. Short OKX network jitter
    must not paint the whole chain red; existing fetch/time thresholds stay.
    """
    warnings: list[str] = []
    for tf, cov in (coverage or {}).items():
        if not isinstance(cov, dict):
            continue
        okx_ok = cov.get("okx_ok")
        okx_scanned = cov.get("okx_scanned")
        binance_scanned = cov.get("binance_scanned")
        err = cov.get("okx_error") or "-"
        if okx_ok is False:
            warnings.append(
                f"{tf} OKX side skipped or incomplete: okx_ok=False "
                f"okx_scanned={okx_scanned} error={err}"
            )
        elif okx_scanned is not None and int(okx_scanned or 0) == 0:
            warnings.append(f"{tf} OKX scanned=0")
        if binance_scanned is not None and int(binance_scanned or 0) == 0:
            warnings.append(f"{tf} Binance scanned=0")
    return warnings


SPOT_SOURCE = "binance_spot"
FUTURES_SOURCES = frozenset({"binance_fapi", "binance_fapi_web", "okx_perp_proxy", "okx_swap_proxy", "okx_swap"})


def _add_source_count(bucket: dict, src: str, n: int = 1) -> None:
    name = str(src or "").strip()
    if not name:
        return
    try:
        bucket[name] = int(bucket.get(name) or 0) + int(n or 0)
    except (TypeError, ValueError):
        bucket[name] = int(bucket.get(name) or 0)


def _ingest_binance_sources(bucket: dict, payload: dict) -> None:
    bd = payload.get("binance_data") if isinstance(payload, dict) else None
    srcs = bd.get("binance_sources") if isinstance(bd, dict) else None
    if not isinstance(srcs, dict):
        return
    for src, symbols in srcs.items():
        if isinstance(symbols, (list, tuple, set)):
            _add_source_count(bucket, src, len(symbols))
        else:
            try:
                _add_source_count(bucket, src, int(symbols or 0))
            except (TypeError, ValueError):
                _add_source_count(bucket, src, 1)


def collect_kline_sources(fetch_stats: dict | None = None, extra: dict | None = None) -> dict:
    """Merge fetch-side and cache-side source counters for this round."""
    fetch_counts: dict[str, int] = {}
    cache_counts: dict[str, int] = {}
    if isinstance(fetch_stats, dict):
        raw = fetch_stats.get("kline_sources")
        if isinstance(raw, dict):
            for src, n in raw.items():
                _add_source_count(fetch_counts, src, n)
        raw_fetch = fetch_stats.get("sources")
        if isinstance(raw_fetch, dict):
            for src, n in raw_fetch.items():
                _add_source_count(fetch_counts, src, n)
        _ingest_binance_sources(fetch_counts, fetch_stats)
    cache = None
    if isinstance(extra, dict):
        cache = extra.get("cache")
    if cache is None and isinstance(fetch_stats, dict):
        cache = fetch_stats.get("cache")
    if isinstance(cache, dict):
        raw_cache = cache.get("sources")
        if isinstance(raw_cache, dict):
            for src, n in raw_cache.items():
                _add_source_count(cache_counts, src, n)
    merged: dict[str, int] = {}
    for bucket in (fetch_counts, cache_counts):
        for src, n in bucket.items():
            _add_source_count(merged, src, n)
    return {"fetch": fetch_counts, "cache": cache_counts, "merged": merged}


def collect_fetch_stats() -> dict:
    out = {"failed": 0, "scanned": 0, "sources": [], "coverage": {}, "kline_sources": {}}
    p15 = HERE / "scan_out" / "signals.json"
    d15 = _read_json(p15)
    if d15:
        scanned = int(d15.get("binance_scanned") or 0) + int(d15.get("okx_scanned") or 0)
        pool = int(d15.get("pool_size") or 0)
        failed = max(0, pool - scanned) if pool else 0
        out["failed"] += failed
        out["scanned"] += scanned
        out["sources"].append({"tf": "15m", "failed": failed, "scanned": scanned, "pool": pool})
        out["coverage"]["15m"] = _exchange_coverage(d15)
        _ingest_binance_sources(out["kline_sources"], d15)
    for tf in ("1h", "4h"):
        d = _read_json(HERE / "scan_out" / "htf" / tf / "signals.json")
        if not d:
            continue
        scanned = int(d.get("binance_scanned") or 0) + int(d.get("okx_scanned") or 0)
        # HTF writer does not store pool_size; treat fail counter if present.
        failed = int(d.get("fail") or 0)
        out["failed"] += failed
        out["scanned"] += scanned
        out["sources"].append({"tf": tf, "failed": failed, "scanned": scanned})
        out["coverage"][tf] = _exchange_coverage(d)
        _ingest_binance_sources(out["kline_sources"], d)
    for tf, rel in (("15m", "ihs_long_signals.json"),
                    ("1h", "htf/1h/ihs_long_signals.json"),
                    ("4h", "htf/4h/ihs_long_signals.json")):
        d = _read_json(HERE / "scan_out" / rel)
        stats = d.get("stats") if isinstance(d.get("stats"), dict) else {}
        if not stats:
            continue
        failed = int(stats.get("failed") or 0)
        scanned = int(stats.get("scanned") or 0)
        out["failed"] += failed
        out["scanned"] += scanned
        out["sources"].append({"tf": f"ihs-{tf}", "failed": failed, "scanned": scanned})
    return out


def evaluate(*, scan_seconds: float, htf_tfs: list[str] | None = None,
             webhook_errors: list | None = None, fetch_stats: dict | None = None,
             extra: dict | None = None) -> dict:
    fetch_stats = fetch_stats or collect_fetch_stats()
    failed = int(fetch_stats.get("failed") or 0)
    scanned = int(fetch_stats.get("scanned") or 0)
    denom = max(1, failed + scanned)
    rate = failed / denom
    htf_tfs = list(htf_tfs or [])
    limit = SCAN_SEC_HTF_MAX if htf_tfs else SCAN_SEC_15M_MAX
    webhook_errors = list(webhook_errors or [])
    reasons = []
    if failed > FETCH_FAIL_COUNT_MAX or rate > FETCH_FAIL_RATE_MAX:
        reasons.append(
            f"kline fetch failures failed={failed} scanned={scanned} rate={rate:.3f} "
            f"(max_count={FETCH_FAIL_COUNT_MAX} max_rate={FETCH_FAIL_RATE_MAX})"
        )
    if float(scan_seconds) > limit:
        reasons.append(f"scan_seconds={scan_seconds:.1f} exceeds {limit:.0f}s")
    if webhook_errors:
        reasons.append(f"webhook errors={len(webhook_errors)}")
    source_report = collect_kline_sources(fetch_stats, extra)
    fetch_spot = int((source_report.get("fetch") or {}).get(SPOT_SOURCE) or 0)
    cache_spot = int((source_report.get("cache") or {}).get(SPOT_SOURCE) or 0)
    if fetch_spot or cache_spot:
        reasons.append(
            f"binance_spot kline source detected fetch={fetch_spot} cache={cache_spot}; "
            "futures scan must not use spot klines"
        )
    extra = extra if isinstance(extra, dict) else {}
    skipped_close_gate = bool(extra.get("skipped_close_gate"))
    scanned_tfs = extra.get("scanned_tfs")
    if scanned_tfs is None:
        scanned_tfs = (["15m"] if extra.get("need_15m") else []) + list(htf_tfs)
        if extra.get("need_15m") is None and not htf_tfs and not skipped_close_gate:
            scanned_tfs = None
    coverage = fetch_stats.get("coverage") if isinstance(fetch_stats, dict) else None
    if not skipped_close_gate:
        actually_scanned = True
        if extra.get("need_15m") is False and not htf_tfs:
            actually_scanned = False
        if actually_scanned and scanned == 0:
            reasons.append("scanned=0 after this round actually ran a scan")
        if isinstance(coverage, dict):
            for tf, cov in coverage.items():
                if scanned_tfs is not None and tf not in scanned_tfs:
                    continue
                if not isinstance(cov, dict):
                    continue
                binance_scanned = cov.get("binance_scanned")
                okx_scanned = cov.get("okx_scanned")
                okx_ok = cov.get("okx_ok")
                if binance_scanned is not None and int(binance_scanned or 0) == 0:
                    reasons.append(f"{tf} binance_scanned=0")
                if okx_ok is False and int(okx_scanned or 0) == 0:
                    reasons.append(f"{tf} okx_ok=False and okx_scanned=0")
                elif okx_scanned is not None and int(okx_scanned or 0) == 0 and okx_ok is not True:
                    reasons.append(f"{tf} okx_scanned=0")
    core_errors = extra.get("core_errors") or fetch_stats.get("core_errors") or []
    for err in core_errors:
        reasons.append(f"core substep error: {err}")
    stage_errors = extra.get("stage_followup_errors") or []
    if stage_errors:
        reasons.append(f"stage_followup errors={len(stage_errors)}")
    warnings = coverage_warnings(coverage)
    extra_warnings = extra.get("warnings") or []
    if extra_warnings:
        warnings.extend(str(w) for w in extra_warnings)
    if warnings:
        print("health warning: " + "; ".join(warnings), flush=True)
    report = {
        "ok": not reasons,
        "reasons": reasons,
        "warnings": warnings,
        "scan_seconds": round(float(scan_seconds), 2),
        "scan_seconds_limit": limit,
        "htf_tfs": htf_tfs,
        "fetch": {**fetch_stats, "fail_rate": round(rate, 4)},
        "kline_sources": source_report,
        "webhook_errors": webhook_errors,
        "push_disabled": os.environ.get("HS_PUSH_DISABLED", ""),
    }
    if extra:
        report["extra"] = extra
    try:
        import chain_watchdog as _CW
        fresh = _CW.freshness_summary()
        report["freshness"] = {
            "last_refresh_cst": fresh.get("last_refresh_cst"),
            "runs_24h": fresh.get("runs_24h"),
            "max_gap_min": fresh.get("max_gap_min"),
            "watchdog_status": fresh.get("watchdog_status"),
            "freshness_line": fresh.get("freshness_line"),
        }
    except Exception:  # noqa: BLE001 — freshness is self-proof only; never fail health
        report["freshness"] = {
            "last_refresh_cst": "",
            "runs_24h": None,
            "max_gap_min": None,
            "watchdog_status": "unavailable",
            "freshness_line": "",
        }
    report["ok"] = not reasons
    return report


def write_report(report: dict, path: Path | None = None) -> Path:
    path = path or HEALTH_PATH
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2, default=str) + "\n", encoding="utf-8")
    return path
