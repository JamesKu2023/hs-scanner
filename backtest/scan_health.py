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


def collect_fetch_stats() -> dict:
    out = {"failed": 0, "scanned": 0, "sources": []}
    p15 = HERE / "scan_out" / "signals.json"
    d15 = _read_json(p15)
    if d15:
        scanned = int(d15.get("binance_scanned") or 0) + int(d15.get("okx_scanned") or 0)
        pool = int(d15.get("pool_size") or 0)
        failed = max(0, pool - scanned) if pool else 0
        out["failed"] += failed
        out["scanned"] += scanned
        out["sources"].append({"tf": "15m", "failed": failed, "scanned": scanned, "pool": pool})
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
    report = {
        "ok": not reasons,
        "reasons": reasons,
        "scan_seconds": round(float(scan_seconds), 2),
        "scan_seconds_limit": limit,
        "htf_tfs": htf_tfs,
        "fetch": {**fetch_stats, "fail_rate": round(rate, 4)},
        "webhook_errors": webhook_errors,
        "push_disabled": os.environ.get("HS_PUSH_DISABLED", ""),
    }
    if extra:
        report["extra"] = extra
    return report


def write_report(report: dict, path: Path | None = None) -> Path:
    path = path or HEALTH_PATH
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return path
