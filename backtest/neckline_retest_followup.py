"""Compatibility wrapper: post-break stage tracking (includes neckline retest).

scan_runner imports neckline_retest_followup.run_followup. Implementation lives in
stage_tracking_followup.py so three-close / fib / retest-success share one bar fetch.
"""
from __future__ import annotations

from stage_tracking_followup import run_followup  # noqa: F401

if __name__ == "__main__":
    import argparse, json
    a = argparse.ArgumentParser()
    a.add_argument("--dry-report-only", action="store_true")
    a.add_argument("--no-enqueue", action="store_true")
    a.add_argument("--no-wake", action="store_true")
    args = a.parse_args()
    rep = run_followup(enqueue=not args.no_enqueue and not args.dry_report_only,
                       dry_report_only=args.dry_report_only, wake=not args.no_wake)
    print(json.dumps({k: rep[k] for k in rep if k != "results"}, ensure_ascii=False, indent=2, default=str))
