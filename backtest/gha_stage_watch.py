#!/usr/bin/env python
"""Lightweight high-frequency stage-tracking watcher for GitHub Actions (notify only, never places orders).

Runs every ~5 minutes via .github/workflows/stage_watch.yml:
1. Restores stage_tracking state (and intrabar_watch_tickets.json) from ../state;
2. Checks STF.list_active_tickets(); if empty, exits 0 immediately (0 API calls, no commit);
3. Otherwise runs stage_tracking_followup.run_followup() only for active tickets and copies
   updated stage_tracking state back to ../state for workflow commit.
"""
from __future__ import annotations

import argparse
import os
import shutil
import sys
import traceback
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
STATE = ROOT / "state"
TZ = ZoneInfo("Asia/Shanghai")
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

MAPPED_FILES = [
    ("stage_tracking/stage_tracking_followup_state.json", "notify_runtime/stage_tracking_followup_state.json"),
    ("stage_tracking/stage_tracking_cutover.json", "notify_runtime/stage_tracking_cutover.json"),
]
READONLY_AUX_FILES = [
    ("scan_out/intrabar_watch_tickets.json", "scan_out/intrabar_watch_tickets.json"),
]


def log(msg: str) -> None:
    print(f"{datetime.now(TZ).strftime('%Y-%m-%d %H:%M:%S')} Asia/Shanghai [stage-watch] {msg}", flush=True)


def restore_stage_state() -> None:
    for state_rel, local_rel in MAPPED_FILES + READONLY_AUX_FILES:
        src = STATE / state_rel
        if src.exists():
            dst = HERE / local_rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            if dst.parent.name == "notify_runtime":
                os.chmod(dst.parent, 0o700)
            shutil.copy2(src, dst)


def save_stage_state() -> None:
    for state_rel, local_rel in MAPPED_FILES:
        src = HERE / local_rel
        if src.exists():
            dst = STATE / state_rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)


def run_watch(*, dry_run: bool = False, push_disabled: bool | None = None, post_fn=None) -> dict:
    restore_stage_state()
    import stage_tracking_followup as STF

    active = STF.list_active_tickets()
    if not active:
        log("no active tickets; fast exit (0 fetches, no state change)")
        return {"active": 0, "skipped_idle": True}

    summary_list = [f"{x.get('exchange')}:{x.get('symbol')}:{x.get('tf')}:{x.get('side', 'short')}" for x in active]
    log(f"active tickets ({len(active)}): {', '.join(summary_list)}")

    if push_disabled is None:
        push_disabled = os.environ.get("HS_PUSH_DISABLED", "0") == "1"

    fn = post_fn
    if fn is None and not dry_run and not push_disabled:
        import scan_runner as SR
        fn = SR._post_webhook_http

    rep = STF.run_followup(
        log=log,
        enqueue=not dry_run,
        dry_report_only=dry_run,
        wake=(not dry_run and not push_disabled),
        post_fn=fn,
    )
    if not dry_run:
        save_stage_state()
    rep["active"] = len(active)
    rep["skipped_idle"] = False
    return rep


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Lightweight stage-tracking watcher for GitHub Actions")
    ap.add_argument("--dry-run", action="store_true", help="Evaluate without enqueue/wake/state commit")
    args = ap.parse_args(argv)
    dry_run = bool(args.dry_run or os.environ.get("HS_STAGE_WATCH_DRY_RUN", "0") == "1")
    try:
        rep = run_watch(dry_run=dry_run)
        log(
            f"done active={rep.get('active')} idle={rep.get('skipped_idle')} "
            f"new={len(rep.get('new_candidates') or [])} wakes={len(rep.get('wakes') or [])} "
            f"errors={len(rep.get('errors') or [])} dry_run={dry_run}"
        )
        return 0
    except Exception:
        log("stage-watch crashed:\n" + traceback.format_exc())
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
