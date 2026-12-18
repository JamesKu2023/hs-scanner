#!/usr/bin/env python3
"""Lightweight intrabar first-neck-touch check for GitHub Actions wait loops.

Restores intrabar watchlist/ledger/tickets from ../state/scan_out/, runs one
intrabar_touch_notify.run_once(force=True) pass (which checks all short H&S and
long IHS structures in parallel and posts immediately via scan_runner.post_webhook
when a forming 15m bar crosses the neckline for the first time), and saves the
updated ledger/tickets back to ../state/scan_out/. Never places orders.
"""
from __future__ import annotations

import os
import shutil
import sys
import traceback
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
STATE_SCAN = ROOT / "state" / "scan_out"
LOCAL_SCAN = HERE / "scan_out"
TZ = ZoneInfo("Asia/Shanghai")

if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

FILES = (
    "intrabar_watchlist.json",
    "intrabar_touch_ledger.json",
    "intrabar_watch_tickets.json",
)


def log(msg: str) -> None:
    print(f"{datetime.now(TZ).strftime('%Y-%m-%d %H:%M:%S')} Asia/Shanghai [intrabar-watch] {msg}", flush=True)


def restore_intrabar_state() -> bool:
    LOCAL_SCAN.mkdir(parents=True, exist_ok=True)
    wl = STATE_SCAN / "intrabar_watchlist.json"
    if not wl.exists():
        return False
    for name in FILES:
        src = STATE_SCAN / name
        dst = LOCAL_SCAN / name
        if src.exists():
            shutil.copy2(src, dst)
    return True


def save_intrabar_state() -> None:
    STATE_SCAN.mkdir(parents=True, exist_ok=True)
    for name in ("intrabar_touch_ledger.json", "intrabar_watch_tickets.json"):
        src = LOCAL_SCAN / name
        if src.exists():
            shutil.copy2(src, STATE_SCAN / name)


def main() -> int:
    if not restore_intrabar_state():
        log("no intrabar_watchlist.json in state; skip")
        return 0
    try:
        import intrabar_touch_notify as ITN
        import scan_runner as SR

        can_push = (
            not SR.push_disabled()
            and bool(os.environ.get("HS_WEBHOOK_URL"))
            and bool(os.environ.get("HS_WEBHOOK_KEY"))
        )
        res = ITN.run_once(
            post_fn=(SR.post_webhook if can_push else None),
            quiet_fn=SR.is_quiet_hours,
            log=log,
            force=True,
        )
        save_intrabar_state()
        log(
            f"done n_touch={res.get('n_touch', 0)} n_events={res.get('n_events', 0)} "
            f"posted={res.get('posted', False)} errors={len(res.get('errors') or [])}"
        )
        return 0
    except Exception:
        log("error:\n" + traceback.format_exc())
        return 0  # never break the parent chain wait


if __name__ == "__main__":
    raise SystemExit(main())
