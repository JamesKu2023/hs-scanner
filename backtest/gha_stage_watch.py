#!/usr/bin/env python
"""Lightweight high-frequency stage-tracking watcher for GitHub Actions (notify only, never places orders).

Supports both single-shot mode (used by scan_chain.yml / manual runs) and high-frequency
loop mode (used by .github/workflows/stage-watch-fast.yml):
1. Restores stage_tracking state from ../state;
2. Checks STF.list_active_tickets(); if empty, exits/sleeps idle with 0 exchange requests and 0 commits;
3. Otherwise runs stage_tracking_followup.run_followup() only for active tickets (TF + LTF + forming bar + ticker)
   and copies updated stage_tracking state back to ../state for workflow commit/merge.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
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
READONLY_AUX_FILES: list[tuple[str, str]] = []
STATE_REL = "state/stage_tracking/stage_tracking_followup_state.json"
IDEM_REL = "state/notify_idempotency.json"
LEDGER_REL = "state/review_ledger.jsonl"
ALLOWED_STATE_PATHS = ("state/stage_tracking/", "state/notify_idempotency.json", "state/review_ledger.jsonl")
DISALLOWED_PATH_MARKERS = ("webhook", "secret", ".env", "sqlite", "box_push", "notify_runtime")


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


def _file_sha256(p: Path) -> str:
    if not p.exists():
        return ""
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _git(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        ["git", *args], cwd=str(ROOT), text=True, capture_output=True, check=False,
    )


def _merge_with_remote_state(branch: str) -> None:
    """Merge local state/stage_tracking_followup_state.json with origin/<branch> without dropping either side."""
    local_p = ROOT / STATE_REL
    res = _git("show", f"origin/{branch}:{STATE_REL}")
    if res.returncode != 0 or not res.stdout.strip():
        return
    if not local_p.exists():
        local_p.parent.mkdir(parents=True, exist_ok=True)
        local_p.write_text(res.stdout, encoding="utf-8")
        return
    import merge_stage_state as MSS
    with tempfile.NamedTemporaryFile("w", suffix=".json", encoding="utf-8", delete=False) as tf:
        tf.write(res.stdout)
        tmp_p = Path(tf.name)
    try:
        MSS.main(["merge_stage_state.py", str(local_p), str(tmp_p)])
    finally:
        tmp_p.unlink(missing_ok=True)


def git_pull_latest_state(branch: str = "main") -> None:
    """Fetch latest remote state/stage_tracking, merging stage state safely."""
    fr = _git("fetch", "-q", "--no-tags", "origin", branch)
    if fr.returncode != 0:
        log(f"git fetch origin/{branch} failed (rc={fr.returncode}); continuing with local state")
        return
    _merge_with_remote_state(branch)
    for rel in (
        "state/stage_tracking/stage_tracking_cutover.json",
    ):
        _git("checkout", f"origin/{branch}", "--", rel)
    _merge_remote_idempotency(branch)
    _merge_remote_review_ledger(branch)


def _jsonl_lines(text: str) -> list[str]:
    return [ln for ln in (text or "").splitlines() if ln.strip()]


def _review_ledger_canonical_key(line: str) -> str | None:
    """review_ledger.py has no merge helper; notification_id is the delivery identity when present."""
    try:
        obj = json.loads(line)
    except Exception:  # noqa: BLE001
        return None
    if isinstance(obj, dict) and obj.get("notification_id"):
        return f"nid:{obj.get('notification_id')}"
    return None


def merge_review_ledger_jsonl(base_text: str, extra_text: str) -> str:
    """Union JSONL receipts: keep base order, append unseen extra lines, drop exact/canonical duplicates."""
    seen_lines: set[str] = set()
    seen_keys: set[str] = set()
    out: list[str] = []
    for blob in (base_text, extra_text):
        for ln in _jsonl_lines(blob):
            if ln in seen_lines:
                continue
            key = _review_ledger_canonical_key(ln)
            if key and key in seen_keys:
                continue
            seen_lines.add(ln)
            if key:
                seen_keys.add(key)
            out.append(ln)
    return ("\n".join(out) + "\n") if out else ""


def _write_review_ledger(text: str) -> None:
    local_p = ROOT / LEDGER_REL
    local_p.parent.mkdir(parents=True, exist_ok=True)
    local_p.write_text(text, encoding="utf-8")


def _merge_remote_review_ledger(branch: str) -> None:
    """Union local review_ledger.jsonl with origin so scan-chain and fast-watch cannot drop receipts."""
    local_p = ROOT / LEDGER_REL
    res = _git("show", f"origin/{branch}:{LEDGER_REL}")
    remote_text = res.stdout if res.returncode == 0 else ""
    local_text = local_p.read_text(encoding="utf-8") if local_p.exists() else ""
    if not remote_text.strip() and not local_text.strip():
        return
    merged = merge_review_ledger_jsonl(remote_text, local_text)
    current = local_text if local_text.endswith("\n") or not local_text else local_text + "\n"
    if merged != current:
        _write_review_ledger(merged)


def _remerge_review_ledger_after_rebase(branch: str, snapshot: str) -> None:
    """Union the pre-rebase local JSONL with the post-rebase file and origin, then amend if needed."""
    local_p = ROOT / LEDGER_REL
    current = local_p.read_text(encoding="utf-8") if local_p.exists() else ""
    merged = merge_review_ledger_jsonl(current, snapshot)
    if merged != (current if current.endswith("\n") or not current else current + "\n"):
        _write_review_ledger(merged)
    _merge_remote_review_ledger(branch)
    if local_p.exists() and _git("diff", "--quiet", "--", LEDGER_REL).returncode != 0:
        _git("add", "--", LEDGER_REL)
        _git("commit", "-q", "--amend", "--no-edit")


def _state_path_allowed(path: str) -> bool:
    if not path.startswith(ALLOWED_STATE_PATHS):
        return False
    low = path.lower()
    return not any(bad in low for bad in DISALLOWED_PATH_MARKERS)


def _status_short_paths(short_status: str) -> list[str]:
    paths: list[str] = []
    for line in (short_status or "").splitlines():
        if len(line) < 4:
            continue
        rest = line[3:]
        if " -> " in rest:
            rest = rest.split(" -> ", 1)[1]
        paths.append(rest.strip().strip('"'))
    return paths


def _log_unexpected_dirty_tracked() -> None:
    """Refuse to hide unexpected dirt: log it, never commit secrets/sqlite/notify_runtime."""
    st = _git("status", "--short", "--untracked-files=no")
    unexpected = [p for p in _status_short_paths(st.stdout) if p and not _state_path_allowed(p)]
    if unexpected:
        log("unexpected dirty tracked files before git pull --rebase; refusing to commit disallowed paths")
        log((st.stdout or "").strip() or "(git status --short empty)")


def _merge_remote_idempotency(branch: str) -> None:
    """Union the shared notify ledger with origin so scan-chain and fast-watch cannot double-push."""
    rel = "state/notify_idempotency.json"
    local_p = ROOT / rel
    res = _git("show", f"origin/{branch}:{rel}")
    if res.returncode != 0 or not res.stdout.strip():
        return
    remote_p = ROOT / "state" / ".notify_idempotency.remote.json"
    try:
        remote_p.write_text(res.stdout, encoding="utf-8")
        import notify_idempotency as NI
        if local_p.exists():
            NI.merge_files(local_p, remote_p)
        else:
            local_p.parent.mkdir(parents=True, exist_ok=True)
            local_p.write_text(res.stdout, encoding="utf-8")
    finally:
        remote_p.unlink(missing_ok=True)


def _remerge_idempotency_after_rebase(branch: str, snapshot: str) -> None:
    """Union the pre-rebase local ledger with the post-rebase file and origin, then amend if needed."""
    local_p = ROOT / IDEM_REL
    import notify_idempotency as NI
    if snapshot.strip():
        snap_p = ROOT / "state" / ".notify_idempotency.local.json"
        try:
            snap_p.parent.mkdir(parents=True, exist_ok=True)
            snap_p.write_text(snapshot, encoding="utf-8")
            if local_p.exists():
                NI.merge_files(local_p, snap_p)
            else:
                local_p.parent.mkdir(parents=True, exist_ok=True)
                local_p.write_text(snapshot, encoding="utf-8")
        finally:
            snap_p.unlink(missing_ok=True)
    _merge_remote_idempotency(branch)
    if local_p.exists() and _git("diff", "--quiet", "--", IDEM_REL).returncode != 0:
        _git("add", "--", IDEM_REL)
        _git("commit", "-q", "--amend", "--no-edit")


def state_files_changed(
    before_stage: str,
    after_stage: str,
    before_idem: str,
    after_idem: str,
    before_ledger: str = "",
    after_ledger: str = "",
) -> bool:
    """True when stage state, the shared notify ledger, or the review ledger changed this round."""
    return (
        before_stage != after_stage
        or before_idem != after_idem
        or before_ledger != after_ledger
    )


def git_commit_and_push_state(branch: str = "main") -> bool:
    """Commit stage_tracking, notify_idempotency, and review_ledger with merge protection and 3x rebase retry."""
    _git("config", "user.name", "hs-scanner-bot")
    _git("config", "user.email", "41898282+github-actions[bot]@users.noreply.github.com")
    _git("fetch", "-q", "--no-tags", "origin", branch)
    _merge_with_remote_state(branch)
    _merge_remote_idempotency(branch)
    _merge_remote_review_ledger(branch)
    add_paths = ["state/stage_tracking", "state/notify_idempotency.json"]
    if (ROOT / LEDGER_REL).exists():
        add_paths.append(LEDGER_REL)
    _git("add", "--", *add_paths)
    staged = _git("diff", "--cached", "--name-only").stdout.splitlines()
    if not staged:
        return True
    for p in staged:
        if not _state_path_allowed(p):
            log(f"refusing to commit unexpected path: {p}")
            _git("reset", "-q")
            return False
    ts_label = datetime.now(TZ).strftime("%m-%d %H:%M")
    cr = _git("commit", "-q", "-m", f"stage-watch-fast {ts_label} Asia/Shanghai [skip ci]")
    if cr.returncode != 0:
        log(f"git commit failed: {cr.stderr.strip()[:160]}")
        return False
    for attempt in range(1, 4):
        # -X theirs keeps the remote ledger on conflict and would drop keys this
        # run just wrote. Snapshot first, then union the snapshot back after rebase.
        idem_snapshot = ""
        idem_path = ROOT / IDEM_REL
        if idem_path.exists():
            idem_snapshot = idem_path.read_text(encoding="utf-8")
        ledger_snapshot = ""
        ledger_path = ROOT / LEDGER_REL
        if ledger_path.exists():
            ledger_snapshot = ledger_path.read_text(encoding="utf-8")
        _log_unexpected_dirty_tracked()
        pr = _git("pull", "-q", "--rebase", "-X", "theirs", "origin", branch)
        if pr.returncode == 0:
            _merge_with_remote_state(branch)
            if _git("diff", "--quiet", "--", STATE_REL).returncode != 0:
                _git("add", "--", STATE_REL)
                _git("commit", "-q", "--amend", "--no-edit")
            _remerge_idempotency_after_rebase(branch, idem_snapshot)
            _remerge_review_ledger_after_rebase(branch, ledger_snapshot)
            push = _git("push", "-q", "origin", f"HEAD:{branch}")
            if push.returncode == 0:
                log(f"state pushed to origin/{branch} (attempt={attempt})")
                return True
            log(f"git push attempt {attempt} failed: {push.stderr.strip()[:160]}")
        else:
            log(f"git pull --rebase attempt {attempt} failed: {pr.stderr.strip()[:160]}")
            _git("rebase", "--abort")
        time.sleep(3)
    log("state push failed after 3 tries")
    return False


def run_watch(*, dry_run: bool = False, push_disabled: bool | None = None, post_fn=None) -> dict:
    restore_stage_state()
    import stage_tracking_followup as STF

    active = STF.list_active_tickets()
    pool_live = False
    try:
        import prebreak_watch_pool as PWP
        pool_live = PWP.pool_nonempty()
    except Exception as _pwp_ex:
        log(f"[ERROR] prebreak pool probe failed err={type(_pwp_ex).__name__}: {_pwp_ex}")
    if not active and not pool_live:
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

    # Unique stage-tracking webhook sender: always evaluate the full stage set.
    rep = STF.run_followup(
        log=log,
        enqueue=not dry_run,
        dry_report_only=dry_run,
        wake=(not dry_run and not push_disabled),
        post_fn=fn,
        first_valid_break_only=False,
    )
    if not dry_run:
        save_stage_state()
    rep["active"] = len(active)
    rep["skipped_idle"] = False
    return rep


def run_watch_loop(
    *,
    duration_sec: int = 600,
    interval_sec: int = 60,
    idle_interval_sec: int = 300,
    dry_run: bool = False,
    git_sync: bool = False,
    branch: str = "main",
    sleep_fn=time.sleep,
) -> dict:
    """High-frequency loop for stage-watch-fast.yml: polls active tickets every ~60s, backs off when idle."""
    start = time.monotonic()
    rounds = 0
    total_new = 0
    total_wakes = 0
    state_path = ROOT / STATE_REL

    while True:
        rounds += 1
        t0 = time.monotonic()
        if git_sync and not dry_run:
            git_pull_latest_state(branch)
        before_hash = _file_sha256(state_path)
        before_idem = _file_sha256(ROOT / IDEM_REL)
        before_ledger = _file_sha256(ROOT / LEDGER_REL)
        rep = run_watch(dry_run=dry_run)
        elapsed = time.monotonic() - t0
        n_new = len(rep.get("new_candidates") or [])
        n_wakes = len(rep.get("wakes") or [])
        total_new += n_new
        total_wakes += n_wakes
        log(
            f"round={rounds} elapsed={elapsed:.1f}s active={rep.get('active')} "
            f"idle={rep.get('skipped_idle')} new={n_new} wakes={n_wakes} "
            f"errors={len(rep.get('errors') or [])} dry_run={dry_run}"
        )
        after_hash = _file_sha256(state_path)
        after_idem = _file_sha256(ROOT / IDEM_REL)
        after_ledger = _file_sha256(ROOT / LEDGER_REL)
        if git_sync and not dry_run and state_files_changed(
            before_hash, after_hash, before_idem, after_idem, before_ledger, after_ledger
        ):
            git_commit_and_push_state(branch)

        spent = time.monotonic() - start
        remaining = duration_sec - spent
        if remaining <= 15:
            break
        wait = idle_interval_sec if rep.get("skipped_idle") else interval_sec
        if rep.get("skipped_idle") and remaining < wait:
            log(f"idle and remaining={remaining:.0f}s < idle_interval={wait}s; exiting early")
            break
        sleep_s = max(1.0, min(float(wait), remaining))
        sleep_fn(sleep_s)

    return {"rounds": rounds, "total_new": total_new, "total_wakes": total_wakes}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Lightweight stage-tracking watcher for GitHub Actions")
    ap.add_argument("--dry-run", action="store_true", help="Evaluate without enqueue/wake/state commit")
    ap.add_argument("--loop", action="store_true", help="Run high-frequency watch loop")
    ap.add_argument("--duration-sec", type=int, default=600, help="Total loop duration in seconds (default 600)")
    ap.add_argument("--interval-sec", type=int, default=60, help="Active poll interval in seconds (default 60)")
    ap.add_argument("--idle-interval-sec", type=int, default=300, help="Idle poll interval in seconds (default 300)")
    ap.add_argument("--git-sync", action="store_true", help="Pull latest state each round and push changes immediately")
    ap.add_argument("--branch", default=os.environ.get("GITHUB_REF_NAME") or "main", help="Git branch for --git-sync")
    args = ap.parse_args(argv)
    dry_run = bool(args.dry_run or os.environ.get("HS_STAGE_WATCH_DRY_RUN", "0") == "1")
    try:
        if args.loop:
            summary = run_watch_loop(
                duration_sec=max(1, int(args.duration_sec)),
                interval_sec=max(15, int(args.interval_sec)),
                idle_interval_sec=max(60, int(args.idle_interval_sec)),
                dry_run=dry_run,
                git_sync=bool(args.git_sync),
                branch=args.branch,
            )
            log(f"loop finished rounds={summary['rounds']} total_new={summary['total_new']} total_wakes={summary['total_wakes']}")
            return 0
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
