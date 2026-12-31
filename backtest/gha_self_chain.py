#!/usr/bin/env python3
"""GitHub Actions self-chain for the head-and-shoulders scanner.

One run scans, then asks GitHub to start the next run with the job's own
GITHUB_TOKEN. Official docs: workflow_dispatch and repository_dispatch are the
exceptions that still create a run when the caller is GITHUB_TOKEN.

This module does not send webhooks and does not change scan rules. The chain
workflow must keep HS_PUSH_DISABLED=1 and must not pass webhook secrets.

workflow_dispatch only starts a workflow whose file already exists on the
repository default branch. Until scan_chain.yml is on that branch, dispatch
returns 404 and the chain cannot be proven on GitHub.
"""
from __future__ import annotations

import json
import os
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

SH = ZoneInfo("Asia/Shanghai")
SLOT_MINUTES = 15
PUBLISH_LAG_SEC = 15
# One full slot plus the publish lag. A lower cap (the candidate used 12 minutes)
# wakes the next run before the 15m candle has closed.
MAX_SLEEP_SEC = 16 * 60
API_VERSION = "2026-03-10"
ACTIVE_STATUSES = ("queued", "pending", "waiting", "requested", "in_progress")
STOP_AFTER_MARK = "[stop_after=1]"
ROOT = Path(__file__).resolve().parent.parent
# Bounded retries for GitHub Actions list-runs. Dispatch already retries POST.
LIST_ATTEMPTS = 4
LIST_RETRY_DELAY_SEC = 1
TRANSIENT_HTTP = frozenset({429, 500, 502, 503, 504})


def _as_sh(now: datetime) -> datetime:
    if now.tzinfo is None:
        return now.replace(tzinfo=SH)
    return now.astimezone(SH)


def latest_closed_15m(now: datetime) -> datetime:
    """Open time of the latest fully closed 15m bar. Matches scan_runner.latest_closed_bar."""
    now = _as_sh(now)
    minute = (now.minute // SLOT_MINUTES) * SLOT_MINUTES
    floored = now.replace(minute=minute, second=0, microsecond=0)
    return floored - timedelta(minutes=SLOT_MINUTES)


def _parse_bar(text: str | None) -> datetime | None:
    if not text or not str(text).strip():
        return None
    raw = str(text).strip()
    for fmt in ("%Y-%m-%d %H:%M", "%Y-%m-%d %H:%M:%S"):
        try:
            return datetime.strptime(raw, fmt).replace(tzinfo=SH)
        except ValueError:
            continue
    return None


def fifteen_unscanned(now: datetime, last_bar_text: str | None) -> bool:
    last = _parse_bar(last_bar_text)
    latest = latest_closed_15m(now)
    return last is None or last < latest


def chain_sleep_seconds(now: datetime, *, chained: bool, unscanned: bool,
                        lag_sec: int = PUBLISH_LAG_SEC) -> int:
    """Seconds to wait before scanning.

    A self-chained run that already scanned the latest closed bar waits until
    45s after the next 15m close, so the exchange candle is published and the
    run does not spin. A catch-up (manual, heal, or a still-unscanned bar)
    scans now, unless the close is still inside the publish lag.
    """
    now = _as_sh(now)
    minute = (now.minute // SLOT_MINUTES) * SLOT_MINUTES
    boundary = now.replace(minute=minute, second=0, microsecond=0)
    lag_end = boundary + timedelta(seconds=lag_sec)
    next_lag_end = boundary + timedelta(minutes=SLOT_MINUTES, seconds=lag_sec)

    if unscanned and now < lag_end:
        target = lag_end
    elif not chained or unscanned:
        return 0
    else:
        target = next_lag_end

    sec = int((target - now).total_seconds())
    if sec < 0:
        return 0
    if sec > MAX_SLEEP_SEC:
        # Clock skew only. MAX is above a normal slot, so it cannot skip a close.
        return MAX_SLEEP_SEC
    return sec


def read_last_15m(path: Path | None = None) -> str | None:
    path = path or (ROOT / "state" / "last_bars.json")
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(data, dict):
        return None
    text = data.get("15m")
    return str(text) if text else None


def assert_push_disabled(env: dict | None = None) -> None:
    """Fail closed before a scan. Webhook env must be absent, not merely unused."""
    env = os.environ if env is None else env
    flag = str(env.get("HS_PUSH_DISABLED", "")).strip().lower()
    if flag not in {"1", "true", "yes"}:
        raise SystemExit("HS_PUSH_DISABLED is not set; refusing to scan")
    if str(env.get("HS_WEBHOOK_URL", "")).strip() or str(env.get("HS_WEBHOOK_KEY", "")).strip():
        raise SystemExit("webhook env is set; refusing to scan")


def http_request(method: str, url: str, token: str, payload: dict | None = None,
                 timeout: int = 30) -> tuple[int, str]:
    parsed = urllib.parse.urlparse(url)
    if parsed.scheme != "https" or parsed.netloc != "api.github.com":
        raise RuntimeError(f"refusing URL host {parsed.netloc!r}")
    data = None if payload is None else json.dumps(payload, default=str).encode("utf-8")
    req = urllib.request.Request(url, data=data, method=method)
    req.add_header("Accept", "application/vnd.github+json")
    req.add_header("Authorization", f"Bearer {token}")
    req.add_header("X-GitHub-Api-Version", API_VERSION)
    req.add_header("User-Agent", "hs-scan-chain")
    if data is not None:
        req.add_header("Content-Type", "application/json")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.status, resp.read().decode("utf-8", "replace")
    except urllib.error.HTTPError as exc:
        return exc.code, exc.read().decode("utf-8", "replace")


def _runs_url(repo: str, workflow: str, status: str) -> str:
    wf = urllib.parse.quote(workflow, safe="")
    return (f"https://api.github.com/repos/{repo}/actions/workflows/{wf}/runs"
            f"?status={status}&per_page=20")


def _truthy_one(value) -> bool:
    return str(value or "").strip() == "1"


def is_stop_after_run(run: dict | None) -> bool:
    """True when a workflow run is a one-off stop_after=1 verification/test.

    GitHub's /actions/workflows/{wf}/runs list does not return workflow_dispatch
    inputs. scan_chain.yml and stage-watch-fast.yml therefore stamp
    ``[stop_after=1]`` into run-name so display_title / name identify those
    runs with zero extra API calls. If a future payload includes stop_after
    (top-level or under inputs), that is honoured too.
    """
    if not isinstance(run, dict):
        return False
    if _truthy_one(run.get("stop_after")):
        return True
    inputs = run.get("inputs")
    if isinstance(inputs, dict) and _truthy_one(inputs.get("stop_after")):
        return True
    for key in ("display_title", "name", "displayTitle", "run_name"):
        if STOP_AFTER_MARK in str(run.get(key) or ""):
            return True
    return False


def blocks_another_dispatch(run: dict) -> bool:
    """Schedule ticks share the concurrency group but are not the successor.

    Counting a pending cron as the queued run made the chain skip dispatch,
    then the cron itself skipped and nothing was left to scan.

    One-off stop_after=1 runs also must not occupy the successor slot: a
    verification dispatch would otherwise make the production chain skip
    linking the next normal run and drop the 15m cadence.
    """
    if str(run.get("event") or "") == "schedule":
        return False
    if is_stop_after_run(run):
        return False
    return True


def _transient_http(code: int) -> bool:
    return int(code) in TRANSIENT_HTTP or 500 <= int(code) <= 599


def _list_runs_with_retries(request, url: str, token: str, sleep) -> tuple[int, str]:
    """GET one workflow-runs page, retrying timeouts and transient HTTP errors.

    ``http_request`` lets URLError/TimeoutError/OSError escape. A single 30s
    socket timeout on api.github.com used to crash dispatch before GITHUB_OUTPUT
    was written, which broke the self-chain until the fallback cron recovered.
    """
    delay = LIST_RETRY_DELAY_SEC
    last_error = ""
    last_code, last_body = 0, ""
    for attempt in range(1, LIST_ATTEMPTS + 1):
        try:
            code, body = request("GET", url, token, None)
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            last_error = f"{type(exc).__name__}: {exc}"
            print(f"[chain] list runs attempt {attempt} {last_error}", flush=True)
            if attempt < LIST_ATTEMPTS:
                sleep(delay)
                delay *= 2
                continue
            raise RuntimeError(f"list runs failed after retries ({last_error})") from exc
        last_code, last_body = int(code), str(body or "")
        if last_code == 200 or not _transient_http(last_code):
            return last_code, last_body
        last_error = f"HTTP {last_code}: {last_body[:200]}"
        print(f"[chain] list runs attempt {attempt} {last_error}", flush=True)
        if attempt < LIST_ATTEMPTS:
            sleep(delay)
            delay *= 2
    raise RuntimeError(f"list runs HTTP {last_code}: {last_body[:200]}")


def other_active_run_ids(request, *, repo: str, token: str, workflow: str,
                         run_id: str, sleep=time.sleep) -> list[int]:
    """Chain runs already queued or running, excluding this one.

    A second dispatch while one successor is waiting would stack runs in the
    concurrency queue and push the next real scan later than 15 minutes.
    Schedule runs are ignored: queue: max keeps them beside the successor,
    and they must not take the successor's slot.
    """
    mine = int(run_id or 0)
    found: list[int] = []
    for status in ACTIVE_STATUSES:
        code, body = _list_runs_with_retries(
            request, _runs_url(repo, workflow, status), token, sleep,
        )
        if code != 200:
            raise RuntimeError(f"list runs HTTP {code}: {body[:200]}")
        try:
            data = json.loads(body or "{}")
        except ValueError as exc:
            raise RuntimeError(f"list runs returned non-JSON (HTTP {code})") from exc
        for run in data.get("workflow_runs") or []:
            if not isinstance(run, dict) or not blocks_another_dispatch(run):
                continue
            rid = int(run.get("id") or 0)
            if rid and rid != mine and rid not in found:
                found.append(rid)
    return found


def dispatch_once(request, *, repo: str, token: str, workflow: str, ref: str) -> tuple[int, str]:
    url = f"https://api.github.com/repos/{repo}/actions/workflows/{urllib.parse.quote(workflow, safe='')}/dispatches"
    inputs = {"chain": "1", "stop_after": "0"}
    if workflow == "scan_chain.yml":
        inputs = {"force_15m": "0", "chain": "1", "stop_after": "0"}
    payload = {"ref": ref, "inputs": inputs}
    return request("POST", url, token, payload)


def dispatch_succeeded(code: int, body: str) -> bool:
    """workflow_dispatch is done on 204, or on 200 whose JSON names the new run.

    GitHub's documented response is 204 with an empty body. This repository's
    token currently gets HTTP 200 and a workflow_run_id. Treating that 200 as
    a failure made the chain retry and queue a run per attempt.
    """
    if code == 204:
        return True
    if code != 200:
        return False
    try:
        data = json.loads(body or "")
    except ValueError:
        return False
    if not isinstance(data, dict):
        return False
    return bool(data.get("workflow_run_id"))


def global_chain_stop(env: dict | None = None) -> bool:
    """HS_CHAIN_STOP=1 is the true kill switch: never dispatch a successor."""
    env = os.environ if env is None else env
    return str(env.get("HS_CHAIN_STOP", "")).strip() == "1"


def stop_after_requested(env: dict | None = None) -> bool:
    env = os.environ if env is None else env
    return str(env.get("STOP_AFTER", "")).strip() == "1"


def allow_break_chain(env: dict | None = None) -> bool:
    """Explicit opt-in to leave the production chain severed after stop_after=1."""
    env = os.environ if env is None else env
    for key in ("ALLOW_BREAK_CHAIN", "allow_break_chain"):
        if str(env.get(key, "")).strip() == "1":
            return True
    return False


def stop_requested(env: dict | None = None) -> bool:
    env = os.environ if env is None else env
    return stop_after_requested(env) or global_chain_stop(env)


def heal_requested(env: dict) -> bool:
    """Schedule reconnect. This run scans only when the chain is down."""
    return str(env.get("CHAIN_HEAL", "")).strip() == "1"


def set_scan_output(env: dict, scan: bool) -> None:
    """steps.chain.outputs.scan. Unset means the later steps still scan."""
    path = str(env.get("GITHUB_OUTPUT", "")).strip()
    if not path:
        return
    with open(path, "a", encoding="utf-8") as fh:
        fh.write(f"scan={'1' if scan else '0'}\n")


def _finish(env: dict, *, scan: bool, code: int) -> int:
    set_scan_output(env, scan)
    return code


def _dispatch_with_retries(request, *, repo: str, token: str, workflow: str, ref: str,
                           sleep, env: dict, heal: bool) -> int:
    delay = 1
    last = ""
    for attempt in range(1, 5):
        try:
            code, body = dispatch_once(request, repo=repo, token=token, workflow=workflow, ref=ref)
        except Exception as exc:  # noqa: BLE001 — network errors keep the chain retrying
            code, body = 0, f"{type(exc).__name__}"
        last = f"HTTP {code} {body[:180]}"
        print(f"[chain] dispatch attempt {attempt} {last}", flush=True)
        if dispatch_succeeded(code, body):
            print(f"[chain] next run dispatched ref={ref}", flush=True)
            return _finish(env, scan=True, code=0)
        if code == 200:
            print("[chain] dispatch HTTP 200 without workflow_run_id; not retrying", flush=True)
            return _finish(env, scan=True, code=1)
        if code == 404:
            print("[chain] dispatch HTTP 404: workflow_dispatch only runs after the workflow "
                  "file is on the default branch. This repository's default branch does not "
                  "have scan_chain.yml yet, so the chain cannot be started from a pull request.",
                  flush=True)
            return _finish(env, scan=True, code=1)
        if code == 422:
            print("[chain] dispatch rejected the inputs; not retrying", flush=True)
            return _finish(env, scan=True, code=1)
        if attempt < 4:
            sleep(delay)
            delay *= 2
    print(f"[chain] dispatch failed after retries ({last})", flush=True)
    return _finish(env, scan=True, code=1)


def cmd_dispatch(request=http_request, env: dict | None = None, sleep=time.sleep) -> int:
    env = os.environ if env is None else env
    heal = heal_requested(env)
    if global_chain_stop(env):
        print("[chain] HS_CHAIN_STOP=1; not dispatching", flush=True)
        # Global kill switch. stop_after still scans this run. A schedule tick must not start one.
        return _finish(env, scan=not heal, code=0)
    token = str(env.get("GITHUB_TOKEN", "")).strip()
    repo = str(env.get("GITHUB_REPOSITORY", "")).strip()
    ref = str(env.get("GITHUB_REF_NAME", "")).strip()
    workflow = str(env.get("WF_FILE", "")).strip() or "scan_chain.yml"
    run_id = str(env.get("GITHUB_RUN_ID", "")).strip()
    if stop_after_requested(env) and allow_break_chain(env):
        print("[chain] stop_after=1 with allow_break_chain=1; not dispatching", flush=True)
        return _finish(env, scan=not heal, code=0)
    if not token or not repo or not ref:
        print("[chain] missing GITHUB_TOKEN, GITHUB_REPOSITORY, or GITHUB_REF_NAME", flush=True)
        return _finish(env, scan=not heal, code=1)
    if repo.count("/") != 1:
        print(f"[chain] refusing repository {repo!r}", flush=True)
        return _finish(env, scan=not heal, code=1)
    try:
        active = other_active_run_ids(
            request, repo=repo, token=token, workflow=workflow, run_id=run_id, sleep=sleep,
        )
    except (RuntimeError, urllib.error.URLError, TimeoutError, OSError) as exc:
        # 404 here means the workflow file is not on the default branch yet.
        text = str(exc)
        if "HTTP 404" in text:
            print("[chain] workflow is not dispatchable (HTTP 404). "
                  "scan_chain.yml must be on the default branch before GITHUB_TOKEN "
                  "can start the next run. Not merged yet — chain cannot continue.", flush=True)
        else:
            print(f"[chain] could not list runs: {text}", flush=True)
        # A schedule tick that cannot see the queue must not scan over a live chain.
        # A stop_after=1 run that cannot list the queue also must not guess-dispatch.
        return _finish(env, scan=not heal, code=1)
    if stop_after_requested(env):
        # One-off verification: skip dispatch only when a normal production
        # successor already exists. Otherwise re-link chain=1, stop_after=0 so
        # the 15m cadence is not severed. HS_CHAIN_STOP=1 already returned above.
        if active:
            print(f"[chain] stop_after=1; normal run(s) already queued or active {active}; "
                  "not dispatching", flush=True)
            return _finish(env, scan=not heal, code=0)
        print("[chain] stop_after=1 and no normal successor; dispatching replacement "
              "chain=1 stop_after=0", flush=True)
        return _dispatch_with_retries(
            request, repo=repo, token=token, workflow=workflow, ref=ref,
            sleep=sleep, env=env, heal=heal,
        )
    if active:
        print(f"[chain] run(s) already queued or active {active}; not dispatching another", flush=True)
        if heal:
            print("[chain] schedule left the queued successor in place", flush=True)
        return _finish(env, scan=not heal, code=0)
    return _dispatch_with_retries(
        request, repo=repo, token=token, workflow=workflow, ref=ref,
        sleep=sleep, env=env, heal=heal,
    )


def cmd_wait(env: dict | None = None, sleep=time.sleep, now: datetime | None = None) -> int:
    env = os.environ if env is None else env
    chained = str(env.get("CHAINED", "0")).strip() == "1"
    clock = now or datetime.now(SH)
    last = read_last_15m(Path(env["HS_LAST_BARS_PATH"]) if env.get("HS_LAST_BARS_PATH") else None)
    unscanned = fifteen_unscanned(clock, last)
    sec = chain_sleep_seconds(clock, chained=chained, unscanned=unscanned)
    print(f"[chain] chained={int(chained)} unscanned={int(unscanned)} "
          f"last_15m={last or '-'} sleep={sec}s", flush=True)
    if sec > 0:
        want_stage = str(env.get("HS_CHAIN_STAGE_WATCH", "0")).strip() == "1"
        if want_stage:
            _sleep_with_stage_watch(
                sec,
                sleep,
                watch=_run_stage_watch_once,
            )
        else:
            sleep(sec)
    return 0


STAGE_WATCH_EVERY_SEC = 300
INTRABAR_WATCH_EVERY_SEC = 90


def _run_stage_watch_once() -> None:
    """T-72: hs-stage-watch's */5 cron never fired (0 schedule runs), so the chain runs the
    lightweight stage watch itself while it waits. Failures never break the chain."""
    import subprocess
    import sys as _sys
    try:
        rc = subprocess.run(
            [_sys.executable, str(Path(__file__).resolve().parent / "gha_stage_watch.py")],
            timeout=240,
        ).returncode
        print(f"[chain] stage-watch during wait rc={rc}", flush=True)
    except Exception as ex:  # noqa: BLE001
        print(f"[chain] stage-watch during wait failed: {type(ex).__name__}: {ex}", flush=True)


def _sleep_with_stage_watch(
    sec: int,
    sleep=time.sleep,
    every: int = STAGE_WATCH_EVERY_SEC,
    watch=_run_stage_watch_once,
    intrabar_watch=None,
    intrabar_every: int = INTRABAR_WATCH_EVERY_SEC,
) -> None:
    """Sleep `sec` seconds in total, running stage_watch every ~`every` s and
    optional intrabar_watch every ~`intrabar_every` s."""
    remaining = int(sec)
    if intrabar_watch is None:
        while remaining > 0:
            chunk = min(every, remaining)
            sleep(chunk)
            remaining -= chunk
            # Only skip at the very end (remaining == 0): the scan right after runs stage tracking.
            if remaining > 0 and watch is not None:
                watch()
        return

    since_stage = 0
    step = max(15, int(intrabar_every))
    while remaining > 0:
        chunk = min(step, remaining)
        # If this is the last chunk and it crosses the stage interval, run the stage watch
        # before it (e.g. sleep=351: at 270s, 270+81>=300) so the wait still gets ~5-min
        # stage tracking instead of deferring everything to the end.
        if (
            watch is not None
            and chunk == remaining
            and since_stage < every <= since_stage + remaining
        ):
            watch()
            since_stage = 0
        sleep(chunk)
        remaining -= chunk
        since_stage += chunk
        if remaining > 25:
            intrabar_watch()
        # Run once ~every seconds have passed even when little wait remains (e.g. sleep=351 with
        # 90s intrabar checks: at 270s since<300, at the end remaining=0). Only skip when the
        # wait is over, because the scan right after runs stage tracking immediately.
        if watch is not None and since_stage >= every and remaining > 0:
            watch()
            since_stage = 0


def cmd_guard(env: dict | None = None) -> int:
    assert_push_disabled(env)
    print("[chain] push gate ok: HS_PUSH_DISABLED set, webhook env empty", flush=True)
    return 0


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv if argv is None else argv)
    cmd = argv[1] if len(argv) > 1 else "dispatch"
    if cmd == "dispatch":
        return cmd_dispatch()
    if cmd == "wait":
        return cmd_wait()
    if cmd == "guard":
        return cmd_guard()
    print(f"unknown command {cmd}", flush=True)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
