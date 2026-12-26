#!/usr/bin/env python3
"""Independent primary-chain liveness watchdog and auto-heal.

Runs from hs-stage-watch-fast every ~10 minutes, even when no tickets are
active. Inspects 15m scan freshness and scan_chain.yml GitHub Actions runs.
When HS_CHAIN_STOP is not set and either no normal (non-stop_after=1) chain
run is queued/in progress, or the latest 15m scan is stale by more than 20
minutes, dispatches a normal replacement (chain=1, force_15m=0, stop_after=0).

Never raises into the caller workflow. Never logs secrets. GitHub API or
Telegram failures degrade to a recorded status; they do not fail the scan.
"""
from __future__ import annotations

import json
import os
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import gha_self_chain as CH  # noqa: E402

SH = ZoneInfo("Asia/Shanghai")
STATE_PATH = ROOT / "state" / "chain_watchdog_state.json"
LAST_BARS_PATH = ROOT / "state" / "last_bars.json"
SIGNALS_PATH = HERE / "scan_out" / "signals.json"
STATE_SIGNALS_PATH = ROOT / "state" / "scan_out" / "signals.json"
STALE_MINUTES = 20
WORKFLOW = "scan_chain.yml"
HEAL_INPUTS = {"force_15m": "0", "chain": "1", "stop_after": "0"}
ALERT_AFTER_FAILURES = 2
CST_FMT = "%Y-%m-%d %H:%M"


def _now(now: datetime | None = None) -> datetime:
    if now is None:
        return datetime.now(SH)
    if now.tzinfo is None:
        return now.replace(tzinfo=SH)
    return now.astimezone(SH)


def _fmt_cst(dt: datetime | None) -> str:
    if dt is None:
        return ""
    return _now(dt).strftime(CST_FMT)


def _parse_cst(text) -> datetime | None:
    raw = str(text or "").strip()
    if not raw:
        return None
    raw = raw.replace("T", " ").replace(" CST", "").replace(" Asia/Shanghai", "")
    for fmt in ("%Y-%m-%d %H:%M:%S", "%Y-%m-%d %H:%M"):
        try:
            return datetime.strptime(raw[:19] if fmt.endswith("%S") else raw[:16], fmt).replace(tzinfo=SH)
        except ValueError:
            continue
    try:
        dt = datetime.fromisoformat(str(text).replace("Z", "+00:00"))
        return dt.replace(tzinfo=SH) if dt.tzinfo is None else dt.astimezone(SH)
    except ValueError:
        return None


def _read_json(path: Path) -> dict:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def load_state(path: Path | None = None) -> dict:
    return _read_json(path or STATE_PATH)


def save_state(data: dict, path: Path | None = None) -> Path:
    dest = path or STATE_PATH
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(data, ensure_ascii=False, indent=2, default=str) + "\n", encoding="utf-8")
    return dest


def last_15m_refresh(now: datetime | None = None, *, last_bars_path: Path | None = None,
                     signals_path: Path | None = None) -> datetime | None:
    """Best-effort wall time of the latest 15m scan refresh."""
    clock = _now(now)
    candidates: list[datetime] = []
    for path in (signals_path, SIGNALS_PATH, STATE_SIGNALS_PATH):
        if path is None:
            continue
        data = _read_json(path)
        for key in ("asof_shanghai", "scan_time", "last_scan_completed_shanghai", "updated_shanghai"):
            parsed = _parse_cst(data.get(key))
            if parsed is not None:
                candidates.append(parsed)
                break
        last_bar = _parse_cst(data.get("last_bar_shanghai"))
        if last_bar is not None:
            # last_bar is the open of the scanned 15m candle; the scan itself
            # lands shortly after that candle closes.
            candidates.append(last_bar + timedelta(minutes=15))
    bars = _read_json(last_bars_path or LAST_BARS_PATH)
    last_15 = _parse_cst(bars.get("15m"))
    if last_15 is not None:
        candidates.append(last_15 + timedelta(minutes=15))
    if not candidates:
        for path in (last_bars_path or LAST_BARS_PATH, STATE_PATH):
            try:
                mtime = datetime.fromtimestamp(path.stat().st_mtime, tz=SH)
                candidates.append(mtime)
            except OSError:
                continue
    if not candidates:
        return None
    latest = max(candidates)
    if latest > clock + timedelta(minutes=5):
        return clock
    return latest


def scan_is_stale(now: datetime | None = None, *, last_refresh: datetime | None = None,
                  stale_minutes: int = STALE_MINUTES) -> bool:
    clock = _now(now)
    refresh = last_refresh if last_refresh is not None else last_15m_refresh(clock)
    if refresh is None:
        return True
    return (clock - refresh) > timedelta(minutes=stale_minutes)


def _parse_github_ts(text: str | None) -> datetime | None:
    raw = str(text or "").strip()
    if not raw:
        return None
    try:
        dt = datetime.fromisoformat(raw.replace("Z", "+00:00"))
    except ValueError:
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(SH)


def list_workflow_runs(request, *, repo: str, token: str, workflow: str = WORKFLOW,
                       per_page: int = 50) -> list[dict]:
    wf = workflow
    url = (f"https://api.github.com/repos/{repo}/actions/workflows/{wf}/runs"
           f"?per_page={int(per_page)}")
    code, body = request("GET", url, token, None)
    if code != 200:
        raise RuntimeError(f"list runs HTTP {code}: {str(body)[:200]}")
    try:
        data = json.loads(body or "{}")
    except ValueError as exc:
        raise RuntimeError("list runs returned non-JSON") from exc
    runs = data.get("workflow_runs") if isinstance(data, dict) else None
    return [r for r in (runs or []) if isinstance(r, dict)]


def classify_runs(runs: list[dict], *, now: datetime | None = None,
                  exclude_run_id: str | int | None = None) -> dict:
    clock = _now(now)
    mine = int(exclude_run_id or 0)
    active_normal: list[int] = []
    stamps: list[datetime] = []
    cutoff = clock - timedelta(hours=24)
    for run in runs:
        rid = int(run.get("id") or 0)
        if mine and rid == mine:
            continue
        if not CH.blocks_another_dispatch(run):
            continue
        status = str(run.get("status") or "")
        if status in CH.ACTIVE_STATUSES and rid:
            active_normal.append(rid)
        created = _parse_github_ts(run.get("created_at") or run.get("run_started_at"))
        if created is not None and created >= cutoff:
            stamps.append(created)
    stamps.sort()
    max_gap = 0.0
    if len(stamps) >= 2:
        for a, b in zip(stamps, stamps[1:]):
            max_gap = max(max_gap, (b - a).total_seconds() / 60.0)
    elif len(stamps) == 1:
        max_gap = max(0.0, (clock - stamps[0]).total_seconds() / 60.0)
    return {
        "active_normal_ids": active_normal,
        "has_normal_active": bool(active_normal),
        "runs_24h": len(stamps),
        "max_gap_min": int(round(max_gap)) if stamps else None,
        "latest_run_cst": _fmt_cst(stamps[-1]) if stamps else "",
    }


def format_freshness_line(summary: dict | None) -> str:
    data = summary if isinstance(summary, dict) else {}
    refresh = str(data.get("last_refresh_cst") or "").strip() or "未知"
    runs = data.get("runs_24h")
    gap = data.get("max_gap_min")
    runs_s = "未知" if runs is None else str(int(runs))
    gap_s = "未知" if gap is None else str(int(gap))
    return f"巡查新鲜度：最近刷新 {refresh} CST｜24h运行 {runs_s} 次｜最长间隔 {gap_s} 分钟"


def freshness_summary(*, now: datetime | None = None, env: dict | None = None,
                      request=None, state: dict | None = None,
                      allow_github: bool = False) -> dict:
    """Concise self-proof. Never raises. GitHub API is optional."""
    env = os.environ if env is None else env
    clock = _now(now)
    stored = state if isinstance(state, dict) else load_state()
    refresh = last_15m_refresh(clock)
    out = {
        "last_refresh_cst": _fmt_cst(refresh) or str(stored.get("last_refresh_cst") or ""),
        "runs_24h": stored.get("runs_24h"),
        "max_gap_min": stored.get("max_gap_min"),
        "watchdog_status": stored.get("watchdog_status") or "unknown",
        "stale": scan_is_stale(clock, last_refresh=refresh),
    }
    token = str(env.get("GITHUB_TOKEN", "")).strip()
    repo = str(env.get("GITHUB_REPOSITORY", "")).strip()
    getter = request
    if allow_github and getter is None and token and repo.count("/") == 1:
        getter = CH.http_request
    if allow_github and getter is not None and token and repo.count("/") == 1:
        try:
            runs = list_workflow_runs(getter, repo=repo, token=token)
            classified = classify_runs(runs, now=clock, exclude_run_id=env.get("GITHUB_RUN_ID"))
            out["runs_24h"] = classified["runs_24h"]
            out["max_gap_min"] = classified["max_gap_min"]
            out["has_normal_active"] = classified["has_normal_active"]
            if classified.get("latest_run_cst") and not out["last_refresh_cst"]:
                out["last_refresh_cst"] = classified["latest_run_cst"]
        except Exception:  # noqa: BLE001 — offline / dry-run must not fail
            out.setdefault("github_api", "unavailable")
    out["freshness_line"] = format_freshness_line(out)
    return out


def _dry_run(env: dict) -> bool:
    for key in ("HS_WATCHDOG_DRY_RUN", "HS_STAGE_WATCH_DRY_RUN", "DRY_RUN"):
        if str(env.get(key, "")).strip() == "1":
            return True
    return False


def dispatch_scan_chain(request, *, repo: str, token: str, ref: str = "main") -> tuple[int, str]:
    url = (f"https://api.github.com/repos/{repo}/actions/workflows/"
           f"{WORKFLOW}/dispatches")
    payload = {"ref": ref or "main", "inputs": dict(HEAL_INPUTS)}
    return request("POST", url, token, payload)


def _alert_text(reason: str, failures: int, detail: str) -> str:
    return (
        "🛠️ 【系统｜扫描链路告警】\n"
        "👉 决策提示：这是系统告警，不是开仓信号。\n"
        "【紧急】三栋：hs-scan-chain 自动修复连续失败\n"
        f"原因：{reason}\n"
        f"连续失败：{failures} 次\n"
        f"详情：{detail}\n"
        "请检查 GitHub Actions 的 hs-scan-chain 是否停摆。"
    )


def send_urgent_alert(text: str, *, env: dict, send_fn=None) -> dict:
    try:
        import telegram_notifier as TN
        fn = send_fn or TN.send_telegram_notification
        return fn(text, [], env=env)
    except Exception as exc:  # noqa: BLE001
        return {"ok": False, "error": type(exc).__name__}


def run_watchdog(*, env: dict | None = None, request=None, now: datetime | None = None,
                 send_fn=None, state_path: Path | None = None,
                 persist: bool = True) -> dict:
    """Inspect + optionally auto-heal. Always returns a report; never raises."""
    env = dict(os.environ if env is None else env)
    clock = _now(now)
    path = state_path or STATE_PATH
    prev = load_state(path)
    dry = _dry_run(env)
    report = {
        "ok": True,
        "dry_run": dry,
        "healed": False,
        "dispatch_attempted": False,
        "dispatch_ok": None,
        "alerted": False,
        "reason": "",
        "watchdog_status": "ok",
        "consecutive_heal_failures": int(prev.get("consecutive_heal_failures") or 0),
    }
    try:
        refresh = last_15m_refresh(clock)
        stale = scan_is_stale(clock, last_refresh=refresh)
        report["last_refresh_cst"] = _fmt_cst(refresh)
        report["stale"] = stale

        token = str(env.get("GITHUB_TOKEN", "")).strip()
        repo = str(env.get("GITHUB_REPOSITORY", "")).strip()
        ref = str(env.get("GITHUB_REF_NAME", "")).strip() or "main"
        getter = request if request is not None else (CH.http_request if token else None)
        classified = {
            "active_normal_ids": [],
            "has_normal_active": False,
            "runs_24h": prev.get("runs_24h"),
            "max_gap_min": prev.get("max_gap_min"),
        }
        api_ok = False
        if getter is not None and token and repo.count("/") == 1:
            try:
                runs = list_workflow_runs(getter, repo=repo, token=token)
                classified = classify_runs(runs, now=clock, exclude_run_id=env.get("GITHUB_RUN_ID"))
                api_ok = True
            except Exception as exc:  # noqa: BLE001
                report["github_api"] = type(exc).__name__
        else:
            report["github_api"] = "unavailable"
        report["runs_24h"] = classified.get("runs_24h")
        report["max_gap_min"] = classified.get("max_gap_min")
        report["has_normal_active"] = bool(classified.get("has_normal_active"))
        report["active_normal_ids"] = list(classified.get("active_normal_ids") or [])

        stopped = CH.global_chain_stop(env)
        no_normal = (not api_ok) or (not classified.get("has_normal_active"))
        # If the API is down we cannot prove the chain is alive; still heal when
        # the 15m scan is stale. If the API is up, heal when no normal run is
        # active OR the 15m scan is stale by > 20 minutes.
        if not api_ok:
            no_normal = False
        need_heal = (not stopped) and (no_normal or stale)
        last_heal = _parse_cst((prev.get("last_event") or {}).get("ts_cst") if isinstance(prev.get("last_event"), dict) else None)
        recently_healed = (
            bool(prev.get("last_event", {}).get("success"))
            and last_heal is not None
            and (clock - last_heal) < timedelta(minutes=STALE_MINUTES)
        )
        if need_heal and recently_healed and classified.get("has_normal_active"):
            need_heal = False

        if stopped:
            report["watchdog_status"] = "stopped"
            report["reason"] = "HS_CHAIN_STOP"
        elif not need_heal:
            report["watchdog_status"] = "ok"
            report["reason"] = "healthy"
            report["consecutive_heal_failures"] = 0
        elif dry:
            report["watchdog_status"] = "dry_run"
            report["reason"] = "no_normal_run" if no_normal else "stale_15m"
        elif not token or repo.count("/") != 1 or getter is None:
            report["watchdog_status"] = "degraded"
            report["reason"] = "missing_github_env"
        else:
            reasons = []
            if no_normal:
                reasons.append("no_normal_run")
            if stale:
                reasons.append("stale_15m")
            report["reason"] = "+".join(reasons) or "heal"
            report["dispatch_attempted"] = True
            try:
                code, body = dispatch_scan_chain(getter, repo=repo, token=token, ref=ref)
                ok = CH.dispatch_succeeded(code, body)
            except Exception as exc:  # noqa: BLE001
                code, body, ok = 0, type(exc).__name__, False
            report["dispatch_ok"] = bool(ok)
            report["dispatch_http"] = code
            if ok:
                report["healed"] = True
                report["watchdog_status"] = "healed"
                report["consecutive_heal_failures"] = 0
            else:
                failures = int(prev.get("consecutive_heal_failures") or 0) + 1
                report["consecutive_heal_failures"] = failures
                report["watchdog_status"] = "heal_failed"
                report["ok"] = True  # never fail the host workflow
                if failures >= ALERT_AFTER_FAILURES:
                    alert = send_urgent_alert(
                        _alert_text(report["reason"], failures, f"HTTP {code}"),
                        env=env,
                        send_fn=send_fn,
                    )
                    report["alerted"] = bool(alert.get("ok"))
                    report["alert_skipped"] = bool(alert.get("skipped"))

        report["freshness_line"] = format_freshness_line(report)
        event = {
            "ts_cst": clock.strftime("%Y-%m-%d %H:%M:%S"),
            "reason": report.get("reason") or "",
            "success": report.get("dispatch_ok"),
            "attempted": report.get("dispatch_attempted"),
            "consecutive_heal_failures": report.get("consecutive_heal_failures"),
            "watchdog_status": report.get("watchdog_status"),
            "dry_run": dry,
        }
        stored = {
            "updated_cst": clock.strftime("%Y-%m-%d %H:%M:%S"),
            "last_refresh_cst": report.get("last_refresh_cst") or "",
            "runs_24h": report.get("runs_24h"),
            "max_gap_min": report.get("max_gap_min"),
            "watchdog_status": report.get("watchdog_status"),
            "consecutive_heal_failures": report.get("consecutive_heal_failures"),
            "stale": stale,
            "has_normal_active": report.get("has_normal_active"),
            "freshness_line": report.get("freshness_line"),
            "last_event": event,
        }
        if persist and not dry:
            save_state(stored, path)
        elif persist and dry:
            # Dry-run still exposes the would-be snapshot in the report; do not
            # write production state.
            report["state_preview"] = stored
        print(f"[watchdog] status={report['watchdog_status']} reason={report['reason'] or '-'} "
              f"stale={int(stale)} active={report.get('active_normal_ids') or '-'} "
              f"{report.get('freshness_line')}", flush=True)
        return report
    except Exception as exc:  # noqa: BLE001
        report["ok"] = True
        report["watchdog_status"] = "error"
        report["reason"] = type(exc).__name__
        print(f"[watchdog] degraded: {type(exc).__name__}", flush=True)
        return report


def main(argv: list[str] | None = None) -> int:
    run_watchdog()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
