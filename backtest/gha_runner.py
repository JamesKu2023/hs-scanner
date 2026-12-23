#!/usr/bin/env python
"""One GitHub Actions cycle of the H&S short scanner (notify only, never places orders).

1. restore persisted state from ../state into the paths scan_runner.py uses;
2. decide what to scan: 15m when its latest closed bar is not yet scanned, 1H / 4H by the same
   catch-up rule as the box daemon (last_bar in signals.json behind the latest closed bar), so a
   late or skipped cron run is caught up on the next one;
3. run scan_runner.run_once() (journals, breaker, dedupe and webhook exactly as on the box);
4. copy state back to ../state (the workflow commits it) and back up charts of newly pushed signals.

Webhook URL / key only come from the HS_WEBHOOK_URL / HS_WEBHOOK_KEY environment (GitHub
Secrets). Missing secrets -> scan + journal still run, push is skipped with a log line.
Exit code is 0 unless the cycle itself crashed, so a missing secret never fails the workflow.
"""
from __future__ import annotations

import json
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
CHARTS = ROOT / "charts"
TZ = ZoneInfo("Asia/Shanghai")
sys.path.insert(0, str(HERE))

# relative to backtest/ ; journals + dedupe + breaker state (all inside the journal json files)
STATE_FILES = [
    "pushed_state.json",
    "scan_out/ihs_long_notify_state.json",
] + [
    f"scan_out/paper_{book}_{kind}"
    for book in ("journal", "watch", "v6_15m", "htf_1h", "htf_4h", "nested_15m", "nested_1h", "nested_4h")
    for kind in ("journal.json", "trades.csv", "journal.md")
]
# paper_journal.json / paper_trades.csv naming for the formal book differs:
STATE_FILES = [f.replace("paper_journal_journal.json", "paper_journal.json")
                .replace("paper_journal_trades.csv", "paper_trades.csv")
                .replace("paper_journal_journal.md", "paper_journal.md") for f in STATE_FILES]
# Non-secret stage tracking state mapped to state/stage_tracking/ (avoids notify_runtime path guard in workflow)
STATE_MAPPED_FILES = [
    ("stage_tracking/stage_tracking_followup_state.json", "notify_runtime/stage_tracking_followup_state.json"),
    ("stage_tracking/stage_tracking_cutover.json", "notify_runtime/stage_tracking_cutover.json"),
]
SIGNAL_FILES = {"15m": "scan_out/signals.json", "1h": "scan_out/htf/1h/signals.json",
                "4h": "scan_out/htf/4h/signals.json"}


def log(msg: str) -> None:
    print(f"{datetime.now(TZ).strftime('%Y-%m-%d %H:%M:%S')} Asia/Shanghai [gha] {msg}", flush=True)


def restore_state() -> None:
    for rel in STATE_FILES:
        src = STATE / rel
        if src.exists():
            dst = HERE / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)
    for state_rel, local_rel in STATE_MAPPED_FILES:
        src = STATE / state_rel
        if src.exists():
            dst = HERE / local_rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            if dst.parent.name == "notify_runtime":
                os.chmod(dst.parent, 0o700)
            shutil.copy2(src, dst)
    bars = {}
    lb = STATE / "last_bars.json"
    if lb.exists():
        try:
            bars = json.loads(lb.read_text(encoding="utf-8"))
        except ValueError:
            bars = {}
    for tf, rel in SIGNAL_FILES.items():
        dst = HERE / rel
        if bars.get(tf) and not dst.exists():
            dst.parent.mkdir(parents=True, exist_ok=True)
            dst.write_text(json.dumps({"last_bar_shanghai": bars[tf], "signals": [], "restored_stub": True},
                                      ensure_ascii=False, default=str) + "\n", encoding="utf-8")
    ledger = STATE / "notify_idempotency.json"
    try:
        import notify_idempotency as NI
        NI.sync_remote_ledger(path=ledger, fetch=True)
    except Exception as ex:  # noqa: BLE001
        log(f"notify idempotency remote sync skip: {type(ex).__name__}: {ex}")
    log(f"state restored: last_bars={bars} notify_idempotency={'yes' if ledger.exists() else 'missing'}")


def save_state() -> dict:
    STATE.mkdir(parents=True, exist_ok=True)
    for rel in STATE_FILES:
        src = HERE / rel
        if src.exists():
            dst = STATE / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)
    for state_rel, local_rel in STATE_MAPPED_FILES:
        src = HERE / local_rel
        if src.exists():
            dst = STATE / state_rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)
    bars = {}
    for tf, rel in SIGNAL_FILES.items():
        try:
            bars[tf] = json.loads((HERE / rel).read_text(encoding="utf-8")).get("last_bar_shanghai") or ""
        except (OSError, ValueError):
            bars[tf] = ""
    (STATE / "last_bars.json").write_text(json.dumps(bars, ensure_ascii=False, indent=1, default=str) + "\n", encoding="utf-8")
    try:
        import notify_idempotency as NI
        path = STATE / "notify_idempotency.json"
        NI.sync_remote_ledger(path=path, fetch=True)
        NI.save(NI.prune(NI.load(path)), path)
    except Exception as ex:  # noqa: BLE001
        log(f"notify idempotency prune skip: {type(ex).__name__}: {ex}")
    return bars


def _ihs_pushed_ids() -> set[str]:
    try:
        d = json.loads((HERE / "scan_out" / "ihs_long_notify_state.json").read_text(encoding="utf-8"))
        return set((d.get("pushed") or {}).keys())
    except (OSError, ValueError):
        return set()


def backup_ihs_charts(before: set[str]) -> int:
    """T-84: copy charts of inverse H&S long signals first pushed in this run into charts/YYYY-MM-DD/.

    IHS charts are drawn to scan_out/charts/<exchange>_<symbol>_<tf>_ihs.png and were never backed up,
    so the committed charts/ folder had no 倒头肩图.
    """
    new = _ihs_pushed_ids() - set(before)
    n = 0
    day = datetime.now(TZ).strftime("%Y-%m-%d")
    for sid in sorted(new):
        parts = sid.split("|")
        if len(parts) < 5 or parts[0] != "ihs-long":
            continue
        _, exch, sym, tf = parts[:4]
        src = HERE / "scan_out" / "charts" / f"{exch}_{sym}_{tf}_ihs.png"
        if src.exists():
            d = CHARTS / day
            d.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, d / f"{datetime.now(TZ).strftime('%H%M')}_{tf}_{exch}_{sym}_ihs.png")
            n += 1
    return n


def backup_charts(before: set[str], after: dict) -> int:
    """Copy the PNG of every signal first pushed in this run into charts/YYYY-MM-DD/."""
    import scan_runner as SR
    new = set(after) - before
    if not new:
        return 0
    n = 0
    day = datetime.now(TZ).strftime("%Y-%m-%d")
    for tf, rel in SIGNAL_FILES.items():
        try:
            data = json.loads((HERE / rel).read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        for s in data.get("signals") or []:
            if not isinstance(s, dict):
                continue
            if tf != "15m":
                s.setdefault("timeframe", tf)
            if SR.pattern_id(s) not in new or not s.get("chart"):
                continue
            src = Path(s["chart"])
            if src.exists():
                d = CHARTS / day
                d.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src, d / f"{datetime.now(TZ).strftime('%H%M')}_{tf}_{src.name}")
                n += 1
    return n


def main() -> int:
    try:
        import kline_cache as KC
        os.environ["HS_KLINE_CACHE"] = os.environ.get("HS_KLINE_CACHE") or "1"
        os.environ["HS_KLINE_CACHE_DIR"] = str(KC.cache_dir())
        KC.ensure_cache_dir()
        KC.reset_runtime()
        log(f"kline cache ready dir={KC.cache_dir()}")
    except Exception:
        log("kline cache init error:\n" + traceback.format_exc())
    restore_state()
    # hs-scan-chain production: never send stage-tracking follow-up webhooks.
    if (
        str(os.environ.get("HS_CHAIN_STAGE_WATCH", "")).strip() == "0"
        or str(os.environ.get("HS_CHAIN_SKIP_STAGE_WEBHOOK", "")).strip().lower() in {"1", "true", "yes", "on"}
    ):
        os.environ["HS_CHAIN_SKIP_STAGE_WEBHOOK"] = "1"
        os.environ.setdefault("HS_CHAIN_STAGE_WATCH", "0")
        log("stage-tracking webhook skipped; hs-stage-watch-fast is the unique stage sender")
    import scan_runner as SR
    now = SR.now_sh()
    force_all = os.environ.get("HS_FORCE_ALL") == "1"
    need_15m = (
        SR.bar_unscanned("15m", now=now)
        or os.environ.get("HS_FORCE_15M") == "1"
        or force_all
    )
    if force_all or os.environ.get("HS_FORCE_HTF") == "1":
        htf = ["1h", "4h"]
    else:
        htf = SR.resolve_htf_tfs([], now=now)  # catch-up rule == "a new 1H/4H bar closed since last scan"
    log(f"plan: 15m={need_15m} htf={htf or '-'} force_all={force_all} night={SR.is_quiet_hours(now)} "
        f"webhook_secrets={'set' if os.environ.get('HS_WEBHOOK_KEY') and os.environ.get('HS_WEBHOOK_URL') else 'missing'} "
        f"telegram_secrets={'set' if os.environ.get('TELEGRAM_BOT_TOKEN') and os.environ.get('TELEGRAM_CHAT_ID') else 'missing'} "
        f"push_disabled={SR.push_disabled()}")
    before = set((SR.load_state().get("pushed") or {}).keys())
    ihs_before = _ihs_pushed_ids()
    rc = 0
    t0 = __import__("time").monotonic()
    if need_15m or htf:
        try:
            rc = SR.run_once(htf_tfs=htf, skip_15m=not need_15m)
        except Exception:
            log("cycle crashed:\n" + traceback.format_exc())
            rc = 1
    else:
        log("nothing to scan (latest closed bars already scanned)")
    scan_seconds = __import__("time").monotonic() - t0
    after = SR.load_state().get("pushed") or {}
    try:
        n = backup_charts(before, after) + backup_ihs_charts(ihs_before)
        if n:
            log(f"backed up {n} chart(s) into charts/")
    except Exception:
        log("chart backup error:\n" + traceback.format_exc())
    try:
        import big_money_bias as BMB
        BMB.annotate_scan_outputs()
    except Exception:
        log("big-money annotate skip:\n" + traceback.format_exc())
    bars = save_state()
    log(f"state saved: last_bars={bars} run_once_rc={rc}")
    try:
        import kline_cache as KC
        cache_root = KC.ensure_cache_dir()
        KC.cleanup_cache()
        cache_stats = KC.stats()
        n_files = sum(1 for p in cache_root.rglob("*.pkl") if p.is_file())
        log(f"kline cache dir={cache_root} files={n_files} stats={cache_stats}")
    except Exception:
        log("kline cache stats error:\n" + traceback.format_exc())
        cache_stats = {}
    try:
        import scan_health as SH
        stats = getattr(SR, "ROUND_STATS", {}) or {}
        skipped = not (need_15m or htf)
        scanned_tfs = (["15m"] if need_15m else []) + list(htf or [])
        report = SH.evaluate(
            scan_seconds=scan_seconds,
            htf_tfs=htf if (need_15m or htf) else [],
            webhook_errors=list(stats.get("webhook_errors") or []),
            extra={
                "cache": cache_stats,
                "run_once_rc": rc,
                "need_15m": need_15m,
                "skipped_close_gate": skipped,
                "scanned_tfs": scanned_tfs,
                "core_errors": list(stats.get("core_errors") or []),
                "stage_followup_errors": list(stats.get("stage_followup_errors") or []),
                "warnings": list(stats.get("warnings") or []),
            },
        )
        SH.write_report(report)
        log(f"health ok={report['ok']} reasons={report['reasons'] or '-'} scan_s={scan_seconds:.1f}")
        health_rc = 0 if report["ok"] and rc != 1 else 1
    except Exception:
        log("health check error:\n" + traceback.format_exc())
        health_rc = 1
    # Persist health rc for the workflow step that runs AFTER state commit.
    try:
        (HERE / "scan_out").mkdir(parents=True, exist_ok=True)
        (HERE / "scan_out" / "health_rc.txt").write_text(str(health_rc) + "\n", encoding="utf-8")
    except OSError:
        pass
    # Always return 0 here so the workflow can commit state / save cache first.
    # The dedicated health step fails the job afterwards without dropping the chain.
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
