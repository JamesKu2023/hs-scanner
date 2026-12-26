#!/workspace/venv/bin/python
"""Wrapper: run the 15m H&S short scan, POST the webhook only on new actionable signals.

Does not place orders. Does not change trading rules.
Schedule (daemon mode): Asia/Shanghai 24h every 30 minutes at :00 and :30.
Each round evaluates 15m, 1H and 4H together and only scans a timeframe that has
new closed bars since the last cursor. Night slots (00:00–08:59 Beijing) still
scan and POST; payload sets quiet=True and night=True so the alert is silent.
15m paper day_R / loss_streak are still recorded for review, but no longer suppress
notifies or send circuit_breaker briefs. 09:02 is not a suppress clock.

1H / 4H (2026-11-12, cadence updated 2026-11-27): the same daemon runs scan_htf.py
in the same 30-minute round when that timeframe has a new closed bar
(1H after each hourly close; 4H also at 00/04/08/12/16/20 Beijing = Binance/OKX 4H closes). Those rows carry
tier="htf" + timeframe, are unvalidated (0.5% risk), have their own paper books
(scan_out/paper_htf_1h_*, paper_htf_4h_*), and neither count toward a 15m notify-suppress switch (1H/4H have no similar switch).
Webhook (2026-11-12, 三栋): only post-break 可入场 (a closed bearish bar below the neckline,
still inside the validity window). Pre-break 观望 is written to signals.json and logged, but
not POSTed; when the same head later breaks, the 可入场 alert fires normally. Nested outer
notes therefore only ride on post-break parent alerts. Nested inner and 15m formal 观望 follow
the same rule; 15m 观察 (near-miss) is already post-break via live_entries.

Incremental window (2026-11-27, catchup updated 2026-11-30): a cursor in
scan_out/scan_cursor.json records the latest closed bar scanned per timeframe.
A no-miss 30-minute incremental round only considers closed bars after that
timestamp, and never earlier than the trailing 30-minute window
(example: a 10:00 scan, then 10:30 only looks after 10:00; 15m still at most two bars).
After a missed slot / long pause / clock jump, scan_mode is catchup_valid_window:
inspect missed closed bars inside the existing validity window (15m: ENTRY_FRESH_BARS
plus remainder of the break bar; 1H/4H: 1+valid_bars), not only the latest closed bar.
A 20-minute in-process gap watchdog (from last scan completion) also forces this
catchup after a stall or mid-scan pause, and writes a file+log event for the
coordinator; it does not change the official :00/:30 slots, does not POST a
webhook, and does not write delivery.sqlite. Expired signals are still not sent. Freshness / post-break rules are otherwise unchanged:
stale breaks are not emitted as 可入场, and pre-break 观望 is still not POSTed.
A three-sentence conclusion is written to scan_out/scan_brief.log for later review.

Nested H&S (2026-11-12, 三栋 UNI 4H): rows with nested_signal=True (a small H&S whose head is
the outer pattern's right shoulder) are stripped out of the regular 15m / 1H / 4H flow, journaled in
their own books (scan_out/paper_nested_{15m,1h,4h}_*), and pushed in a separate payload
(nested=True). Unvalidated, 0.5% risk, never count toward nor are silenced by the 15m breaker.
"""
from __future__ import annotations

import argparse
import fcntl
import json
import os
import signal
import subprocess
import sys
import time
import traceback
from datetime import datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import requests

# Candidate snapshot path bootstrap (before local imports).
from pathlib import Path as _PathForBoot
import sys as _sys_for_boot
_HERE_BOOT = _PathForBoot(__file__).resolve().parent
_PROD_BT = _PathForBoot("/workspace/trading/backtest")
_PROD_RS = _PathForBoot("/workspace/trading/research")
_CAND_RS = _HERE_BOOT.parent / "research"
for _p in reversed([_HERE_BOOT, _CAND_RS, _PROD_BT, _PROD_RS]):
    _s = str(_p)
    if _s in _sys_for_boot.path:
        _sys_for_boot.path.remove(_s)
    _sys_for_boot.path.insert(0, _s)

import paper_journal
import notify_delivery as notify
import neck_slope_priority as NSP
import pattern_quality as PQ
import same_hr_ls as SHLS
import volume_advance_observe as VAO
import notify_score_and_alt_stop as NSAS
import adverse_in_position_alert as AIA

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
VENV_PY = Path("/workspace/venv/bin/python")
if not VENV_PY.exists():  # GitHub Actions / any other host
    VENV_PY = Path(sys.executable)
SCAN_PY = HERE / "scan_15m.py"
SCAN_HTF_PY = HERE / "scan_htf.py"
HTF_OUT_DIR = HERE / "scan_out" / "htf"
BUILD_PY = HERE / "build_core_pool.py"
# 隔离候选 t505：池写候选目录；不改生产 core_pool.json
if "candidates" in HERE.parts:
    POOL_PATH = ROOT / "pools" / "core_pool.json"
else:
    POOL_PATH = ROOT / "core_pool.json"
OUT_DIR = HERE / "scan_out"
SIGNALS_PATH = OUT_DIR / "signals.json"
STATE_PATH = HERE / "pushed_state.json"
LOG_PATH = HERE / "scan_runner.log"
LOCK_PATH = HERE / "scan_runner.lock"
PID_PATH = HERE / "scan_daemon.pid"
HEARTBEAT_PATH = HERE / "scan_heartbeat.json"
SLEEP_CHUNK_SEC = 10        # never sleep longer than this without re-checking the wall clock
HEARTBEAT_LOG_EVERY_SEC = 600  # also drop a heartbeat line in the log every 10 min
MISSED_SLOT_GRACE_SEC = 90  # woke this late after a slot -> log it as missed (still run once)
GAP_WATCHDOG_SEC = 20 * 60  # stall threshold counted from last scan completion
# Official :00/:30 slots are unchanged. A 20-minute gap during the normal
# wait for the next official slot is not a stall. See gap_watchdog_due().
ADVISOR_EVENTS_DIR = HERE / "advisor_events"
ADVISOR_GAP_WATCHDOG_PATH = ADVISOR_EVENTS_DIR / "gap_watchdog.jsonl"
ADVISOR_AUDIENCE = "交易顾问 · 合约风控与头肩做空"
SLOT_MINUTES = (0, 15, 30, 45)  # 15m every 15 minutes; HTF still gated by HTF_SLOT_MINUTE/HTF_4H_HOURS
INTRABAR_TOUCH_EVERY_SEC = 90  # 档间盘中触线检查间隔；不改 SLOT_MINUTES
INCREMENT_WINDOW = timedelta(minutes=30)
CURSOR_PATH = HERE / "scan_out" / "scan_cursor.json"
BRIEF_LOG_PATH = HERE / "scan_out" / "scan_brief.log"
BRIEF_JSON_PATH = HERE / "scan_out" / "scan_brief.json"
ROUND_STATS: dict = {}


def _note_core_error(name: str, exc: BaseException | None = None, detail: str = "") -> None:
    msg = detail or (f"{name}:{type(exc).__name__}:{exc}" if exc is not None else name)
    ROUND_STATS.setdefault("core_errors", []).append(str(msg)[:240])
QUIET_END_HOUR = 9          # 00:00-08:59 Beijing: scan+POST, but payload quiet/night=True
EXCHANGE_CN = {"binance": "币安", "okx": "欧易"}
ENV_FILE = Path.home() / ".config" / "hs-scanner" / "webhook.env"
URL_FILE = Path.home() / ".config" / "hs-scanner" / "webhook_url"


def load_webhook_url() -> str:
    """HS_WEBHOOK_URL env (GitHub Secret) > HS_WEBHOOK_URL= line in webhook.env > webhook_url file.
    The URL is not committed to the repo."""
    url = os.environ.get("HS_WEBHOOK_URL", "").strip()
    if url:
        return url
    try:
        for raw in ENV_FILE.read_text(encoding="utf-8").splitlines():
            line = raw.strip()
            if line.startswith("HS_WEBHOOK_URL="):
                val = line.split("=", 1)[1].strip().strip('"').strip("'")
                if val:
                    return val
    except OSError:
        pass
    try:
        return URL_FILE.read_text(encoding="utf-8").strip()
    except OSError:
        return ""


WEBHOOK_URL = ""  # loaded only by actual transport, never on import
IS_GITHUB = os.environ.get("GITHUB_ACTIONS", "").lower() == "true"
PUSHER = "github" if IS_GITHUB else "box"
# Box standby switch (2026-11-13): once GitHub Actions is the primary pusher, the box daemon keeps
# scanning/journaling but stops POSTing. Enable with this flag file or HS_PUSH_DISABLED=1.
PUSH_DISABLED_FLAG = HERE / "box_push_disabled"
DATA_SOURCE_NOTE_SPOT = "Binance 数据源：现货K线（GitHub 无法访问合约接口）"
TZ = ZoneInfo("Asia/Shanghai")
# t505：每次扫描前按当前 24h 成交额重选前 100（候选口径）
POOL_MAX_AGE_SEC = 0  # 每次扫描前按当前 24h 成交额重选前 100；不依赖路径是否含 candidates
SCAN_TIMEOUT_SEC = 600
STATE_KEEP_DAYS = 14
# Webhook only after a bearish close below the neckline. Pre-break 观望 stays in
# signals.json / logs so a later break can fire as 可入场. 15m 观察 (near-miss) already
# uses the post-break live_entries gate.
ACTIONABLE = {"可入场", "观察", "已破位·等回踩"}  # 15m webhook statuses (no pre-break formal 观望)
STATUS_OBSERVE = "观察"
STATUS_RETEST = "已破位·等回踩"
TIER_FORMAL = "formal"
TIER_WATCH = "watch"
TIER_HTF = "htf"
TIER_V6 = "v6"  # 2026-11-14 三栋: 15m v6 三栋认肩（未验证 0.5%），独立账本 paper_v6_15m；day_R/连亏记于此，不再停发
V6_TIER_CN = "15m·v6 三栋认肩·未验证"
HTF_TFS = ("1h", "4h")
HTF_SLOT_MINUTE = 0          # first slot after the hourly close (:00)
HTF_4H_HOURS = (0, 4, 8, 12, 16, 20)  # Beijing; == UTC 16/20/0/4/8/12 4H closes
HTF_ACTIONABLE = {"可入场", "已破位·等回踩"}  # 1H/4H: never webhook 观望; retest is a post-break limit
HTF_TF_CN = {"1h": "1小时", "4h": "4小时"}
WATCH_DAILY_CAP = None  # 观察档不限每日条数；watch_alerts_today 仍作计数
# Try in this order when --test-webhook (or first real post if Bearer is unknown).
AUTH_STYLES = ("bearer", "x-webhook-key", "x-api-key", "raw-authorization")
PREFERRED_AUTH_FILE = Path.home() / ".config" / "hs-scanner" / "auth_style"


def now_sh() -> datetime:
    return datetime.now(TZ)


def _stdout_is_log() -> bool:
    try:
        out = os.fstat(sys.stdout.fileno())
        st = LOG_PATH.stat()
        return out.st_ino == st.st_ino and out.st_dev == st.st_dev
    except OSError:
        return False


def log(msg: str) -> None:
    line = f"{now_sh().strftime('%Y-%m-%d %H:%M:%S')} Asia/Shanghai {msg}"
    with LOG_PATH.open("a", encoding="utf-8") as f:
        f.write(line + "\n")
    if not _stdout_is_log():
        print(line, flush=True)


def load_webhook_key() -> str:
    key = os.environ.get("HS_WEBHOOK_KEY", "").strip()
    if key:
        return key
    if ENV_FILE.is_file():
        for raw in ENV_FILE.read_text(encoding="utf-8").splitlines():
            line = raw.strip()
            if not line or line.startswith("#"):
                continue
            if line.startswith("HS_WEBHOOK_KEY="):
                val = line.split("=", 1)[1].strip().strip('"').strip("'")
                if val:
                    return val
    raise RuntimeError(
        f"HS_WEBHOOK_KEY not in environment and not readable from {ENV_FILE}"
    )


def auth_headers(style: str, key: str) -> dict[str, str]:
    if style == "bearer":
        return {"Authorization": f"Bearer {key}"}
    if style == "x-webhook-key":
        return {"x-webhook-key": key}
    if style == "x-api-key":
        return {"x-api-key": key}
    if style == "raw-authorization":
        return {"Authorization": key}
    raise ValueError(f"unknown auth style {style}")


def remembered_auth_style() -> str | None:
    if PREFERRED_AUTH_FILE.is_file():
        val = PREFERRED_AUTH_FILE.read_text(encoding="utf-8").strip()
        if val in AUTH_STYLES:
            return val
    return None


def remember_auth_style(style: str) -> None:
    PREFERRED_AUTH_FILE.parent.mkdir(parents=True, exist_ok=True)
    PREFERRED_AUTH_FILE.write_text(style + "\n", encoding="utf-8")
    os.chmod(PREFERRED_AUTH_FILE, 0o600)


def push_disabled() -> bool:
    return os.environ.get("HS_PUSH_DISABLED", "").strip() in ("1", "true", "yes") or PUSH_DISABLED_FLAG.exists()


def webhook_key_or_none() -> str | None:
    try:
        return load_webhook_key()
    except RuntimeError:
        return None


def decorate_payload(payload: dict) -> dict:
    """pusher + data-source notes (in place). Never touches secrets."""
    payload["pusher"] = PUSHER
    srcs = sorted({s.get("data_source") for s in (payload.get("signals") or [])
                   if isinstance(s, dict) and s.get("data_source")})
    payload["data_sources"] = srcs
    notes = []
    if any(x == "binance_spot" for x in srcs):
        notes.append(DATA_SOURCE_NOTE_SPOT)
    if any(x in ("okx_perp_proxy", "okx_swap_proxy") for x in srcs):
        notes.append("部分币安币种用欧易同名永续K线代替（币安合约主备源均不可用）")
    payload["data_source_note"] = "；".join(notes)
    # Reference-only Hyperliquid big-money lean. Never blocks or alters gates.
    try:
        import big_money_bias as _BMB
        _BMB.attach_to_payload(payload)
    except Exception:  # noqa: BLE001
        payload.setdefault("big_money_line", "大资金风向：暂不可用")
        payload.setdefault("big_money_liq_warning", "")
    try:
        import chain_watchdog as _CW
        fresh = _CW.freshness_summary()
        line = fresh.get("freshness_line") or ""
        if line:
            payload["freshness_line"] = line
            payload["freshness"] = {
                "last_refresh_cst": fresh.get("last_refresh_cst"),
                "runs_24h": fresh.get("runs_24h"),
                "max_gap_min": fresh.get("max_gap_min"),
                "watchdog_status": fresh.get("watchdog_status"),
            }
    except Exception:  # noqa: BLE001
        pass
    # Grok webhook text is the payload body, not Telegram format_notification.
    try:
        import symmetry_select_and_score100 as _S100
        _S100.ensure_payload_score_line(payload)
    except Exception:  # noqa: BLE001
        pass
    return payload


def grok_webhook_disabled(status, excerpt: str = "") -> bool:
    """True when the Grok Bot receiver rejected the POST because it is paused/disabled."""
    try:
        code = int(status or 0)
    except (TypeError, ValueError):
        return False
    if code != 400:
        return False
    blob = str(excerpt or "").lower()
    return ("disabled" in blob) or ("automation" in blob and "paus" in blob)


def _mark_telegram_delivery(payload: dict) -> None:
    try:
        import notify_idempotency as _NI
        _NI.mark_payload_telegram_sent(payload)
    except Exception as _ie:  # noqa: BLE001
        log(f"notify telegram idempotency mark skip: {type(_ie).__name__}: {_ie}")


def _telegram_already_delivered(payload: dict) -> bool:
    try:
        import notify_idempotency as _NI
        return bool(_NI.payload_telegram_already_sent(payload))
    except Exception as _ie:  # noqa: BLE001
        log(f"notify telegram idempotency check skip: {type(_ie).__name__}: {_ie}")
        return False


def _complete_after_telegram_grok_paused(payload: dict, route, excerpt: str) -> tuple[int, str, str]:
    """Telegram already reached the trader; Grok is paused. Stop the retry loop."""
    try:
        import notify_idempotency as _NI
        _NI.mark_payload_sent(payload)
    except Exception as _ie:  # noqa: BLE001
        log(f"notify idempotency mark skip: {type(_ie).__name__}: {_ie}")
    log(
        f"grok webhook paused/disabled after telegram sent; notice complete "
        f"kind={payload.get('kind')} body={str(excerpt or '')[:160]!r}"
    )
    if route is not None:
        try:
            import notify_router as _NR
            _NR.log_route(route, tg="sent", grok="paused", log=log)
        except Exception:  # noqa: BLE001
            pass
    return 200, "telegram", "grok webhook disabled; telegram already sent"


def _post_webhook_http(payload: dict, styles: list[str] | None = None) -> tuple[int, str, str]:
    """POST JSON. Returns (status_code, style_used, body_excerpt). Never logs the key.

    Status 0 = not sent (error, push disabled, or webhook secret missing): callers keep the
    signals unmarked so a later run can still send them.
    """
    try:
        import first_break_prep as _FBP
        safe = _FBP.json_safe(payload)
        if isinstance(safe, dict) and isinstance(payload, dict):
            payload.clear()
            payload.update(safe)
    except Exception as _js_ex:  # noqa: BLE001
        log(
            f"[WARN] webhook payload json-safe skip kind={payload.get('kind') if isinstance(payload, dict) else '-'} "
            f"err={type(_js_ex).__name__}: {_js_ex}"
        )
    decorate_payload(payload)
    # T-83 第二道防线：外发前统一硬拦截（未申报实盘的时间托底/跨度滞留离场、淘汰形态、快照明确下架合约）。
    # 文案红线只记日志不拦截；guard 自身异常一律放行，绝不吞掉合法过门信号。
    try:
        import notify_guard as _NG
        _g = _NG.apply_runtime_guard(payload, log=log)
        if _g.get("blocked"):
            log(f"notify_guard blocked payload; webhook not sent kind={payload.get('kind')}")
            try:
                import notify_router as _NR
                _NR.log_route(
                    {"kind": payload.get("kind"), "exchange": "-", "reason": "blocked",
                     "mode": _NR.grok_webhook_mode()},
                    tg="skip", grok="suppressed", log=log,
                )
            except Exception:  # noqa: BLE001
                pass
            return 0, "guard_blocked", "blocked by notify_guard"
    except Exception as _ge:  # noqa: BLE001
        log(f"notify_guard skip: {type(_ge).__name__}: {_ge}")
        ROUND_STATS.setdefault("warnings", []).append(
            f"notify_guard skip: {type(_ge).__name__}: {_ge}"
        )
    # P0-1: shared ledger across hs-scan-chain and hs-stage-watch-fast. Check before send.
    try:
        import notify_idempotency as _NI
        _NI.sync_remote_ledger()
        if _NI.payload_already_sent(payload):
            log(f"notify idempotency skip kind={payload.get('kind')} n={len(payload.get('signals') or [])}")
            try:
                import notify_router as _NR
                _NR.log_route(
                    {"kind": payload.get("kind"), "exchange": "-", "reason": "deduplicated",
                     "mode": _NR.grok_webhook_mode()},
                    tg="skip", grok="suppressed", log=log,
                )
            except Exception:  # noqa: BLE001
                pass
            return 0, "idempotent_skip", "already recorded in notify_idempotency ledger"
    except Exception as _ie:  # noqa: BLE001
        log(f"notify idempotency check skip: {type(_ie).__name__}: {_ie}")
    if push_disabled():
        log(f"push disabled (standby: {PUSH_DISABLED_FLAG.name} / HS_PUSH_DISABLED); webhook not sent "
            f"kind={payload.get('kind')} n={len(payload.get('signals') or [])}")
        try:
            import notify_router as _NR
            _NR.log_route(
                {"kind": payload.get("kind"), "exchange": "-", "reason": "push_disabled",
                 "mode": _NR.grok_webhook_mode()},
                tg="skip", grok="suppressed", log=log,
            )
        except Exception:  # noqa: BLE001
            pass
        return 0, "disabled", "push disabled"
    # Package 5: repo-side pre-gate + Telegram direct push + dual-exchange (Binance + OKX) actionable Grok routing.
    _tg_sent = False
    _grok_allowed = True
    _route = None
    try:
        import notify_router as _NR
        _route = _NR.decide_channels(payload, log=log)
        if _route.get("blocked"):
            _NR.log_route(_route, tg="skip", grok="suppressed", log=log)
            return 0, "router_blocked", str(_route.get("reason") or "blocked")
        if _route.get("send_telegram"):
            if _telegram_already_delivered(payload):
                _tg_sent = True
                log(
                    f"telegram idempotency skip kind={payload.get('kind')} "
                    f"n={len(payload.get('signals') or [])}; already tg=sent"
                )
            else:
                _tg = _NR.send_telegram_for_payload(payload, log=log)
                _tg_sent = bool(_tg.get("ok"))
                if _tg_sent:
                    _mark_telegram_delivery(payload)
        _grok_allowed = bool(_route.get("send_grok"))
        if not _grok_allowed:
            _NR.log_route(
                _route,
                tg="sent" if _tg_sent else "skip",
                grok="suppressed",
                log=log,
            )
            if _tg_sent:
                try:
                    import notify_idempotency as _NI
                    _NI.mark_payload_sent(payload)
                except Exception as _ie:  # noqa: BLE001
                    log(f"notify idempotency mark skip: {type(_ie).__name__}: {_ie}")
                return 200, "telegram", "grok suppressed; telegram sent"
            return 0, "no-telegram", "grok suppressed; telegram not sent"
    except Exception as _re:  # noqa: BLE001
        log(f"notify_router skip: {type(_re).__name__}")
        _grok_allowed = True
    key = webhook_key_or_none()
    if not key:
        log("HS_WEBHOOK_KEY 未配置（GitHub Secrets 里加 HS_WEBHOOK_URL / HS_WEBHOOK_KEY）；跳过推送 "
            f"kind={payload.get('kind')} n={len(payload.get('signals') or [])}")
        if _route is not None:
            try:
                import notify_router as _NR
                _NR.log_route(_route, tg="sent" if _tg_sent else "skip", grok="suppressed", log=log)
            except Exception:  # noqa: BLE001
                pass
        if _tg_sent:
            try:
                import notify_idempotency as _NI
                _NI.mark_payload_sent(payload)
            except Exception as _ie:  # noqa: BLE001
                log(f"notify idempotency mark skip: {type(_ie).__name__}: {_ie}")
            return 200, "telegram", "webhook key missing; telegram sent"
        return 0, "no-key", "webhook key missing"
    url = WEBHOOK_URL or load_webhook_url()
    if not url:
        log("HS_WEBHOOK_URL 未配置（GitHub Secrets 里加 HS_WEBHOOK_URL）；跳过推送")
        if _tg_sent:
            try:
                import notify_idempotency as _NI
                _NI.mark_payload_sent(payload)
            except Exception as _ie:  # noqa: BLE001
                log(f"notify idempotency mark skip: {type(_ie).__name__}: {_ie}")
            return 200, "telegram", "webhook url missing; telegram sent"
        return 0, "no-url", "webhook url missing"
    styles = styles or [remembered_auth_style() or "bearer"]
    last_status, last_style, last_excerpt = 0, styles[0], ""
    retry_delays = (1.0, 2.0, 4.0)
    sleep_fn = globals().get("_WEBHOOK_SLEEP") or time.sleep
    for style in styles:
        attempt = 0
        while True:
            try:
                r = requests.post(
                    url,
                    json=payload if not isinstance(payload, dict) else __import__("first_break_prep").json_safe(payload),
                    headers={
                        "Content-Type": "application/json",
                        "Accept": "application/json",
                        **auth_headers(style, key),
                    },
                    timeout=30,
                )
            except requests.RequestException as e:
                last_status, last_style, last_excerpt = 0, style, f"{type(e).__name__}"
                log(f"webhook error style={style} err={type(e).__name__} attempt={attempt + 1}")
                if attempt < len(retry_delays):
                    sleep_fn(retry_delays[attempt])
                    attempt += 1
                    continue
                return last_status, last_style, last_excerpt
            excerpt = (r.text or "").replace("\n", " ")[:200]
            last_status, last_style, last_excerpt = r.status_code, style, excerpt
            log(f"webhook HTTP {r.status_code} style={style} body={excerpt!r}")
            if 200 <= r.status_code < 300:
                remember_auth_style(style)
                try:
                    import notify_idempotency as _NI
                    _NI.mark_payload_sent(payload)
                except Exception as _ie:  # noqa: BLE001
                    log(f"notify idempotency mark skip: {type(_ie).__name__}: {_ie}")
                if _route is not None:
                    try:
                        import notify_router as _NR
                        _NR.log_route(
                            _route,
                            tg="sent" if _tg_sent else "skip",
                            grok="sent",
                            log=log,
                        )
                    except Exception:  # noqa: BLE001
                        pass
                return r.status_code, style, excerpt
            # Only explicit authentication rejection permits another auth style.
            if r.status_code in (401, 403):
                break
            if r.status_code == 429 or r.status_code >= 500:
                if attempt < len(retry_delays):
                    sleep_fn(retry_delays[attempt])
                    attempt += 1
                    continue
            if _tg_sent and grok_webhook_disabled(r.status_code, excerpt):
                return _complete_after_telegram_grok_paused(payload, _route, excerpt)
            if _tg_sent and r.status_code == 400:
                # Permanent client rejection: Telegram already delivered, do not
                # retry-loop the same alert. Keep the 400 visible in logs.
                return _complete_after_telegram_grok_paused(payload, _route, excerpt)
            if _route is not None:
                try:
                    import notify_router as _NR
                    _NR.log_route(
                        _route,
                        tg="sent" if _tg_sent else "skip",
                        grok="failed",
                        log=log,
                    )
                except Exception:  # noqa: BLE001
                    pass
            return r.status_code, style, excerpt
    if _tg_sent and grok_webhook_disabled(last_status, last_excerpt):
        return _complete_after_telegram_grok_paused(payload, _route, last_excerpt)
    return last_status, last_style, last_excerpt


_CORE_POOL_READY = False


def _scan_child_env() -> dict:
    """Absolute cache dir + same-round pool flags for scan_15m / scan_htf children."""
    env = os.environ.copy()
    try:
        import kline_cache as KC
        env["HS_KLINE_CACHE"] = env.get("HS_KLINE_CACHE") or "1"
        env["HS_KLINE_CACHE_DIR"] = str(KC.cache_dir())
    except Exception as e:  # noqa: BLE001
        log(f"kline_cache env setup failed: {type(e).__name__}: {e}")
    if _CORE_POOL_READY:
        env["HS_CORE_POOL_READY"] = "1"
    if os.environ.get("HS_OKX_POOL_READY") == "1":
        env["HS_OKX_POOL_READY"] = "1"
    return env


def pool_age_sec(path: Path) -> float | None:
    """Age from the file's asof_utc (git checkouts reset mtimes), else mtime; None if missing."""
    if not path.exists():
        return None
    try:
        asof = json.loads(path.read_text(encoding="utf-8")).get("asof_utc")
        if asof:
            t = datetime.strptime(str(asof)[:19], "%Y-%m-%dT%H:%M:%S").replace(tzinfo=ZoneInfo("UTC"))
            return max(0.0, time.time() - t.timestamp())
    except (OSError, ValueError, AttributeError):
        pass
    return time.time() - path.stat().st_mtime


def _mark_core_pool_ready() -> None:
    global _CORE_POOL_READY
    if POOL_PATH.exists():
        _CORE_POOL_READY = True
        os.environ["HS_CORE_POOL_READY"] = "1"


def ensure_core_pool() -> None:
    global _CORE_POOL_READY
    if (_CORE_POOL_READY or os.environ.get("HS_CORE_POOL_READY") == "1") and POOL_PATH.exists():
        _mark_core_pool_ready()
        return
    age = pool_age_sec(POOL_PATH)
    missing = age is None
    if not missing and age <= POOL_MAX_AGE_SEC:
        _mark_core_pool_ready()
        return
    reason = "missing" if missing else f"age={int(age // 86400)}d"
    log(f"rebuilding core pool ({reason})")
    try:
        subprocess.run(
            [str(VENV_PY), str(BUILD_PY)],
            cwd=str(HERE),
            check=True,
            timeout=300,
        )
        _mark_core_pool_ready()
        return
    except Exception as e:  # noqa: BLE001  (fapi blocked on GitHub runners)
        log(f"core pool rebuild via fapi failed: {type(e).__name__}; keeping previous futures pool")
    # Never rebuild the core pool from spot tickers. Spot ranking drops perp-only coins
    # and would impersonate a USDT-M universe.
    if not missing:
        try:
            prev_pool = json.loads(POOL_PATH.read_text(encoding="utf-8"))
            prev_src = ((prev_pool.get("rules") or {}).get("source") or "")
            prev_n = len(prev_pool.get("symbols") or [])
            if prev_src != "spot_fallback" and prev_n >= 1:  # t543: anomaly filter may leave n<100
                log("keeping the previous qualified USDT-M core pool; spot ranking is disabled")
                _mark_core_pool_ready()
                return
        except (OSError, ValueError, TypeError):
            pass
    if missing:
        raise RuntimeError("core pool missing and could not be rebuilt from futures sources")
    log("keeping the previous qualified core pool")
    _mark_core_pool_ready()


def run_scan() -> int:
    ensure_core_pool()
    proc = subprocess.run(
        [str(VENV_PY), str(SCAN_PY)],
        cwd=str(HERE),
        timeout=SCAN_TIMEOUT_SEC,
        env=_scan_child_env(),
    )
    os.environ["HS_OKX_POOL_READY"] = "1"
    return proc.returncode


def signal_id(sig: dict) -> str:
    """Stable physical-pattern id. Dynamic status is excluded so one pattern cannot twin-ticket."""
    import notify_delivery as notify
    return notify.sid(sig)


def pattern_id(sig: dict) -> str:
    # Binance and OKX symbol names never collide (BTCUSDT vs BTC-USDT-SWAP), so the key
    # stays identical to the pre-OKX format and old pushed_state.json entries remain valid.
    # 1H/4H and 15m v6: key includes R_time so a new right shoulder on the same head
    # is not suppressed as a duplicate of an earlier aborted break. Same (H, RS) stays
    # idempotent. Nested inner signals keep the per-head namespace.
    tf = sig.get("timeframe")
    r_time = str(sig.get("R_time") or sig.get("rs_t") or "")
    if sig.get("nested_signal"):
        return "|".join(["nested", str(tf or "15m"), str(sig.get("symbol") or ""), str(sig.get("status") or ""),
                         str(sig.get("H_time") or "")])
    if sig.get("tier") == TIER_V6:  # must match paper_journal.pattern_id
        parts = ["v6", str(tf or "15m"), str(sig.get("symbol") or ""), str(sig.get("status") or ""),
                 str(sig.get("H_time") or "")]
        if r_time:
            parts.append(r_time)
        return "|".join(parts)
    if tf in HTF_TFS:
        parts = [str(tf), str(sig.get("symbol") or ""), str(sig.get("status") or ""),
                 str(sig.get("H_time") or "")]
        if r_time:
            parts.append(r_time)
        return "|".join(parts)
    return "|".join(
        [
            str(sig.get("symbol") or ""),
            str(sig.get("status") or ""),
            str(sig.get("L_time") or ""),
            str(sig.get("H_time") or ""),
            str(sig.get("R_time") or ""),
        ]
    )


def legacy_pattern_id(sig: dict) -> str:
    return paper_journal.legacy_pattern_id(sig)


def resolve_pushed_key(sig: dict, pushed: dict | None) -> str:
    return paper_journal.resolve_pushed_key(sig, pushed)


def pushed_record(sig: dict, pushed: dict | None) -> dict:
    return paper_journal.pushed_record(sig, pushed)


def load_state() -> dict:
    if not STATE_PATH.exists():
        return {"pushed": {}}
    data=json.loads(STATE_PATH.read_text(encoding="utf-8"))
    if not isinstance(data,dict) or not isinstance(data.get("pushed"),dict):
        raise ValueError("invalid dedup state; fail closed, never reset history")
    return data


def save_state(state: dict) -> None:
    # first_pushed remains a compatibility acceptance tombstone, not a delivery claim.
    notify.atomic(STATE_PATH,state)


def tier_of(sig: dict) -> str:
    t = sig.get("tier")
    if t in (TIER_FORMAL, TIER_WATCH, TIER_HTF, TIER_V6):
        return t
    return TIER_WATCH if sig.get("status") == STATUS_OBSERVE else TIER_FORMAL


def watch_pushed_today(pushed: dict, today: str) -> int:
    """Count 观察 alerts actually sent on this Beijing calendar day."""
    n = 0
    for v in (pushed or {}).values():
        v = v or {}
        if v.get("tier") != TIER_WATCH or v.get("suppressed"):
            continue
        if str(v.get("first_pushed") or "")[:10] == today:
            n += 1
    return n


def split_fresh(fresh: list[dict], pushed: dict, today: str, cap: int | None = None):
    """Return (formal_rows, watch_rows_to_send, watch_rows_over_cap).

    Observe/watch alerts are not count-capped, so over_cap is always empty.
    The unused `cap` argument is kept so older callers do not break.
    """
    formal = [s for s in fresh if tier_of(s) == TIER_FORMAL]
    watch = [s for s in fresh if tier_of(s) == TIER_WATCH]
    return formal, watch, []


def is_quiet_hours(t: datetime | None = None) -> bool:
    """True during 00:00–08:59 Asia/Shanghai. Scans still run; webhook is marked quiet."""
    t = t or now_sh()
    if t.tzinfo is not None:
        t = t.astimezone(TZ)  # runner clock may be UTC (GitHub); night is Beijing time
    return t.hour < QUIET_END_HOUR


def build_payload(rows: list[dict], tier: str, scan_time: str, last_bar, n_watch_today: int = 0,
                  scan_meta: dict | None = None, now: datetime | None = None) -> dict:
    scan_meta = scan_meta or {}
    exchanges = sorted({(s.get("exchange") or "binance") for s in rows})
    quiet = is_quiet_hours(now)
    payload = {
        "test": False,
        "kind": "signals",
        "tier": tier,
        "scan_time": scan_time,
        "last_bar_shanghai": last_bar,
        "quiet": quiet,
        "night": quiet,
        "n_entry": sum(1 for s in rows if s.get("status") == "可入场"),
        "n_retest": sum(1 for s in rows if s.get("status") == STATUS_RETEST),
        "n_watch": sum(1 for s in rows if s.get("status") == "观望"),
        "n_observe": sum(1 for s in rows if s.get("status") == STATUS_OBSERVE),
        "signals": [summarize(s) for s in rows],
        "exchanges_in_payload": exchanges,
        "exchanges_in_payload_cn": [EXCHANGE_CN.get(e, e) for e in exchanges],
        "exchanges_scanned": scan_meta.get("exchanges") or ["binance"],
        "okx_ok": scan_meta.get("okx_ok", None),
        "okx_error": scan_meta.get("okx_error") or "",
        "okx_note": "欧易用同一规则扫描；规则只在币安数据上回测，欧易未单独验证。",
    }
    if tier == TIER_V6:
        payload["validated"] = False
        payload["suggested_risk_pct"] = 0.5
        payload["tier_cn"] = V6_TIER_CN
        payload["counts_toward_breaker"] = True
        payload["disclaimer"] = ("15m·v6 三栋认肩：收盘跌破 v6 颈线后才推送；未经样本外验证，建议风险 0.5%；"
                                 "比例分与确认 x/3 只作参考，不过滤；独立账本 paper_v6_15m，15m 熔断作用于此账本。")
    elif tier == TIER_WATCH:
        payload["validated"] = False
        payload["suggested_risk_pct"] = 0.5
        payload["watch_alerts_today"] = n_watch_today
        payload["watch_daily_cap"] = WATCH_DAILY_CAP
        payload["disclaimer"] = "观察档：差一条的 near-miss，未经样本外验证，建议风险 0.5%，自行判断；不计入正式统计与熔断。"
    else:
        payload["validated"] = True
        payload["suggested_risk_pct"] = 1.0
    return payload


CATCHUP_DELAY_TEXT = "漏扫延迟，不是准时信号"
BELOW_ENTRY_NO_CHASE_TEXT = "现价已低于官方入场，不要市价追空。"
ABOVE_ENTRY_NO_CHASE_LONG_TEXT = "现价已高于官方入场，不要市价追多。"


def official_rr(sig: dict) -> float | None:
    """Official R:R uses official entry vs TP1, never scan current-price rr."""
    try:
        entry = float(sig.get("official_entry"))
        stop = float(sig.get("stop"))
        t1 = float(sig.get("target_1h"))
    except (TypeError, ValueError):
        return None
    is_long = str(sig.get("side") or "").lower() == "long" or str(sig.get("pattern") or "").lower() == "ihs"
    if is_long and t1 > entry > stop:
        return (t1 - entry) / (entry - stop)
    if (not is_long) and stop > entry > t1:
        return (entry - t1) / (stop - entry)
    return None


def apply_notify_presentation(sig: dict, delivery_delay: str | None = None) -> dict:
    """Add display title/body on a payload copy. Does not change identity `status`.

    Already-sent notifications are not rewritten; callers apply this only to the
    outgoing payload. Official RR is attached separately and is not replaced by
    current-price rr.
    """
    out = sig
    delay = delivery_delay or sig.get("delivery_delay")
    if delay is None and DELIVERY_CONTEXT.get("missed_slot"):
        delay = "missed_slot_catchup"
    notes: list[str] = []
    if delay == "missed_slot_catchup":
        out["delivery_delay"] = "missed_slot_catchup"
        notes.append(CATCHUP_DELAY_TEXT)
    is_long = str(sig.get("side") or "").lower() == "long" or str(sig.get("pattern") or "").lower() == "ihs"
    chased = False
    try:
        current, official = sig.get("current"), sig.get("official_entry")
        if current is not None and official is not None:
            chased = (float(current) > float(official)) if is_long else (float(current) < float(official))
    except (TypeError, ValueError):
        chased = False
    title = sig.get("notify_title") or sig.get("title") or sig.get("status") or ""
    if chased:
        title = STATUS_RETEST
        notes.append(ABOVE_ENTRY_NO_CHASE_LONG_TEXT if is_long else BELOW_ENTRY_NO_CHASE_TEXT)
        out["notify_below_official_entry"] = True
    # Display title must not stay 可入场 when price is already below official entry.
    out["notify_title"] = title
    out["title"] = title
    rr_off = official_rr(sig)
    if rr_off is not None:
        out["official_rr"] = rr_off
    existing = out.get("note") or ""
    extra = " ".join(n for n in notes if n not in existing)
    if extra:
        out["note"] = (existing + " " + extra).strip() if existing else extra
    yt = out.get("daily_headwind_yellow_text") or (
        "日线逆风·黄牌" if out.get("daily_headwind_yellow") else None
    )
    if yt:
        for field in ("note", "notify_line", "notify_body", "text"):
            cur = out.get(field)
            if isinstance(cur, str) and yt not in cur:
                out[field] = cur + " " + str(yt)
        cap = out.get("suggested_risk_u_text")
        if cap:
            for field in ("note", "notify_line", "notify_body", "text"):
                cur = out.get(field)
                if isinstance(cur, str) and str(cap) not in cur:
                    out[field] = cur + " " + str(cap)
        existing = out["note"]
    vat = out.get("volume_advance_text") or ""
    if vat and vat not in existing:
        out["note"] = (existing + ("\n" if existing else "") + vat).strip()
    prev_body = out.get("notify_body") or ""
    _score_keep = out.get("score100_summary_line") or ""
    sizing_block = out.get("t57_sizing_text") or ""
    _sizing_marks = ("四档综合加仓核算", "三档综合加仓核算")
    if not sizing_block and any(m in prev_body for m in _sizing_marks):
        idx_m = min(prev_body.find(m) for m in _sizing_marks if m in prev_body)
        sizing_block = prev_body[idx_m:].strip()
    out["notify_body"] = out.get("note") or prev_body or ""
    try:
        import symmetry_select_and_score100 as _S100
        for _f in ("notify_body", "notify_line", "text", "note"):
            if isinstance(out.get(_f), str) and out.get(_f):
                out[_f] = _S100.strip_legacy_score_text(out[_f])
        _pub = _S100.notification_score_line(out, prefix=True)
        if _pub:
            _score_keep = _pub
        if _score_keep:
            _score_txt = _score_keep if str(_score_keep).startswith("100分评分") else ("100分评分：" + str(_score_keep))
            for _f in ("notify_body", "notify_line", "text"):
                _t = out.get(_f)
                if isinstance(_t, str) and _t and not _S100.text_has_canonical_score(_t):
                    out[_f] = _S100.insert_canonical_score_line(_t, _score_txt)
    except Exception:  # noqa: BLE001
        if _score_keep:
            _score_txt = _score_keep if str(_score_keep).startswith("100分评分") else ("100分评分：" + str(_score_keep))
            for _f in ("notify_body", "notify_line", "text"):
                _t = out.get(_f)
                if isinstance(_t, str) and _t and "100分评分" not in _t and str(_score_keep) not in _t:
                    _lines = _t.split("\n")
                    _lines.insert(1 if _lines and _lines[0].startswith("概要：") else 0, _score_txt)
                    out[_f] = "\n".join(_lines)
    # T-45/T-46：通知文案附各点位 K 线形态（只作参考；无命中不加行；异常不影响通知）
    try:
        import candle_pattern_labels as _CPL
        _CPL.append_candle_pattern_notify_text(out, fields=("notify_body",))
    except Exception:
        pass
    # T-64：保留已生成的 T-57 三档综合加仓核算，防止 apply_notify_presentation 覆写丢失
    if sizing_block and not any(m in (out.get("notify_body") or "") for m in _sizing_marks):
        out["notify_body"] = ((out.get("notify_body") or "").rstrip() + "\n" + sizing_block).strip()
    # T-87（三栋 2026-12-19 16:11）：首次破颈通知开头带「概要：…观察预警、暂不入场、等待本周期站稳确认」；
    # 突破量能不足时概要醒目标「⚠️ 无量突破、谨防假破」。只改展示文字，不扣发、不改判定。
    try:
        _k = str(out.get("kind") or "")
        _st = str(out.get("status") or "")
        if (not _k.startswith("stage_") and _k != "touch" and "触线后收回" not in _st
                and (_st == "可入场" or _st.startswith("已破位") or "破颈" in _st)
                and out.get("pattern_cull") is not True
                and not str(out.get("pattern_cull_status") or "").startswith("淘汰")):
            import break_volume_note as _BVN
            _summ = ("概要：大周期首次突破颈线，观察预警、暂不入场、等待本周期站稳确认。" if is_long
                     else "概要：大周期首次跌破颈线，观察预警、暂不入场、等待本周期站稳确认。")
            _low = _BVN.row_is_low_volume(out)
            for _f in ("notify_body", "notify_line"):
                _t = out.get(_f)
                if not isinstance(_t, str) or not _t:
                    continue
                if not _t.startswith(("概要：", "阶段：")):
                    _t = _summ + "\n" + _t
                elif "先等待，暂不入场" in _t.split("\n")[0]:
                    _t = _t.replace("已开始用小周期跟踪。先等待，暂不入场。", "观察预警、暂不入场、等待本周期站稳确认。", 1)
                if _low:
                    _t = _BVN.mark_summary(_t)
                out[_f] = _t
    except Exception:
        pass
    return out


def summarize(sig: dict) -> dict:
    entry = sig.get("suggest_entry")
    if entry is None:
        entry = sig.get("official_entry")
    chart = sig.get("chart")
    exchange = sig.get("exchange") or "binance"
    tf = sig.get("timeframe") or "15m"
    out = {
        "signal_id": signal_id(sig),
        "timeframe": tf,
        "data_source": sig.get("data_source") or ("okx_swap" if exchange == "okx" else "binance_fapi"),
        "chart_spec": sig.get("chart_spec"),
        "exchange": exchange,
        "exchange_cn": EXCHANGE_CN.get(exchange, exchange),
        "symbol": sig.get("symbol"),
        "coin": sig.get("coin"),
        "same_coin_on_other_exchange": sig.get("same_coin_on_other_exchange"),
        "status": sig.get("status"),
        "tier": tier_of(sig),
        "suggested_risk_pct": sig.get("suggested_risk_pct", 0.5 if tier_of(sig) == TIER_WATCH else 1.0),
        "missed_condition": sig.get("missed_condition"),
        "missed_condition_cn": sig.get("missed_condition_cn"),
        "missed_value": sig.get("missed_value"),
        "missed_by": sig.get("missed_by"),
        "missed_text": sig.get("missed_text"),
        "neck": sig.get("neck"),
        "neck_s2": sig.get("neck_s2"),
        "neck_class_cn": sig.get("neck_class_cn"),
        "neck_angle_deg": sig.get("neck_angle_deg"),
        "neck_standard_angle_deg": sig.get("neck_standard_angle_deg"),
        "prop_ls_time": sig.get("prop_ls_time"),
        "prop_rs_time": sig.get("prop_rs_time"),
        "prop_ls_height": sig.get("prop_ls_height"),
        "prop_rs_height": sig.get("prop_rs_height"),
        "prop_class_cn": sig.get("prop_class_cn"),
        "prop_text": sig.get("prop_text"),
        "entry": entry,
        "official_entry": sig.get("official_entry"),
        "official_entry_time": sig.get("official_entry_time"),
        "break_level": sig.get("break_level"),
        "valid_until_shanghai": sig.get("valid_until_shanghai"),
        "leverage_cap": sig.get("leverage_cap"),
        "leverage_note": sig.get("leverage_note"),
        "stop": sig.get("stop"),
        "target_1h": sig.get("target_1h"),
        "target_15h": sig.get("target_15h"),
        "current": sig.get("current"),
        "rr": sig.get("rr"),
        "L_time": sig.get("L_time"),
        "H_time": sig.get("H_time"),
        "R_time": sig.get("R_time"),
        "note": sig.get("note"),
        "chart": chart,
        # 2026-11-12 嵌套头肩（display only; None on ordinary rows）
        "nested": bool(sig.get("nested")),
        "nested_role": sig.get("nested_role"),
        "nested_text": sig.get("nested_text"),
        "parent": sig.get("parent"),
        "child": sig.get("child"),
        "parent_neck_now": sig.get("parent_neck_now"),
        "parent_target_1h": sig.get("parent_target_1h"),
        "parent_target_15h": sig.get("parent_target_15h"),
        # 2026-11-12 fib extension + dual neckline (display / info only)
        "fib_ext": sig.get("fib_ext"),
        "fib_text": sig.get("fib_text"),
        "dual_neck_tier1": sig.get("dual_neck_tier1"),
        "dual_neck_tier2": sig.get("dual_neck_tier2"),
        "dual_neck_text": sig.get("dual_neck_text"),
        # 2026-11-14 v6 三栋认肩 (15m tier "v6"; 1H/4H rows carry v6=True). Display only.
        "v6": bool(sig.get("v6")),
        "tier_cn": sig.get("tier_cn"),
        "validated": sig.get("validated"),
        "prop_score": sig.get("prop_score"),
        "prop_score_text": sig.get("prop_score_text"),
        "v6_spans": sig.get("v6_spans"),
        "v6_ratios": sig.get("v6_ratios"),
        "confirm_n": sig.get("confirm_n"),
        "confirm_total": sig.get("confirm_total"),
        "confirm_x3_text": sig.get("confirm_x3_text"),
        "break_bar_shanghai": sig.get("break_bar_shanghai"),
        "exits": sig.get("exits"),
        # 2026-11-27 破位量能：只记录/标注，不否决通知，不改 LAM。
        "vol_ratio": sig.get("vol_ratio"),
        "vol_ratio_lam": sig.get("vol_ratio_lam"),
        "break_vol_ok": sig.get("break_vol_ok"),
        "break_vol_short": sig.get("break_vol_short"),
        "break_vol_text": sig.get("break_vol_text"),
        # 2026-11-26 candidate: same head + same RS, different qualified LS (not dual_neck, not nested)
        "same_hr_ls_count": sig.get("same_hr_ls_count"),
        "same_hr_ls_structures": sig.get("same_hr_ls_structures"),
        "same_hr_ls_preferred_structure_id": sig.get("same_hr_ls_preferred_structure_id"),
        "same_hr_ls_preferred_wave_label": sig.get("same_hr_ls_preferred_wave_label"),
        "same_hr_ls_preferred_disclaimer": sig.get("same_hr_ls_preferred_disclaimer"),
        "same_hr_ls_text": sig.get("same_hr_ls_text"),
        # 2026-11-27 形态质量三级：叠在已合格结构上的说明，不是通知入口，不改触发。
        **PQ.payload_fields(sig),
        # 2026-11-28 展示板一行（与图上同样内容）。不是新的通知入口。
        "scoreboard_line": sig.get("scoreboard_line") or NSP.scoreboard_line(sig),
        "scoreboard_quality": sig.get("scoreboard_quality"),
        "scoreboard_divergence": sig.get("scoreboard_divergence"),
        "neck_above_right_shoulder": sig.get("neck_above_right_shoulder"),
        # 2026-12-01 20:28 上涨段/头下跌量能与破位后观察：只展示，不成门，不否决通知。
        "volume_advance_text": sig.get("volume_advance_text"),
        "volume_advance_vl": sig.get("volume_advance_vl"),
        "volume_advance_vh": sig.get("volume_advance_vh"),
        "volume_advance_vr": sig.get("volume_advance_vr"),
        "volume_advance_vhd": sig.get("volume_advance_vhd"),
        "volume_advance_sets": sig.get("volume_advance_sets"),
        "volume_advance_contrast_text": sig.get("volume_advance_contrast_text"),
        "head_vs_ls_volume_div_advance": sig.get("head_vs_ls_volume_div_advance"),
        "rs_volume_decay_advance": sig.get("rs_volume_decay_advance"),
        "advance_volume_stepdown": sig.get("advance_volume_stepdown"),
        "head_decline_gt_rs_advance": sig.get("head_decline_gt_rs_advance"),
        "post_break_observe_state": sig.get("post_break_observe_state"),
        "post_break_observe_label": sig.get("post_break_observe_label"),
        "post_break_stood_back": sig.get("post_break_stood_back"),
        "post_break_observe_ended": sig.get("post_break_observe_ended"),
        "post_break_complete_failure": sig.get("post_break_complete_failure"),
        "post_break_observe_text": sig.get("post_break_observe_text"),
        "rally_vol_text": sig.get("rally_vol_text"),
        "observe_blocks_notify": sig.get("observe_blocks_notify"),
        # 2026-12-02 四维打分与对照止损：只标注，不改官方字段，不进推送门。
        **NSAS.payload_fields(sig),
        # T-45/T-46 2026-12-17：峰谷 K 线形态标注带进通知载荷，只展示，不作通知门。
        "candle_pattern_labels": sig.get("candle_pattern_labels"),
        # C: HTF / EMA / BTC display context for tickets and later stage notices.
        "htf_supports_short": sig.get("htf_supports_short"),
        "htf_supports_long": sig.get("htf_supports_long"),
        "htf_mode": sig.get("htf_mode") if sig.get("htf_mode") is not None else sig.get("htf_support_mode"),
        "htf_reason": sig.get("htf_reason") if sig.get("htf_reason") is not None else sig.get("htf_support_reason"),
        "htf_support_mode": sig.get("htf_support_mode"),
        "htf_support_reason": sig.get("htf_support_reason"),
        "htf_ema_bias": (
            sig.get("htf_ema_bias")
            if sig.get("htf_ema_bias") is not None
            else (sig.get("htf_align_state") or sig.get("htf_align_text"))
        ),
        "btc_wind": sig.get("btc_wind"),
        "btc_line": sig.get("btc_line"),
        "htf_strict_yellow": sig.get("htf_strict_yellow"),
        "htf_strict_yellow_text": sig.get("htf_strict_yellow_text"),
        "strict_gate": sig.get("strict_gate"),
        "strict_mode": sig.get("strict_mode"),
        "htf_strict_blocked": sig.get("htf_strict_blocked"),
        "daily_headwind_yellow": sig.get("daily_headwind_yellow"),
        "daily_headwind_yellow_text": sig.get("daily_headwind_yellow_text"),
        "suggested_risk_u": sig.get("suggested_risk_u"),
        "yellow_risk_cap_u": sig.get("yellow_risk_cap_u"),
        "suggested_risk_u_text": sig.get("suggested_risk_u_text"),
    }
    # T-76：100 分评分带进 webhook signals（只展示，不作通知门）。行上没有评分时不加键，保持原样。
    for _k in ("score100", "score100_total", "score100_summary_line", "score100_pattern",
               "score100_volume", "score100_rsi", "score100_macd", "score100_passed"):
        if sig.get(_k) is not None:
            out[_k] = sig.get(_k)
    if out.get("score100") is None and sig.get("score100_total") is not None:
        out["score100"] = sig.get("score100_total")
    return apply_notify_presentation(out)


def acquire_lock():
    fp = open(LOCK_PATH, "a+")
    try:
        fcntl.flock(fp.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        fp.close()
        return None
    fp.seek(0)
    fp.truncate()
    fp.write(str(os.getpid()) + "\n")
    fp.flush()
    return fp


def next_slot(after: datetime | None = None) -> datetime:
    now = after or now_sh()
    slots = [(h, m) for h in range(24) for m in SLOT_MINUTES]
    for h, m in slots:
        t = now.replace(hour=h, minute=m, second=0, microsecond=0)
        if t > now + timedelta(seconds=1):
            return t
    tomorrow = (now + timedelta(days=1)).date()
    return datetime(tomorrow.year, tomorrow.month, tomorrow.day, 0, SLOT_MINUTES[0], tzinfo=TZ)


def pid_is_live(pid: int) -> bool:
    if pid <= 0:
        return False
    try:
        os.kill(pid, 0)
    except OSError:
        return False
    cmdline_path = Path(f"/proc/{pid}/cmdline")
    if not cmdline_path.exists():
        return False
    try:
        cmd = cmdline_path.read_bytes().replace(b"\x00", b" ").decode("utf-8", "replace")
    except OSError:
        return False
    return "scan_runner.py" in cmd


def write_pid() -> None:
    PID_PATH.write_text(str(os.getpid()) + "\n", encoding="utf-8")


def clear_pid_if_ours() -> None:
    try:
        if PID_PATH.exists() and PID_PATH.read_text(encoding="utf-8").strip() == str(os.getpid()):
            PID_PATH.unlink(missing_ok=True)
    except OSError:
        pass



def finish_round(plan: dict, next_slot_dt: datetime | None = None, now: datetime | None = None) -> str:
    """Record cursor last-closed bars and append the three-sentence brief. No trading rules."""
    now = now or now_sh()
    last_bars = {}
    stats_fresh = 0
    stats_entry = 0
    stats_retest = 0
    prev_cursor = read_cursor()
    prev_incomplete = [tf for tf in (prev_cursor.get("incomplete_tfs") or []) if tf in ("15m", "1h", "4h")]
    incomplete_tfs: list[str] = []
    for tf in ("15m", "1h", "4h"):
        st = ROUND_STATS.get(tf) or {}
        planned = bool((plan.get("bars") or {}).get(tf))
        if st.get("last_bar"):
            last_bars[tf] = st["last_bar"]
        else:
            prev = cursor_last_bar(tf, cursor=prev_cursor)
            # A planned scan that left no last_bar timed out or failed.
            # Do not advance to the planned end bar: the next incremental
            # 30-minute window would otherwise skip those unscanned bars.
            if planned:
                if prev is not None:
                    last_bars[tf] = prev.strftime("%Y-%m-%d %H:%M")
                incomplete_tfs.append(tf)
            elif tf in prev_incomplete:
                if prev is not None:
                    last_bars[tf] = prev.strftime("%Y-%m-%d %H:%M")
                incomplete_tfs.append(tf)
            else:
                # unchanged timeframe: keep previous cursor / signals last_bar
                latest = latest_closed_bar(tf, now)
                if prev is not None and prev >= latest:
                    last_bars[tf] = prev.strftime("%Y-%m-%d %H:%M")
                else:
                    last_bars[tf] = latest.strftime("%Y-%m-%d %H:%M")
        stats_fresh += int(st.get("fresh") or 0)
        stats_entry += int(st.get("n_entry") or 0)
        stats_retest += int(st.get("n_retest") or 0)
    mode = plan.get("mode") or "incremental"
    write_cursor(now, last_bars, mode, next_slot_dt=next_slot_dt,
                 incomplete_tfs=incomplete_tfs or None)
    brief = write_scan_brief({
        "scan_time": now.strftime("%Y-%m-%d %H:%M:%S"),
        "mode": mode,
        "fresh": stats_fresh,
        "n_entry": stats_entry,
        "n_retest": stats_retest,
        "bars": plan.get("bars") or {},
        "next_slot": next_slot_dt.strftime("%Y-%m-%d %H:%M") if next_slot_dt else "",
        "last_closed_bars": last_bars,
    })
    log("brief " + brief)
    return brief


def _live_verify_enabled() -> bool:
    return os.environ.get("HS_LIVE_VERIFY", "1").strip().lower() not in {"0", "false", "off", "no"}


def chain_skip_stage_webhook() -> bool:
    """hs-scan-chain skip: stage-tracking webhooks belong to hs-stage-watch-fast."""
    try:
        import stage_tracking_followup as STF
        return bool(STF.chain_skip_stage_webhook())
    except Exception:
        skip = os.environ.get("HS_CHAIN_SKIP_STAGE_WEBHOOK", "").strip().lower()
        if skip in {"1", "true", "yes", "on"}:
            return True
        if "HS_CHAIN_STAGE_WATCH" in os.environ and os.environ.get("HS_CHAIN_STAGE_WATCH", "").strip() != "1":
            return True
        return False


def _flush_stage_confirms(reason: str) -> None:
    """After a timeframe finishes live-verify + ticket register, confirm/push immediately.

    T-89 still requires a valid neckline break before the first webhook. This only
    stops later 1H/4H/IHS scans from delaying that confirmation.
    When HS_CHAIN_STAGE_WATCH=0 / HS_CHAIN_SKIP_STAGE_WEBHOOK=1, scan-chain
    does not generate or wake any stage_* webhook. New tickets stay in
    delivered_tickets for hs-stage-watch-fast, the unique stage_* sender.
    first_break_prep remains a scan-chain notice and is not a stage_* webhook.
    """
    if os.environ.get("HS_STAGE_FLUSH", "1").strip().lower() in {"0", "false", "off", "no"}:
        return
    skip_stage = chain_skip_stage_webhook()
    if skip_stage:
        log(f"stage confirm flush {reason} skipped; hs-stage-watch-fast is the unique stage_* sender")
        return
    try:
        import stage_tracking_followup as STF
        rep = STF.run_followup(
            log=log,
            enqueue=True,
            wake=not push_disabled(),
            post_fn=_post_webhook_http,
            first_valid_break_only=False,
        )
        errs = list((rep or {}).get("errors") or [])
        if errs:
            ROUND_STATS.setdefault("stage_followup_errors", []).extend(errs)
            _note_core_error("stage_followup", detail=f"stage_followup:{reason}:errors={len(errs)}")
        log(f"stage confirm flush {reason}")
    except Exception:
        log(f"stage confirm flush {reason} error:\n" + traceback.format_exc())
        ROUND_STATS.setdefault("webhook_errors", []).append(f"stage-flush:{reason}")
        _note_core_error("stage_followup", detail=f"stage_followup:{reason}")


def run_once(dry_run: bool = False, journal_paths: dict | None = None,
             htf_tfs: list[str] | tuple[str, ...] | None = None, skip_15m: bool = False,
             plan: dict | None = None, next_slot_dt: datetime | None = None) -> int:
    """One scan cycle. dry_run=True: scan + journal into journal_paths (temp), never POST,
    never touch pushed_state.json. htf_tfs: also run the 1H/4H scan after the 15m part
    (15m alerts are never delayed by it). plan: optional 30-minute incremental round plan."""
    lock = acquire_lock()
    if lock is None:
        log("skip: another scan_runner is already running")
        return 0
    ROUND_STATS.clear()
    try:
        rc = 0 if skip_15m else _cycle_15m(dry_run=dry_run, journal_paths=journal_paths)
        if htf_tfs:
            try:
                catchup = (plan or {}).get("mode") == "catchup_valid_window"
                rc_h = run_htf(list(htf_tfs), dry_run=dry_run, journal_paths=journal_paths,
                               catchup_valid_window=catchup)
            except Exception:
                log("htf runner error:\n" + traceback.format_exc())
                rc_h = 1
            rc = rc or rc_h
        # T-33 倒头肩做多通知短路径（只新增；做空路径不受影响；异常只记日志）
        if not skip_15m:
            try:
                import ihs_long_notify_path as IHS_LONG  # lazy: import failure cannot break short path
                ihs_summary = IHS_LONG.run_ihs_long_notify(
                    dry_run=dry_run, log=log, post_fn=post_webhook,
                    quiet_fn=is_quiet_hours,
                )
                ROUND_STATS["ihs_long"] = {
                    k: ihs_summary.get(k) for k in ("enabled", "n_eligible", "n_fresh", "posted", "rc")
                }
            except Exception as _ihs_ex:
                log("ihs-long notify path error (short path unaffected):\n" + traceback.format_exc())
                _note_core_error("ihs_long", _ihs_ex)
        # T-82 补齐 1H / 4H 倒头肩做多收盘扫描（复用 scan_htf 刚写入的周期 K 线缓存，零重复拉行情）
        if htf_tfs:
            _ihs_catchup = (plan or {}).get("mode") == "catchup_valid_window"
            for _htf in list(htf_tfs):
                _htf_l = str(_htf).strip().lower()
                if _htf_l not in ("1h", "4h"):
                    continue
                try:
                    import ihs_long_notify_path as IHS_LONG
                    _ihs_h = IHS_LONG.run_ihs_long_notify(
                        dry_run=dry_run, log=log, post_fn=post_webhook,
                        quiet_fn=is_quiet_hours, timeframe=_htf_l,
                        catchup_valid_window=_ihs_catchup,
                    )
                    ROUND_STATS[f"ihs_long_{_htf_l}"] = {
                        k: _ihs_h.get(k) for k in ("enabled", "timeframe", "n_eligible", "n_fresh", "posted", "rc")
                    }
                except Exception as _ihs_h_ex:
                    log(f"ihs-long({_htf_l}) notify path error (short path unaffected):\n" + traceback.format_exc())
                    _note_core_error(f"ihs_long_{_htf_l}", _ihs_h_ex)
        if not dry_run:
            _flush_stage_confirms("after-ihs")
        # T-89：已取消盘中首次触颈直推（须先确认有效突破颈线才推送与进入小周期跟踪）
        # 回攻颈线失败跟踪（T-523；独立步骤，不改扫描判定；异常只记日志）
        if not dry_run:
            if chain_skip_stage_webhook():
                log("skip stage-tracking followup webhook; hs-stage-watch-fast is the unique stage sender")
                ROUND_STATS["neckline_retest"] = {
                    "tracked": 0, "new_candidates": 0, "enqueued": 0, "errors": 0, "wakes": 0,
                    "skipped_single_sender": True,
                }
            else:
                try:
                    import neckline_retest_followup as NRTF
                    nrt = NRTF.run_followup(log=log, enqueue=True, wake=True, post_fn=_post_webhook_http)
                    ROUND_STATS["neckline_retest"] = {
                        "tracked": nrt.get("tracked"),
                        "new_candidates": len(nrt.get("new_candidates") or []),
                        "enqueued": len(nrt.get("enqueued") or []),
                        "errors": len(nrt.get("errors") or []),
                        "wakes": len(nrt.get("wakes") or []),
                    }
                except Exception:
                    log("neckline-retest followup error (scan path unaffected):\n" + traceback.format_exc())
        if plan is not None and not dry_run:
            try:
                finish_round(plan, next_slot_dt=next_slot_dt)
            except Exception:
                log("brief/cursor write error:\n" + traceback.format_exc())
        return rc
    finally:
        try:
            notify.flush_journals(delivery_store(), log)
        except Exception:
            log("noncritical journal drain error; jobs retained\n" + traceback.format_exc())
        try:
            fcntl.flock(lock.fileno(), fcntl.LOCK_UN)
        except OSError:
            pass
        lock.close()


def strip_nested(data: dict) -> tuple[dict, list[dict]]:
    """Split nested inner signals out of a scan output; the rest flows exactly as before."""
    sigs = [s for s in (data.get("signals") or []) if isinstance(s, dict)]
    nested = [s for s in sigs if s.get("nested_signal")]
    if not nested:
        return data, []
    return {**data, "signals": [s for s in sigs if not s.get("nested_signal")]}, nested


def _cycle_15m(dry_run: bool = False, journal_paths: dict | None = None) -> int:
    """15m part: regular cycle (unchanged), then the nested inner signals (own book / payload)."""
    box: list = []
    rc = _cycle_15m_regular(dry_run=dry_run, journal_paths=journal_paths, nested_box=box)
    if box:
        try:
            rc_n = run_nested(box[0][1], "15m", box[0][0], dry_run=dry_run, journal_paths=journal_paths)
        except Exception:
            log("nested 15m error:\n" + traceback.format_exc())
            rc_n = 1
        rc = rc or rc_n
    return rc


def _cycle_15m_regular(dry_run: bool = False, journal_paths: dict | None = None,
                       nested_box: list | None = None) -> int:
    """15m part of a cycle. Fresh POST runs before journal/adverse bookkeeping so
    HTF/ihs (already after this in run_once) and journal work cannot delay 15m tickets.
    Journal failure must never drop a fresh POST (breaker suppress already disabled)."""
    try:
        with notify.timed(log,"scan_15m"):
            rc = run_scan()
        if rc != 0:
            log(f"scan exited {rc}; no webhook")
            return rc
        if not SIGNALS_PATH.exists():
            log("missing signals.json; no webhook")
            return 2
        data = json.loads(SIGNALS_PATH.read_text(encoding="utf-8"))
        data, nested_rows = strip_nested(data)
        if _live_verify_enabled():
            try:
                import candidate_live_verify as CLV
                verified = CLV.verify_short_candidates(
                    [s for s in (data.get("signals") or []) if notify_eligible(s, ACTIONABLE)],
                    log=log,
                )
                verified_nested = CLV.verify_short_candidates(nested_rows, log=log) if nested_rows else []
                data = {**data, "signals": verified}
                nested_rows = verified_nested
            except Exception as _lv_ex:
                log("15m live-verify error; refusing to ticket unverified candidates:\n" + traceback.format_exc())
                _note_core_error("live_verify", _lv_ex)
                data = {**data, "signals": []}
                nested_rows = []
        if nested_box is not None:
            nested_box.append((data, nested_rows))
        rows = [s for s in (data.get("signals") or []) if notify_eligible(s, ACTIONABLE)]
        n_entry = sum(1 for s in rows if s.get("status") == "可入场")
        n_retest = sum(1 for s in rows if s.get("status") == STATUS_RETEST)
        n_watch = sum(1 for s in rows if s.get("status") == "观望")
        n_observe = sum(1 for s in rows if s.get("status") == STATUS_OBSERVE)
        scan_time = data.get("asof_shanghai") or now_sh().strftime("%Y-%m-%d %H:%M")
        formal_paths = journal_paths.get("formal") if journal_paths else None
        watch_paths = journal_paths.get("watch") if journal_paths else None
        v6_paths = journal_paths.get("v6") if journal_paths else None

        state = load_state()
        pushed = state["pushed"]
        fresh = [s for s in rows if notification_fresh(s, pushed)]
        log(
            f"scan ok entries={n_entry} retests={n_retest} watches={n_watch} (15m 观望 kept internal, not pushed) "
            f"observes={n_observe} fresh={len(fresh)} last_bar={data.get('last_bar_shanghai', '')} "
            f"okx_ok={data.get('okx_ok')} okx_scanned={data.get('okx_scanned')} "
            f"scan_s={data.get('scan_seconds_total')} (binance={data.get('scan_seconds_binance')} "
            f"okx={data.get('scan_seconds_okx')})"
        )
        ROUND_STATS["15m"] = {
            "n_entry": n_entry, "n_retest": n_retest, "n_watch": n_watch,
            "fresh": len(fresh), "last_bar": data.get("last_bar_shanghai") or "",
        }
        if data.get("okx_ok") is False:
            log(f"OKX skipped/partial this slot: {data.get('okx_error')}")

        # Breaker suppress permanently off (2026-12-01); journal is not a POST gate.
        plan = {
            "suppress_trading": False,
            "send_breaker_notice": False,
            "payload": None,
        }
        today = now_sh().strftime("%Y-%m-%d")
        f_rows, w_rows, _w_over = split_fresh(fresh, pushed, today)
        v_rows = [s for s in fresh if tier_of(s) == TIER_V6]

        if dry_run:
            log(
                f"DRY-RUN no webhook: breaker_suppress={bool(plan.get('suppress_trading'))} "
                f"would_send v6={len(v_rows)} formal={len(f_rows)} watch={len(w_rows)}"
            )
            # dry-run still updates journals for ledger observability (after would_send log)
            _cycle_15m_update_journals(data, formal_paths, watch_paths, v6_paths)
            try:
                run_adverse_in_position_alert_hook(data, dry_run=True, now=now_sh())
            except Exception:
                log("adverse-in-position alert hook error:\n" + traceback.format_exc())
            return 0

        # --- C (T-89): 仅静默登记待有效突破确认票据，单根破颈不直接推送 ---
        # 所有周期须走满有效突破颈线（15m/1H 本周期连收 3 根；4H 折中）后，才由
        # stage_tracking_followup 发出首条有效突破通知并启动小级别周期跟踪。
        posted_v6 = posted_formal = posted_watch = False
        rc = 0
        ts = now_sh().strftime("%Y-%m-%d %H:%M:%S")
        if fresh:
            if plan.get("send_breaker_notice") or plan.get("payload"):
                log("breaker brief requested by unexpected plan; suppressed and not posted")
            for _rows, _tier, _extra_n in (
                (v_rows, TIER_V6, None),
                (f_rows, TIER_FORMAL, None),
                (w_rows, TIER_WATCH, watch_pushed_today(pushed, today) + len(w_rows) if w_rows else None),
            ):
                if not _rows:
                    continue
                payload = (
                    build_payload(_rows, _tier, scan_time, data.get("last_bar_shanghai"), _extra_n, scan_meta=data)
                    if _extra_n is not None
                    else build_payload(_rows, _tier, scan_time, data.get("last_bar_shanghai"), scan_meta=data)
                )
                decorate_payload(payload)
                try:
                    import stage_tracking_followup as _STF
                    _STF.register_delivered_tickets(
                        payload["signals"],
                        source="main_scan_pending_valid_break",
                        notification_id=None,
                        log=log,
                    )
                except Exception as _ex:
                    log(f"stage-tracking pending register skip ({_tier}): {type(_ex).__name__}: {_ex}")
                    _note_core_error("register_tickets", _ex)
                _prep_rows = []
                for s in _rows:
                    pid = resolve_pushed_key(s, pushed)
                    prev = pushed.get(pid) if isinstance(pushed.get(pid), dict) else {}
                    pushed[pattern_id(s)] = {
                        "first_pushed": prev.get("first_pushed") or ts,
                        "delivery_status": "pending_valid_break",
                        "pending_valid_break": True,
                        "symbol": s.get("symbol"),
                        "exchange": s.get("exchange") or "binance",
                        "status": s.get("status"),
                        "tier": _tier,
                        "first_break_prep_sent": bool(prev.get("first_break_prep_sent")),
                        "R_time": s.get("R_time"),
                    }
                    if not prev.get("first_break_prep_sent"):
                        _prep_rows.append(s)
                save_state(state)
                log(f"pending_valid_break {len(_rows)} new {_tier} 15m signal(s) registered (awaiting valid break)")
                # P2（三栋 2026-12-22 10:00）：仅 15m 首根收盘破颈发 1 条轻量预备预警。1H/4H 仍静默。
                try:
                    posted_n = _post_15m_first_break_prep(_prep_rows, log=log)
                    if posted_n:
                        for s in _prep_rows:
                            rec = pushed.get(resolve_pushed_key(s, pushed))
                            if isinstance(rec, dict):
                                rec["first_break_prep_sent"] = True
                        save_state(state)
                    if _tier == TIER_V6:
                        posted_v6 = posted_v6 or posted_n
                    elif _tier == TIER_FORMAL:
                        posted_formal = posted_formal or posted_n
                    else:
                        posted_watch = posted_watch or posted_n
                except Exception as _prep_ex:
                    _syms = ",".join(
                        f"{s.get('exchange') or '-'} {s.get('symbol') or '-'} {s.get('timeframe') or s.get('tf') or '15m'}"
                        for s in (_prep_rows or []) if isinstance(s, dict)
                    ) or "-"
                    log(
                        f"[ERROR] 15m first-break prep send failed ({_tier}) "
                        f"symbols={_syms} err={type(_prep_ex).__name__}: {_prep_ex}\n"
                        + traceback.format_exc()
                    )

        # --- bookkeeping AFTER POST (must not undo / block fresh delivery) ---
        journal, wjournal, v6journal = _cycle_15m_update_journals(
            data, formal_paths, watch_paths, v6_paths)
        try:
            run_adverse_in_position_alert_hook(data, dry_run=False, now=now_sh())
        except Exception:
            log("adverse-in-position alert hook error:\n" + traceback.format_exc())

        if posted_v6 and v6journal is not None:
            try:
                defer_delivery_flag(
                    v6journal, [pattern_id(s) for s in v_rows if s.get("status") == "可入场"],
                    paths=v6_paths or paper_journal.JournalPaths.v6(),
                )
            except Exception:
                log("v6 defer_delivery_flag error (POST already accepted):\n" + traceback.format_exc())
        if posted_formal and journal is not None:
            try:
                defer_delivery_flag(
                    journal,
                    [pattern_id(s) for s in f_rows if s.get("status") == "可入场"],
                    paths=paper_journal.JournalPaths.default(),
                )
            except Exception:
                log("formal defer_delivery_flag error (POST already accepted):\n" + traceback.format_exc())
        if posted_watch and wjournal is not None:
            try:
                defer_delivery_flag(
                    wjournal, [pattern_id(s) for s in w_rows],
                    paths=watch_paths or paper_journal.JournalPaths.watch(),
                )
            except Exception:
                log("watch defer_delivery_flag error (POST already accepted):\n" + traceback.format_exc())
        try:
            import prebreak_watch_pool as PWP
            PWP.refresh_from_scan(bars_cache=None, log=log)
        except Exception as _pwp_ex:
            log(f"[ERROR] prebreak watch pool refresh failed err={type(_pwp_ex).__name__}: {_pwp_ex}\n" + traceback.format_exc())
        _flush_stage_confirms("after-15m")
        return rc
    except subprocess.TimeoutExpired:
        log("scan timed out; no webhook")
        return 4
    except Exception:
        log("runner error:\n" + traceback.format_exc())
        return 1


def _cycle_15m_update_journals(data, formal_paths, watch_paths, v6_paths):
    """Update formal/watch/v6 journals. Exceptions are logged; never raised to caller.
    Returns (journal, wjournal, v6journal) — each may be None on failure."""
    journal = None
    try:
        journal = update_route_journal(
            {**data, "signals": [s for s in (data.get("signals") or [])
                                 if not VAO.observe_blocks_notify(s)]},
            paths=formal_paths)
        log(route_journal_log_line(journal))
    except Exception:
        log("journal update error:\n" + traceback.format_exc())
    wjournal = None
    try:
        wjournal = update_route_journal(
            data, paths=watch_paths or paper_journal.JournalPaths.watch(), book=paper_journal.BOOK_WATCH
        )
        log(route_journal_log_line(wjournal))
    except Exception:
        log("watch journal update error:\n" + traceback.format_exc())
    v6journal = None
    try:
        v6journal = update_route_journal(
            data, paths=v6_paths or paper_journal.JournalPaths.v6(), book=paper_journal.BOOK_V6_15M
        )
        log(route_journal_log_line(v6journal))
    except Exception:
        log("v6 journal update error:\n" + traceback.format_exc())
    if v6journal is None:
        log("v6 journal update failed; ledger problem logged, notify evaluation continues without breaker suppress")
    return journal, wjournal, v6journal



# --------------------------------------------------------------------------- 1H / 4H
def htf_due(slot: datetime) -> list[str]:
    """Timeframes whose bar just closed at this Beijing slot: 1H at every :00, 4H at 00/04/../20:00."""
    if slot.minute != HTF_SLOT_MINUTE:
        return []
    tfs = ["1h"]
    if slot.hour in HTF_4H_HOURS:
        tfs.append("4h")
    return tfs


def bar_step(tf: str) -> timedelta:
    if tf == "15m":
        return timedelta(minutes=15)
    if tf == "1h":
        return timedelta(hours=1)
    if tf == "4h":
        return timedelta(hours=4)
    raise ValueError(f"unknown tf {tf}")


def read_cursor(path: Path | None = None) -> dict:
    p = path or CURSOR_PATH
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError, TypeError):
        return {}
    return data if isinstance(data, dict) else {}


def write_cursor(now: datetime, last_bars: dict, mode: str, next_slot_dt: datetime | None = None,
                 path: Path | None = None, incomplete_tfs: list[str] | None = None) -> None:
    payload = {
        "updated_shanghai": now.astimezone(TZ).strftime("%Y-%m-%d %H:%M:%S") if now.tzinfo else now.strftime("%Y-%m-%d %H:%M:%S"),
        "mode": mode,
        "last_closed_bars": {tf: val for tf, val in last_bars.items() if val},
        "next_slot_shanghai": next_slot_dt.strftime("%Y-%m-%d %H:%M:%S") if next_slot_dt else None,
    }
    if incomplete_tfs:
        payload["incomplete_tfs"] = list(incomplete_tfs)
    dest = path or CURSOR_PATH
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(payload, ensure_ascii=False, indent=2, default=str) + "\n", encoding="utf-8")


def cursor_last_bar(tf: str, now: datetime | None = None, signals_dir: Path | None = None,
                    m15_path: Path | None = None, cursor: dict | None = None) -> datetime | None:
    data = cursor if cursor is not None else read_cursor()
    bars = data.get("last_closed_bars") if isinstance(data, dict) else None
    if isinstance(bars, dict):
        parsed = parse_bar_shanghai(bars.get(tf) or "")
        if parsed is not None:
            return parsed
    if tf == "15m":
        return read_last_scanned_bar("15m", path=m15_path or SIGNALS_PATH)
    return read_last_scanned_bar(tf, signals_dir=signals_dir)


def catchup_max_bars(tf: str) -> int:
    """Max closed bars a missed-slot catchup may inspect. Existing validity, not a new period.

    15m: ENTRY_FRESH_BARS plus remainder of the break bar.
    1H/4H: 1 + valid_bars from scan_htf.TF_CFG (currently 4 and 3).
    """
    if tf == "15m":
        from scan_15m import ENTRY_FRESH_BARS
        return int(ENTRY_FRESH_BARS) + 1
    if tf in ("1h", "4h"):
        from scan_htf import TF_CFG
        return 1 + int(TF_CFG[tf]["valid_bars"])
    raise ValueError(f"unknown tf {tf}")


def increment_bars(tf: str, now: datetime | None = None, last: datetime | None = None,
                   mode: str = "incremental") -> list[datetime]:
    """Closed bars this round may treat as new for tf. Pattern lookback is unchanged.

    incremental: bars strictly after `last`, not earlier than latest minus 30 minutes.
    wake_latest_only: only the current latest closed bar (kept for explicit/old callers; scan_mode never selects this).
    catchup_valid_window: bars after `last` up to latest, capped to the existing validity window.
    If `last` is None and mode is not wake_latest_only, the validity window is used (not only the latest bar).
    """
    latest = latest_closed_bar(tf, now)
    if last is not None and last >= latest:
        return []
    if mode == "wake_latest_only":
        return [latest]
    # No cursor (last is None) must not silently fall back to only the latest bar.
    # Inspect the existing validity window, same as catchup_valid_window.
    if mode == "catchup_valid_window" or last is None:
        step = bar_step(tf)
        max_n = catchup_max_bars(tf)
        window_start = latest - (max_n - 1) * step
        t = (last + step) if last is not None else window_start
        bars: list[datetime] = []
        while t <= latest:
            if t >= window_start:
                bars.append(t)
            t += step
        return bars
    step = bar_step(tf)
    t = last + step
    bars = []
    if tf in ("1h", "4h"):
        while t <= latest:
            bars.append(t)
            t += step
        # a long gap must not replay every missed HTF close; only the latest bar
        if len(bars) > 1:
            return [latest]
        return bars
    window_start = latest - INCREMENT_WINDOW + step  # at most two 15m bars in a 30-minute window
    while t <= latest:
        if t >= window_start:
            bars.append(t)
        t += step
    return bars


def scan_mode(now: datetime, late_sec: float = 0.0, jumps: list | None = None,
              cursor: dict | None = None) -> str:
    """catchup_valid_window after a missed slot / long pause / clock jump / missing cursor; else incremental."""
    # A missed slot (late beyond grace) must not stay incremental and thereby
    # rely on a 30-minute cap that can miss a still-valid already-closed break.
    if late_sec > MISSED_SLOT_GRACE_SEC:
        return "catchup_valid_window"
    for item in jumps or []:
        wall = item[0] if isinstance(item, (list, tuple)) and item else 0
        if wall >= INCREMENT_WINDOW.total_seconds() - 1:
            return "catchup_valid_window"
    data = cursor if cursor is not None else read_cursor()
    if (data or {}).get("incomplete_tfs"):
        return "catchup_valid_window"
    last_done = parse_bar_shanghai((data or {}).get("updated_shanghai") or "")
    if last_done is None:
        # Lost or never-written cursor: inspect the validity window, not only the latest bar.
        return "catchup_valid_window"
    if now.tzinfo is None:
        cmp = now.replace(tzinfo=TZ)
    else:
        cmp = now.astimezone(TZ)
    if cmp - last_done > INCREMENT_WINDOW:
        return "catchup_valid_window"
    return "incremental"


def round_plan(now: datetime | None = None, signals_dir: Path | None = None,
               m15_path: Path | None = None, mode: str = "incremental",
               cursor: dict | None = None) -> dict:
    """What this 30-minute round should scan. Pure: no logs, no POST, no file writes."""
    now = now or now_sh()
    data = cursor if cursor is not None else read_cursor()
    bars_out: dict[str, list[str]] = {}
    htf: list[str] = []
    need_15m = False
    for tf in ("15m", "1h", "4h"):
        last = cursor_last_bar(tf, now=now, signals_dir=signals_dir, m15_path=m15_path, cursor=data)
        bars = increment_bars(tf, now=now, last=last, mode=mode)
        bars_out[tf] = [b.strftime("%Y-%m-%d %H:%M") for b in bars]
        if not bars:
            continue
        if tf == "15m":
            need_15m = True
        else:
            htf.append(tf)
    return {"mode": mode, "htf_tfs": htf, "need_15m": need_15m, "bars": bars_out}


def write_scan_brief(summary: dict, path: Path | None = None, json_path: Path | None = None) -> str:
    """Write a three-sentence, conclusion-first brief for later review. Returns the text."""
    n_fresh = int(summary.get("fresh") or 0)
    n_entry = int(summary.get("n_entry") or 0)
    n_retest = int(summary.get("n_retest") or 0)
    if n_fresh > 0:
        lead = f"{'一条' if n_fresh == 1 else str(n_fresh) + '条'}待核。"
    else:
        lead = "无新信号。"
    bars = summary.get("bars") or {}
    parts = []
    for tf, label in (("15m", "15分钟"), ("1h", "1小时"), ("4h", "4小时")):
        seq = bars.get(tf) or []
        if seq:
            parts.append(f"{label}只扫 {('、'.join(seq))} 这些新已收盘K线")
        else:
            parts.append(f"{label}无新已收盘K线")
    mid = "本轮" + "，".join(parts) + "，更早的不重扫。"
    nxt = summary.get("next_slot") or ""
    mode = summary.get("mode") or ""
    if mode in {"catchup_valid_window", "wake_latest_only"}:
        # Missed-scan catchup: closed bars within the existing validity window.
        # Still does not send expired signals. Must not say 不补历史分钟线.
        mid = "本轮是漏扫补检（有效期内已收盘K线），仍不补发已过期信号；" + "，".join(parts) + "，更早的不重扫。"
        tail = f"下一轮预计 {nxt}。" if nxt else "下一轮按每30分钟节奏继续。"
    else:
        tail = f"下一轮预计 {nxt}。" if nxt else "下一轮按每30分钟节奏继续。"
    text_out = lead + mid + tail
    # hard cap: already 3 sentences
    dest = path or BRIEF_LOG_PATH
    dest.parent.mkdir(parents=True, exist_ok=True)
    ts = summary.get("scan_time") or now_sh().strftime("%Y-%m-%d %H:%M:%S")
    with dest.open("a", encoding="utf-8") as f:
        f.write(f"{ts} {text_out}\n")
    payload = dict(summary)
    payload["brief"] = text_out
    jdest = json_path or BRIEF_JSON_PATH
    jdest.write_text(json.dumps(payload, ensure_ascii=False, indent=2, default=str) + "\n", encoding="utf-8")
    return text_out


def latest_closed_bar(tf: str, now: datetime | None = None) -> datetime:
    """Open time (Asia/Shanghai) of the latest fully closed bar for tf.

    Exchange candles are labeled by open time: the 4H bar that closes at 16:00 Beijing
    is last_bar_shanghai=12:00 (covers [12:00, 16:00)). At an exact close boundary the
    bar that just closed is the previous one, not the one that is opening now.
    """
    now = now or now_sh()
    if now.tzinfo is None:
        now = now.replace(tzinfo=TZ)
    else:
        now = now.astimezone(TZ)
    if tf == "15m":
        minute = (now.minute // 15) * 15
        floored = now.replace(minute=minute, second=0, microsecond=0)
        return floored - timedelta(minutes=15)
    if tf == "1h":
        floored = now.replace(minute=0, second=0, microsecond=0)
        return floored - timedelta(hours=1)
    if tf == "4h":
        floored = now.replace(minute=0, second=0, microsecond=0)
        current_open = floored.replace(hour=(floored.hour // 4) * 4)
        return current_open - timedelta(hours=4)
    raise ValueError(f"unknown tf {tf}")


def parse_bar_shanghai(text: str | None) -> datetime | None:
    if not text or not str(text).strip():
        return None
    raw = str(text).strip()
    for fmt in ("%Y-%m-%d %H:%M", "%Y-%m-%d %H:%M:%S"):
        try:
            return datetime.strptime(raw, fmt).replace(tzinfo=TZ)
        except ValueError:
            continue
    return None


def signals_path_for(tf: str, signals_dir: Path | None = None) -> Path:
    if tf in HTF_TFS:
        return (signals_dir or HTF_OUT_DIR) / tf / "signals.json"
    return (signals_dir / "signals.json") if signals_dir is not None else SIGNALS_PATH


def read_last_scanned_bar(tf: str, signals_dir: Path | None = None,
                          path: Path | None = None) -> datetime | None:
    """last_bar_shanghai from the tf's signals.json, or None if missing/unreadable."""
    p = path or signals_path_for(tf, signals_dir)
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError, TypeError):
        return None
    if not isinstance(data, dict):
        return None
    return parse_bar_shanghai(data.get("last_bar_shanghai") or "")


def bar_unscanned(tf: str, now: datetime | None = None, signals_dir: Path | None = None,
                  path: Path | None = None) -> bool:
    """True if signals.json has no last_bar, or last_bar is older than the latest closed bar."""
    last = read_last_scanned_bar(tf, signals_dir=signals_dir, path=path)
    latest = latest_closed_bar(tf, now)
    return last is None or last < latest


def htf_catchup(now: datetime | None = None, signals_dir: Path | None = None) -> list[str]:
    """1H/4H timeframes whose latest closed bar is not yet recorded in signals.json."""
    now = now or now_sh()
    return [tf for tf in HTF_TFS if bar_unscanned(tf, now=now, signals_dir=signals_dir)]


def resolve_htf_tfs(scheduled: list[str] | tuple[str, ...] | None = None,
                    now: datetime | None = None, signals_dir: Path | None = None) -> list[str]:
    """Union of slot-scheduled TFs and catch-up TFs, in HTF_TFS order (1h then 4h)."""
    want = set(scheduled or ())
    want.update(htf_catchup(now=now, signals_dir=signals_dir))
    return [tf for tf in HTF_TFS if tf in want]


def catchup_plan(now: datetime | None = None, signals_dir: Path | None = None,
                 m15_path: Path | None = None) -> dict:
    """What a catch-up pass should run. Pure: no logs, no POST, no file writes."""
    now = now or now_sh()
    tfs = htf_catchup(now=now, signals_dir=signals_dir)
    need_15m = bar_unscanned("15m", now=now, path=m15_path or SIGNALS_PATH)
    return {"htf_tfs": tfs, "need_15m": need_15m}


def run_catchup_if_needed(now: datetime | None = None, signals_dir: Path | None = None,
                          m15_path: Path | None = None, dry_run: bool = False,
                          journal_paths: dict | None = None) -> int:
    """On startup / after a pause: scan lagging 15m and 1H/4H bars. No-op if already current.

    Uses the same run_once path, so post-break-only webhook and freshness windows apply.
    """
    plan = catchup_plan(now=now, signals_dir=signals_dir, m15_path=m15_path)
    tfs, need_15m = plan["htf_tfs"], plan["need_15m"]
    if not tfs and not need_15m:
        return 0
    log(f"catch-up scan tfs={','.join(tfs) or '-'} 15m={need_15m} "
        f"(latest closed bar not yet in signals.json)")
    # Legacy helper (daemon now uses scan_mode + round_plan). Must still pass
    # catchup_valid_window so HTF does not scan only the latest bar, and so
    # still-valid first-seen breaks are marked as delayed catch-up.
    run_plan = {"mode": "catchup_valid_window", "htf_tfs": tfs, "need_15m": need_15m, "bars": {}}
    prev_ctx = dict(DELIVERY_CONTEXT)
    DELIVERY_CONTEXT.update(missed_slot=True, reason="run_catchup_if_needed",
                            scan_mode="catchup_valid_window")
    try:
        return run_once(dry_run=dry_run, journal_paths=journal_paths, htf_tfs=tfs,
                        skip_15m=not need_15m, plan=run_plan)
    finally:
        DELIVERY_CONTEXT.clear()
        DELIVERY_CONTEXT.update(prev_ctx)


def run_htf_scan(tfs: list[str], catchup_valid_window: bool = False) -> int:
    ensure_core_pool()
    cmd = [str(VENV_PY), str(SCAN_HTF_PY), "--tf", ",".join(tfs)]
    if catchup_valid_window:
        cmd.append("--catchup-valid-window")
    proc = subprocess.run(
        cmd,
        cwd=str(HERE),
        timeout=SCAN_TIMEOUT_SEC,
        env=_scan_child_env(),
    )
    os.environ["HS_OKX_POOL_READY"] = "1"
    return proc.returncode


def summarize_htf(sig: dict) -> dict:
    d = summarize(sig)
    d.update({
        "tier": TIER_HTF,
        "timeframe": sig.get("timeframe"),
        "timeframe_cn": sig.get("timeframe_cn") or HTF_TF_CN.get(sig.get("timeframe"), ""),
        "validated": False,
        "suggested_risk_pct": sig.get("suggested_risk_pct", 0.5),
        "official_entry_time": sig.get("official_entry_time"),
        "break_bar_shanghai": sig.get("break_bar_shanghai"),
        "break_level": sig.get("break_level"),
        "head_height": sig.get("head_height"),
        "dist_stop_pct": sig.get("dist_stop_pct"),
        "dist_t1_pct": sig.get("dist_t1_pct"),
        "leverage_cap": sig.get("leverage_cap"),
        "leverage_note": sig.get("leverage_note"),
        "valid_until_shanghai": sig.get("valid_until_shanghai"),
        "htf_trend_bullish": sig.get("htf_trend_bullish"),
        "htf_trend_note": sig.get("htf_trend_note"),
        "confirm_text": sig.get("confirm_text"),
        "exits": sig.get("exits"),
    })
    return d


def build_htf_payload(rows: list[dict], tf: str, scan_time: str, last_bar,
                      scan_meta: dict | None = None, now: datetime | None = None) -> dict:
    scan_meta = scan_meta or {}
    exchanges = sorted({(s.get("exchange") or "binance") for s in rows})
    quiet = is_quiet_hours(now)
    return {
        "test": False,
        "kind": "signals",
        "tier": TIER_HTF,
        "timeframe": tf,
        "timeframe_cn": HTF_TF_CN.get(tf, tf),
        "scan_time": scan_time,
        "last_bar_shanghai": last_bar,
        "quiet": quiet,
        "night": quiet,
        "validated": False,
        "suggested_risk_pct": 0.5,
        "counts_toward_breaker": False,
        "n_entry": sum(1 for s in rows if s.get("status") == "可入场"),
        "n_retest": sum(1 for s in rows if s.get("status") == STATUS_RETEST),
        "n_watch": sum(1 for s in rows if s.get("status") == "观望"),
        "n_observe": 0,
        "signals": [summarize_htf(s) for s in rows],
        "exchanges_in_payload": exchanges,
        "exchanges_in_payload_cn": [EXCHANGE_CN.get(e, e) for e in exchanges],
        "exchanges_scanned": scan_meta.get("exchanges") or ["binance"],
        "okx_ok": scan_meta.get("okx_ok", None),
        "okx_error": scan_meta.get("okx_error") or "",
        "rule": scan_meta.get("rule") or f"v3 价格认肩（左肩回调按收盘价）+ 收盘破颈线 + R:R≥{SHLS.RR_MIN:.1f}",
        "disclaimer": (
            f"{HTF_TF_CN.get(tf, tf)}头肩（未验证）：v3 价格认肩，量/RSI/MACD 只作确认；"
            "1H/4H 历史回测为负、样本太薄，建议风险 0.5%，单独记账，不计入也不受 15m 熔断影响。只通知，不下单。"
        ),
    }


def run_htf(tfs: list[str], dry_run: bool = False, journal_paths: dict | None = None,
            catchup_valid_window: bool = False) -> int:
    """1H/4H part of a cycle. Never silenced by the 15m breaker; own books; no daily cap."""
    t0 = time.monotonic()
    try:
        with notify.timed(log,"scan_htf"):
            rc = run_htf_scan(tfs, catchup_valid_window=catchup_valid_window)
    except subprocess.TimeoutExpired:
        log(f"htf scan timed out tfs={tfs}; no webhook")
        return 4
    if rc != 0:
        log(f"htf scan exited {rc} tfs={tfs}; no webhook")
        return rc
    out_rc = 0
    pending_nested: list = []
    for tf in tfs:
        path = HTF_OUT_DIR / tf / "signals.json"
        if not path.exists():
            log(f"htf {tf}: missing {path.name}; no webhook")
            out_rc = out_rc or 2
            continue
        data = json.loads(path.read_text(encoding="utf-8"))
        data, nested_rows = strip_nested(data)
        if _live_verify_enabled():
            try:
                import candidate_live_verify as CLV
                data = {**data, "signals": CLV.verify_short_candidates(
                    [s for s in (data.get("signals") or []) if notify_eligible(s, HTF_ACTIONABLE)],
                    log=log,
                )}
                nested_rows = CLV.verify_short_candidates(nested_rows, log=log) if nested_rows else []
            except Exception as _lv_h_ex:
                log(f"htf {tf} live-verify error; refusing to ticket unverified candidates:\n" + traceback.format_exc())
                _note_core_error("live_verify", _lv_h_ex, detail=f"live_verify:{tf}:{type(_lv_h_ex).__name__}:{_lv_h_ex}")
                data = {**data, "signals": []}
                nested_rows = []
        pending_nested.append((nested_rows, tf, data))
        rows = [s for s in (data.get("signals") or []) if notify_eligible(s, HTF_ACTIONABLE)]
        for s in rows:
            s.setdefault("timeframe", tf)
        book = paper_journal.HTF_BOOKS[tf]
        jpaths = (journal_paths or {}).get(book) if journal_paths else None
        journal = None
        try:
            journal = update_route_journal(
                {**data, "signals": [s for s in (data.get("signals") or [])
                                     if not VAO.observe_blocks_notify(s)]},
                paths=jpaths or paper_journal.JournalPaths.htf(tf), book=book)
            log(route_journal_log_line(journal))
        except Exception:
            log(f"htf {tf} journal update error:\n" + traceback.format_exc())
        state = load_state()
        pushed = state["pushed"]
        fresh = [
            s for s in rows
            if notification_fresh(s, pushed)
            and not (pushed_record(s, pushed) or {}).get("first_break_prep_sent")
        ]
        log(f"htf {tf} scan ok entries={data.get('n_entry')} retests={data.get('n_retest')} watches={data.get('n_watch')} "
            f"(watches kept internal, not pushed) fresh_entry={len(fresh)} "
            f"last_bar={data.get('last_bar_shanghai', '')} okx_ok={data.get('okx_ok')} "
            f"scan_s={data.get('scan_seconds_total')}")
        ROUND_STATS[tf] = {
            "n_entry": data.get("n_entry") or 0,
            "n_retest": data.get("n_retest") or 0,
            "n_watch": data.get("n_watch") or 0,
            "fresh": len(fresh),
            "last_bar": data.get("last_bar_shanghai") or "",
        }
        if dry_run:
            log(f"DRY-RUN no webhook: htf {tf} would_send={len(fresh)}")
            continue
        if not fresh:
            continue
        # T-89：1H/4H 破颈未确认有效突破前不直推，仅静默登记待确认票据
        scan_time = data.get("asof_shanghai") or now_sh().strftime("%Y-%m-%d %H:%M")
        payload = build_htf_payload(fresh, tf, scan_time, data.get("last_bar_shanghai"), scan_meta=data)
        decorate_payload(payload)
        try:
            import stage_tracking_followup as _STF
            _STF.register_delivered_tickets(
                payload["signals"],
                source="main_scan_pending_valid_break",
                notification_id=None,
                log=log,
            )
        except Exception as _ex:
            log(f"stage-tracking pending register skip (htf {tf}): {type(_ex).__name__}: {_ex}")
            _note_core_error("register_tickets", _ex)
        ts = now_sh().strftime("%Y-%m-%d %H:%M:%S")
        for s in fresh:
            pushed[pattern_id(s)] = {
                "first_pushed": ts,
                "delivery_status": "pending_valid_break",
                "pending_valid_break": True,
                "symbol": s.get("symbol"),
                "exchange": s.get("exchange") or "binance",
                "status": s.get("status"),
                "tier": TIER_HTF,
                "timeframe": tf,
                "R_time": s.get("R_time"),
            }
        save_state(state)
        log(f"pending_valid_break {len(fresh)} new htf {tf} signal(s) registered (awaiting valid break)")
        try:
            posted_htf = _post_15m_first_break_prep(fresh, log=log)
            for s in fresh:
                rec = pushed.get(resolve_pushed_key(s, pushed))
                if isinstance(rec, dict):
                    rec["first_break_prep_sent"] = True
            save_state(state)
            log(f"htf {tf} first-break prep posted={bool(posted_htf)} n={len(fresh)}")
        except Exception as _prep_ex:
            _syms = ",".join(
                f"{s.get('exchange') or '-'} {s.get('symbol') or '-'} {s.get('timeframe') or s.get('tf') or tf}"
                for s in fresh if isinstance(s, dict)
            ) or "-"
            log(
                f"[ERROR] htf {tf} first-break prep send failed "
                f"symbols={_syms} err={type(_prep_ex).__name__}: {_prep_ex}\n"
                + traceback.format_exc()
            )
    for nested_rows, tf, data in pending_nested:  # after the regular (outer) alerts of this slot
        try:
            rc_n = run_nested(nested_rows, tf, data, dry_run=dry_run, journal_paths=journal_paths)
        except Exception:
            log(f"nested {tf} error:\n" + traceback.format_exc())
            rc_n = 1
        out_rc = out_rc or rc_n
    log(f"htf cycle done tfs={','.join(tfs)} in {time.monotonic() - t0:.1f}s")
    if not dry_run:
        _flush_stage_confirms("after-htf")
    return out_rc


# --------------------------------------------------------------------------- nested H&S
NESTED_ACTIONABLE = {"可入场", "已破位·等回踩"}  # inner already requires a close below the small neckline to push


def notify_eligible(sig, actionable) -> bool:
    """Webhook/journal eligibility. Observe-blocked rows stay in signals.json
    for internal tracking but are not sent and are not ingested as entries.
    This is not a volume veto and does not call volume_vetoes_notify.
    """
    return (
        isinstance(sig, dict)
        and sig.get("status") in actionable
        and NSP.may_enter_neck_break_notify_review(sig)
        and not VAO.observe_blocks_notify(sig)
    )

NESTED_TF_CN = {"15m": "15分钟", "1h": "1小时", "4h": "4小时"}


def build_nested_payload(rows: list[dict], tf: str, scan_time: str, last_bar,
                         scan_meta: dict | None = None, now: datetime | None = None) -> dict:
    scan_meta = scan_meta or {}
    exchanges = sorted({(s.get("exchange") or "binance") for s in rows})
    quiet = is_quiet_hours(now)
    tier = TIER_WATCH if tf == "15m" else TIER_HTF
    sigs = []
    for s in rows:
        d = summarize_htf(s)
        d["tier"] = tier
        d["timeframe"] = tf
        d["timeframe_cn"] = NESTED_TF_CN.get(tf, tf)
        sigs.append(d)
    return {
        "test": False,
        "kind": "signals",
        "nested": True,
        "tier": tier,
        "timeframe": tf,
        "timeframe_cn": NESTED_TF_CN.get(tf, tf),
        "scan_time": scan_time,
        "last_bar_shanghai": last_bar,
        "quiet": quiet,
        "night": quiet,
        "validated": False,
        "suggested_risk_pct": 0.5,
        "counts_toward_breaker": False,
        "n_entry": sum(1 for s in rows if s.get("status") == "可入场"),
        "n_retest": sum(1 for s in rows if s.get("status") == STATUS_RETEST),
        "n_watch": sum(1 for s in rows if s.get("status") == "观望"),
        "n_observe": 0,
        "signals": sigs,
        "exchanges_in_payload": exchanges,
        "exchanges_in_payload_cn": [EXCHANGE_CN.get(e, e) for e in exchanges],
        "exchanges_scanned": scan_meta.get("exchanges") or ["binance"],
        "okx_ok": scan_meta.get("okx_ok", None),
        "okx_error": scan_meta.get("okx_error") or "",
        "rule": "嵌套头肩：大头肩的右肩作小头，同一套 v3 价格认肩（k=1.0u）找小LS/小RS；小颈线收盘破位入场，"
                "止损小右肩+0.5ATR，TP 按小形态头高，大颈线/大目标为后续目标；量/RSI/MACD 只作确认",
        "disclaimer": (
            f"{NESTED_TF_CN.get(tf, tf)}嵌套小头肩（未验证）：建议风险 0.5%，独立记账（paper_nested_{tf}），"
            "不计入也不受 15m 熔断影响。只通知，不下单。"
        ),
    }


def run_nested(rows: list[dict], tf: str, data: dict, dry_run: bool = False,
               journal_paths: dict | None = None) -> int:
    """Journal + push nested inner signals for one timeframe. Own book; no breaker; no cap."""
    if _live_verify_enabled():
        try:
            import candidate_live_verify as CLV
            rows = CLV.verify_short_candidates(rows or [], log=log)
        except Exception as _lv_n_ex:
            log(f"nested {tf} live-verify error; refusing to ticket unverified candidates:\n" + traceback.format_exc())
            _note_core_error("live_verify", _lv_n_ex, detail=f"live_verify:nested-{tf}:{type(_lv_n_ex).__name__}:{_lv_n_ex}")
            rows = []
    rows = [s for s in (rows or []) if notify_eligible(s, NESTED_ACTIONABLE)]
    for s in rows:
        s.setdefault("timeframe", tf)
    book = paper_journal.NESTED_BOOKS[tf]
    jpaths = (journal_paths or {}).get(book) if journal_paths else None
    jpaths = jpaths or paper_journal.JournalPaths.nested(tf)
    journal = None
    try:
        journal = update_route_journal({**data, "signals": rows}, paths=jpaths, book=book)
        log(route_journal_log_line(journal))
    except Exception:
        log(f"nested {tf} journal update error:\n" + traceback.format_exc())
    state = load_state()
    pushed = state["pushed"]
    fresh = [s for s in rows if notification_fresh(s, pushed)]
    log(f"nested {tf} rows={len(rows)} fresh_entry={len(fresh)} (pre-break 观望 not pushed)")
    if dry_run:
        if fresh:
            log(f"DRY-RUN no webhook: nested {tf} would_send={len(fresh)}")
        return 0
    if not fresh:
        return 0
    # T-89：嵌套头肩同样须先确认有效突破颈线才推送，仅静默登记待确认票据
    scan_time = data.get("asof_shanghai") or now_sh().strftime("%Y-%m-%d %H:%M")
    payload = build_nested_payload(fresh, tf, scan_time, data.get("last_bar_shanghai"), scan_meta=data)
    decorate_payload(payload)
    try:
        import stage_tracking_followup as _STF
        _STF.register_delivered_tickets(
            payload["signals"],
            source="main_scan_pending_valid_break",
            notification_id=None,
            log=log,
        )
    except Exception as _ex:
        log(f"stage-tracking pending register skip (nested {tf}): {type(_ex).__name__}: {_ex}")
        _note_core_error("register_tickets", _ex)
    ts = now_sh().strftime("%Y-%m-%d %H:%M:%S")
    _prep_rows = []
    for s in fresh:
        pid = resolve_pushed_key(s, pushed)
        prev = pushed.get(pid) if isinstance(pushed.get(pid), dict) else {}
        pushed[pid] = {
            "first_pushed": prev.get("first_pushed") or ts,
            "delivery_status": "pending_valid_break",
            "pending_valid_break": True,
            "symbol": s.get("symbol"),
            "exchange": s.get("exchange") or "binance",
            "status": s.get("status"),
            "tier": "nested",
            "timeframe": tf,
            "first_break_prep_sent": bool(prev.get("first_break_prep_sent")),
        }
        if str(tf).lower() == "15m" and not prev.get("first_break_prep_sent"):
            _prep_rows.append(s)
    save_state(state)
    log(f"pending_valid_break {len(fresh)} new nested {tf} signal(s) registered (awaiting valid break)")
    if _prep_rows:
        try:
            if _post_15m_first_break_prep(_prep_rows, log=log):
                for s in _prep_rows:
                    rec = pushed.get(resolve_pushed_key(s, pushed))
                    if isinstance(rec, dict):
                        rec["first_break_prep_sent"] = True
                save_state(state)
        except Exception as _prep_ex:
            _syms = ",".join(
                f"{s.get('exchange') or '-'} {s.get('symbol') or '-'} {s.get('timeframe') or s.get('tf') or tf}"
                for s in (_prep_rows or []) if isinstance(s, dict)
            ) or "-"
            log(
                f"[ERROR] nested 15m first-break prep send failed "
                f"symbols={_syms} err={type(_prep_ex).__name__}: {_prep_ex}\n"
                + traceback.format_exc()
            )
    return 0


def test_webhook() -> int:
    payload = {
        "test": True,
        "scan_time": now_sh().strftime("%Y-%m-%d %H:%M"),
        "signals": [],
        "note": "connectivity test only; no trading signals",
    }
    # Prefer trying all styles until one 2xx, so we can report which works.
    status, style, excerpt = post_webhook(payload, styles=list(AUTH_STYLES))
    print(f"TEST_POST status={status} style={style} excerpt={excerpt!r}")
    return 0 if 200 <= status < 300 else 1


def _as_sh(dt: datetime | None) -> datetime | None:
    if dt is None:
        return None
    if dt.tzinfo is None:
        return dt.replace(tzinfo=TZ)
    return dt.astimezone(TZ)


def gap_sec_since(now: datetime, last_completed: datetime | None) -> float | None:
    """Wall seconds since last scan completion, or None if none recorded."""
    if last_completed is None:
        return None
    return (_as_sh(now) - _as_sh(last_completed)).total_seconds()


def clock_span(wall0, mono0, wall1, mono1) -> dict:
    """Compare a wall-clock span to a monotonic span (VM pause detector)."""
    if hasattr(wall0, "tzinfo") or hasattr(wall1, "tzinfo"):
        w_gap = (_as_sh(wall1) - _as_sh(wall0)).total_seconds()
    else:
        w_gap = float(wall1) - float(wall0)
    m_gap = float(mono1) - float(mono0)
    jumps = []
    if w_gap - m_gap > 60:
        jumps.append((round(w_gap, 1), round(m_gap, 1)))
    return {"wall_sec": w_gap, "mono_sec": m_gap, "jumps": jumps}


def gap_watchdog_due(now: datetime, last_completed: datetime | None,
                     official_target: datetime | None = None,
                     late_sec: float = 0.0, jumps: list | None = None,
                     scan_wall_sec: float | None = None) -> dict:
    """Whether the 20-minute gap watchdog should force catchup and notify 统筹.

    Threshold is counted from last scan completion, but official :00/:30 slots
    are not moved:
    - Idle while the next official slot is still in the future is not a stall,
      even if 20 minutes have already passed since the last completion.
    - An on-time official slot (late_sec within grace, no clock jump, no long
      in-scan pause) is not a stall, even if the inter-slot gap is 20–30 min.
    - A stall is: >= 20 minutes since last completion AND (missed slot, clock
      jump, already past the official target we were waiting for with a late
      wake, or a just-finished scan itself spanned >= 20 minutes of wall time).
    """
    gap = gap_sec_since(now, last_completed)
    now_s = _as_sh(now)
    target_s = _as_sh(official_target)
    jump_list = list(jumps or [])
    long_jump = any(
        (item[0] if isinstance(item, (list, tuple)) and item else 0) >= GAP_WATCHDOG_SEC - 1
        for item in jump_list
    )
    long_scan = scan_wall_sec is not None and scan_wall_sec >= GAP_WATCHDOG_SEC
    if long_scan:
        return {"due": True, "reason": "scan_paused_over_20m", "gap_sec": gap,
                "scan_wall_sec": scan_wall_sec}
    if gap is None:
        return {"due": False, "reason": None, "gap_sec": None}
    if gap < GAP_WATCHDOG_SEC and not long_jump:
        return {"due": False, "reason": None, "gap_sec": gap}
    if target_s is not None and now_s < target_s and not long_jump:
        # Normal wait for the next official :00/:30 slot.
        return {"due": False, "reason": None, "gap_sec": gap}
    late = float(late_sec or 0.0)
    if late <= MISSED_SLOT_GRACE_SEC and not long_jump and not jump_list:
        # On-time official slot; inter-slot gap of 20–30 min is expected.
        return {"due": False, "reason": None, "gap_sec": gap}
    reason = "clock_jump_over_20m" if long_jump or jump_list else "no_scan_completed_over_20m"
    return {"due": True, "reason": reason, "gap_sec": gap}


def gap_watchdog_event_id(last_completed: datetime | None, official_target: datetime | None,
                          reason: str) -> str:
    last_s = _as_sh(last_completed).strftime("%Y-%m-%dT%H:%M:%S") if last_completed else "none"
    slot_s = _as_sh(official_target).strftime("%Y-%m-%dT%H:%M:%S") if official_target else "none"
    return f"gap_watchdog|{last_s}|{slot_s}|{reason}"


def make_gap_watchdog_event(*, now: datetime, last_completed: datetime | None,
                            official_target: datetime | None = None,
                            late_sec: float = 0.0, jumps: list | None = None,
                            scan_wall_sec: float | None = None,
                            reason: str = "no_scan_completed_over_20m",
                            gap_sec: float | None = None,
                            increment_bars: dict | None = None) -> dict:
    """Structured event for 统筹. File+log only: never a webhook, never delivery.sqlite."""
    gap = gap_sec if gap_sec is not None else gap_sec_since(now, last_completed)
    return {
        "type": "gap_watchdog",
        "event_id": gap_watchdog_event_id(last_completed, official_target, reason),
        "ts_shanghai": _as_sh(now).strftime("%Y-%m-%d %H:%M:%S"),
        "audience": ADVISOR_AUDIENCE,
        "channel": "file_and_log_only",
        "transport": "none",
        "no_webhook": True,
        "no_send_to_agent": True,
        "no_send_to_user": True,
        "reason": reason,
        "last_scan_completed_shanghai": (
            _as_sh(last_completed).strftime("%Y-%m-%d %H:%M:%S") if last_completed else None
        ),
        "gap_sec": None if gap is None else round(float(gap), 3),
        "gap_watchdog_sec": GAP_WATCHDOG_SEC,
        "slot_target": official_target.isoformat() if official_target is not None else None,
        "slot_lateness_sec": late_sec,
        "clock_jumps": [list(x) for x in (jumps or [])],
        "scan_wall_sec": None if scan_wall_sec is None else round(float(scan_wall_sec), 3),
        "scan_mode": "catchup_valid_window",
        "action": "catchup_valid_window",
        "increment_bars": increment_bars or {},
        "message": (
            "扫描守护超过20分钟未完成扫描（或扫描过程中机器被挂起）。"
            "已按既有 catchup_valid_window 补扫仍在有效期内的档。"
            "未向三栋发 webhook，未改 delivery.sqlite。请统筹知悉。"
        ),
    }


def _event_id_already_written(path: Path, event_id: str) -> bool:
    if not event_id or not path.exists():
        return False
    try:
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                prev = json.loads(line)
            except json.JSONDecodeError:
                continue
            if prev.get("event_id") == event_id:
                return True
    except OSError:
        return False
    return False


def write_advisor_gap_event(event: dict, path: Path | None = None) -> bool:
    """Append one JSONL advisor event if event_id is new. Never posts a webhook."""
    path = Path(path) if path is not None else ADVISOR_GAP_WATCHDOG_PATH
    path.parent.mkdir(parents=True, exist_ok=True)
    eid = str(event.get("event_id") or "")
    payload = dict(event)
    payload.setdefault("no_webhook", True)
    payload.setdefault("no_send_to_agent", True)
    payload.setdefault("transport", "none")
    line = json.dumps(payload, ensure_ascii=False, default=str)
    try:
        with path.open("a+", encoding="utf-8") as f:
            fcntl.flock(f.fileno(), fcntl.LOCK_EX)
            f.seek(0)
            existing = f.read()
            if eid:
                for prev_line in existing.splitlines():
                    if not prev_line.strip():
                        continue
                    try:
                        prev = json.loads(prev_line)
                    except json.JSONDecodeError:
                        continue
                    if prev.get("event_id") == eid:
                        return False
            f.write(line + "\n")
            f.flush()
    except OSError as exc:
        log(f"advisor gap event write failed: {type(exc).__name__}: {exc}")
        return False
    log("advisor_gap_watchdog " + line)
    return True


def emit_advisor_gap_event(**kwargs) -> dict | None:
    """Write the advisor event and log it. File and log only; no webhook, no agent message."""
    path = kwargs.pop("path", None)
    event = make_gap_watchdog_event(**kwargs)
    if write_advisor_gap_event(event, path=path):
        return event
    return None


def plan_after_wake(*, now: datetime, target: datetime, late_sec: float = 0.0,
                    jumps: list | None = None, last_completed: datetime | None = None,
                    cursor: dict | None = None, scan_wall_sec: float | None = None) -> dict:
    """Decide scan mode and whether to notify 统筹 after a daemon wake (pure besides cursor read)."""
    wd = gap_watchdog_due(now, last_completed, official_target=target,
                          late_sec=late_sec, jumps=jumps, scan_wall_sec=scan_wall_sec)
    mode = scan_mode(now, late_sec=late_sec, jumps=jumps, cursor=cursor)
    if wd["due"]:
        mode = "catchup_valid_window"
    plan = round_plan(now=now, mode=mode, cursor=cursor)
    missed = late_sec > MISSED_SLOT_GRACE_SEC or mode == "catchup_valid_window"
    reason = "missed_slot_catchup_valid_window" if missed else "incremental"
    if wd["due"]:
        reason = "gap_watchdog_catchup_valid_window"
    return {
        "mode": mode,
        "plan": plan,
        "watchdog": wd,
        "missed": missed,
        "reason": reason,
    }


def write_heartbeat(state: str, next_slot_dt: datetime | None = None, extra: dict | None = None) -> None:
    """Small JSON file whose mtime/ts proves the daemon loop is alive (ensure_scanner.sh checks it)."""
    now = now_sh()
    data = {
        "pid": os.getpid(),
        "ts_epoch": int(time.time()),
        "ts_shanghai": now.strftime("%Y-%m-%d %H:%M:%S"),
        "state": state,
        "next_slot_shanghai": next_slot_dt.strftime("%Y-%m-%d %H:%M:%S") if next_slot_dt else None,
    }
    if extra:
        data.update(extra)
    tmp = HEARTBEAT_PATH.with_name(HEARTBEAT_PATH.name + ".tmp")
    try:
        tmp.write_text(json.dumps(data, ensure_ascii=False, default=str) + "\n", encoding="utf-8")
        tmp.replace(HEARTBEAT_PATH)
    except OSError:
        pass


def wait_until(target: datetime, *, chunk: float = SLEEP_CHUNK_SEC, sleep=time.sleep,
               clock=None, mono=time.monotonic, on_tick=None, abort_if=None) -> dict:
    """Sleep until wall-clock `target` in short chunks.

    time.sleep() runs on the monotonic clock, which does not advance while the box VM is
    paused/snapshotted. Re-checking the wall clock after every short chunk means that after a
    resume we notice within `chunk` seconds that the slot has passed. Returns
    {"late_sec": wall seconds past target on wake, "jumps": [(wall_gap, mono_gap), ...],
     "aborted": bool, "abort_reason": str|None}.

    abort_if(now) may end the wait early (used by the 20-minute gap watchdog when a
    slot has already been missed). It must not fire during the normal wait for the
    next official :00/:30 slot.
    """
    clock = clock or now_sh
    jumps = []
    while True:
        now = clock()
        left = (target - now).total_seconds()
        if left <= 0:
            return {"late_sec": -left, "jumps": jumps, "aborted": False, "abort_reason": None}
        if abort_if is not None:
            reason = abort_if(now)
            if reason:
                return {"late_sec": max(0.0, -left), "jumps": jumps, "aborted": True,
                        "abort_reason": reason if isinstance(reason, str) else "gap_watchdog"}
        step = min(left, chunk)
        w0, m0 = clock(), mono()
        sleep(step)
        w_gap = (clock() - w0).total_seconds()
        m_gap = mono() - m0
        if w_gap - m_gap > 60:  # wall clock moved much more than we slept: VM pause / suspend
            jumps.append((round(w_gap, 1), round(m_gap, 1)))
        if on_tick:
            on_tick()


def daemon_step(now: datetime, target: datetime, late_sec: float) -> str:
    """Decide what to do after waking for `target`. Returns 'run' or 'run_missed'.

    A missed slot is run once immediately (no catch-up burst): the caller recomputes the
    next slot from the current wall clock afterwards. Scans run 24 hours; night posts
    carry quiet=True / night=True in the webhook payload.
    """
    if late_sec > MISSED_SLOT_GRACE_SEC:
        return "run_missed"
    return "run"


def sync_state_if_standby() -> None:
    """Box in standby (GitHub is the primary pusher): mirror GitHub's ledgers / dedupe each cycle."""
    if IS_GITHUB or not push_disabled():
        return
    script = HERE / "sync_state_from_github.py"
    if not script.exists():
        return
    try:
        out = subprocess.run([str(VENV_PY), str(script)], cwd=str(HERE), capture_output=True,
                             text=True, timeout=150)
        log((out.stdout or out.stderr or "").strip().splitlines()[-1:][0] if (out.stdout or out.stderr)
            else f"state sync rc={out.returncode}")
    except Exception as e:  # noqa: BLE001
        log(f"state sync error: {type(e).__name__}: {e}")


def daemon() -> int:
    instance_lock = acquire_daemon_instance()
    if instance_lock is None:
        log("another daemon owns lifetime lock; exiting")
        return 0
    if PID_PATH.exists():
        try:
            old = int(PID_PATH.read_text(encoding="utf-8").strip())
        except ValueError:
            old = 0
        if old != os.getpid() and pid_is_live(old):
            log(f"daemon already running pid={old}; exiting")
            return 0
    write_pid()
    delivery_store().recover(startup=True)

    def _stop(signum, _frame):
        log(f"daemon got signal {signum}, stopping")
        clear_pid_if_ours()
        sys.exit(0)

    signal.signal(signal.SIGTERM, _stop)
    signal.signal(signal.SIGINT, _stop)
    log(f"daemon started pid={os.getpid()} (sleep chunk {SLEEP_CHUNK_SEC}s, "
        f"gap watchdog {GAP_WATCHDOG_SEC}s, heartbeat {HEARTBEAT_PATH.name})")
    last_hb_log = [time.time()]
    last_completed = [None]  # wall datetime of last finished round (startup or slot)

    def _hb_extra(extra: dict | None = None) -> dict:
        out = dict(extra or {})
        if last_completed[0] is not None:
            out["last_scan_completed_shanghai"] = last_completed[0].strftime("%Y-%m-%d %H:%M:%S")
        return out

    def _mark_completed(when: datetime | None = None) -> None:
        last_completed[0] = _as_sh(when or now_sh())

    def _run_plan(plan: dict, now: datetime, following, *, clock=now_sh, mono=time.monotonic) -> dict:
        """Run one planned round and measure wall vs monotonic (mid-scan pause)."""
        w0, m0 = clock(), mono()
        try:
            if plan["need_15m"] or plan["htf_tfs"]:
                run_once(htf_tfs=plan["htf_tfs"], skip_15m=not plan["need_15m"],
                         plan=plan, next_slot_dt=following)
            else:
                finish_round(plan, next_slot_dt=following, now=now)
                log("round already current; no scan")
            err = False
        except Exception:
            log("daemon iteration error:\n" + traceback.format_exc())
            err = True
        span = clock_span(w0, m0, clock(), mono())
        for w_gap, m_gap in span["jumps"]:
            log(f"clock jump during scan: wall +{w_gap}s vs monotonic +{m_gap}s (box paused/suspended?)")
        span["error"] = err
        return span

    def _maybe_emit_watchdog(now, target, wd, late_sec, jumps, scan_wall_sec, bars) -> None:
        if not wd["due"]:
            return
        emit_advisor_gap_event(
            now=now, last_completed=last_completed[0], official_target=target,
            late_sec=late_sec, jumps=jumps, scan_wall_sec=scan_wall_sec,
            reason=wd["reason"] or "no_scan_completed_over_20m",
            gap_sec=wd.get("gap_sec"), increment_bars=bars,
        )

    try:
        start_now = now_sh()
        start_mode = scan_mode(start_now, late_sec=INCREMENT_WINDOW.total_seconds() + 1, cursor=read_cursor())
        start_plan = round_plan(now=start_now, mode=start_mode)
        DELIVERY_CONTEXT.update(missed_slot=True, reason="startup_catchup_valid_window",
                                scan_mode=start_plan["mode"], increment_bars=start_plan["bars"])
        write_heartbeat("scanning", None, _hb_extra({"catchup": True, "scan_mode": start_plan["mode"]}))
        if start_plan["need_15m"] or start_plan["htf_tfs"]:
            log(f"startup round mode={start_plan['mode']} 15m={start_plan['need_15m']} "
                f"htf={','.join(start_plan['htf_tfs']) or '-'} bars={start_plan['bars']}")
            run_once(htf_tfs=start_plan["htf_tfs"], skip_15m=not start_plan["need_15m"],
                     plan=start_plan, next_slot_dt=next_slot(start_now))
        else:
            finish_round(start_plan, next_slot_dt=next_slot(start_now), now=start_now)
            log(f"startup round mode={start_plan['mode']} already current; no scan")
        _mark_completed()
    except Exception:
        log("startup catch-up error:\n" + traceback.format_exc())
    write_heartbeat("idle", None, _hb_extra())
    while True:
        nxt = next_slot()
        delay = max(0.0, (nxt - now_sh()).total_seconds())
        log(f"sleep {int(delay)}s until {nxt.strftime('%Y-%m-%d %H:%M:%S')} Asia/Shanghai")
        write_heartbeat("sleeping", nxt, _hb_extra())

        def _tick(nxt=nxt):
            write_heartbeat("sleeping", nxt, _hb_extra())
            if time.time() - last_hb_log[0] >= HEARTBEAT_LOG_EVERY_SEC:
                last_hb_log[0] = time.time()
                log(f"heartbeat ok next={nxt.strftime('%H:%M')}")
            # T-89：已取消盘中首次触颈直推

        def _abort(now, nxt=nxt):
            # Only abort when the watchdog would already call this a stall.
            # Must not fire during the normal wait for official :00/:30.
            late = max(0.0, (now - nxt).total_seconds())
            wd = gap_watchdog_due(now, last_completed[0], official_target=nxt, late_sec=late)
            return wd["reason"] if wd["due"] else None

        res = wait_until(nxt, on_tick=_tick, abort_if=_abort)
        for w_gap, m_gap in res["jumps"]:
            log(f"clock jump detected: wall +{w_gap}s vs monotonic +{m_gap}s (box paused/suspended?)")
        now = now_sh()
        decided = plan_after_wake(now=now, target=nxt, late_sec=res["late_sec"],
                                  jumps=res["jumps"], last_completed=last_completed[0])
        mode = decided["mode"]
        plan = decided["plan"]
        # Delay mark must follow catchup mode as well as late_sec, so a clock jump
        # that still arrives near the slot cannot disguise a catch-up as timely.
        missed = decided["missed"]
        reason = decided["reason"]
        DELIVERY_CONTEXT.update(missed_slot=missed, reason=reason, scan_mode=mode,
                                increment_bars=plan["bars"], slot_target=nxt.isoformat(),
                                slot_lateness_sec=res["late_sec"], clock_jumps=res["jumps"],
                                gap_watchdog=decided["watchdog"])
        log("delivery_slot_context=" + json.dumps(DELIVERY_CONTEXT, default=str))
        if decided["watchdog"]["due"]:
            log(f"gap watchdog due reason={decided['watchdog']['reason']} "
                f"gap_sec={decided['watchdog']['gap_sec']} -> catchup_valid_window")
            _maybe_emit_watchdog(now, nxt, decided["watchdog"], res["late_sec"],
                                 res["jumps"], None, plan["bars"])
        delivery_store().recover()
        action = daemon_step(now, nxt, res["late_sec"])
        if action == "run_missed":
            log(f"missed slot {nxt.strftime('%H:%M')} by {int(res['late_sec'])}s; running once now (no catch-up burst)")
        scheduled = htf_due(nxt)
        extra = [tf for tf in plan["htf_tfs"] if tf not in scheduled]
        if extra:
            log(f"htf incremental added {','.join(extra)} (new closed bar not yet in cursor/signals.json)")
        log(f"round mode={plan['mode']} 15m={plan['need_15m']} htf={','.join(plan['htf_tfs']) or '-'} bars={plan['bars']}")
        following = next_slot(now)
        write_heartbeat("scanning", nxt, _hb_extra({"scan_started_shanghai": now.strftime("%Y-%m-%d %H:%M:%S"),
                                          "htf_tfs": plan["htf_tfs"], "htf_catchup": extra,
                                          "scan_mode": plan["mode"], "increment_bars": plan["bars"]}))
        sync_state_if_standby()
        prior_completed = last_completed[0]
        span = _run_plan(plan, now, following)
        # Mid-scan pause: the round that just finished may be stale (cursor window
        # from before the freeze). Force catchup immediately instead of sleeping
        # to the next official slot. This is the 2026-12-03 07:47 class of miss.
        post = gap_watchdog_due(now_sh(), prior_completed, official_target=nxt,
                                late_sec=res["late_sec"],
                                jumps=span["jumps"] or res["jumps"],
                                scan_wall_sec=span["wall_sec"])
        if post["due"] and (plan["mode"] != "catchup_valid_window" or span["wall_sec"] >= GAP_WATCHDOG_SEC):
            catch_now = now_sh()
            catch_mode = "catchup_valid_window"
            catch_plan = round_plan(now=catch_now, mode=catch_mode)
            log(f"gap watchdog post-scan catchup reason={post['reason']} "
                f"scan_wall_sec={span['wall_sec']:.1f} bars={catch_plan['bars']}")
            DELIVERY_CONTEXT.update(missed_slot=True, reason="gap_watchdog_post_scan_catchup",
                                    scan_mode=catch_mode, increment_bars=catch_plan["bars"],
                                    slot_target=nxt.isoformat(), clock_jumps=span["jumps"],
                                    gap_watchdog=post)
            _maybe_emit_watchdog(catch_now, nxt, post, res["late_sec"],
                                 span["jumps"] or res["jumps"], span["wall_sec"],
                                 catch_plan["bars"])
            delivery_store().recover()
            write_heartbeat("scanning", nxt, _hb_extra({
                "scan_mode": catch_mode, "gap_watchdog_post_scan": True,
                "increment_bars": catch_plan["bars"],
            }))
            _run_plan(catch_plan, catch_now, next_slot(catch_now))
        sync_state_if_standby()
        _mark_completed()
        write_heartbeat("idle", None, _hb_extra())


def main() -> int:
    parser = argparse.ArgumentParser(description="15m H&S scan runner / webhook notifier")
    parser.add_argument("--once", action="store_true", help="run one scan cycle (default)")
    parser.add_argument("--daemon", action="store_true", help="loop every 30 minutes at :00 and :30 Beijing")
    parser.add_argument("--test-webhook", action="store_true", help="POST a test:true empty payload")
    parser.add_argument(
        "--dry-run", action="store_true",
        help="one scan cycle without any webhook; journals go to a temp dir (live journals untouched)",
    )
    parser.add_argument("--htf", default="", help="also run 1H/4H scan, e.g. --htf 1h,4h")
    parser.add_argument("--htf-only", action="store_true", help="skip the 15m part (with --htf)")
    args = parser.parse_args()
    htf = [x.strip().lower() for x in args.htf.split(",") if x.strip().lower() in HTF_TFS]
    if args.test_webhook:
        return test_webhook()
    if args.daemon:
        return daemon()
    htf = resolve_htf_tfs(htf)
    # One-shot / dry-run must not silently use incremental latest-only after a
    # missed slot, long pause, clock jump, or missing cursor.
    oneshot_now = now_sh()
    oneshot_mode = scan_mode(oneshot_now, cursor=read_cursor())
    oneshot_plan = round_plan(now=oneshot_now, mode=oneshot_mode)
    if oneshot_mode == "catchup_valid_window":
        DELIVERY_CONTEXT.update(missed_slot=True, reason="oneshot_catchup_valid_window",
                                scan_mode=oneshot_mode, increment_bars=oneshot_plan["bars"])
    if args.dry_run:
        import shutil
        import tempfile
        tmp = Path(tempfile.mkdtemp(prefix="hs_dry_"))
        for name in ("paper_journal.json", "paper_watch_journal.json",
                     "paper_htf_1h_journal.json", "paper_htf_4h_journal.json",
                     "paper_nested_15m_journal.json", "paper_nested_1h_journal.json",
                     "paper_nested_4h_journal.json"):
            src = OUT_DIR / name
            if src.exists():
                shutil.copy2(src, tmp / name)
        paths = {
            "formal": paper_journal.JournalPaths.under(tmp),
            "watch": paper_journal.JournalPaths.under(tmp, book=paper_journal.BOOK_WATCH),
            paper_journal.BOOK_HTF_1H: paper_journal.JournalPaths.under(tmp, book=paper_journal.BOOK_HTF_1H),
            paper_journal.BOOK_HTF_4H: paper_journal.JournalPaths.under(tmp, book=paper_journal.BOOK_HTF_4H),
            **{b: paper_journal.JournalPaths.under(tmp, book=b) for b in paper_journal.NESTED_BOOKS.values()},
        }
        rc = run_once(dry_run=True, journal_paths=paths, htf_tfs=htf, skip_15m=args.htf_only,
                      plan=oneshot_plan)
        print(f"dry-run rc={rc} temp journals={tmp}")
        return rc
    return run_once(htf_tfs=htf, skip_15m=args.htf_only, plan=oneshot_plan)


# r2 reliable delivery: existing scanning/routes/breaker retained. No new scheduler.
DELIVERY_ROOT = HERE / "notify_runtime"
DELIVERY_CONTEXT = {"missed_slot": False}


def acquire_daemon_instance():
    handle=(HERE / "scan_daemon.instance.lock").open("a+")
    try:
        fcntl.flock(handle.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
    except BlockingIOError:
        handle.close()
        return None
    return handle


def delivery_store():
    return notify.Store(DELIVERY_ROOT)


def run_adverse_in_position_alert_hook(data, *, dry_run=False, now=None,
                                       official_delivery_root=None,
                                       isolated_ledger_root=None,
                                       fetch_1m_fn=None, fetch_15m_fn=None):
    """Observe/scan hook: evaluate already-delivered tickets for a section-6 alert.

    Official break-neck delivery ledger is read-only. Dedup and send-intent
    handoff use an isolated ledger that is never DELIVERY_ROOT.
    This function does not call volume_vetoes_notify, post_webhook, or SendToUser.
    """
    official = Path(official_delivery_root or DELIVERY_ROOT)
    isolated = isolated_ledger_root or AIA.isolated_ledger_root(official_root=official)
    if isolated is None:
        log("adverse alert hook skipped: isolated ledger would collide with official delivery db")
        return []
    return AIA.run_cycle_hook(
        rows=list((data or {}).get("signals") or []),
        official_delivery_root=official,
        isolated_ledger_root_path=isolated,
        now=now or now_sh(),
        dry_run=dry_run,
        fetch_1m_fn=fetch_1m_fn,
        fetch_15m_fn=fetch_15m_fn,
        log=log,
    )



def notification_fresh(row, pushed):
    return delivery_store().eligible(row, resolve_pushed_key(row, pushed), pushed, DELIVERY_CONTEXT, now_sh())


def update_route_journal(data, paths=None, book=None, **kwargs):
    selected = book or paper_journal.BOOK_FORMAL
    if selected == paper_journal.BOOK_V6_15M:
        # Critical safety gate: never replace live breaker calculation with a stale snapshot.
        with notify.timed(log,"v6_journal_critical_breaker"):
            return paper_journal.update_from_scan(data, paths=paths, book=book, **kwargs)
    if paths is None:
        paths = paper_journal.JournalPaths.default()
    return notify.queue_journal(delivery_store(), data, paths, selected)


def route_journal_log_line(journal):
    if journal.get("deferred"):
        return f"journal[{journal.get('book')}] queued after notifications (engineering budget bounded)"
    return paper_journal.journal_log_line(journal)


def defer_delivery_flag(*args, **kwargs):
    # Cosmetic paper 'alerted' flags cannot attest real chat delivery. No trading maths changed.
    log("paper delivery flag NOT set on HTTP acceptance; notify_runtime ledger is authoritative")


def _post_15m_first_break_prep(rows: list[dict], *, log=None, now_ms=None) -> bool:
    """Send one lightweight 15m first-break prep alert per coin.

    Returns True only when every merged notice was actually accepted (HTTP 2xx)
    or the idempotency ledger already recorded that send. A network or HTTP
    failure returns False so the caller does not set first_break_prep_sent.
    Intentional skips (already confirmed / same terminal shape / stale break)
    return True when nothing remains to send, so the scanner does not retry.
    """
    import first_break_prep as FBP
    import cross_exchange_merge as CEM
    ready = []
    skipped_blocked = 0
    try:
        import notify_display_policy as NDP
        stage_state = NDP.load_stage_tracking_state()
        NDP.bind_stage_state(stage_state)
    except Exception:
        NDP = None  # type: ignore
        stage_state = {}
    for s in rows or []:
        if not isinstance(s, dict):
            continue
        row = dict(s)
        row.setdefault("timeframe", row.get("tf") or "15m")
        if not FBP.is_prep_tf(row):
            continue
        # Un-broken 观望 / watch structures must never emit first_break_prep.
        if str(row.get("status") or "") in ("观望", "watch"):
            skipped_blocked += 1
            if log:
                log(
                    f"first-break prep skip unbroken_watch "
                    f"{row.get('exchange')} {row.get('symbol')} "
                    f"tf={row.get('timeframe') or row.get('tf') or '15m'}"
                )
            continue
        # PR19：破位棒超过新鲜窗口的 first_break_prep 一律拒发，state 被清空也不能倒流旧票。
        if NDP is not None and NDP.is_first_break_prep_stale(row, now_ms=now_ms):
            skipped_blocked += 1
            if log:
                log(
                    f"15m first-break prep skip stale_first_break_prep "
                    f"{row.get('exchange')} {row.get('symbol')}"
                )
            continue
        # PR17：已确认有效突破的票严禁倒流补发 first_break_prep。
        # PR19：同一形态即使已终态，也不得再发预备预警；不同窗口的新形态仍放行。
        if NDP is not None and NDP.row_already_valid_break(row, stage_state):
            skipped_blocked += 1
            if log:
                log(f"15m first-break prep skip already-confirmed {row.get('exchange')} {row.get('symbol')}")
            continue
        try:
            _bad, _why = PQ.is_hard_structure_unqualified(row)
        except Exception:
            _bad, _why = False, []
        if _bad:
            skipped_blocked += 1
            if log:
                log(
                    f"15m first-break prep skip hard_structure_unqualified "
                    f"{row.get('exchange')} {row.get('symbol')} reasons={_why}"
                )
            continue
        # 破颈当根 / 最新已收盘 / 现价已触及或越过 fib 1.0：预备预警已滞后，按已兑现放弃静默跳过。
        try:
            _fib_hit, _fib_why = FBP.prep_reached_fib10(row)
        except Exception as _fib_ex:
            _fib_hit, _fib_why = False, ""
            if log:
                log(
                    f"[WARN] 15m first-break prep fib10 check failed "
                    f"{row.get('exchange')} {row.get('symbol')} "
                    f"tf={row.get('timeframe') or row.get('tf') or '15m'} "
                    f"err={type(_fib_ex).__name__}: {_fib_ex}"
                )
        if _fib_hit:
            skipped_blocked += 1
            tf = row.get("timeframe") or row.get("tf") or "15m"
            if log:
                log(
                    f"first-break prep skip {_fib_why} "
                    f"{row.get('exchange')} {row.get('symbol')} tf={tf}"
                )
            try:
                if FBP.missed_notice_already_sent(row):
                    if log:
                        log(
                            f"missed_fib10_notice skip already-sent "
                            f"{row.get('exchange')} {row.get('symbol')} tf={tf}"
                        )
                else:
                    missed = FBP.build_missed_fib10_payload(row)
                    status, style, _excerpt = post_webhook(missed)
                    sent = (200 <= int(status or 0) < 300) or style in ("idempotent_skip", "ledger")
                    if sent:
                        FBP.mark_missed_notice_sent(row)
                    if log:
                        log(
                            f"missed_fib10_notice {row.get('exchange')} {row.get('symbol')} tf={tf} "
                            f"HTTP {status} style={style} sent={sent}"
                        )
            except Exception as _miss_ex:
                if log:
                    log(
                        f"[ERROR] missed_fib10_notice send failed "
                        f"{row.get('exchange')} {row.get('symbol')} tf={tf} "
                        f"err={type(_miss_ex).__name__}: {_miss_ex}\n"
                        + traceback.format_exc()
                    )
            try:
                import stage_tracking_followup as _STF
                _st = _STF._load_stage_state({"emitted": {}, "tickets": {}, "delivered_tickets": {}})
                tickets = _st.get("tickets") if isinstance(_st.get("tickets"), dict) else {}
                delivered = _st.get("delivered_tickets") if isinstance(_st.get("delivered_tickets"), dict) else {}
                for eid, snap in list(delivered.items()):
                    if not isinstance(snap, dict):
                        continue
                    if str(snap.get("symbol") or "") != str(row.get("symbol") or ""):
                        continue
                    if str(snap.get("tf") or "") != str(tf).lower().replace("v6-", "").replace("nested-", ""):
                        continue
                    ts = tickets.get(eid) if isinstance(tickets.get(eid), dict) else {}
                    ts = dict(ts)
                    ts["reached_fib10"] = True
                    ts["closed"] = True
                    ts["closed_reason"] = "missed_reached_fib10"
                    ts["terminal_reason"] = "missed_reached_fib10"
                    ts["no_more_entry"] = True
                    ts["missed_fib10_notice_emitted"] = True
                    tickets[eid] = ts
                    delivered.pop(eid, None)
                _st["tickets"] = tickets
                _st["delivered_tickets"] = delivered
                _STF._atomic_write(_STF.STATE_PATH, _st)
            except Exception as _cl_ex:
                if log:
                    log(
                        f"[WARN] missed_fib10 close-ticket skip "
                        f"{row.get('exchange')} {row.get('symbol')} "
                        f"err={type(_cl_ex).__name__}: {_cl_ex}"
                    )
            continue
        ready.append(row)
    if not ready:
        return bool(skipped_blocked)
    merged = CEM.merge_same_coin(ready)
    if NDP is not None:
        try:
            merged = NDP.prepare_push_batch(merged, record=True, state=stage_state)
            try:
                NDP.save_stage_tracking_state(stage_state)
            except Exception:
                pass
        except Exception as _disp_ex:
            if log:
                log(f"15m first-break prep display-policy skip: {type(_disp_ex).__name__}: {_disp_ex}")
    all_sent = True
    for row in merged:
        tf = row.get("timeframe") or row.get("tf") or "15m"
        try:
            payload = FBP.json_safe(FBP.build_prep_payload(row))
            status, style, _excerpt = post_webhook(payload)
        except Exception as _send_ex:
            all_sent = False
            if log:
                log(
                    f"[ERROR] 15m first-break prep send failed "
                    f"{row.get('exchange')} {row.get('symbol')} tf={tf} "
                    f"err={type(_send_ex).__name__}: {_send_ex}\n"
                    + traceback.format_exc()
                )
            continue
        sent = (200 <= int(status or 0) < 300) or style in ("idempotent_skip", "ledger")
        if not sent:
            try:
                import prebreak_watch_pool as PWP
                _ok, _why = PWP.freshness_ok(row)
            except Exception:
                _ok, _why = True, ""
            if not _ok:
                skipped_blocked += 1
                if log:
                    log(
                        f"first-break prep abandon after send fail {_why} "
                        f"{row.get('exchange')} {row.get('symbol')} "
                        f"tf={tf}"
                    )
            else:
                all_sent = False
                if log:
                    log(
                        f"first-break prep send failed; will retry inside freshness window "
                        f"{row.get('exchange')} {row.get('symbol')} tf={tf} HTTP {status}"
                    )
        if log:
            log(
                f"15m first-break prep {row.get('exchange')} {row.get('symbol')} "
                f"HTTP {status} style={style}"
            )
        # Peer venues were not sent; mark them once the primary send succeeded.
        if sent:
            try:
                import notify_idempotency as NI
                for peer in row.get("cross_exchange_peers") or []:
                    peer_payload = FBP.json_safe(FBP.build_prep_payload(peer))
                    NI.mark_payload_sent(peer_payload)
            except Exception as _peer_ex:
                if log:
                    log(
                        f"[WARN] 15m first-break prep peer ledger skip "
                        f"{row.get('exchange')} {row.get('symbol')} tf={tf} "
                        f"err={type(_peer_ex).__name__}: {_peer_ex}"
                    )
    return all_sent


def post_webhook(payload, styles=None):
    store=delivery_store()
    batch=store.begin(payload, now_sh())
    if batch is None:
        log("delivery already pending/final/quarantined; no duplicate transport")
        return 208, "ledger", "already recorded; not a new actual delivery"
    if payload.get("signals"):
        payload["signals"]=[s for s in payload["signals"] if notify.eid(s) in batch["event_ids"]]
        for s in payload["signals"]:
            ev=store.event(notify.eid(s)) or {}
            apply_notify_presentation(s, ev.get("delivery_delay"))
        # T-57：第一次破颈通知附三档综合加仓核算（目标总可亏 15/30/50）；短超时，失败降级跳过，绝不阻塞通知
        try:
            import break_sizing_notify as _BSN
            _BSN.attach_to_payload(payload, log=log)
            if isinstance(payload.get("notify_lines"), list) and payload.get("signals"):
                payload["notify_lines"] = [
                    s.get("notify_line") or s.get("notify_body") or ""
                    for s in payload["signals"]
                ]
        except Exception as _e:
            log(f"t57 break sizing skip: {type(_e).__name__}: {_e}")
    payload.update(notification_id=batch["id"], delivery_event_ids=batch["event_ids"],
                   delivery_ack_required=True, delivery_status="candidate_review_not_delivery",
                   parent_bot=notify.PARENT_BOT,
                   receipt_protocol="local_operator_v2; review -> send-intent -> actual SendToUser -> ack",
                   recovery_context=dict(DELIVERY_CONTEXT))
    payload["delivery_phases"]=[{"event_id":key,
        "first_structure_disclosure":store.event(key).get("first_structure_disclosure"),
        "requires_substantive_review":store.event(key).get("requires_substantive_review"),
        "phase":store.event(key).get("phase")} for key in batch["event_ids"]]
    store.attach_payload(batch["id"],payload)
    try:
        with notify.timed(log,"webhook_transport"):
            status,style,excerpt=_post_webhook_http(payload, styles=styles)
    except Exception:
        store.finish(batch["id"],0,"exception","",now_sh())
        raise
    store.finish(batch["id"],status,style,excerpt,now_sh())
    if 200 <= int(status or 0) < 300 and payload.get("signals"):
        try:
            import stage_tracking_followup as _STF
            _STF.register_delivered_tickets(payload["signals"], source="main_scan", notification_id=batch["id"], log=log)
        except Exception as _e:
            log(f"stage-tracking register skip: {type(_e).__name__}: {_e}")
            _note_core_error("register_tickets", _e)
    log(f"notification_id={batch['id']} transport_status={status}; accepted is NOT delivered")
    return status,style,excerpt


if __name__ == "__main__":
    raise SystemExit(main())
