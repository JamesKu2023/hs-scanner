"""Cross-workflow webhook idempotency ledger.

Once-per-ticket events use a stable key (physical_pattern_key, event kind) that
does not drift with the latest scan bar. Bar-repeating events still bind
bar_open_ms. notification_id and wake_key are recorded as extra identities.

The ledger lives in state/notify_idempotency.json so hs-scan-chain and
hs-stage-watch-fast share it. Check immediately before a webhook send, after
union-merging the latest remote ledger. Register the full notice after a
successful send. Telegram delivery is recorded separately (`tg|` keys) as soon
as Telegram succeeds, so a later Grok webhook 400/disabled retry cannot resend
the same Telegram alert.
"""
from __future__ import annotations

import json
import os
import subprocess
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
LEDGER_REL = "state/notify_idempotency.json"
TTL_MS = 14 * 24 * 3600 * 1000
MAX_ENTRIES = 8000
TG_KEY_PREFIX = "tg|"

# Events that fire at most once per physical ticket. Their keys must not include
# the current scan bar, or stage-watch (11:00 bar) and scan-chain (11:15 bar)
# would treat the same notice as two different events.
ONCE_KINDS = frozenset({
    "stage_first_retest_entry",
    "stage_second_entry_hint",
    "first_break_prep",
    "missed_fib10_notice",
    "valid_break_confirm",
    "stage_first_entry_hint",
    "stage_three_close_left",
    "stage_third_entry_hint",
    "stage_fourth_entry_hint",
    "stage_rebreak_third_entry",
    "stage_rs_reject_second_entry",
    "stage_rs_reject_third_entry",
    "stage_ltf_preentry_window",
    "stage_ltf_preentry_cancel",
    "stage_reverse_incubating",
    "stage_reverse_handover",
    "stage_old_runner_force_exit",
})

# Same kind may fire again only when the reclaim rule upgrades (e.g. 站回线 -> 破右肩).
RULE_ONCE_KINDS = frozenset({
    "stage_reclaim_early_exit",
})

RECLAIM_FAMILY_KINDS = frozenset({
    "stage_ltf_neck_retest_start",
    "stage_ltf_rs_retest_start",
    "stage_reclaim_warn_no_add",
    "stage_high_vol_up_warn",
    "stage_ltf_rs_strong_vol_warn",
    "stage_neck_reclaim_warn",
    "stage_ltf_neck_reclaim_success",
    "stage_ltf_rs_reclaim_success",
    "stage_reclaim_early_exit",
})


def ledger_path() -> Path | None:
    override = (os.environ.get("HS_NOTIFY_IDEMPOTENCY_PATH") or "").strip()
    if override:
        return Path(override)
    # Unit tests must not write the production ledger unless they opt in.
    if os.environ.get("PYTEST_CURRENT_TEST") and os.environ.get("HS_NOTIFY_IDEMPOTENCY") != "1":
        return None
    return ROOT / LEDGER_REL


def _now_ms() -> int:
    return int(time.time() * 1000)


def is_once_kind(kind: str) -> bool:
    return str(kind or "").strip() in ONCE_KINDS


def _rule_of(row: dict | None) -> str:
    if not isinstance(row, dict):
        return ""
    layer = row.get("t90_reclaim_layer")
    if isinstance(layer, dict) and layer.get("rule"):
        return str(layer.get("rule") or "").strip()
    return str(row.get("reclaim_rule") or row.get("rule") or "").strip()


def make_key(physical_key: str, kind: str, bar_open_ms: int | None = None, rule: str | None = None) -> str:
    kind = str(kind or "").strip()
    if is_once_kind(kind):
        return f"{physical_key}|{kind}"
    if kind in RULE_ONCE_KINDS:
        token = str(rule or "").strip() or "once"
        return f"{physical_key}|{kind}|{token}"
    return f"{physical_key}|{kind}|{int(bar_open_ms or 0)}"


def coin_scope_key(row: dict | None, kind: str, bar_open_ms: int | None = None) -> str:
    """Cross-exchange identity: same coin / tf / side / kind, ignoring venue."""
    if not isinstance(row, dict):
        return ""
    try:
        import cross_exchange_merge as CEM
        coin = CEM.coin_key(str(row.get("symbol") or ""), str(row.get("exchange") or "binance"))
    except Exception:
        coin = str(row.get("symbol") or "")
    tf = str(row.get("timeframe") or row.get("tf") or "15m").lower()
    side = str(row.get("side") or "").lower() or "short"
    kind = str(kind or "").strip()
    if not coin or not kind:
        return ""
    if is_once_kind(kind) or kind in RULE_ONCE_KINDS:
        rule = _rule_of(row)
        extra = f"|{rule}" if kind in RULE_ONCE_KINDS and rule else ""
        return f"xex|{coin}|{tf}|{side}|{kind}{extra}"
    if kind in RECLAIM_FAMILY_KINDS:
        return f"xex|{coin}|{tf}|{side}|reclaim|{int(bar_open_ms or 0)}"
    return f"xex|{coin}|{tf}|{side}|{kind}|{int(bar_open_ms or 0)}"


def stable_key(physical_key: str, kind: str) -> str:
    return f"{physical_key}|{kind}"


def physical_key_of(row: dict | None) -> str:
    if not isinstance(row, dict):
        return ""
    try:
        import notify_delivery as nd
        key = nd.physical_pattern_key(row)
        if key:
            return key
    except Exception:
        pass
    try:
        import stage_tracking_followup as stf
        return stf.physical_ticket_key(row) or ""
    except Exception:
        return ""


def _bar_open_ms(row: dict, payload: dict | None = None) -> int:
    for src in (row, payload or {}):
        if not isinstance(src, dict):
            continue
        if src.get("bar_open_ms") is not None:
            try:
                return int(src["bar_open_ms"])
            except (TypeError, ValueError):
                pass
    cms = None
    for src in (row, payload or {}):
        if isinstance(src, dict) and src.get("confirm_close_ms") is not None:
            try:
                cms = int(src["confirm_close_ms"])
                break
            except (TypeError, ValueError):
                pass
    step = 900_000
    tf = str((row or {}).get("timeframe") or (row or {}).get("tf") or "").lower()
    step = {"5m": 300_000, "15m": 900_000, "1h": 3_600_000, "4h": 14_400_000}.get(tf, step)
    if cms and cms > 0:
        return max(0, cms - step)
    return 0


def _payload_rows(payload: dict | None) -> tuple[str, list[dict]]:
    if not isinstance(payload, dict):
        return "", []
    kind = str(payload.get("kind") or "").strip()
    sigs = [s for s in (payload.get("signals") or []) if isinstance(s, dict)]
    if not sigs:
        sigs = [payload]
    return kind, sigs


def _fallback_identity(payload: dict | None, sig: dict | None = None) -> str:
    srcs = [s for s in (sig, payload) if isinstance(s, dict)]
    symbol = ""
    exchange = ""
    kind = ""
    for src in srcs:
        symbol = symbol or str(src.get("symbol") or "").strip()
        exchange = exchange or str(src.get("exchange") or "").strip()
        kind = kind or str(src.get("kind") or "").strip()
    if isinstance(payload, dict):
        kind = kind or str(payload.get("kind") or "").strip()
        nid = str(payload.get("notification_id") or "").strip()
        wake = str(payload.get("wake_key") or payload.get("_key") or "").strip()
        if nid:
            return f"nid|{nid}"
        if wake:
            return f"wake|{wake}"
    if symbol and kind:
        return f"{exchange or 'binance'}|{symbol}|{kind}"
    return ""


def keys_from_payload(payload: dict | None) -> list[str]:
    kind, sigs = _payload_rows(payload)
    out: list[str] = []
    seen: set[str] = set()
    for sig in sigs:
        knd = str(sig.get("kind") or kind or "").strip()
        phys = physical_key_of(sig) or physical_key_of(payload)
        if not phys or not knd:
            fb = _fallback_identity(payload, sig)
            if fb and fb not in seen:
                seen.add(fb)
                out.append(fb)
            continue
        key = make_key(phys, knd, _bar_open_ms(sig, payload), _rule_of(sig) or _rule_of(payload))
        if key not in seen:
            seen.add(key)
            out.append(key)
        xex = coin_scope_key(sig if sig.get("symbol") else payload, knd, _bar_open_ms(sig, payload))
        if xex and xex not in seen:
            seen.add(xex)
            out.append(xex)
    return out


def identity_keys_from_payload(payload: dict | None) -> list[str]:
    """All identities that mean 'this notice already went out'."""
    kind, sigs = _payload_rows(payload)
    out: list[str] = []
    seen: set[str] = set()

    def _add(key: str) -> None:
        key = str(key or "").strip()
        if key and key not in seen:
            seen.add(key)
            out.append(key)

    if isinstance(payload, dict):
        nid = payload.get("notification_id")
        if nid:
            _add(f"nid|{nid}")
        wake = payload.get("wake_key") or payload.get("_key")
        if wake:
            _add(f"wake|{wake}")
    for sig in sigs:
        knd = str(sig.get("kind") or kind or "").strip()
        phys = physical_key_of(sig) or physical_key_of(payload if isinstance(payload, dict) else None)
        bar = _bar_open_ms(sig, payload if isinstance(payload, dict) else None)
        if phys and knd:
            # Stable phys|kind is only for once-per-ticket events. Bar-repeating
            # kinds (high-vol warn, trailing-stop hints, ...) must keep bar_open_ms
            # so a later candle is not treated as already sent.
            rule = _rule_of(sig) or _rule_of(payload if isinstance(payload, dict) else None)
            if is_once_kind(knd):
                _add(stable_key(phys, knd))
                _add(make_key(phys, knd, bar, rule))
            elif knd in RULE_ONCE_KINDS:
                _add(make_key(phys, knd, bar, rule))
            _add(f"{phys}|{knd}|{int(bar)}")
            xex = coin_scope_key(sig if isinstance(sig, dict) else payload, knd, bar)
            if xex:
                _add(xex)
        nid = sig.get("notification_id")
        if nid:
            _add(f"nid|{nid}")
        wake = sig.get("wake_key") or sig.get("_key") or sig.get("event_id")
        if wake:
            _add(f"wake|{wake}")
    return out


def mark_keys_from_payload(payload: dict | None) -> list[str]:
    """Keys written after a successful send: primary keys plus extra identities."""
    keys = keys_from_payload(payload)
    extra = identity_keys_from_payload(payload)
    out: list[str] = []
    seen: set[str] = set()
    for key in keys + extra:
        if key and key not in seen:
            seen.add(key)
            out.append(key)
    return out


def _empty() -> dict:
    return {"version": 1, "entries": {}}


def load(path: Path | None = None) -> dict:
    p = path if path is not None else ledger_path()
    if p is None or not p.exists():
        return _empty()
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return _empty()
    if not isinstance(data, dict):
        return _empty()
    entries = data.get("entries")
    if not isinstance(entries, dict):
        data["entries"] = {}
    data.setdefault("version", 1)
    return data


def prune(data: dict, *, now_ms: int | None = None, ttl_ms: int = TTL_MS, max_entries: int = MAX_ENTRIES) -> dict:
    now_ms = _now_ms() if now_ms is None else int(now_ms)
    entries = data.get("entries") if isinstance(data.get("entries"), dict) else {}
    kept = []
    for key, rec in entries.items():
        if not isinstance(rec, dict):
            continue
        try:
            at_ms = int(rec.get("at_ms") or 0)
        except (TypeError, ValueError):
            at_ms = 0
        if at_ms and now_ms - at_ms > ttl_ms:
            continue
        kept.append((at_ms, str(key), rec))
    kept.sort(key=lambda it: it[0], reverse=True)
    if max_entries > 0:
        kept = kept[: int(max_entries)]
    data["entries"] = {k: rec for _, k, rec in kept}
    data["version"] = 1
    data["pruned_at_ms"] = now_ms
    return data


def save(data: dict, path: Path | None = None) -> None:
    p = path if path is not None else ledger_path()
    if p is None:
        return
    p.parent.mkdir(parents=True, exist_ok=True)
    prune(data)
    tmp = p.with_name(p.name + ".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=1, default=str) + "\n", encoding="utf-8")
    tmp.replace(p)


def seen(key: str, path: Path | None = None) -> bool:
    if not key:
        return False
    data = load(path)
    return key in (data.get("entries") or {})


def _entry_matches_once(entries: dict, phys: str, kind: str) -> bool:
    if not phys or not kind:
        return False
    stable = stable_key(phys, kind)
    if stable in entries:
        return True
    prefix = stable + "|"
    return any(str(k) == stable or str(k).startswith(prefix) for k in entries)


def payload_already_sent(payload: dict | None, path: Path | None = None) -> bool:
    data = load(path)
    entries = data.get("entries") or {}
    if not entries:
        return False
    identities = identity_keys_from_payload(payload)
    if any(k in entries for k in identities):
        return True
    kind, sigs = _payload_rows(payload)
    once_hits = []
    bar_keys = []
    for sig in sigs:
        knd = str(sig.get("kind") or kind or "").strip()
        phys = physical_key_of(sig) or physical_key_of(payload if isinstance(payload, dict) else None)
        if not phys or not knd:
            continue
        if is_once_kind(knd) or knd in RULE_ONCE_KINDS:
            if is_once_kind(knd):
                once_hits.append(_entry_matches_once(entries, phys, knd))
            else:
                rule = _rule_of(sig) or _rule_of(payload if isinstance(payload, dict) else None)
                once_hits.append(make_key(phys, knd, None, rule) in entries)
        else:
            bar_keys.append(make_key(phys, knd, _bar_open_ms(sig, payload if isinstance(payload, dict) else None)))
        xex = coin_scope_key(sig, knd, _bar_open_ms(sig, payload if isinstance(payload, dict) else None))
        if xex and xex in entries:
            return True
    if once_hits and all(once_hits) and not bar_keys:
        return True
    if bar_keys and all(k in entries for k in bar_keys) and (not once_hits or all(once_hits)):
        return True
    keys = keys_from_payload(payload)
    return bool(keys) and all(k in entries for k in keys)


def mark_sent(keys: list[str], *, path: Path | None = None, now_ms: int | None = None, extra: dict | None = None) -> None:
    p = path if path is not None else ledger_path()
    if p is None or not keys:
        return
    data = load(p)
    entries = data.setdefault("entries", {})
    at_ms = _now_ms() if now_ms is None else int(now_ms)
    for key in keys:
        if not key:
            continue
        rec = {"at_ms": at_ms, "key": key}
        if extra:
            rec.update(extra)
        entries[key] = rec
    save(data, p)


def mark_payload_sent(payload: dict | None, *, path: Path | None = None) -> None:
    mark_sent(mark_keys_from_payload(payload), path=path)


def telegram_mark_keys_from_payload(payload: dict | None) -> list[str]:
    """Ledger keys that mean this notice already went out on Telegram."""
    out: list[str] = []
    seen: set[str] = set()
    for key in mark_keys_from_payload(payload):
        tg_key = TG_KEY_PREFIX + key
        if tg_key not in seen:
            seen.add(tg_key)
            out.append(tg_key)
    return out


def payload_telegram_already_sent(payload: dict | None, path: Path | None = None) -> bool:
    """True when Telegram already delivered this event, even if Grok did not."""
    if payload_already_sent(payload, path=path):
        return True
    data = load(path)
    entries = data.get("entries") or {}
    if not entries:
        return False
    keys = telegram_mark_keys_from_payload(payload)
    return bool(keys) and any(k in entries for k in keys)


def mark_payload_telegram_sent(payload: dict | None, *, path: Path | None = None) -> None:
    mark_sent(
        telegram_mark_keys_from_payload(payload),
        path=path,
        extra={"channel": "telegram"},
    )


def merge_ledgers(local: dict, remote: dict) -> dict:
    """Union of keys. The later at_ms wins when both sides recorded the same key."""
    out = _empty()
    merged: dict[str, dict] = {}
    for src in (remote, local):
        entries = src.get("entries") if isinstance(src, dict) else None
        if not isinstance(entries, dict):
            continue
        for key, rec in entries.items():
            if not isinstance(rec, dict):
                continue
            prev = merged.get(str(key))
            if prev is None or int(rec.get("at_ms") or 0) >= int(prev.get("at_ms") or 0):
                merged[str(key)] = dict(rec)
    out["entries"] = merged
    return prune(out)


def merge_files(local_path: Path, remote_path: Path) -> dict:
    merged = merge_ledgers(load(local_path), load(remote_path))
    save(merged, local_path)
    return merged


def union_remote_keys(local: dict, remote: dict) -> dict:
    """Strict remote ∪ local. Never drops a key that either side already recorded."""
    return merge_ledgers(local, remote)


def _git_show_remote_ledger(branch: str) -> str:
    ref = f"origin/{branch}:{LEDGER_REL}"
    res = subprocess.run(
        ["git", "-C", str(ROOT), "show", ref],
        capture_output=True, text=True, timeout=30,
    )
    if res.returncode != 0:
        return ""
    return res.stdout or ""


def sync_remote_ledger(*, branch: str | None = None, path: Path | None = None, fetch: bool = True) -> dict:
    """Fetch origin and union-merge the remote ledger into the local file.

    Scan-chain can sit on a checkout that is many minutes old. Stage-watch may
    have written keys in that window. Always refresh immediately before send.
    """
    p = path if path is not None else ledger_path()
    if p is None:
        # Pytest isolation: never touch the production ledger or the network.
        return _empty()
    branch = (branch or os.environ.get("GITHUB_REF_NAME") or "main").strip() or "main"
    if fetch and not (
        os.environ.get("PYTEST_CURRENT_TEST") and os.environ.get("HS_NOTIFY_IDEMPOTENCY_SYNC") != "1"
    ):
        subprocess.run(
            ["git", "-C", str(ROOT), "fetch", "-q", "--no-tags", "origin", branch],
            capture_output=True, text=True, timeout=40,
        )
    remote_txt = ""
    remote_override = (os.environ.get("HS_NOTIFY_IDEMPOTENCY_REMOTE_PATH") or "").strip()
    if remote_override and Path(remote_override).exists():
        remote_txt = Path(remote_override).read_text(encoding="utf-8")
    else:
        try:
            remote_txt = _git_show_remote_ledger(branch)
        except Exception:
            remote_txt = ""
    local = load(p) if p.exists() else _empty()
    if remote_txt.strip():
        try:
            remote = json.loads(remote_txt)
        except ValueError:
            remote = _empty()
        merged = union_remote_keys(local, remote if isinstance(remote, dict) else _empty())
        save(merged, p)
        return merged
    return local


def main(argv: list[str] | None = None) -> int:
    import sys
    args = list(sys.argv[1:] if argv is None else argv)
    if len(args) >= 3 and args[0] == "merge":
        merge_files(Path(args[1]), Path(args[2]))
        return 0
    if args and args[0] == "sync-remote":
        branch = args[1] if len(args) > 1 else "main"
        sync_remote_ledger(branch=branch, path=ROOT / LEDGER_REL, fetch=True)
        return 0
    if args and args[0] == "prune":
        p = ledger_path() or (ROOT / LEDGER_REL)
        data = prune(load(p))
        save(data, p)
        return 0
    print("usage: notify_idempotency.py merge LOCAL REMOTE | sync-remote [branch] | prune")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
