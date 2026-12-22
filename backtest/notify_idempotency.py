"""Cross-workflow webhook idempotency ledger.

Key = (physical_pattern_key, event kind, bar_open_ms). Dynamic status is excluded
because physical_pattern_key already drops it. The ledger lives in
state/notify_idempotency.json so hs-scan-chain and hs-stage-watch-fast share it.

Check immediately before a webhook send. Register only after a successful send.
A rolling TTL and a max-entry cap keep the file from growing without bound.
"""
from __future__ import annotations

import json
import os
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
LEDGER_REL = "state/notify_idempotency.json"
TTL_MS = 14 * 24 * 3600 * 1000
MAX_ENTRIES = 8000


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


def make_key(physical_key: str, kind: str, bar_open_ms: int) -> str:
    return f"{physical_key}|{kind}|{int(bar_open_ms)}"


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


def keys_from_payload(payload: dict | None) -> list[str]:
    if not isinstance(payload, dict):
        return []
    kind = str(payload.get("kind") or "").strip()
    sigs = [s for s in (payload.get("signals") or []) if isinstance(s, dict)]
    if not sigs:
        sigs = [payload]
    out: list[str] = []
    seen: set[str] = set()
    for sig in sigs:
        knd = str(sig.get("kind") or kind or "").strip()
        phys = physical_key_of(sig) or physical_key_of(payload)
        if not phys or not knd:
            continue
        key = make_key(phys, knd, _bar_open_ms(sig, payload))
        if key not in seen:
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


def payload_already_sent(payload: dict | None, path: Path | None = None) -> bool:
    keys = keys_from_payload(payload)
    if not keys:
        return False
    data = load(path)
    entries = data.get("entries") or {}
    return all(k in entries for k in keys)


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
    mark_sent(keys_from_payload(payload), path=path)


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


def main(argv: list[str] | None = None) -> int:
    import sys
    args = list(sys.argv[1:] if argv is None else argv)
    if len(args) >= 3 and args[0] == "merge":
        merge_files(Path(args[1]), Path(args[2]))
        return 0
    if args and args[0] == "prune":
        p = ledger_path() or (ROOT / LEDGER_REL)
        data = prune(load(p))
        save(data, p)
        return 0
    print("usage: notify_idempotency.py merge LOCAL REMOTE | prune")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
