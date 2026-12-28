#!/usr/bin/env python
"""T-72: merge stage_tracking state with the latest copy on origin before a workflow commits.

A chain run refreshes state at its start and may commit ~15-30 min later. Its
`git pull --rebase -X theirs` then lets that stale copy overwrite newer
stage-watch commits. On 12-18 13:35 this wiped `emitted` and the KAITO branch-B
flags written by stage-watch at 13:32, and the 13:51 scan re-emitted and re-woke
the same KAITO neck-reclaim notice.

Merge rules (monotonic; never drops progress):
- emitted: union by key. If both sides have a key, keep the record that was woken
  (wake_attempted) if only one was; otherwise keep the earlier `at`.
- tickets: union by event_id; per ticket union of fields. Local wins on conflict,
  except terminal_reason / *_emitted / *_hinted / *_warned / *_confirmed flags are
  kept if either side has them truthy. `invalidated` is dropped when the merged
  ticket has neck_reclaim_confirmed (old 「破位失效」 marker must not stop branch B).
  hs-scan-chain rewrite merge prefers the remote copy of every tickets[tid] that
  already exists on origin, so a 10-minute stale scan snapshot cannot roll back
  progress fields such as second_entry_ep / t90_reclaim_warn_state /
  soft_reclaim_emitted that hs-stage-watch-fast just wrote.
- delivered_tickets: union by event_id, local wins on conflict.
- other top-level keys: local wins, remote-only keys kept.

Usage: merge_stage_state.py LOCAL REMOTE_COPY
"""
from __future__ import annotations

import datetime as dt

import json
import sys
from pathlib import Path

STICKY_SUFFIXES = ("_emitted", "_hinted", "_warned", "_confirmed")


def _load(p: Path) -> dict:
    try:
        d = json.loads(p.read_text(encoding="utf-8"))
        return d if isinstance(d, dict) else {}
    except (OSError, ValueError):
        return {}


def _merge_emitted(local: dict, remote: dict) -> dict:
    out = dict(remote)
    for k, lv in local.items():
        rv = out.get(k)
        if not isinstance(rv, dict) or not isinstance(lv, dict):
            out[k] = lv
            continue
        def _real_wake(e: dict) -> bool:
            # A disabled / not-sent wake is not a real attempt.
            return bool(e.get("wake_attempted")) and e.get("wake_style") not in ("disabled", "no-key", "no-url")

        def _accepted(e: dict) -> bool:
            return e.get("wake_status") == "accepted_not_delivered"

        la, ra = _accepted(lv), _accepted(rv)
        if la != ra:
            # accepted_not_delivered always beats disabled / wake_failed.
            out[k] = lv if la else rv
            continue
        # Record-only -> promoted-once: keep the promoted side.
        lp, rp = bool(lv.get("promoted_from_record_only")), bool(rv.get("promoted_from_record_only"))
        if lp != rp and not (la or ra):
            out[k] = lv if lp else rv
            continue
        lw, rw = _real_wake(lv), _real_wake(rv)
        if lw != rw:
            out[k] = lv if lw else rv
            continue
        elif str(rv.get("at") or "") and str(rv.get("at") or "") < str(lv.get("at") or ""):
            out[k] = rv
        else:
            out[k] = lv
    return out


def _empty_progress(v) -> bool:
    return v in (None, "", [], {}, False)


def prefer_remote_existing_tickets(env: dict | None = None) -> bool:
    """hs-scan-chain holds a stale ticket snapshot; origin is the live progress."""
    src = env if env is not None else __import__("os").environ
    flag = str(src.get("HS_STAGE_MERGE_PREFER_REMOTE_TICKETS") or "").strip().lower()
    if flag in {"1", "true", "yes", "on"}:
        return True
    if str(src.get("GITHUB_WORKFLOW") or "").strip() == "hs-scan-chain":
        return True
    skip = str(src.get("HS_CHAIN_SKIP_STAGE_WEBHOOK") or "").strip().lower()
    if skip in {"1", "true", "yes", "on"}:
        return True
    if "HS_CHAIN_STAGE_WATCH" in src and str(src.get("HS_CHAIN_STAGE_WATCH") or "").strip() != "1":
        return True
    return False


def _merge_ticket(local: dict, remote: dict, *, prefer_remote: bool = False) -> dict:
    if prefer_remote:
        # Remote already-advanced fields win. Local may only fill keys the
        # remote copy does not yet have (new ticket progress written this run).
        out = dict(remote)
        for k, v in local.items():
            if k not in out or _empty_progress(out.get(k)):
                out[k] = v
            elif isinstance(out.get(k), dict) and isinstance(v, dict):
                merged_d = dict(out[k])
                for dk, dv in v.items():
                    if dk not in merged_d or _empty_progress(merged_d.get(dk)):
                        merged_d[dk] = dv
                out[k] = merged_d
    else:
        out = dict(remote)
        out.update(local)
    # Deep-merge nested stage sizing dict so neither side wipes the other.
    r_t57 = remote.get("t57b_stages") if isinstance(remote.get("t57b_stages"), dict) else {}
    l_t57 = local.get("t57b_stages") if isinstance(local.get("t57b_stages"), dict) else {}
    if r_t57 or l_t57:
        if prefer_remote:
            merged_t57 = dict(l_t57)
            merged_t57.update(r_t57)
        else:
            merged_t57 = dict(r_t57)
            merged_t57.update(l_t57)
        out["t57b_stages"] = merged_t57
    # Union monotonic list fields.
    for lf in ("hv_warn_bars", "fib_emitted", "t85_start_episodes", "rs_intrabar_pierce_bars",
               "t90_reclaim_exit_keys", "t90_reclaim_warn_keys"):
        rl = remote.get(lf) if isinstance(remote.get(lf), list) else []
        ll = local.get(lf) if isinstance(local.get(lf), list) else []
        if rl or ll:
            seen = []
            for item in rl + ll:
                if item not in seen:
                    seen.append(item)
            out[lf] = seen
    r_warn = remote.get("t90_reclaim_warn_state") if isinstance(remote.get("t90_reclaim_warn_state"), dict) else {}
    l_warn = local.get("t90_reclaim_warn_state") if isinstance(local.get("t90_reclaim_warn_state"), dict) else {}
    if (r_warn or l_warn) and ("last_severity" in r_warn or "last_severity" in l_warn):
        r_sev = int(r_warn.get("last_severity") or 0)
        l_sev = int(l_warn.get("last_severity") or 0)
        if l_sev > r_sev:
            out["t90_reclaim_warn_state"] = dict(l_warn)
        elif r_sev > l_sev:
            out["t90_reclaim_warn_state"] = dict(r_warn)
        else:
            r_ms = int(r_warn.get("last_bar_ms") or 0)
            l_ms = int(l_warn.get("last_bar_ms") or 0)
            out["t90_reclaim_warn_state"] = dict(l_warn if l_ms >= r_ms else r_warn)
    # Monotonic branch B retention.
    if remote.get("branch") == "B" or local.get("branch") == "B":
        out["branch"] = "B"
    for src in (remote, local):
        for f, v in src.items():
            if (f in ("terminal_reason", "closed", "closed_reason", "closed_at_ms") or f.endswith(STICKY_SUFFIXES)) and v and not out.get(f):
                out[f] = v
    for bf in ("neck_reclaim_bar", "neck_reclaim_complete_i", "neck_reclaim_close_ms",
               "retest_success_open", "invalidated_cleared_by_branch_b",
               "branch_b_rs_reject_i", "branch_b_rs_reject_close_ms",
               "ltf_neck_reclaim_close_ms", "ltf_neck_reclaim_bar", "t85_rs_reject_bar"):
        if not out.get(bf):
            for src in (remote, local):
                if src.get(bf):
                    out[bf] = src[bf]
                    break
    if out.get("terminal_reason") and not out.get("terminal_at"):
        for src in (remote, local):
            if src.get("terminal_at"):
                out["terminal_at"] = src["terminal_at"]
    # A ticket whose false RS-reject flags were cleared must not get them back from the other copy.
    if local.get("false_rs_reject_cleared") or remote.get("false_rs_reject_cleared"):
        out["false_rs_reject_cleared"] = True
        cleared_side = local if local.get("false_rs_reject_cleared") else remote
        for f in ("rs_reject_bar", "branch_b_second_hinted", "branch_b_rs_reject_i",
                  "branch_b_rs_reject_close_ms", "second_entry_hinted"):
            if f in cleared_side:
                out[f] = cleared_side[f]
            else:
                out.pop(f, None)
        if local.get("false_rebreak_cleared") or remote.get("false_rebreak_cleared"):
            out["false_rebreak_cleared"] = True
            if local.get("false_rebreak_cleared_v2") or remote.get("false_rebreak_cleared_v2"):
                out["false_rebreak_cleared_v2"] = True
            def _real(side: dict) -> bool:
                # DOGS 12-18 23:45 rs reject was a false positive; it does not count.
                return bool(side.get("branch_b_rs_reject_i")) and side.get("rs_reject_bar") != "12-18 23:45"
            real_reject = _real(local) or _real(remote) or _real(out)
            if not real_reject:
                # No real RS reject yet: any third/rebreak flags on this ticket are the false ones.
                for f in ("branch_b_third_hinted", "third_entry_hinted", "branch_b_rebreak_i",
                          "branch_b_rebreak_vol_reference"):
                    out.pop(f, None)
    if out.get("neck_reclaim_confirmed") and out.get("invalidated"):
        out.pop("invalidated", None)
        out["invalidated_cleared_by_branch_b"] = True
    if out.get("invalidated") and not out.get("first_entry_hinted") and not out.get("neck_reclaim_confirmed"):
        out.pop("invalidated", None)
    return out


# T-100: a deliberate reopen (manual or rule-based) stamps reopened_at_ms and removes the
# close fields. A long run that loaded the ticket while it was still closed (e.g. 12-20 17:33
# chain run) must not bring that old close back through the sticky-close merge. A close whose
# own timestamp is at/after the reopen is a new close and is kept.
_CLOSE_FIELDS = ("closed", "closed_reason", "closed_at_ms", "terminal_reason", "terminal_at", "no_more_entry")


def _ts_ms(v) -> int | None:
    if v is None or v == "" or isinstance(v, bool):
        return None
    try:
        return int(v)
    except (TypeError, ValueError):
        pass
    try:
        d = dt.datetime.fromisoformat(str(v))
        if d.tzinfo is None:
            d = d.replace(tzinfo=dt.timezone(dt.timedelta(hours=8)))
        return int(d.timestamp() * 1000)
    except ValueError:
        return None


def _close_stamp_ms(t: dict) -> int | None:
    stamps = [m for m in (_ts_ms(t.get("terminal_at")), _ts_ms(t.get("closed_at_ms"))) if m is not None]
    return max(stamps) if stamps else None


def _is_closed_copy(t: dict) -> bool:
    return bool(t.get("closed")) or bool(t.get("terminal_reason"))


def _apply_reopen(out: dict, local: dict, remote: dict) -> dict:
    stamps = [m for m in (_ts_ms(local.get("reopened_at_ms")), _ts_ms(remote.get("reopened_at_ms"))) if m]
    if not stamps:
        return out
    reopen = max(stamps)
    out["reopened_at_ms"] = reopen
    closed_sides = [s for s in (local, remote) if _is_closed_copy(s)]
    if not closed_sides:
        return out
    for s in closed_sides:
        cs = _close_stamp_ms(s)
        if cs is None or cs >= reopen:
            return out  # a close at/after the reopen (or undated) wins
    for f in _CLOSE_FIELDS:
        out.pop(f, None)
    return out


def merge(local: dict, remote: dict, *, prefer_remote_tickets: bool | None = None) -> dict:
    if prefer_remote_tickets is None:
        prefer_remote_tickets = prefer_remote_existing_tickets()
    out = dict(remote)
    out.update(local)
    out["emitted"] = _merge_emitted(local.get("emitted") or {}, remote.get("emitted") or {})
    lt, rt = local.get("tickets") or {}, remote.get("tickets") or {}
    tickets = {}
    for tid in list(rt) + [t for t in lt if t not in rt]:
        a, b = lt.get(tid), rt.get(tid)
        if isinstance(a, dict) and isinstance(b, dict):
            tickets[tid] = _apply_reopen(
                _merge_ticket(a, b, prefer_remote=bool(prefer_remote_tickets)), a, b
            )
        elif prefer_remote_tickets and isinstance(b, dict):
            tickets[tid] = b
        else:
            tickets[tid] = a if isinstance(a, dict) else b
    out["tickets"] = tickets
    if prefer_remote_tickets:
        dd = dict(local.get("delivered_tickets") or {})
        dd.update(remote.get("delivered_tickets") or {})
        for eid, snap in (local.get("delivered_tickets") or {}).items():
            if eid not in (remote.get("delivered_tickets") or {}):
                dd[eid] = snap
    else:
        dd = dict(remote.get("delivered_tickets") or {})
        dd.update(local.get("delivered_tickets") or {})
    out["delivered_tickets"] = dd
    sd = dict(remote.get("sent_dedup_keys") or {})
    sd.update(local.get("sent_dedup_keys") or {})
    if sd:
        out["sent_dedup_keys"] = sd
    try:
        import notify_display_policy as NDP
        merged_review = NDP._merge_review_buckets(
            local.get("display_review") or {},
            remote.get("display_review") or {},
            {"events": local.get("display_review_events") or [], "recent_signals": local.get("display_review_recent_signals") or []},
            {"events": remote.get("display_review_events") or [], "recent_signals": remote.get("display_review_recent_signals") or []},
        )
        out["display_review"] = merged_review
        out["display_review_events"] = list(merged_review.get("events") or [])
        out["display_review_recent_signals"] = list(merged_review.get("recent_signals") or [])
    except Exception:
        pass
    try:
        import stage_tracking_followup as STF
        out = STF.merge_twin_tickets_in_state(out)
    except Exception:
        pass
    return out


def main(argv: list[str]) -> int:
    if len(argv) != 3:
        print(__doc__)
        return 2
    local_p, remote_p = Path(argv[1]), Path(argv[2])
    if not local_p.exists() or not remote_p.exists():
        print(f"[merge-stage-state] skip: local={local_p.exists()} remote={remote_p.exists()}")
        return 0
    merged = merge(_load(local_p), _load(remote_p), prefer_remote_tickets=prefer_remote_existing_tickets())
    local_p.write_text(json.dumps(merged, ensure_ascii=False, indent=1, default=str) + "\n", encoding="utf-8")
    print(f"[merge-stage-state] emitted={len(merged['emitted'])} tickets={len(merged['tickets'])} "
          f"delivered={len(merged['delivered_tickets'])}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
