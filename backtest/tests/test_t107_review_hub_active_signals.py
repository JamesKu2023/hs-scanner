"""T-107: hs-review-hub v2.2 active wall, pre_trade_eval, and terminal回流.

Covers qualified-ticket upsert + whitelist fields, stage upgrades, hard-structure
block (CYSUSDT L_ms == t1), terminal delist without double-counting official OOS,
zero-diff idempotency, privacy sanitization, and read-only state/.
Tests passing is not a profitability proof.
"""
from __future__ import annotations

import hashlib
import json
import shutil
import sys
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parent
for _p in (str(HERE), str(ROOT / "research"), str(ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import pattern_quality as PQ  # noqa: E402
import review_hub_sync as RHS  # noqa: E402
import scan_health as SH  # noqa: E402

CST = ZoneInfo("Asia/Shanghai")
CYS_EID = "evt-ef3111ea3d170cc8d41cb58304a2ebf26a171d0248e1b45be9827ba98d9e53dd"
OK_EID = "evt-ok-ena-15m-short-20261222"
HUB_SCRIPTS = Path("/tmp/hs-review-hub/scripts")

WHITELIST_RULES = [
    {"tag": "weak_pattern_chase", "name": "弱形硬做", "count": 14, "hits_7d": 4,
     "last_seen": "2026-12-19", "zero_recurrence_streak": 13, "status": "red", "case_ids": []},
    {"tag": "counter_trend_cluster", "name": "逆大盘同源扎堆", "count": 7, "hits_7d": 6,
     "last_seen": "2026-12-22", "zero_recurrence_streak": 0, "status": "red", "case_ids": []},
    {"tag": "cluster_overexposure", "name": "同源批簇/跨所叠加", "count": 5, "hits_7d": 5,
     "last_seen": "2026-12-22", "zero_recurrence_streak": 0, "status": "red", "case_ids": []},
    {"tag": "tail_wave_chase", "name": "尾波追接", "count": 5, "hits_7d": 0,
     "last_seen": "2026-12-11", "zero_recurrence_streak": 26, "status": "green", "case_ids": []},
    {"tag": "fake_volume_break", "name": "假量破颈", "count": 3, "hits_7d": 1,
     "last_seen": "2026-12-16", "zero_recurrence_streak": 22, "status": "green", "case_ids": []},
]

ACTIVE_ALLOWED = {
    "signal_id", "symbol", "exchange", "tf", "direction", "stage",
    "entry_price", "stop_loss", "tp1", "rr", "neckline_angle_deg",
    "market_regime", "cluster_count", "remaining_to_fib10_pct",
    "defect_flags", "chart_path", "detected_at_bj", "pre_trade_eval",
}
EVAL_REQUIRED = {
    "verdict", "verdict_label", "rr", "matched_rules", "reasons",
    "similar_case_ids", "evaluated_at_bj", "engine",
}


def _ms(y, mo, d, h, m=0) -> int:
    return int(datetime(y, mo, d, h, m, tzinfo=CST).timestamp() * 1000)


L_CYS = _ms(2026, 12, 22, 11, 0)
L_OK = _ms(2026, 12, 22, 10, 0)
T1_OK = _ms(2026, 12, 22, 11, 0)
TB_OK = _ms(2026, 12, 22, 16, 30)


def _write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def _sha256_tree(path: Path) -> str:
    h = hashlib.sha256()
    if not path.exists():
        return h.hexdigest()
    for p in sorted(path.rglob("*")):
        if p.is_file():
            h.update(str(p.relative_to(path)).encode())
            h.update(p.read_bytes())
    return h.hexdigest()


def _hub(tmp_path: Path, *, cases=None, with_scripts: bool = False) -> Path:
    hub = tmp_path / "hs-review-hub"
    _write_json(hub / "data" / "review_ledger.json", {
        "schema_version": "2.0",
        "updated_at_bj": "2026-12-22 16:05 (UTC+8)",
        "privacy_sanitized": True,
        "oos_target": 50,
        "cases": cases or [],
    })
    _write_json(hub / "data" / "lesson_rules.json", {
        "schema_version": "2.0",
        "updated_at_bj": "2026-12-22 16:05 (UTC+8)",
        "total_cases": len(cases or []),
        "rules": [dict(r) for r in WHITELIST_RULES],
    })
    _write_json(hub / "data" / "periodic_summaries.json", {
        "schema_version": "2.0",
        "updated_at_bj": "2026-12-22 16:05 (UTC+8)",
        "weekly": {},
        "monthly": {},
    })
    _write_json(hub / "data" / "active_signals.json", {
        "schema_version": "2.2",
        "updated_at_bj": "2026-12-22T16:05:00+08:00",
        "signals": [],
    })
    (hub / "assets" / "charts").mkdir(parents=True, exist_ok=True)
    if with_scripts and HUB_SCRIPTS.is_dir():
        dest = hub / "scripts"
        dest.mkdir(parents=True, exist_ok=True)
        for name in ("sync_active_signal.py", "privacy_check.py"):
            src = HUB_SCRIPTS / name
            if src.is_file():
                shutil.copy2(src, dest / name)
    return hub


def _scanner(tmp_path: Path, state: dict) -> Path:
    root = tmp_path / "hs-scanner"
    _write_json(root / "state" / "stage_tracking" / "stage_tracking_followup_state.json", state)
    (root / "charts" / "2026-12-22").mkdir(parents=True, exist_ok=True)
    return root


def _ok_ticket(eid=OK_EID, *, extra_state=None, extra_del=None, closed=False, reason=""):
    delivered = {
        "event_id": eid,
        "exchange": "binance",
        "symbol": "ENAUSDT",
        "tf": "15m",
        "side": "short",
        "pattern": "hs",
        "entry": 0.12284,
        "stop": 0.12580,
        "tp1": 0.11751,
        "L_ms": L_OK,
        "t1": T1_OK,
        "tb": TB_OK,
        "delivered_ms": TB_OK,
        "neck_standard_angle_deg": 2.0,
        "market_regime": "with_btc",
    }
    if extra_del:
        delivered.update(extra_del)
    st = {
        "closed": closed,
        "closed_reason": reason,
        "terminal_reason": reason,
    }
    if extra_state:
        st.update(extra_state)
    return eid, st, delivered


def _cys_ticket(*, closed=False):
    delivered = {
        "event_id": CYS_EID,
        "exchange": "binance",
        "symbol": "CYSUSDT",
        "tf": "15m",
        "side": "short",
        "pattern": "hs",
        "entry": 0.0404,
        "stop": 0.04185,
        "tp1": 0.03794,
        "L_ms": L_CYS,
        "t1": L_CYS,
        "tb": _ms(2026, 12, 22, 16, 30),
        "delivered_ms": _ms(2026, 12, 22, 16, 30),
    }
    st = {"closed": closed, "closed_reason": "rs_reclaim_failed" if closed else "",
          "terminal_reason": "rs_reclaim_failed" if closed else ""}
    return CYS_EID, st, delivered


def _state_from(rows) -> dict:
    tickets, delivered = {}, {}
    for eid, st, meta in rows:
        tickets[eid] = st
        delivered[eid] = meta
    return {"tickets": tickets, "delivered_tickets": delivered}


def _load_active(hub: Path) -> dict:
    return json.loads((hub / "data" / "active_signals.json").read_text(encoding="utf-8"))


def _load_ledger(hub: Path) -> dict:
    return json.loads((hub / "data" / "review_ledger.json").read_text(encoding="utf-8"))


def test_active_qualified_ticket_walls_with_whitelist_fields(tmp_path):
    scanner = _scanner(tmp_path, _state_from([_ok_ticket()]))
    hub = _hub(tmp_path, with_scripts=True)
    report = RHS.sync_review_hub(scanner_root=scanner, hub_dir=hub, dry_run=False)
    active = _load_active(hub)
    assert active["schema_version"] == "2.2"
    assert "T" in active["updated_at_bj"] and active["updated_at_bj"].endswith("+08:00")
    assert len(active["signals"]) == 1
    sig = active["signals"][0]
    assert set(sig) <= ACTIVE_ALLOWED
    assert set(RHS.ACTIVE_REQUIRED) <= set(sig)
    assert sig["signal_id"] == OK_EID
    assert sig["symbol"] == "ENAUSDT"
    assert sig["exchange"] == "binance"
    assert sig["tf"] == "15m"
    assert sig["direction"] == "short"
    assert sig["stage"] == "first_break_prep"
    assert sig["entry_price"] == 0.12284
    assert sig["stop_loss"] == 0.12580
    assert sig["tp1"] == 0.11751
    assert sig["rr"] == round(abs(0.12284 - 0.11751) / abs(0.12284 - 0.12580), 2)
    ev = sig["pre_trade_eval"]
    assert set(EVAL_REQUIRED) <= set(ev)
    assert ev["verdict"] in {"pass", "half_size", "skip"}
    assert ev["engine"] == "v2.2"
    assert report["wrote"] is True
    assert report["state_untouched"] is True
    privacy = hub / "scripts" / "privacy_check.py"
    if privacy.is_file():
        import subprocess
        r = subprocess.run([sys.executable, str(privacy), "--root", str(hub)], capture_output=True, text=True)
        assert r.returncode == 0, r.stdout + r.stderr


def test_stage_upgrade_is_idempotent_update(tmp_path):
    scanner = _scanner(tmp_path, _state_from([_ok_ticket()]))
    hub = _hub(tmp_path)
    RHS.sync_review_hub(scanner_root=scanner, hub_dir=hub, dry_run=False)
    first = _load_active(hub)["signals"][0]
    assert first["stage"] == "first_break_prep"
    detected = first["detected_at_bj"]

    state_path = scanner / "state" / "stage_tracking" / "stage_tracking_followup_state.json"
    state = json.loads(state_path.read_text(encoding="utf-8"))
    state["tickets"][OK_EID]["first_entry_hinted"] = True
    state["tickets"][OK_EID]["valid_break_confirmed"] = True
    _write_json(state_path, state)
    RHS.sync_review_hub(scanner_root=scanner, hub_dir=hub, dry_run=False)
    mid = _load_active(hub)
    assert len(mid["signals"]) == 1
    assert mid["signals"][0]["stage"] == "stage_first_entry_hint"
    assert mid["signals"][0]["detected_at_bj"] == detected

    state["tickets"][OK_EID]["retest_started"] = True
    _write_json(state_path, state)
    RHS.sync_review_hub(scanner_root=scanner, hub_dir=hub, dry_run=False)
    last = _load_active(hub)
    assert len(last["signals"]) == 1
    assert last["signals"][0]["stage"] == "retest_ready"
    assert last["signals"][0]["signal_id"] == OK_EID


def test_cys_hard_structure_unqualified_never_walls(tmp_path):
    bad, reasons = PQ.is_hard_structure_unqualified({
        "event_id": CYS_EID, "symbol": "CYSUSDT", "side": "short", "pattern": "hs",
        "tf": "15m", "L_ms": L_CYS, "t1": L_CYS,
    })
    assert bad is True
    assert any("同根" in r for r in reasons)

    scanner = _scanner(tmp_path, _state_from([_cys_ticket(), _ok_ticket()]))
    hub = _hub(tmp_path)
    RHS.sync_review_hub(scanner_root=scanner, hub_dir=hub, dry_run=False)
    active = _load_active(hub)
    ids = [s["signal_id"] for s in active["signals"]]
    symbols = [s["symbol"] for s in active["signals"]]
    assert CYS_EID not in ids
    assert "CYSUSDT" not in symbols
    assert OK_EID in ids
    blob = json.dumps(active, ensure_ascii=False)
    assert "CYSUSDT" not in blob

    # Terminal CYS must also stay out of official OOS.
    scanner2 = _scanner(tmp_path / "cys-term", _state_from([_cys_ticket(closed=True), _ok_ticket()]))
    hub2 = _hub(tmp_path / "cys-term")
    RHS.sync_review_hub(scanner_root=scanner2, hub_dir=hub2, dry_run=False, since_date="2026-12-22")
    ledger = _load_ledger(hub2)
    ledger_blob = json.dumps(ledger, ensure_ascii=False)
    assert "CYSUSDT" not in ledger_blob
    assert CYS_EID not in ledger_blob
    assert not any("CYS" in str(c.get("case_id") or "") for c in ledger["cases"])
    assert not any(c.get("source_event_id") == CYS_EID for c in ledger["cases"])
    extracted = RHS.iter_official_terminal_tickets(_state_from([_cys_ticket(closed=True)]))
    assert extracted == []


def test_terminal_delist_flows_eval_without_double_counting_oos(tmp_path):
    existing = [{
        "case_id": "T02",
        "category": "failure_lesson",
        "ledger_type": "official_oos",
        "symbol": "SHIB (1000SHIBUSDT / SHIB-USDT-SWAP)",
        "tf": "15m",
        "side": "倒头肩做多",
        "date": "2026-12-22",
        "iso_week": "2026-W52",
        "month": "2026-12",
        "title": "manual T02",
        "summary": "manual",
        "absorbed": "manual",
        "error_tags": ["counter_trend_cluster"],
        "images": [],
        "script_vs_actual": {"entry": "a", "sizing": "b", "sl_move": "c", "tp_split": "d", "cleanup": "e"},
    }]
    scanner = _scanner(tmp_path, _state_from([_ok_ticket()]))
    hub = _hub(tmp_path, cases=existing)
    RHS.sync_review_hub(scanner_root=scanner, hub_dir=hub, dry_run=False)
    wall_eval = _load_active(hub)["signals"][0]["pre_trade_eval"]
    assert wall_eval["verdict"]

    state_path = scanner / "state" / "stage_tracking" / "stage_tracking_followup_state.json"
    state = json.loads(state_path.read_text(encoding="utf-8"))
    state["tickets"][OK_EID].update({
        "closed": True,
        "closed_reason": "tp1_hit",
        "terminal_reason": "tp1_hit",
        "tp1_hit_recorded": True,
        "terminal_at": "2026-12-22T18:00:00+08:00",
    })
    # Same-day SHIB terminal that already exists as T02 must not create a second OOS row.
    shib_eid, shib_st, shib_del = _ok_ticket(
        "evt-shib-bn",
        extra_del={"symbol": "1000SHIBUSDT", "side": "long", "pattern": "ihs",
                   "entry": 0.01, "stop": 0.009, "tp1": 0.012},
        closed=True, reason="rs_reclaim_failed",
    )
    state["tickets"][shib_eid] = shib_st
    state["delivered_tickets"][shib_eid] = shib_del
    _write_json(state_path, state)

    report = RHS.sync_review_hub(
        scanner_root=scanner, hub_dir=hub, dry_run=False, since_date="2026-12-22",
    )
    active = _load_active(hub)
    assert active["signals"] == []
    ledger = _load_ledger(hub)
    ids = [c["case_id"] for c in ledger["cases"]]
    assert ids.count("T02") == 1
    oos = [c for c in ledger["cases"] if c.get("ledger_type") == "official_oos"]
    assert sum(1 for c in oos if RHS.normalize_symbol(c.get("symbol")) == "SHIB") == 1
    ena = [c for c in ledger["cases"] if c.get("source_signal_id") == OK_EID or c.get("source_event_id") == OK_EID]
    assert len(ena) == 1
    case = ena[0]
    assert case["ledger_type"] == "official_oos"
    assert case["outcome"] == "tp1"
    assert case["pre_trade_eval"]["verdict"] == wall_eval["verdict"]
    assert case["pre_trade_eval"]["engine"] == "v2.2"
    t02 = next(c for c in ledger["cases"] if c["case_id"] == "T02")
    assert not t02.get("pre_trade_eval")  # never on wall: do not reconstruct
    official_before = sum(1 for c in ledger["cases"] if c.get("ledger_type") == "official_oos")

    report2 = RHS.sync_review_hub(
        scanner_root=scanner, hub_dir=hub, dry_run=False, since_date="2026-12-22",
    )
    ledger2 = _load_ledger(hub)
    assert report2["added"] == []
    assert len([c for c in ledger2["cases"] if c.get("ledger_type") == "official_oos"]) == official_before
    assert [c["case_id"] for c in ledger2["cases"]].count("T02") == 1
    assert report["state_untouched"] is True


def test_two_consecutive_runs_are_zero_diff(tmp_path):
    scanner = _scanner(tmp_path, _state_from([_ok_ticket(extra_state={"first_entry_hinted": True})]))
    hub = _hub(tmp_path)
    r1 = RHS.sync_review_hub(scanner_root=scanner, hub_dir=hub, dry_run=False)
    assert r1["wrote"] is True
    snap = {
        name: (hub / "data" / name).read_bytes()
        for name in ("active_signals.json", "review_ledger.json", "lesson_rules.json", "periodic_summaries.json")
    }
    active_stamp = _load_active(hub)["updated_at_bj"]
    r2 = RHS.sync_review_hub(scanner_root=scanner, hub_dir=hub, dry_run=False)
    assert r2["wrote"] is False
    assert r2["added"] == []
    for name, blob in snap.items():
        assert (hub / "data" / name).read_bytes() == blob
    assert _load_active(hub)["updated_at_bj"] == active_stamp


def test_privacy_sanitize_and_state_untouched(tmp_path):
    dirty_note_ticket = _ok_ticket(extra_del={
        "market_regime": "with_btc",
        "downgrade_reason": "余额 1234.56 USDT UID=99887766 api_key=abcdEFGHijklMNOP",
    })
    scanner = _scanner(tmp_path, _state_from([dirty_note_ticket, _cys_ticket()]))
    hub = _hub(tmp_path, with_scripts=True)
    real_state = ROOT / "state"
    real_pool = ROOT / "okx_pool.json"
    before_state = _sha256_tree(real_state)
    before_pool = hashlib.sha256(real_pool.read_bytes()).hexdigest() if real_pool.exists() else ""
    scanner_before = _sha256_tree(scanner / "state")
    report = RHS.sync_review_hub(scanner_root=scanner, hub_dir=hub, dry_run=False)
    assert report["state_untouched"] is True
    assert _sha256_tree(scanner / "state") == scanner_before
    assert _sha256_tree(real_state) == before_state
    if real_pool.exists():
        assert hashlib.sha256(real_pool.read_bytes()).hexdigest() == before_pool
    active = _load_active(hub)
    blob = json.dumps(active, ensure_ascii=False)
    for secret in ("1234.56", "99887766", "abcdEFGHijklMNOP"):
        assert secret not in blob
    for sig in active["signals"]:
        assert set(sig) <= ACTIVE_ALLOWED
        assert "CYSUSDT" != sig["symbol"]
    privacy = hub / "scripts" / "privacy_check.py"
    if privacy.is_file():
        import subprocess
        r = subprocess.run([sys.executable, str(privacy), "--root", str(hub)], capture_output=True, text=True)
        assert r.returncode == 0, r.stdout + r.stderr
    wf = (ROOT / ".github/workflows/review-hub-sync.yml").read_text(encoding="utf-8")
    assert "privacy_check.py" in wf
    assert "git add -- data assets/charts" in wf
    assert SH.SCAN_SEC_15M_MAX == 180.0
    scan_yml = (ROOT / ".github/workflows/scan.yml").read_text(encoding="utf-8")
    assert 'HS_PUSH_DISABLED: "1"' in scan_yml
    assert float(__import__("same_hr_ls").RR_MIN) == 1.0


def test_empty_wall_writes_no_fictional_signals(tmp_path):
    scanner = _scanner(tmp_path, {"tickets": {}, "delivered_tickets": {}})
    hub = _hub(tmp_path)
    RHS.sync_review_hub(scanner_root=scanner, hub_dir=hub, dry_run=False)
    active = _load_active(hub)
    assert active["schema_version"] == "2.2"
    assert active["signals"] == []


def test_hub_evaluate_loader_matches_builtin_when_scripts_present(tmp_path):
    if not (HUB_SCRIPTS / "sync_active_signal.py").is_file():
        return
    hub = _hub(tmp_path, with_scripts=True)
    fn = RHS.load_hub_evaluate(hub)
    assert callable(fn)
    sig = {
        "signal_id": OK_EID,
        "symbol": "ENAUSDT",
        "exchange": "binance",
        "tf": "15m",
        "direction": "short",
        "stage": "stage_first_entry_hint",
        "entry_price": 0.12284,
        "stop_loss": 0.12580,
        "tp1": 0.11751,
        "rr": 1.8,
        "market_regime": "with_btc",
        "cluster_count": 1,
        "defect_flags": [],
    }
    rules = {"rules": WHITELIST_RULES}
    ledger = {"cases": []}
    hub_ev = fn(sig, rules, ledger)
    builtin = RHS.builtin_evaluate(sig, rules, ledger)
    for key in ("verdict", "verdict_label", "rr", "matched_rules", "engine"):
        assert hub_ev[key] == builtin[key]


def test_zombie_tickets_never_wall(tmp_path):
    expired = _ok_ticket(
        "evt-zombie-expired",
        extra_del={"symbol": "EXPUSDT", "valid_until_shanghai": "2026-12-19 12:00", "expire_ms": 1},
    )
    fib = _ok_ticket(
        "evt-zombie-fib",
        extra_del={"symbol": "FIBUSDT"},
        extra_state={"reached_fib10": True, "time_exit_emitted": True},
    )
    broken = _ok_ticket(
        "evt-zombie-retest",
        extra_del={"symbol": "BRKUSDT"},
        extra_state={"retest_final": "破位失效（离开颈线前收盘回到外延颈上方；既有规则，不通知）"},
    )
    voided = _ok_ticket(
        "evt-zombie-void",
        extra_del={"symbol": "VOIDUSDT"},
        extra_state={"retest_final": "回踩作废"},
    )
    live = _ok_ticket()
    scanner = _scanner(tmp_path, _state_from([expired, fib, broken, voided, live]))
    hub = _hub(tmp_path)
    RHS.sync_review_hub(scanner_root=scanner, hub_dir=hub, dry_run=False)
    ids = [s["signal_id"] for s in _load_active(hub)["signals"]]
    symbols = [s["symbol"] for s in _load_active(hub)["signals"]]
    assert ids == [OK_EID]
    assert symbols == ["ENAUSDT"]
    for banned in ("EXPUSDT", "FIBUSDT", "BRKUSDT", "VOIDUSDT"):
        assert banned not in symbols


def test_never_walled_history_is_not_backfilled_and_similar_excludes_self(tmp_path):
    existing = [{
        "case_id": "T02",
        "category": "failure_lesson",
        "ledger_type": "official_oos",
        "symbol": "SHIB (1000SHIBUSDT / SHIB-USDT-SWAP)",
        "tf": "15m",
        "side": "倒头肩做多",
        "date": "2026-12-22",
        "iso_week": "2026-W52",
        "month": "2026-12",
        "title": "manual T02",
        "summary": "manual",
        "absorbed": "manual",
        "error_tags": ["counter_trend_cluster"],
        "images": [],
        "script_vs_actual": {"entry": "a", "sizing": "b", "sl_move": "c", "tp_split": "d", "cleanup": "e"},
    }, {
        "case_id": "SELFCASE",
        "category": "good_practice",
        "ledger_type": "official_oos",
        "symbol": "ENAUSDT",
        "tf": "15m",
        "side": "头肩顶做空",
        "date": "2026-12-21",
        "iso_week": "2026-W52",
        "month": "2026-12",
        "title": "self",
        "summary": "self",
        "absorbed": "self",
        "error_tags": [],
        "images": [],
        "source_event_id": OK_EID,
        "source_signal_id": OK_EID,
        "script_vs_actual": {"entry": "a", "sizing": "b", "sl_move": "c", "tp_split": "d", "cleanup": "e"},
    }]
    shib = _ok_ticket(
        "evt-shib-bn",
        extra_del={"symbol": "1000SHIBUSDT", "side": "long", "pattern": "ihs",
                   "entry": 0.01, "stop": 0.009, "tp1": 0.012},
        closed=True, reason="rs_reclaim_failed",
    )
    never_walled = _ok_ticket(
        "evt-never-wall",
        extra_del={"symbol": "NEWUSDT"},
        closed=True, reason="tp1_hit",
        extra_state={"tp1_hit_recorded": True, "terminal_at": "2026-12-22T18:00:00+08:00"},
    )
    scanner = _scanner(tmp_path, _state_from([_ok_ticket(), shib, never_walled]))
    hub = _hub(tmp_path, cases=existing)
    RHS.sync_review_hub(scanner_root=scanner, hub_dir=hub, dry_run=False, since_date="2026-12-22")
    active = _load_active(hub)
    assert len(active["signals"]) == 1
    similar = active["signals"][0]["pre_trade_eval"]["similar_case_ids"]
    assert "SELFCASE" not in similar
    assert OK_EID not in similar
    ledger = _load_ledger(hub)
    t02 = next(c for c in ledger["cases"] if c["case_id"] == "T02")
    assert "pre_trade_eval" not in t02
    never = [c for c in ledger["cases"] if c.get("source_event_id") == "evt-never-wall"]
    assert len(never) == 1
    assert not never[0].get("pre_trade_eval")
    self_case = next(c for c in ledger["cases"] if c["case_id"] == "SELFCASE")
    assert "pre_trade_eval" not in self_case


def test_orphan_active_charts_are_removed_after_delist(tmp_path):
    from PIL import Image

    scanner = _scanner(tmp_path, _state_from([_ok_ticket()]))
    Image.new("RGB", (640, 320), (10, 20, 30)).save(
        scanner / "charts" / "2026-12-22" / "1200_15m_binance_ENAUSDT.png"
    )
    hub = _hub(tmp_path)
    orphan = hub / "assets" / "charts" / "active_evt-stale-orphan.jpg"
    Image.new("RGB", (320, 160), (1, 2, 3)).save(orphan, "JPEG")
    RHS.sync_review_hub(scanner_root=scanner, hub_dir=hub, dry_run=False)
    live_chart = hub / "assets" / "charts" / f"active_{OK_EID}.jpg"
    assert live_chart.is_file()
    assert not orphan.exists()

    state_path = scanner / "state" / "stage_tracking" / "stage_tracking_followup_state.json"
    state = json.loads(state_path.read_text(encoding="utf-8"))
    state["tickets"][OK_EID].update({
        "closed": True,
        "closed_reason": "tp1_hit",
        "terminal_reason": "tp1_hit",
        "tp1_hit_recorded": True,
        "terminal_at": "2026-12-22T18:00:00+08:00",
    })
    _write_json(state_path, state)
    report = RHS.sync_review_hub(scanner_root=scanner, hub_dir=hub, dry_run=False, since_date="2026-12-22")
    assert _load_active(hub)["signals"] == []
    assert not live_chart.exists()
    ledger = _load_ledger(hub)
    ena = [c for c in ledger["cases"] if c.get("source_event_id") == OK_EID]
    assert len(ena) == 1
    assert ena[0].get("pre_trade_eval")
    assert report["wrote"] is True
    leftover = list((hub / "assets" / "charts").glob("active_*.jpg"))
    assert leftover == []
