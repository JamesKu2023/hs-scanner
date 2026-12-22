"""T-106: block 不合格 / left same-bar hard-structure tickets from pool and outbound webhooks.

Live case: CYSUSDT 15m evt-ef3111ea, L == lt == 2026-12-22 11:00.
Short and long mirrors share the same four gates. R == rt is not a standalone
hard error (2026-12-05 t450u). Frozen trading gates are unchanged.
Tests passing is not a profitability proof.
"""
from __future__ import annotations

import hashlib
import json
import sys
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import notify_guard as NG  # noqa: E402
import pattern_quality as PQ  # noqa: E402
import scan_health as SH  # noqa: E402
import scan_runner as SR  # noqa: E402
import stage_tracking_followup as STF  # noqa: E402

CST = ZoneInfo("Asia/Shanghai")
STEP = 900_000
CYS_EID = "evt-ef3111ea3d170cc8d41cb58304a2ebf26a171d0248e1b45be9827ba98d9e53dd"


def _ms(y, mo, d, h, m=0) -> int:
    return int(datetime(y, mo, d, h, m, tzinfo=CST).timestamp() * 1000)


L_CYS = _ms(2026, 12, 22, 11, 0)
H_CYS = _ms(2026, 12, 22, 13, 0)
RT_CYS = _ms(2026, 12, 22, 14, 30)
R_CYS = _ms(2026, 12, 22, 16, 0)
TB_CYS = _ms(2026, 12, 22, 16, 30)

L_OK = _ms(2026, 12, 22, 10, 0)
LT_OK = _ms(2026, 12, 22, 11, 0)
H_OK = _ms(2026, 12, 22, 13, 0)
RT_OK = _ms(2026, 12, 22, 14, 30)
R_OK = _ms(2026, 12, 22, 16, 0)
TB_OK = _ms(2026, 12, 22, 16, 30)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _repo_frozen_hashes() -> dict[str, str]:
    out = {}
    state_root = ROOT / "state"
    for p in sorted(state_root.rglob("*")):
        if p.is_file():
            out[str(p.relative_to(ROOT))] = _sha256(p)
    pool = ROOT / "okx_pool.json"
    if pool.exists():
        out["okx_pool.json"] = _sha256(pool)
    return out


def _isolate(tmp_path, monkeypatch, state):
    local_here = tmp_path / "backtest"
    runtime = local_here / "notify_runtime"
    runtime.mkdir(parents=True, exist_ok=True)
    (local_here / "scan_out").mkdir(parents=True, exist_ok=True)
    st_path = runtime / "stage_tracking_followup_state.json"
    monkeypatch.setattr(STF, "HERE", local_here)
    monkeypatch.setattr(STF, "STATE_PATH", st_path)
    monkeypatch.setattr(STF, "CUTOVER_PATH", runtime / "stage_tracking_cutover.json")
    monkeypatch.setattr(STF, "OUT_DIR", runtime / "stage_tracking_candidates")
    monkeypatch.setattr(STF, "PROD_DB", runtime / "delivery.sqlite")
    STF.CUTOVER_PATH.write_text(json.dumps({
        "cutover_start_shanghai": "2026-12-01T00:00:00+08:00",
        "cutover_start_ms": L_CYS - 40 * STEP,
    }), encoding="utf-8")
    st_path.write_text(json.dumps(state, ensure_ascii=False), encoding="utf-8")
    monkeypatch.setenv("HS_STAGE_TRACKING_STATE", str(st_path))
    return st_path


def _short_row(*, unqualified: bool, r_eq_rt: bool = False, **extra):
    L, lt, H, rt, R, tb = (L_CYS, L_CYS, H_CYS, RT_CYS, R_CYS, TB_CYS) if unqualified else (
        L_OK, LT_OK, H_OK, RT_OK, RT_OK if r_eq_rt else R_OK, TB_OK
    )
    row = {
        "exchange": "binance",
        "symbol": "CYSUSDT" if unqualified else "OKSHORTUSDT",
        "timeframe": "15m",
        "tf": "15m",
        "side": "short",
        "pattern": "hs",
        "status": "可入场",
        "signal_id": "hs|binance|CYSUSDT|15m|2026-12-22 13:00" if unqualified else "hs|binance|OKSHORTUSDT|15m|ok",
        "L": 40 if unqualified else 36,
        "lt": 40 if unqualified else 42,
        "H": 48,
        "rt": 54,
        "R": 54 if r_eq_rt else 60,
        "p0": 30,
        "y1": 0.04010,
        "y2": 0.04040,
        "neck": 0.04040,
        "official_entry": 0.04040,
        "entry": 0.04040,
        "stop": 0.04185,
        "target_1h": 0.03794,
        "target_15h": 0.03658,
        "rs_high": 0.04185,
        "rr": 1.5,
        "pattern_quality_eligibility": "不合格" if unqualified else "合格",
        "break_bar_shanghai": datetime.fromtimestamp(tb / 1000, CST).strftime("%Y-%m-%d %H:%M"),
        "tb": tb,
        "chart_spec": {
            "y1": 0.04010,
            "y2": 0.04040,
            "idx_ms": {"L": L, "lt": lt, "H": H, "rt": rt, "R": R, "break_i": tb},
        },
    }
    row.update(extra)
    return row


def _long_row(*, unqualified: bool, r_eq_rt: bool = False, **extra):
    L, lt, H, rt, R, tb = (L_CYS, L_CYS, H_CYS, RT_CYS, R_CYS, TB_CYS) if unqualified else (
        L_OK, LT_OK, H_OK, RT_OK, RT_OK if r_eq_rt else R_OK, TB_OK
    )
    row = {
        "exchange": "binance",
        "symbol": "CYSLONGUSDT" if unqualified else "OKLONGUSDT",
        "timeframe": "15m",
        "tf": "15m",
        "side": "long",
        "pattern": "ihs",
        "status": "可入场",
        "signal_id": "ihs-long|binance|CYSLONGUSDT|15m|2026-12-22 13:00" if unqualified else "ihs-long|binance|OKLONGUSDT|15m|ok",
        "L": 40 if unqualified else 36,
        "lt": 40 if unqualified else 42,
        "H": 48,
        "rt": 54,
        "R": 54 if r_eq_rt else 60,
        "p0": 30,
        "break_i": 66,
        "y1": 0.05010,
        "y2": 0.04980,
        "break_level": 0.04980,
        "neck": 0.04980,
        "official_entry": 0.04980,
        "entry": 0.04980,
        "stop": 0.04820,
        "target_1h": 0.05240,
        "target_15h": 0.05380,
        "rs_low": 0.04820,
        "head_low": 0.04750,
        "rr": 1.5,
        "pattern_quality_eligibility": "不合格" if unqualified else "合格",
        "break_bar_shanghai": datetime.fromtimestamp(tb / 1000, CST).strftime("%Y-%m-%d %H:%M"),
        "tb": tb,
        "chart_spec": {
            "y1": 0.05010,
            "y2": 0.04980,
            "idx_ms": {"L": L, "lt": lt, "H": H, "rt": rt, "R": R, "break_i": tb},
        },
    }
    row.update(extra)
    return row


def _snapshot_from_row(row: dict, *, eid: str, side: str) -> dict:
    idx = ((row.get("chart_spec") or {}).get("idx_ms") or {})
    # Relative to the frozen break time so the ticket never depends on wall clock.
    delivered_ms = int(row["tb"]) + STEP
    return {
        "event_id": eid,
        "signal_id": row.get("signal_id") or "",
        "exchange": row["exchange"],
        "symbol": row["symbol"],
        "tf": "15m",
        "step": STEP,
        "side": side,
        "pattern": "ihs" if side == "long" else "hs",
        "source": "main_scan",
        "t1": int(idx["lt"]),
        "y1": float(row["y1"]),
        "t2": int(idx["rt"]),
        "y2": float(row["y2"]),
        "tb": int(idx["break_i"]),
        "rs_t": int(idx["R"]),
        "L_ms": int(idx["L"]),
        "stop": float(row["stop"]),
        "entry": float(row["official_entry"]),
        "tp1": float(row["target_1h"]),
        "tp2": float(row["target_15h"]),
        "rs": float(row.get("rs_low") or row.get("rs_high") or row["stop"]),
        "delivered_ms": delivered_ms,
        "row": {
            "exchange": row["exchange"],
            "symbol": row["symbol"],
            "side": side,
            "stop": row["stop"],
            "official_entry": row["official_entry"],
            "target_1h": row["target_1h"],
        },
    }


def _bars_after(tb: int) -> list:
    return [
        [tb, 0.0405, 0.0408, 0.0402, 0.0403, 1000.0],
        [tb + STEP, 0.0403, 0.0404, 0.0400, 0.0401, 1000.0],
        [tb + 2 * STEP, 0.0401, 0.0402, 0.0398, 0.0399, 1000.0],
    ]


def test_shared_helper_cys_short_and_ihs_long_and_r_eq_rt_boundary():
    bad_s, why_s = PQ.is_hard_structure_unqualified(_short_row(unqualified=True))
    assert bad_s is True
    assert any("同根" in r or "不合格" in r for r in why_s)

    bad_l, why_l = PQ.is_hard_structure_unqualified(_long_row(unqualified=True))
    assert bad_l is True
    assert any("同根" in r or "不合格" in r for r in why_l)

    ok_s, why_ok_s = PQ.is_hard_structure_unqualified(_short_row(unqualified=False))
    assert ok_s is False, why_ok_s
    ok_l, why_ok_l = PQ.is_hard_structure_unqualified(_long_row(unqualified=False))
    assert ok_l is False, why_ok_l

    # 2026-12-05 t450u: R == rt is not a standalone hard error.
    rrt_s, why_rrt_s = PQ.is_hard_structure_unqualified(_short_row(unqualified=False, r_eq_rt=True))
    assert rrt_s is False, why_rrt_s
    rrt_l, why_rrt_l = PQ.is_hard_structure_unqualified(_long_row(unqualified=False, r_eq_rt=True))
    assert rrt_l is False, why_rrt_l
    assert PQ.hard_structure_errors({"L": 36, "lt": 42, "H": 48, "rt": 54, "R": 54, "p0": 30}) == []

    snap = {
        "event_id": CYS_EID, "symbol": "CYSUSDT", "side": "short", "pattern": "hs",
        "tf": "15m", "L_ms": L_CYS, "t1": L_CYS, "t2": RT_CYS, "rs_t": R_CYS, "tb": TB_CYS,
    }
    bad_snap, why_snap = PQ.is_hard_structure_unqualified(snap)
    assert bad_snap is True
    assert any("同根" in r for r in why_snap)

    long_snap = dict(snap, side="long", pattern="ihs", symbol="CYSLONGUSDT")
    bad_ls, why_ls = PQ.is_hard_structure_unqualified(long_snap)
    assert bad_ls is True
    assert any("同根" in r for r in why_ls)


def test_gate1_ticket_from_signal_row_blocks_unqualified_both_sides():
    assert STF.ticket_from_signal_row(_short_row(unqualified=True), delivered_ms=TB_CYS) is None
    assert STF.ticket_from_signal_row(_long_row(unqualified=True), delivered_ms=TB_CYS) is None
    assert STF.ticket_from_signal_row(_short_row(unqualified=False), delivered_ms=TB_OK) is not None
    assert STF.ticket_from_signal_row(_long_row(unqualified=False), delivered_ms=TB_OK) is not None
    assert STF.ticket_from_signal_row(_short_row(unqualified=False, r_eq_rt=True), delivered_ms=TB_OK) is not None
    assert STF.ticket_from_signal_row(_long_row(unqualified=False, r_eq_rt=True), delivered_ms=TB_OK) is not None


def test_gate2_first_break_prep_zero_post_both_sides(tmp_path, monkeypatch):
    _isolate(tmp_path, monkeypatch, {"tickets": {}, "delivered_tickets": {}, "emitted": {}})
    posts = []
    logs = []
    monkeypatch.setattr(SR, "post_webhook", lambda payload, styles=None: posts.append(payload) or (200, "bearer", "ok"))
    now_ms = TB_CYS + 10 * 60 * 1000

    assert SR._post_15m_first_break_prep([_short_row(unqualified=True)], log=logs.append, now_ms=now_ms) is True
    assert SR._post_15m_first_break_prep([_long_row(unqualified=True)], log=logs.append, now_ms=now_ms) is True
    assert posts == []
    assert any("hard_structure_unqualified" in str(m) for m in logs)

    posts.clear()
    assert SR._post_15m_first_break_prep([_short_row(unqualified=False)], log=logs.append, now_ms=TB_OK + 10 * 60 * 1000) is True
    assert posts and posts[-1].get("kind") == "first_break_prep"
    posts.clear()
    assert SR._post_15m_first_break_prep([_long_row(unqualified=False)], log=logs.append, now_ms=TB_OK + 10 * 60 * 1000) is True
    assert posts and posts[-1].get("kind") == "first_break_prep"
    posts.clear()
    assert SR._post_15m_first_break_prep(
        [_short_row(unqualified=False, r_eq_rt=True)], log=logs.append, now_ms=TB_OK + 10 * 60 * 1000
    ) is True
    assert posts and posts[-1].get("kind") == "first_break_prep"


def test_gate3_old_pool_snapshot_silent_skip_zero_stage_post(tmp_path, monkeypatch):
    short_bad = _snapshot_from_row(_short_row(unqualified=True), eid=CYS_EID, side="short")
    long_bad = _snapshot_from_row(_long_row(unqualified=True), eid="evt-ihs-samebar", side="long")
    short_ok = _snapshot_from_row(_short_row(unqualified=False), eid="evt-ok-short", side="short")
    long_ok = _snapshot_from_row(_long_row(unqualified=False), eid="evt-ok-long", side="long")
    rrt_ok = _snapshot_from_row(_short_row(unqualified=False, r_eq_rt=True), eid="evt-ok-rrt", side="short")
    state = {
        "emitted": {},
        "tickets": {
            CYS_EID: {"valid_break_confirmed": True, "first_entry_hinted": True},
            "evt-ihs-samebar": {"valid_break_confirmed": True, "first_entry_hinted": True},
        },
        "delivered_tickets": {
            CYS_EID: short_bad,
            "evt-ihs-samebar": long_bad,
            "evt-ok-short": short_ok,
            "evt-ok-long": long_ok,
            "evt-ok-rrt": rrt_ok,
        },
    }
    st_path = _isolate(tmp_path, monkeypatch, state)
    now_ms = TB_OK + 3 * STEP
    monkeypatch.setattr(STF, "load_tracked", lambda now_ms: ([], []))
    monkeypatch.setattr(STF, "fetch_bars", lambda x, now_t: _bars_after(int(x["tb"])))
    monkeypatch.setattr(STF.time, "time", lambda: now_ms / 1000.0)
    monkeypatch.delenv("HS_CHAIN_STAGE_WATCH", raising=False)
    monkeypatch.delenv("HS_CHAIN_SKIP_STAGE_WEBHOOK", raising=False)

    active = STF.list_active_tickets(now_ms=now_ms)
    active_ids = {a.get("event_id") for a in active}
    assert CYS_EID not in active_ids
    assert "evt-ihs-samebar" not in active_ids
    assert "evt-ok-short" in active_ids
    assert "evt-ok-long" in active_ids
    assert "evt-ok-rrt" in active_ids

    posted = []
    logs = []
    monkeypatch.setattr(
        STF, "evaluate_ticket",
        lambda x, bars, cut_ms, ticket_state: [{
            "_key": f"k-{x['event_id']}",
            "_push": True,
            "kind": "stage_first_entry_hint",
            "push": True,
            "symbol": x["symbol"],
            "exchange": x["exchange"],
            "tf": x["tf"],
            "text": f"stage_first_entry_hint {x['symbol']}",
            "signals": [{
                "kind": "stage_first_entry_hint",
                "symbol": x["symbol"],
                "exchange": x["exchange"],
                "timeframe": x["tf"],
                "side": x["side"],
            }],
        }],
    )
    monkeypatch.setattr(STF, "t57b_apply", lambda ticket, bars, ts, cands: cands)
    rep = STF.run_followup(
        enqueue=False,
        dry_report_only=False,
        wake=True,
        post_fn=lambda p: posted.append(p) or (200, "bearer", ""),
        log=logs.append,
        first_valid_break_only=False,
    )
    posted_syms = set()
    for p in posted:
        posted_syms.add(p.get("symbol"))
        for s in p.get("signals") or []:
            posted_syms.add(s.get("symbol"))
    assert "CYSUSDT" not in posted_syms
    assert "CYSLONGUSDT" not in posted_syms
    kinds_by_sym = {}
    for item in rep.get("results") or []:
        kinds_by_sym[item.get("event_id")] = item
    assert CYS_EID not in {r.get("event_id") for r in (rep.get("results") or [])}
    saved = json.loads(st_path.read_text(encoding="utf-8"))
    # Silent skip must not delete the polluted snapshot from isolated state.
    assert CYS_EID in saved["delivered_tickets"]
    assert saved["delivered_tickets"][CYS_EID]["L_ms"] == saved["delivered_tickets"][CYS_EID]["t1"]


def test_gate4_notify_guard_blocks_unqualified_both_sides():
    short_sig = _short_row(unqualified=True)
    long_sig = _long_row(unqualified=True)
    assert "hard_structure_unqualified" in NG.check_signal({"kind": "first_break_prep"}, short_sig)
    assert "hard_structure_unqualified" in NG.check_signal({"kind": "signals"}, long_sig)
    snap = {
        "kind": "stage_first_entry_hint",
        "symbol": "CYSUSDT",
        "exchange": "binance",
        "side": "short",
        "pattern": "hs",
        "L_ms": L_CYS,
        "t1": L_CYS,
        "text": "CYSUSDT stage",
    }
    assert "hard_structure_unqualified" in NG.check_signal({"kind": "stage_first_entry_hint"}, snap)

    ok_short = _short_row(unqualified=False)
    ok_long = _long_row(unqualified=False)
    rrt = _short_row(unqualified=False, r_eq_rt=True)
    assert "hard_structure_unqualified" not in NG.check_signal({"kind": "signals"}, ok_short)
    assert "hard_structure_unqualified" not in NG.check_signal({"kind": "signals"}, ok_long)
    assert "hard_structure_unqualified" not in NG.check_signal({"kind": "signals"}, rrt)

    blocked = NG.apply_runtime_guard(
        {"kind": "first_break_prep", "signals": [short_sig], "text": short_sig["symbol"]},
        log=lambda m: None,
    )
    assert blocked["blocked"] is True
    kept = NG.apply_runtime_guard(
        {"kind": "signals", "signals": [ok_short], "text": ok_short["symbol"] + "\n盈亏比 1.50"},
        log=lambda m: None,
    )
    assert kept["blocked"] is False


def test_state_and_okx_pool_untouched_and_frozen_redlines():
    before = _repo_frozen_hashes()
    PQ.is_hard_structure_unqualified(_short_row(unqualified=True))
    STF.ticket_from_signal_row(_short_row(unqualified=True), delivered_ms=TB_CYS)
    NG.check_signal({"kind": "signals"}, _short_row(unqualified=True))
    after = _repo_frozen_hashes()
    assert before == after
    assert SH.SCAN_SEC_15M_MAX == 180.0
    scan_yml = (ROOT / ".github/workflows/scan.yml").read_text(encoding="utf-8")
    assert 'HS_PUSH_DISABLED: "1"' in scan_yml
    assert float(__import__("same_hr_ls").RR_MIN) == 1.0
    tests_yml = (ROOT / ".github/workflows/tests.yml").read_text(encoding="utf-8")
    assert "tests/test_t106_hard_structure_unqualified_guard.py" in tests_yml
    nested_src = (HERE / "nested_hs.py").read_text(encoding="utf-8")
    assert "is_hard_structure_unqualified" not in nested_src
