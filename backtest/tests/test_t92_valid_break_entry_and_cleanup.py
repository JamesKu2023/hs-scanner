"""T-89 regression tests: valid neckline break required before any push or LTF tracking,
plus obsolete intrabar-touch / stage_watch.yml cleanup contracts.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from unittest import mock

import pytest

BT = Path(__file__).resolve().parents[1]
REPO = BT.parent
for _p in (str(BT), str(REPO)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import notify_guard as NG  # noqa: E402
import stage_tracking_followup as STF  # noqa: E402

T0 = 1797500000000
P = 200.0
TF_STEP = {"15m": 900_000, "1h": 3_600_000, "4h": 14_400_000}
LTF_STEP = {"15m": 300_000, "1h": 900_000, "4h": 3_600_000}


def _bar(t, o, h, l, c, v=1000.0):
    return [int(t), float(o), float(h), float(l), float(c), float(v)]


def _flip(b):
    out = [b[0], P - b[1], P - b[3], P - b[2], P - b[4]]
    if len(b) > 5:
        out.extend(b[5:])
    return out


def _ticket(tf: str, side: str) -> dict:
    step = TF_STEP[tf]
    base = dict(
        event_id=f"evt-t92-{tf}-{side}",
        signal_id=f"okx|TEST-USDT-SWAP|{tf}|t92|可入场",
        exchange="okx",
        symbol="TEST-USDT-SWAP",
        tf=tf,
        step=step,
        t1=T0 - 10 * step,
        y1=100.0,
        t2=T0 - 2 * step,
        y2=100.0,
        tb=T0,
        rs_t=T0 - step,
        entry=100.0,
        delivered_ms=T0,
        chart_spec={"compact": True, "v": 1, "tf": tf, "side": side, "symbol": "TEST-USDT-SWAP"},
    )
    if side == "short":
        base.update(
            side="short",
            pattern="hs",
            stop=102.5,
            rs=102.0,
            tp1=90.0,
            fib_ext={"1.0": 90.0, "1.272": 87.28, "1.618": 83.82},
            row={
                "exchange": "okx",
                "symbol": "TEST-USDT-SWAP",
                "stop": 102.5,
                "official_entry": 100.0,
                "target_1h": 90.0,
                "vol_ratio": 0.6,
            },
        )
    else:
        base.update(
            side="long",
            pattern="ihs",
            stop=97.5,
            rs=98.0,
            rs_low=98.0,
            tp1=110.0,
            fib_ext={"1.0": 110.0, "1.272": 112.72, "1.618": 116.18},
            row={
                "exchange": "okx",
                "symbol": "TEST-USDT-SWAP",
                "stop": 97.5,
                "official_entry": 100.0,
                "target_1h": 110.0,
                "vol_ratio": 0.6,
            },
        )
    return base


@pytest.mark.parametrize("tf", ["15m", "1h"])
@pytest.mark.parametrize("side", ["short", "long"])
@pytest.mark.parametrize("n_closed_break_bars", [1, 2])
def test_15m_1h_unconfirmed_break_blocks_all_pushes_and_ltf_tracking(tf, side, n_closed_break_bars):
    """1 or 2 closed bars beyond neckline on 15m/1H MUST NOT confirm valid break
    or start T-85 LTF 回攻跟踪. Package 3 may open the LTF pre-entry pullback window."""
    step = TF_STEP[tf]
    lstep = LTF_STEP[tf]
    x = _ticket(tf, side)
    htf_s = [_bar(T0 - step, 100.5, 102.0, 100.2, 100.4)]
    for k in range(n_closed_break_bars):
        htf_s.append(_bar(T0 + k * step, 99.6, 99.8, 99.0, 99.2))
    # LTF bars that would otherwise trigger neck retest start + 3-bar reclaim + intrabar RS pierce
    ltf_s = [
        _bar(T0 + step + 0 * lstep, 99.2, 100.4, 99.1, 100.2),
        _bar(T0 + step + 1 * lstep, 100.2, 100.6, 100.0, 100.4),
        _bar(T0 + step + 2 * lstep, 100.4, 100.8, 100.1, 100.5),
    ]
    forming_s = _bar(T0 + step + 3 * lstep, 100.5, 102.2, 100.4, 102.1)
    if side == "long":
        bars = [_flip(b) for b in htf_s]
        x["_ltf_bars"] = [_flip(b) for b in ltf_s]
        x["_ltf_forming_bar"] = _flip(forming_s)
    else:
        bars = htf_s
        x["_ltf_bars"] = ltf_s
        x["_ltf_forming_bar"] = forming_s
    x["_now_ms"] = T0 + step + 3 * lstep + lstep // 2

    ts = {}
    with mock.patch.object(STF, "format_size_block", return_value="仓位核算"):
        cands = STF.evaluate_ticket(x, bars, T0 - step, ts)
    kinds = [c["kind"] for c in cands]
    # Package 3：首根收盘破颈可启动小周期前置回踩窗口；仍不得发首次入场或启动 T-85 回攻跟踪。
    assert set(kinds) <= {"stage_ltf_preentry_window", "stage_ltf_preentry_cancel"}, (
        f"unconfirmed {tf} {side} ({n_closed_break_bars} bars) emitted: {kinds}"
    )
    assert "stage_first_entry_hint" not in kinds
    assert "stage_ltf_neck_retest_start" not in kinds
    assert "stage_rs_intrabar_pierce_alert" not in kinds
    assert not ts.get("valid_break_confirmed")


@pytest.mark.parametrize("tf", ["15m", "1h"])
@pytest.mark.parametrize("side", ["short", "long"])
def test_15m_1h_three_closes_confirms_valid_break_and_starts_ltf_after_confirm(tf, side):
    """3 consecutive own-TF closes beyond neckline confirms valid break, emits first notice,
    and activates LTF tracking ONLY from valid_break_confirm_ms onward."""
    step = TF_STEP[tf]
    lstep = LTF_STEP[tf]
    x = _ticket(tf, side)
    htf_s = [
        _bar(T0 - step, 100.5, 102.0, 100.2, 100.4),
        _bar(T0 + 0 * step, 99.8, 99.9, 99.2, 99.4),
        _bar(T0 + 1 * step, 99.4, 99.6, 99.0, 99.2),
        _bar(T0 + 2 * step, 99.2, 99.5, 99.0, 99.3),  # 3rd consecutive close -> confirms at T0 + 3*step
    ]
    confirm_ms = T0 + 3 * step
    # Pre-confirmation LTF bar (at T0 + step) touches neck -> MUST be ignored;
    # Post-confirmation LTF bar (at confirm_ms) touches neck -> MUST trigger stage_ltf_neck_retest_start!
    ltf_s = [
        _bar(T0 + step, 99.4, 100.3, 99.3, 99.5),
        _bar(confirm_ms, 99.3, 100.2, 99.2, 99.6),
    ]
    if side == "long":
        bars = [_flip(b) for b in htf_s]
        x["_ltf_bars"] = [_flip(b) for b in ltf_s]
    else:
        bars = htf_s
        x["_ltf_bars"] = ltf_s
    x["_now_ms"] = confirm_ms + lstep

    ts = {}
    with mock.patch.object(STF, "format_size_block", return_value="仓位核算"):
        cands = STF.evaluate_ticket(x, bars, T0 - step, ts)
    kinds = [c["kind"] for c in cands]
    assert ts.get("valid_break_confirmed") is True
    assert ts.get("valid_break_confirm_ms") == confirm_ms
    assert any(k in ("stage_first_entry_hint", "stage_three_close_left") for k in kinds), kinds
    assert (
        "stage_ltf_neck_retest_start" in kinds
        or any(
            "stage_ltf_neck_retest_start" in (c.get("same_bar_merged_kinds") or [])
            for c in cands
        )
    ), kinds
    # First notice carries valid-break confirmation wording and no 保证金
    first = next(c for c in cands if c["kind"] in ("stage_first_entry_hint", "stage_three_close_left"))
    assert "有效突破确认通知" in first["text"]
    assert "保证金" not in first["text"]


@pytest.mark.parametrize("side", ["short", "long"])
def test_4h_compromise_paths_and_single_normal_bar_blocked(side):
    """4H: 1 normal close -> blocked; Path A (2 consecutive 4H closes) -> confirmed;
    Path B (1 volume-backed solid-body 4H close + 1H 3 consecutive closes) -> confirmed."""
    step = TF_STEP["4h"]
    lstep = LTF_STEP["4h"]

    # 1) 1 normal 4H close -> blocked
    x0 = _ticket("4h", side)
    b0_s = [
        _bar(T0 - step, 100.5, 102.0, 100.2, 100.4, 1000.0),
        _bar(T0, 99.8, 100.1, 99.2, 99.5, 900.0),
    ]
    bars0 = [_flip(b) for b in b0_s] if side == "long" else b0_s
    x0["_ltf_bars"] = []
    ts0 = {}
    with mock.patch.object(STF, "format_size_block", return_value="仓位核算"):
        kinds0 = [c["kind"] for c in STF.evaluate_ticket(x0, bars0, T0 - step, ts0)]
        assert set(kinds0) <= {"stage_ltf_preentry_window", "stage_ltf_preentry_cancel"}, kinds0
        assert "stage_first_entry_hint" not in kinds0
    assert not ts0.get("valid_break_confirmed")

    # 2) Path A: 2 consecutive 4H closes -> confirmed
    xA = _ticket("4h", side)
    bA_s = b0_s + [_bar(T0 + step, 99.5, 99.7, 99.0, 99.2, 900.0)]
    barsA = [_flip(b) for b in bA_s] if side == "long" else bA_s
    xA["_ltf_bars"] = []
    tsA = {}
    with mock.patch.object(STF, "format_size_block", return_value="仓位核算"):
        cA = STF.evaluate_ticket(xA, barsA, T0 - step, tsA)
    assert tsA.get("valid_break_confirmed") is True
    assert tsA.get("valid_break_basis") == "4h_2_close"
    assert any(c["kind"] in ("stage_first_entry_hint", "stage_three_close_left") for c in cA)

    # 3) Path B: 1 volume-backed solid-body 4H close + 1H 3 consecutive closes -> confirmed
    xB = _ticket("4h", side)
    bB_s = [
        _bar(T0 - 3 * step, 100.5, 101.0, 100.1, 100.4, 1000.0),
        _bar(T0 - 2 * step, 100.4, 101.2, 100.2, 100.6, 1000.0),
        _bar(T0 - 1 * step, 100.6, 102.0, 100.2, 100.4, 1000.0),
        # Solid body >=50% of range, opposite wick <=40%, vol >=1.5x avg
        _bar(T0, 100.2, 100.3, 98.2, 98.4, 2500.0),
    ]
    ltfB_s = [
        _bar(T0 + 0 * lstep, 99.5, 99.7, 98.8, 99.0, 500.0),
        _bar(T0 + 1 * lstep, 99.0, 99.3, 98.5, 98.7, 500.0),
        _bar(T0 + 2 * lstep, 98.7, 99.0, 98.3, 98.5, 500.0),
    ]
    barsB = [_flip(b) for b in bB_s] if side == "long" else bB_s
    xB["_ltf_bars"] = [_flip(b) for b in ltfB_s] if side == "long" else ltfB_s
    tsB = {}
    with mock.patch.object(STF, "format_size_block", return_value="仓位核算"):
        cB = STF.evaluate_ticket(xB, barsB, T0 - step, tsB)
    assert tsB.get("valid_break_confirmed") is True
    assert tsB.get("valid_break_basis") == "4h_vol_body_plus_1h_3close"
    assert any(c["kind"] in ("stage_first_entry_hint", "stage_three_close_left") for c in cB)


def test_ihs_long_main_scan_registers_silently_without_webhook(tmp_path, monkeypatch):
    """IHS long scan registers the ticket and may send first_break_prep via scan_runner.post_webhook.

    The legacy IHS post_fn path stays unused. Prep send is mocked so CI does not
    depend on a live webhook key or a leftover delivery ledger.
    """
    import ihs_long_notify_path as ILN
    import scan_runner as SR

    fake_sig = {
        "signal_id": "ihs-long|okx|TEST-USDT-SWAP|1h|2026-12-19 10:00|可入场",
        "exchange": "okx",
        "symbol": "TEST-USDT-SWAP",
        "timeframe": "1h",
        "side": "long",
        "pattern": "ihs",
        "status": "可入场",
        "stop": 97.5,
        "official_entry": 100.0,
        "target_1h": 110.0,
    }
    posted = []
    prep_posts = []
    registered = []

    monkeypatch.setattr(ILN, "STATE_PATH", tmp_path / "ihs_state.json")
    monkeypatch.setattr(ILN, "OUT_DIR", tmp_path)
    monkeypatch.setattr(ILN, "SIGNALS_OUT", tmp_path / "ihs_signals.json")
    monkeypatch.setattr(ILN, "enabled", lambda: True)
    monkeypatch.setattr(ILN, "scan_pool", lambda **kw: ([fake_sig], {"scanned": 1, "last_bar_shanghai": "2026-12-19 10:00"}))
    monkeypatch.setattr(STF, "register_delivered_tickets", lambda rows, **kw: registered.append((rows, kw)) or len(rows))
    monkeypatch.setattr(SR, "post_webhook", lambda payload, styles=None: prep_posts.append(payload) or (200, "bearer", "ok"))

    summary = ILN.run_ihs_long_notify(
        dry_run=False,
        post_fn=lambda p: posted.append(p) or (200, "bearer", ""),
        timeframe="1h",
        log=lambda _m: None,
    )
    assert posted == [], "IHS long scan still does not use the legacy post_fn webhook"
    assert len(prep_posts) == 1 and prep_posts[0].get("kind") == "first_break_prep"
    assert summary["posted"] is True
    assert summary.get("first_break_prep") is True
    assert summary.get("pending_valid_break") == 1
    assert len(registered) == 1 and registered[0][1]["source"] == "ihs_long_pending_valid_break"


def test_cleanup_and_active_state_contracts():
    """Verify obsolete files are deleted, workflows clean, notify_guard blocks intrabar_touch,
    and AKE 1H unconfirmed ticket is retired from active tracking."""
    for rel in (
        ".github/workflows/stage_watch.yml",
        "backtest/gha_intrabar_watch.py",
        "backtest/intrabar_touch_notify.py",
        "backtest/intrabar_touch_runner.py",
        "backtest/intrabar_watchlist_export.py",
        "backtest/forming_bar_neck_touch.py",
        "state/scan_out/intrabar_watchlist.json",
        "state/scan_out/intrabar_touch_ledger.json",
        "state/scan_out/intrabar_watch_tickets.json",
    ):
        assert not (REPO / rel).exists(), f"obsolete file still exists: {rel}"

    scan_yml = (REPO / ".github/workflows/scan.yml").read_text(encoding="utf-8")
    assert 'HS_PUSH_DISABLED: "1"' in scan_yml
    chain_yml = (REPO / ".github/workflows/scan_chain.yml").read_text(encoding="utf-8")
    assert "HS_CHAIN_INTRABAR_WATCH" not in chain_yml
    assert 'HS_CHAIN_STAGE_WATCH: "0"' in chain_yml

    assert "intrabar_touch_disabled_t89" in NG.check_signal({"kind": "intrabar_touch"}, {"symbol": "BTCUSDT"})
    assert "intrabar_touch_disabled_t89" in NG.check_signal({"kind": "touch"}, {"symbol": "BTCUSDT"})

    st = json.loads((REPO / "state/stage_tracking/stage_tracking_followup_state.json").read_text(encoding="utf-8"))
    ake_eid = "evt-c77e63e316617709ee141ead39d98c1d1afebe96c339340066fdc35b5c7f9710"
    assert st["tickets"][ake_eid].get("terminal_reason") == "unconfirmed_valid_break_cleanup"
