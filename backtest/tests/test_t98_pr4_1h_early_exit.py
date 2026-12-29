"""PR-4: 1H-only E1/E2 early-exit warning + shadow comparison bookkeeping."""
from __future__ import annotations

import copy
import json
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
BACKTEST = HERE.parent
ROOT = BACKTEST.parent
if str(BACKTEST) not in sys.path:
    sys.path.insert(0, str(BACKTEST))

import early_exit_1h as EE  # noqa: E402

H = 3_600_000
T0 = 1_798_000_000_000 - (1_798_000_000_000 % H)
TB_IDX = 20


def _hist(n=TB_IDX + 1, base=100.0):
    """Flat history with ~1.0 range so ATR14 ~ 1."""
    bars = []
    for i in range(n):
        o = base
        bars.append([T0 + i * H, o, o + 0.5, o - 0.5, o, 1000.0])
    return bars


def _ticket(side="short", tf="1h", **kw):
    if side == "short":
        x = dict(entry=100.0, stop=103.0, tp1=94.0)
    else:
        x = dict(entry=100.0, stop=97.0, tp1=106.0)
    x.update(
        event_id="evt-test", signal_id=f"binance|TESTUSDT|{tf}|{side}|2026-12-20 18:00",
        exchange="binance", symbol="TESTUSDT", tf=tf, side=side,
        t1=T0 + 5 * H, y1=100.0, t2=T0 + 15 * H, y2=100.0,  # flat neckline at 100
        tb=T0 + TB_IDX * H, rs_t=T0 + 15 * H, step=H,
    )
    x.update(kw)
    return x


def _after(rows, start=TB_IDX + 1):
    return [[T0 + (start + k) * H, o, h, l, c, 1000.0] for k, (o, h, l, c) in enumerate(rows)]


def _mirror_rows(rows, P=200.0):
    return [(P - o, P - l, P - h, P - c) for (o, h, l, c) in rows]


# ------------------------------------------------------------------ switch
def test_switch_default_on_and_zero_rolls_back(monkeypatch):
    monkeypatch.delenv(EE.ENV, raising=False)
    assert EE.enabled() is True
    assert EE.enabled({}) is True
    assert EE.enabled({EE.ENV: "0"}) is False
    x = _ticket()
    bars = _hist() + _after([(100, 102.2, 99.8, 102.0)])
    ts = {}
    assert EE.apply_to_ticket(x, bars, ts, env={EE.ENV: "0"}) is None
    assert ts == {}
    monkeypatch.setenv(EE.ENV, "0")
    assert EE.evaluate(x, bars) is None


# ------------------------------------------------------------------ E1
def test_e1_short_reverse_bull_body_triggers():
    x = _ticket("short")
    bars = _hist() + _after([(100.0, 102.2, 99.8, 102.0)])  # bull body 2.0 >= 1.5*ATR(~1)
    rec = EE.evaluate(x, bars, {})
    assert rec["status"] == "ok"
    assert rec["e1_triggered"] is True
    assert rec["e1_body_atr_mult"] >= 1.5
    assert rec["e2_triggered"] is False
    assert rec["signal_id"]
    assert rec["auto_close"] is False
    # shadow exit: close + 0.05% slippage for short cover
    assert rec["e1_shadow_exit_px"] == pytest.approx(102.0 * 1.0005)
    exp_r = (100.0 - 102.0 * 1.0005) / 3.0 - 0.0015 * 100.0 / 3.0
    assert rec["e1_shadow_R"] == pytest.approx(exp_r)
    assert "仅预警与对照记账" in rec["e1_warning_text"]
    assert rec["e1_close_bj"]


def test_e1_long_mirror_reverse_bear_body_triggers():
    rows = [(100.0, 102.2, 99.8, 102.0)]
    xs, xl = _ticket("short"), _ticket("long")
    rs = EE.evaluate(xs, _hist() + _after(rows), {})
    rl = EE.evaluate(xl, _hist() + _after(_mirror_rows(rows)), {})
    assert rs["e1_triggered"] is True and rl["e1_triggered"] is True
    assert rl["side"] == "long"
    assert rl["e1_shadow_exit_px"] == pytest.approx(98.0 * (1 - 0.0005))
    assert rl["e1_shadow_R"] == pytest.approx(rs["e1_shadow_R"], abs=0.01)


def test_e1_not_triggered_by_small_body_or_favourable_body():
    x = _ticket("short")
    small = _hist() + _after([(100.0, 101.2, 99.8, 101.0)])  # body 1.0 < 1.5 ATR
    assert EE.evaluate(x, small, {})["e1_triggered"] is False
    favourable = _hist() + _after([(100.0, 100.2, 97.5, 97.8)])  # big bear body favours short
    assert EE.evaluate(x, favourable, {})["e1_triggered"] is False
    xl = _ticket("long")
    fav_long = _hist() + _after([(100.0, 102.5, 99.8, 102.2)])
    assert EE.evaluate(xl, fav_long, {})["e1_triggered"] is False


def test_e1_not_after_tp1_reached():
    x = _ticket("short")
    bars = _hist() + _after([
        (100.0, 100.2, 93.5, 95.0),   # TP1 94 hit
        (95.0, 99.5, 94.8, 99.0),     # big reverse body afterwards: must not count
    ])
    rec = EE.evaluate(x, bars, {})
    assert rec["e1_triggered"] is False
    assert rec["original_status"] == "tp1_reached"
    assert rec["window_end_reason"] == "tp1_hit"


def test_break_bar_itself_not_evaluated():
    x = _ticket("short")
    bars = _hist()
    bars[TB_IDX] = [T0 + TB_IDX * H, 100.0, 102.5, 99.8, 102.3, 1000.0]  # reverse body on tb
    bars += _after([(100.0, 100.3, 99.5, 99.8)])
    assert EE.evaluate(x, bars, {})["e1_triggered"] is False


# ------------------------------------------------------------------ E2
_E2_SHORT = [
    (99.8, 100.2, 99.0, 99.6),   # new low 99.0
    (99.6, 100.4, 99.3, 100.2),
    (100.2, 100.6, 99.5, 100.3),
    (100.3, 100.7, 99.6, 100.4),
    (100.4, 100.8, 99.7, 100.5),  # 4 bars without new low, close > neck 100
]


def test_e2_short_triggers_on_fourth_stall_bar_above_neck():
    rec = EE.evaluate(_ticket("short"), _hist() + _after(_E2_SHORT), {})
    assert rec["e2_triggered"] is True
    assert rec["e2_close_px"] == pytest.approx(100.5)
    assert rec["e2_neck_px"] == pytest.approx(100.0)
    assert rec["e1_triggered"] is False
    assert rec["e2_shadow_exit_px"] == pytest.approx(100.5 * 1.0005)


def test_e2_long_mirror():
    rs = EE.evaluate(_ticket("short"), _hist() + _after(_E2_SHORT), {})
    rl = EE.evaluate(_ticket("long"), _hist() + _after(_mirror_rows(_E2_SHORT)), {})
    assert rs["e2_triggered"] is True and rl["e2_triggered"] is True
    assert rl["e2_close_ms"] == rs["e2_close_ms"]
    assert rl["e2_shadow_R"] == pytest.approx(rs["e2_shadow_R"], abs=0.01)


def test_e2_not_before_four_bars_and_not_if_close_on_favourable_side():
    rec = EE.evaluate(_ticket("short"), _hist() + _after(_E2_SHORT[:4]), {})
    assert rec["e2_triggered"] is False
    below = [r[:3] + (99.8,) for r in _E2_SHORT]  # closes below neck 100 -> favourable for short
    below[0] = _E2_SHORT[0]
    assert EE.evaluate(_ticket("short"), _hist() + _after(below), {})["e2_triggered"] is False


def test_e2_not_if_half_tp_reached_or_new_extreme():
    half = list(_E2_SHORT)
    half[1] = (99.6, 100.4, 96.9, 100.2)  # low 96.9 <= half TP (97.0) and new low
    assert EE.evaluate(_ticket("short"), _hist() + _after(half), {})["e2_triggered"] is False
    newext = list(_E2_SHORT)
    newext[3] = (100.3, 100.7, 98.5, 100.4)  # new low at j=3 resets the stall count
    assert EE.evaluate(_ticket("short"), _hist() + _after(newext), {})["e2_triggered"] is False


def test_e1_e2_independent():
    rows = list(_E2_SHORT)
    rows[4] = (98.6, 100.8, 99.7, 100.5)  # reverse bull body 1.9 on the E2 bar, no new low
    rec = EE.evaluate(_ticket("short"), _hist() + _after(rows), {})
    assert rec["e1_triggered"] is True and rec["e2_triggered"] is True
    only_e1 = EE.evaluate(_ticket("short"), _hist() + _after([(100.0, 102.2, 99.8, 102.0)]), {})
    assert only_e1["e1_triggered"] is True and only_e1["e2_triggered"] is False


# ------------------------------------------------------------------ isolation 15m / 4h
@pytest.mark.parametrize("tf", ["15m", "4h", "4H", "15M"])
def test_other_timeframes_untouched(tf):
    x = _ticket("short", tf=tf)
    bars = _hist() + _after([(100.0, 102.2, 99.8, 102.0)])
    assert EE.evaluate(x, bars, {}) is None
    ts = {"closed": False}
    before = copy.deepcopy(ts)
    assert EE.apply_to_ticket(x, bars, ts) is None
    assert ts == before


def test_nested_1h_untouched():
    x = _ticket("short", nested_signal=True)
    assert EE.evaluate(x, _hist() + _after([(100.0, 102.2, 99.8, 102.0)]), {}) is None


# ------------------------------------------------------------------ persistence / idempotency
def test_record_persisted_with_signal_id_and_idempotent():
    x = _ticket("short")
    bars = _hist() + _after([(100.0, 102.2, 99.8, 102.0)])
    ts = {"first_entry_hinted": True}
    r1 = EE.apply_to_ticket(x, bars, ts, now_ms=T0 + 30 * H)
    assert ts["early_exit_1h"] is r1
    assert r1["signal_id"] and r1["source_signal_id"] == x["signal_id"]
    first_ms = r1["e1_close_ms"]
    # later run with extra bars: first trigger stays
    bars2 = bars + _after([(102.0, 104.0, 101.9, 103.8)], start=TB_IDX + 2)
    r2 = EE.apply_to_ticket(x, bars2, ts, now_ms=T0 + 31 * H)
    assert r2["e1_close_ms"] == first_ms
    assert r2["first_recorded_bj"] == r1["first_recorded_bj"]
    # ticket gates untouched
    assert ts["first_entry_hinted"] is True
    assert "closed" not in ts and "terminal_reason" not in ts


def test_original_path_recorded_against_shadow():
    x = _ticket("short")
    bars = _hist() + _after([
        (100.0, 102.2, 99.8, 102.0),  # E1
        (102.0, 103.2, 101.5, 103.0),  # stop 103 hit -> original path -1R
    ])
    rec = EE.evaluate(x, bars, {})
    assert rec["e1_triggered"] is True
    assert rec["original_exit_reason"] == "stop_hit"
    assert rec["original_exit_px"] == 103.0
    assert rec["original_R"] < -1.0
    assert rec["e1_minus_original_R"] == pytest.approx(rec["e1_shadow_R"] - rec["original_R"])
    assert rec["original_exit_bj"]


# ------------------------------------------------------------------ missing data
@pytest.mark.parametrize("bars", [None, [], [[1, 2]], [["a", "b", "c", "d", "e"]], [[T0, None, None, None, None]]])
def test_missing_bars_do_not_crash(bars):
    rec = EE.evaluate(_ticket("short"), bars, {})
    assert rec is not None and rec["status"] in {"missing_bars", "no_post_break_bars"}


def test_missing_levels_do_not_crash():
    x = _ticket("short")
    x["stop"] = None
    rec = EE.evaluate(x, _hist(), {})
    assert rec["status"] == "missing_levels"
    x = _ticket("short", t1=None)
    rec = EE.evaluate(x, _hist() + _after(_E2_SHORT), {})
    assert rec["status"] == "ok" and rec["e2_triggered"] is False
    x = _ticket("short", stop=99.0)  # invalid risk for short
    assert EE.evaluate(x, _hist(), {})["status"] == "invalid_levels"


# ------------------------------------------------------------------ stage tracking hook
def test_stage_followup_hook_present_and_guarded():
    src = (BACKTEST / "stage_tracking_followup.py").read_text(encoding="utf-8")
    assert "early_exit_1h" in src
    assert 'if str(x.get("tf") or "").lower() == "1h":' in src


# ------------------------------------------------------------------ paper journal sync
def test_paper_journal_sync_copies_fields_only_for_htf1h():
    x = _ticket("short")
    rec = EE.evaluate(x, _hist() + _after([(100.0, 102.2, 99.8, 102.0)]), {})
    state = {
        "tickets": {"evt-test": {"early_exit_1h": rec}},
        "delivered_tickets": {"evt-test": {}},
    }
    trade = {"symbol": "TESTUSDT", "exchange": "binance", "timeframe": "1h",
             "H_time": "2026-12-20 18:00", "pnl_R": 0.1}
    j = {"book": "htf1h", "trades": [trade]}
    assert EE.sync_paper_journal(j, state=state) == 1
    assert trade["early_exit_1h_e1_triggered"] is True
    assert trade["early_exit_1h_signal_id"] == rec["signal_id"]
    assert trade["pnl_R"] == 0.1
    j4 = {"book": "htf4h", "trades": [dict(trade)]}
    assert EE.sync_paper_journal(j4, state=state) == 0
    assert EE.sync_paper_journal({"book": "htf1h", "trades": [dict(trade)]}, state=state, env={EE.ENV: "0"}) == 0


def test_paper_journal_hook_and_csv_fields():
    import paper_journal as PJ
    src = (BACKTEST / "paper_journal.py").read_text(encoding="utf-8")
    assert "sync_paper_journal" in src
    assert "early_exit_1h_signal_id" in PJ.CSV_FIELDS
    assert "pnl_R" in PJ.CSV_FIELDS


# ------------------------------------------------------------------ workflows
def test_workflows_pass_switch_default_on():
    for wf in ("stage-watch-fast.yml", "scan_chain.yml"):
        s = (ROOT / ".github" / "workflows" / wf).read_text(encoding="utf-8")
        assert "HS_1H_EARLY_EXIT_WARN: " in s and "vars.HS_1H_EARLY_EXIT_WARN || '1'" in s


# ------------------------------------------------------------------ notify guard compatibility
def test_warning_text_passes_notify_guard_strict_audit():
    import notify_guard as NG
    x = _ticket("short")
    rec = EE.evaluate(x, _hist() + _after(_E2_SHORT[:4] + [(98.6, 100.8, 98.6, 100.5)]), {})
    for key in ("e1_warning_text", "e2_warning_text"):
        txt = rec.get(key)
        if not txt:
            continue
        res = NG.audit_notification_text(txt) if hasattr(NG, "audit_notification_text") else None
        if isinstance(res, dict):
            assert not res.get("violations"), res
        elif isinstance(res, (list, tuple)):
            assert not res, res
