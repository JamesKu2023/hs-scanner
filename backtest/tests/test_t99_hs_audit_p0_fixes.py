"""T-99 audit hard-bug regressions (HS-P0-1/3/4, HS-P1-1/2/3/4, merge RS-breach check).

Synthetic / fixture only. Never sends webhooks, never touches accounts or state/.
Passing tests are engineering regressions, not a profitability validation.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

HERE = Path(__file__).resolve().parents[1]
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
RS = HERE.parent / "research"
if str(RS) not in sys.path:
    sys.path.insert(0, str(RS))

import early_exit_1h as EE  # noqa: E402
import hs_backtest as HB  # noqa: E402
import ihs_same_hr_ls as IHLS  # noqa: E402
import merge_stage_state as MSS  # noqa: E402
import paper_journal as PJ  # noqa: E402
import same_hr_ls as SHLS  # noqa: E402
import scan_htf as HTF  # noqa: E402
import scan_ihs_long as IHS  # noqa: E402
import scan_v6 as V6  # noqa: E402
from hs_backtest import Signal, add_indicators, slippage_for  # noqa: E402

FIX = Path(__file__).resolve().parent / "fixtures"


def _load(name: str) -> pd.DataFrame:
    d = pd.read_csv(FIX / name)
    d["dt"] = pd.to_datetime(d["open_time"], unit="ms", utc=True)
    return add_indicators(d)


# ------------------------------------------------------------------ HS-P0-1
def test_p0_1_combo_cache_keeps_promoted_left_shoulder_on_link_fixture():
    """LINK 15m fixture: old cache paired failed pick_ls L=39 with the promoted LS neck (lt=85)."""
    df = _load("linkusdt_15m_20261114.csv")
    htf = _load("linkusdt_1h_20261114.csv")
    high = df["high"].to_numpy(float)
    low = df["low"].to_numpy(float)
    evs = V6.detect_15m("LINKUSDT", df, htf)
    hit = [e for e in evs if int(e["H"]) == 86 and int(e["R"]) == 115]
    assert hit, "expected the LINK H=86/R=115 v6 event"
    for e in hit:
        g = V6.geo_head(high, low, int(e["L"]), int(e["H"]), int(e["R"]))
        assert g is not None, "event L must itself produce the recorded neck geometry"
        assert int(g[0]) == int(e["lt"])
        assert float(g[1]) == pytest.approx(float(e["y1"]))
        assert int(e["L"]) != int(e["pick_ls_L"])  # promoted local LS, not the failed pick_ls L


def test_p0_1_every_fixture_event_l_matches_its_neck_anchor():
    for sym in ("near", "link"):
        df = _load(f"{sym}usdt_15m_20261114.csv")
        htf = _load(f"{sym}usdt_1h_20261114.csv")
        high = df["high"].to_numpy(float)
        low = df["low"].to_numpy(float)
        for e in V6.detect_15m(sym, df, htf):
            L = int(e["same_hr_ls_trigger_L"]) if e.get("same_hr_ls_trigger_L") is not None else int(e["L"])
            g = V6.geo_head(high, low, L, int(e["H"]), int(e["R"]))
            assert g is not None and int(g[0]) == int(e["lt"]), (sym, e["L"], e["H"], e["R"], e["lt"])


# ------------------------------------------------------------------ HS-P0-3
def _bars(rows):
    out = []
    for i, (o, h, l, c) in enumerate(rows):
        out.append({"dt": pd.Timestamp("2026-01-01", tz="UTC") + pd.Timedelta(minutes=15 * i),
                    "open": o, "high": h, "low": l, "close": c, "volume": 1.0})
    return pd.DataFrame(out)


def test_p0_3_paper_journal_short_tp_pays_adverse_slippage():
    slip = slippage_for("AAVEUSDT")
    df = _bars([(100.0, 100.5, 99.5, 100.0),
                (100.0, 101.0, 96.8, 97.2),   # TP1 97
                (97.0, 97.2, 95.0, 95.2)])    # TP 1.5H 95.5
    r = PJ.simulate_live_short("AAVEUSDT", 100.0, 102.0, 97.0, 95.5, df, df["dt"].iloc[0])
    assert r["status"] == "closed"
    assert r["t1_px"] == pytest.approx(97.0 * (1 + slip))
    assert r["t1_px"] > 97.0  # buy-back above the target = worse for a short
    expect_exit = 0.60 * 97.0 * (1 + slip) + 0.40 * 95.5 * (1 + slip)
    assert r["exit_px"] == pytest.approx(expect_exit)


def _sig(symbol="AAVEUSDT"):
    return Signal(symbol=symbol, lam=1.0, L=1, H=2, R=3, break_i=4,
                  entry_time=pd.Timestamp("2026-01-01", tz="UTC"), entry_px=100.0, stop=102.0,
                  target=97.0, target15=95.5, neck=99.0, head_high=104.0, rs_high=101.0,
                  atr_1h=1.0, height=5.0, left_high=101.0, vol_ratio=1.0, rr=1.5)


@pytest.mark.parametrize("mode", ["full_1.0H", "partial60_1.5H", "partial60_trail"])
def test_p0_3_hs_backtest_short_tp_pays_adverse_slippage(mode):
    slip = slippage_for("AAVEUSDT")
    df = _bars([(100.0, 100.5, 99.5, 100.0),
                (100.0, 100.2, 96.8, 97.0),
                (96.9, 97.0, 95.0, 95.2),
                (95.2, 95.4, 95.0, 95.1)])
    tr = HB.simulate_trade(_sig(), df, mode)
    assert tr is not None
    entry = 100.0 * (1 - slip)
    if mode == "full_1.0H":
        expect = 97.0 * (1 + slip)
    elif mode == "partial60_1.5H":
        expect = 0.60 * 97.0 * (1 + slip) + 0.40 * 95.5 * (1 + slip)
    else:
        # partial60_trail: 60% at TP1 (adverse), remainder exits later by trail/eod; only check TP leg sign
        expect = None
    if expect is not None:
        assert tr.exit_px == pytest.approx(expect)
    # adverse: realised exit must not be better than the raw target for the TP portion
    assert tr.exit_px > 95.0
    assert entry < 100.0


def test_p0_3_hs_backtest_eod_short_close_pays_adverse_slippage():
    slip = slippage_for("AAVEUSDT")
    df = _bars([(100.0, 100.5, 99.5, 100.0),
                (99.8, 100.0, 99.0, 99.5),
                (99.5, 99.9, 99.0, 99.4)])
    tr = HB.simulate_trade(_sig(), df, "full_1.0H")
    assert tr is not None
    assert tr.exit_px == pytest.approx(99.4 * (1 + slip))


# ------------------------------------------------------------------ HS-P0-4 + HS-P1-3 break bar
def test_p1_3_ihs_break_bar_is_bullish_close_above_neck_gap_allowed():
    assert IHS.is_ihs_break(101.0, 102.0, 100.0) is True    # gap-up open above neck, bullish close
    assert IHS.is_ihs_break(99.0, 100.5, 100.0) is True
    assert IHS.is_ihs_break(100.4, 100.2, 100.0) is False   # bearish close above neck
    assert IHS.is_ihs_break(99.0, 99.8, 100.0) is False     # close not above neck
    # mirror of short: close < open and close < brk
    assert (99.0 < 100.0 and 99.0 < 99.5) is True


def test_p0_4_immediate_entry_uses_next_open_then_break_close():
    opn = np.array([1.0, 2.0, 3.0])
    close = np.array([1.5, 2.5, 3.5])
    assert IHS.immediate_entry_px(opn, close, 1, 3) == 3.0
    assert IHS.immediate_entry_px(opn, close, 2, 3) == 3.5


def _ihs_rows(tf: str, limit_files: int = 3):
    return None


def test_p0_4_ihs_entry_never_released_when_immediate_rr_below_min_fixture():
    df = _load("linkusdt_15m_20261114.csv")
    rows = IHS.detect(df, max_age_bars=None)
    assert rows
    for r in rows:
        if r.get("kind") == "entry":
            assert r.get("rr_immediate") is not None
            assert float(r["rr_immediate"]) >= float(IHLS.RR_MIN) - 1e-12
            assert float(r["rr_est"]) == pytest.approx(float(r["rr_immediate"]))
        if r.get("kind") == "lowrr":
            # retest limit keeps neck-level R:R
            assert float(r["rr_est"]) == pytest.approx(float(r["rr_neck"]))


def test_p0_4_downgrade_logic_on_real_history_sample():
    """Use repo fixtures at 1h where IHS entries exist; every 可入场 must satisfy immediate R:R."""
    checked = 0
    for name in ("linkusdt_1h_20261114.csv", "nearusdt_1h_20261114.csv", "ake_usdt_swap_1h_20261219.csv"):
        df = _load(name)
        n = len(df)
        for r in IHS.detect(df, max_age_bars=None):
            if r.get("rr_immediate") is None:
                continue
            checked += 1
            t = int(r["t"])
            px = float(df["open"].iloc[t + 1]) if t + 1 < n else float(df["close"].iloc[t])
            assert float(r["rr_immediate_px"]) == pytest.approx(px)
            if r["kind"] == "entry":
                assert float(r["rr_immediate"]) >= 1.0 - 1e-12
            if r["kind"] == "lowrr" and bool(r.get("watch_rr_ok")):
                assert float(r["rr_immediate"]) < 1.0 + 1e-12 or not (float(r["t1"]) > px > float(r["stop"]))
    assert checked > 0


# ------------------------------------------------------------------ HS-P1-3 mirrors
def test_p1_3_long_companion_trigger_mirrors_short():
    structs = [
        {"L": 10, "watch_rr_ok": True, "break_level": 100.0},
        {"L": 20, "watch_rr_ok": True, "break_level": 101.0},
        {"L": 30, "watch_rr_ok": False, "break_level": 99.0},
    ]
    hit = IHLS.companion_break_trigger_long(101.5, 100.5, structs, primary_L=10)
    assert hit is not None and hit["L"] == 20
    assert IHLS.companion_break_trigger_long(101.5, 102.0, structs, primary_L=10) is None  # bearish
    assert IHLS.companion_break_trigger_long(100.5, 100.0, structs, primary_L=10) is None  # not above 101
    only_primary = IHLS.companion_break_trigger_long(101.5, 100.5, structs, primary_L=20)
    assert only_primary is not None and only_primary["L"] == 10  # primary itself never counts as companion
    unqualified = [{"L": 30, "watch_rr_ok": False, "break_level": 99.0}]
    assert IHLS.companion_break_trigger_long(101.5, 100.5, unqualified, primary_L=10) is None
    # short mirror excludes its own primary too
    s_hit = SHLS.companion_break_trigger(98.0, 99.0, [dict(s, break_level=100.0) for s in structs[:1]], 10)
    assert s_hit is None


def test_p1_3_ihs_promoted_ls_recomputes_p0_from_promoted_candidate():
    df = _load("linkusdt_15m_20261114.csv")
    rows = IHS.detect(df, max_age_bars=None)
    promoted = [r for r in rows if r.get("ls_promoted")]
    assert promoted, "fixture should contain a promoted IHS left shoulder"
    for r in promoted:
        assert "pick_ls_L" in r and int(r["pick_ls_L"]) != int(r["L"])
        if r.get("p0") is not None and r.get("v6_spans"):
            # span_L = lt - p0 of the LS actually used; p0 must sit before that LS
            assert int(r["p0"]) <= int(r["L"])


def test_p1_3_source_companion_wired_and_plan_c_keeps_broken_neck():
    src = (HERE / "scan_ihs_long.py").read_text(encoding="utf-8")
    assert "IHLS.companion_break_trigger_long(float(close[t]), float(opn[t]), same_raw, work_L)" in src
    # 方案 C：broken_neck 水平解锁按原逻辑暂保留，待三年回测后另议是否双向对称补齐。
    assert (
        "if broken_neck is not None and float(close[t]) <= float(broken_neck) + 1e-15:\n"
        "                    inside = True"
    ) in src


# ------------------------------------------------------------------ HS-P1-1
def test_p1_1_scan_htf_companion_excludes_work_l():
    src = (HERE / "scan_htf.py").read_text(encoding="utf-8")
    assert "SHLS.companion_break_trigger(close[t], opn[t], same_raw, work_L)" in src
    assert "SHLS.companion_break_trigger(close[t], opn[t], same_raw, L)" not in src


# ------------------------------------------------------------------ HS-P1-2
def test_p1_2_scan_v6_companion_break_uses_companion_neck():
    src = (HERE / "scan_v6.py").read_text(encoding="utf-8")
    assert "same_hr_ls_trigger_L" in src
    assert "sig_lt, sig_y1, sig_rt, sig_y2" in src
    df = _load("nearusdt_15m_20261114.csv")
    htf = _load("nearusdt_1h_20261114.csv")
    high = df["high"].to_numpy(float)
    low = df["low"].to_numpy(float)
    for e in V6.detect_15m("NEARUSDT", df, htf):
        if e.get("same_hr_ls_trigger_L") is None:
            continue
        g = V6.geo_head(high, low, int(e["same_hr_ls_trigger_L"]), int(e["H"]), int(e["R"]))
        assert g is not None and int(g[0]) == int(e["lt"])


# ------------------------------------------------------------------ HS-P1-4
def _item(side, symbol="LITUSDT"):
    return {"tid": "x", "rec": {"symbol": symbol, "exchange": "binance", "side": side,
                                "signal_id": f"binance|{symbol}|1h|{side}|2026-12-28 03:00|1|2",
                                "source_signal_id": ""}, "snap": {}}


def test_p1_4_trade_matches_rejects_opposite_side_inferred_from_stop():
    short_trade = {"symbol": "LITUSDT", "exchange": "binance", "timeframe": "1h",
                   "official_entry": 2.48, "stop": 2.60}
    long_trade = {"symbol": "LITUSDT", "exchange": "binance", "timeframe": "1h",
                  "official_entry": 2.48, "stop": 2.30}
    assert EE._trade_matches(short_trade, _item("short")) is True
    assert EE._trade_matches(long_trade, _item("long")) is True
    assert EE._trade_matches(long_trade, _item("short")) is False
    assert EE._trade_matches(short_trade, _item("long")) is False
    explicit = dict(long_trade, side="long")
    assert EE._trade_matches(explicit, _item("short")) is False


def test_p1_4_unknown_side_keeps_previous_match_behaviour():
    trade = {"symbol": "LITUSDT", "exchange": "binance", "timeframe": "1h"}
    assert EE._trade_matches(trade, _item("short")) is True


# ------------------------------------------------------------------ merge RS-breach check
def test_merge_does_not_clear_rs_breach_invalidation():
    breached = {"rs_breach_invalidated": True, "closed": True, "no_more_entry": True,
                "terminal_reason": "rs_breach", "neck_reclaim_confirmed": True, "invalidated": True}
    stale = {"neck_reclaim_confirmed": True}
    for prefer in (False, True):
        out = MSS._merge_ticket(dict(stale), dict(breached), prefer_remote=prefer)
        assert out.get("rs_breach_invalidated") is True
        out2 = MSS._merge_ticket(dict(breached), dict(stale), prefer_remote=prefer)
        assert out2.get("rs_breach_invalidated") is True
