"""PR-3 shadow M gates (M1-M4a/b + N1) and HTF wind label tests."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "backtest"))

import shadow_m_gates as SMG  # noqa: E402
from hs_backtest import add_indicators  # noqa: E402


@pytest.fixture(autouse=True)
def _default_switches(monkeypatch):
    monkeypatch.delenv("HS_SHADOW_M_GATES", raising=False)
    monkeypatch.delenv("HS_HARD_M_GATES", raising=False)


def _df(n=60, vol=None):
    v = np.full(n, 100.0) if vol is None else np.asarray(vol, dtype=float)
    high = np.full(n, 10.0)
    low = np.full(n, 9.0)
    return pd.DataFrame({
        "high": high, "low": low, "open": low, "close": (high + low) / 2,
        "volume": v, "atr": np.full(n, 0.2),
    })


def _short_row(**kw):
    row = dict(symbol="TESTUSDT", exchange="binance", side="short", L=5, lt=10, H=15, rt=20, R=25,
               break_i=30, y1=9.0, y2=9.0, head_height=2.0, status="可入场",
               break_bar_shanghai="x", official_entry=9.0, timeframe="1h",
               L_time="a", H_time="b", R_time="c")
    row.update(kw)
    return row


def _set_short(df, L=5, H=15, R=25, ls=10.5, h=11.0, rs=10.4):
    df.loc[L, "high"] = ls
    df.loc[H, "high"] = h
    df.loc[R, "high"] = rs
    return df


def _long_df(ls=9.5, h=9.0, rs=9.6):
    df = _df()
    df.loc[5, "low"] = ls
    df.loc[15, "low"] = h
    df.loc[25, "low"] = rs
    return df


def _long_row(**kw):
    row = _short_row(side="long", pattern="ihs", y2=11.0, head_height=2.0)
    row.update(kw)
    return row


def _fixture(name: str, end: int | None = None):
    p = ROOT / "backtest" / "tests" / "fixtures" / name
    df = pd.read_csv(p)
    if end:
        df = df.iloc[:end]
    df = df.reset_index(drop=True)
    df["dt"] = pd.to_datetime(df["open_time"].astype("int64"), unit="ms", utc=True)
    return add_indicators(df)


# ---------------- switches ----------------

def test_switch_defaults():
    assert SMG.shadow_enabled() is True
    assert SMG.hard_enabled() is False


def test_hard_switch_only_explicit(monkeypatch):
    monkeypatch.setenv("HS_HARD_M_GATES", "")
    assert SMG.hard_enabled() is False
    monkeypatch.setenv("HS_HARD_M_GATES", "0")
    assert SMG.hard_enabled() is False
    monkeypatch.setenv("HS_HARD_M_GATES", "1")
    assert SMG.hard_enabled() is True


def test_shadow_off_rollback(monkeypatch):
    monkeypatch.setenv("HS_SHADOW_M_GATES", "0")
    row = _short_row()
    before = dict(row)
    SMG.attach(row, _set_short(_df()))
    assert row == before


# ---------------- M1 ----------------

def test_m1_ma20_excludes_break_bar():
    vol = np.full(60, 100.0)
    vol[30] = 1000.0
    vol[31:] = 5000.0
    r = SMG.compute(_short_row(), _set_short(_df(vol=vol)))
    assert r["m1_vol_ratio"] == pytest.approx(10.0)
    assert r["m1_vol_window_n"] == 20
    assert r["m1_fallback_used"] is False
    assert r["m1_status"] == "preferred"


@pytest.mark.parametrize("vt,status,low", [(79.0, "low_vol", True), (80.0, "pass", False),
                                          (99.0, "pass", False), (100.0, "preferred", False)])
def test_m1_boundaries(vt, status, low):
    vol = np.full(60, 100.0)
    vol[30] = vt
    r = SMG.compute(_short_row(), _set_short(_df(vol=vol)))
    assert r["m1_status"] == status
    assert r["shadow_m1_low_vol"] is low
    assert ("shadow_m1_low_vol" in r["shadow_tags"]) is low


def test_m1_newcoin_median_fallback():
    vol = np.full(60, 100.0)
    vol[0] = 1e6
    vol[10] = 50.0
    r = SMG.compute(_short_row(break_i=10), _set_short(_df(vol=vol)))
    assert r["m1_fallback_used"] is True
    assert r["m1_vol_window_n"] == 9
    assert r["m1_vol_ratio"] == pytest.approx(0.5)
    assert r["shadow_m1_low_vol"] is True


def test_m1_insufficient_history_not_zero():
    r = SMG.compute(_short_row(break_i=4), _set_short(_df()))
    assert r["m1_status"] == "insufficient_history"
    assert r["m1_vol_ratio"] is None
    assert r["shadow_m1_low_vol"] is False
    assert "M1" not in r["shadow_m_hard_reasons"]


def test_m1_no_break_bar_pending():
    row = _short_row(status="观望")
    row.pop("break_i")
    row.pop("break_bar_shanghai")
    r = SMG.compute(row, _set_short(_df()))
    assert r["m1_status"] == "no_break_bar"


# ---------------- M2 ----------------

@pytest.mark.parametrize("rs,weak", [(9.0 + 0.35 * 2.0, False), (9.0 + 0.34 * 2.0, True)])
def test_m2_short_boundary(rs, weak):
    r = SMG.compute(_short_row(), _set_short(_df(), rs=rs))
    assert r["shadow_m2_weak_rs"] is weak


def test_m2_short_denominator_fail_closed():
    r = SMG.compute(_short_row(y2=9.0), _set_short(_df(), h=9.0))
    assert r["m2_status"] == "fail_closed"
    assert r["shadow_m2_weak_rs"] is True


@pytest.mark.parametrize("rs,weak", [(11.0 - 0.35 * 2.0, False), (11.0 - 0.30 * 2.0, True)])
def test_m2_long_mirror_boundary(rs, weak):
    r = SMG.compute(_long_row(), _long_df(rs=rs), side="long")
    assert r["shadow_m_side"] == "long"
    assert r["shadow_m2_weak_rs"] is weak


def test_m2_long_denominator_fail_closed():
    r = SMG.compute(_long_row(y2=9.0), _long_df(h=9.0), side="long")
    assert r["m2_status"] == "fail_closed"


# ---------------- M3 ----------------

@pytest.mark.parametrize("ls,rs,spike", [(10.0, 10.0, True), (10.01, 9.9, False), (9.9, 9.8, True)])
def test_m3_short(ls, rs, spike):
    r = SMG.compute(_short_row(head_height=2.0), _set_short(_df(), ls=ls, h=11.0, rs=rs))
    assert r["shadow_m3_spike_head"] is spike


def test_m3_long_mirror():
    r = SMG.compute(_long_row(), _long_df(ls=9.5, h=9.0, rs=9.6), side="long")
    assert r["m3_head_prominence_ratio"] == pytest.approx(0.25)
    assert r["shadow_m3_spike_head"] is False
    r2 = SMG.compute(_long_row(), _long_df(ls=10.2, h=9.0, rs=10.1), side="long")
    assert r2["shadow_m3_spike_head"] is True


@pytest.mark.parametrize("hgt", [0.0, -1.0, float("nan"), None])
def test_m3_bad_denominator_fail_closed(hgt):
    r = SMG.compute(_short_row(head_height=hgt), _set_short(_df()))
    assert r["m3_status"] == "fail_closed"


# ---------------- M4a / M4b ----------------

def test_m4a_short_pass_and_fail():
    assert SMG.compute(_short_row(y2=9.0), _set_short(_df(), ls=10.5))["m4a_status"] == "pass"
    assert SMG.compute(_short_row(y2=9.0), _set_short(_df(), ls=8.5))["shadow_m4_no_vertical"] is True
    assert SMG.compute(_short_row(y2=9.0), _set_short(_df(), ls=9.0))["shadow_m4_no_vertical"] is True


def test_m4a_order_and_break_index():
    df = _set_short(_df(), ls=10.5)
    assert SMG.compute(_short_row(lt=5), df)["shadow_m4_no_vertical"] is True
    assert SMG.compute(_short_row(break_i=25), df)["shadow_m4_no_vertical"] is True


def test_m4a_long_mirror():
    assert SMG.compute(_long_row(y2=11.0), _long_df(ls=9.5), side="long")["m4a_status"] == "pass"
    assert SMG.compute(_long_row(y2=11.0), _long_df(ls=11.5), side="long")["shadow_m4_no_vertical"] is True


def test_m4b_same_bar_label_only():
    df = _set_short(_df())
    r = SMG.compute(_short_row(rt=25), df)
    assert r["shadow_r_eq_rt"] is True
    assert "shadow_r_eq_rt" in r["shadow_tags"]
    assert SMG.compute(_short_row(), df)["shadow_r_eq_rt"] is False
    assert SMG.compute(_long_row(rt=25), _long_df(), side="long")["shadow_r_eq_rt"] is True


# ---------------- N1 ----------------

def test_n1_cache_tag(monkeypatch):
    import review_ledger as RL
    monkeypatch.setattr(RL, "coin_age_from_cache", lambda sym, exch=None, **kw: {
        "listing_ts_utc": "2026-11-01T00:00:00Z", "listing_source": "test",
        "coin_age_days": 58.0, "shadow_newcoin_90d": True,
    })
    r = SMG.compute(_short_row(), _set_short(_df()))
    assert r["shadow_newcoin_90d"] is True
    assert "shadow_newcoin_90d" in r["shadow_tags"]
    assert r["n1_status"] == "newcoin_lt_90d"
    assert r["coin_age_days"] == 58.0


# ---------------- missing data ----------------

def test_missing_data_fail_safe_pending():
    row = {"symbol": "X", "side": "short"}
    out = SMG.attach(row, None)
    assert out is row
    assert row["m2_status"] == "pending"
    assert row["shadow_m_pending"]
    json.dumps(row, default=str)


def test_missing_volume_column():
    df = _set_short(_df()).drop(columns=["volume"])
    r = SMG.compute(_short_row(), df)
    assert r["m1_status"] == "pending"


# ---------------- hard gate default locked ----------------

def test_default_hard_off_never_blocks_even_when_all_fail():
    vol = np.full(60, 100.0)
    vol[30] = 10.0
    df = _set_short(_df(vol=vol), ls=8.0, h=9.0, rs=9.0)
    row = _short_row(rt=25)
    SMG.attach(row, df)
    assert row["shadow_m_hard_would_block"] is True
    assert row["shadow_m_hard_blocked"] is False
    assert SMG.hard_blocked(row) is False
    assert row["status"] == "可入场"


def test_hard_on_marks_block(monkeypatch):
    monkeypatch.setenv("HS_HARD_M_GATES", "1")
    vol = np.full(60, 100.0)
    vol[30] = 10.0
    row = _short_row()
    SMG.attach(row, _set_short(_df(vol=vol)))
    assert row["shadow_m_hard_blocked"] is True
    assert SMG.hard_blocked(row) is True


def test_hard_on_does_not_block_m4b_or_n1_alone(monkeypatch):
    monkeypatch.setenv("HS_HARD_M_GATES", "1")
    row = _short_row(rt=25)
    SMG.attach(row, _set_short(_df(), ls=10.5, rs=10.6))
    assert row["shadow_r_eq_rt"] is True
    assert row["shadow_m_hard_blocked"] is False


# ---------------- scanner wiring ----------------

def test_htf_live_rows_shadow_fields_and_no_drop(monkeypatch):
    import scan_htf as HTF
    df = _fixture("uni_4h_20261112.csv", 209)
    monkeypatch.setenv("HS_SHADOW_M_GATES", "0")
    base = HTF.live_rows("UNIUSDT", "4h", df, None, nested=False)
    monkeypatch.setenv("HS_SHADOW_M_GATES", "1")
    got = HTF.live_rows("UNIUSDT", "4h", df, None, nested=False)
    assert got
    key = lambda rows: [(r.get("status"), r.get("L"), r.get("H"), r.get("R"), r.get("stop")) for r in rows]
    assert key(base) == key(got)
    assert all("shadow_m_version" not in r for r in base)
    for r in got:
        assert r.get("shadow_m_version") == "pr3-shadow-v1"
        assert r.get("shadow_m_hard_blocked") is False
        assert r.get("signal_id")


def test_ihs_detect_shadow_fields_and_no_drop(monkeypatch):
    import scan_ihs_long as SIL
    df = _fixture("ake_usdt_swap_1h_20261219.csv")
    monkeypatch.setenv("HS_SHADOW_M_GATES", "0")
    base = SIL.detect(df, max_age_bars=None)
    monkeypatch.setenv("HS_SHADOW_M_GATES", "1")
    got = SIL.detect(df, max_age_bars=None)
    assert got
    key = lambda rows: [(r.get("status"), r.get("L"), r.get("H"), r.get("R"), r.get("may_enter_notify_review")) for r in rows]
    assert key(base) == key(got)
    for r in got:
        assert r.get("shadow_m_version") == "pr3-shadow-v1"
        assert r.get("shadow_m_side") == "long"
        assert r.get("shadow_m_hard_blocked") is False


def test_v6_detect_15m_shadow_fields_and_no_drop(monkeypatch):
    import scan_v6 as S6
    df15 = _fixture("linkusdt_15m_20261114.csv")
    df1 = _fixture("linkusdt_1h_20261114.csv")
    monkeypatch.setenv("HS_SHADOW_M_GATES", "0")
    base = S6.detect_15m("LINKUSDT", df15, df1)
    monkeypatch.setenv("HS_SHADOW_M_GATES", "1")
    got = S6.detect_15m("LINKUSDT", df15, df1)
    key = lambda rows: [(r.get("kind"), r.get("L"), r.get("H"), r.get("R"), r.get("t")) for r in rows]
    assert key(base) == key(got)
    for r in got:
        assert r.get("shadow_m_version") == "pr3-shadow-v1"


# ---------------- persistence ----------------

def test_paper_journal_persists_shadow_fields():
    import paper_journal as PJ
    vol = np.full(60, 100.0)
    vol[30] = 50.0
    sig = _short_row(official_entry_time="2026-12-29 12:00")
    SMG.attach(sig, _set_short(_df(vol=vol)))
    trade = PJ._new_trade_from_signal(sig, PJ.now_sh(), True, "")
    for k in ("signal_id", "shadow_tags", "m1_vol_ratio", "m1_vol_window_n", "m1_fallback_used",
              "m1_status", "shadow_m1_low_vol", "m2_status", "m3_status", "m4a_status",
              "shadow_r_eq_rt", "shadow_newcoin_90d", "coin_age_days", "n1_status",
              "listing_ts_utc", "listing_source"):
        assert k in trade, k
    assert trade["shadow_m1_low_vol"] is True
    assert trade["signal_id"]


def test_paper_journal_shadow_off_no_fields(monkeypatch):
    monkeypatch.setenv("HS_SHADOW_M_GATES", "0")
    import paper_journal as PJ
    trade = PJ._new_trade_from_signal(_short_row(), PJ.now_sh(), True, "")
    assert "shadow_tags" not in trade


def test_review_ledger_carries_shadow_fields():
    import review_ledger as RL
    sig = _short_row()
    SMG.attach(sig, _set_short(_df()))
    recs = RL.build_records({"kind": "signals", "signals": [sig]}, {"ok": True, "message_id": 7})
    assert recs and recs[0].get("shadow_m_version") == "pr3-shadow-v1"
    assert recs[0].get("signal_id")
    assert "m1_status" in recs[0]


# ---------------- wind label & workflow ----------------

def test_htf_wind_label_sources():
    fbp = (ROOT / "backtest" / "first_break_prep.py").read_text()
    nr = (ROOT / "backtest" / "notify_router.py").read_text()
    assert "高周期顺逆风：" in fbp
    assert 'f"顺逆风：' not in fbp
    assert nr.count("高周期顺逆风：") == 2
    assert '"顺逆风：' not in nr and 'f"顺逆风：' not in nr


def test_workflow_passthrough():
    y = (ROOT / ".github" / "workflows" / "scan_chain.yml").read_text()
    assert "HS_SHADOW_M_GATES:" in y and "vars.HS_SHADOW_M_GATES || '1'" in y
    assert "HS_HARD_M_GATES:" in y and "vars.HS_HARD_M_GATES || '0'" in y
