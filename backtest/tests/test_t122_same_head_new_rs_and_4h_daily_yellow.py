"""T-122: same-head new right shoulder re-break + 4H daily not_support yellow card.

Covers H&S short and IHS long on 15m / 1H / 4H. Frozen hard gates stay in place.
Tests passing is not a profitability proof.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parent
for _p in (str(HERE), str(ROOT / "research"), str(ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import five_wave_notify_gate as FWG  # noqa: E402
import htf_short_support as HSS  # noqa: E402
import htf_strict_gate as HSG  # noqa: E402
import ihs_long_notify_path as ILN  # noqa: E402
import ihs_notify_gate as IG  # noqa: E402
import neck_slope_priority as NSP  # noqa: E402
import paper_journal as PJ  # noqa: E402
import pattern_quality as PQ  # noqa: E402
import prebreak_watch_pool as PWP  # noqa: E402
import scan_htf as HTF  # noqa: E402
import scan_ihs_long as IHS  # noqa: E402
import scan_runner as SR  # noqa: E402
import scan_v6 as S6  # noqa: E402
from hs_backtest import add_indicators, to_shanghai  # noqa: E402

FIX = Path(__file__).resolve().parent / "fixtures"
TFS = ("15m", "1h", "4h")


def _load_csv(name: str) -> pd.DataFrame:
    d = pd.read_csv(FIX / name)
    d["dt"] = pd.to_datetime(d["dt"], utc=True)
    return add_indicators(d)


def _downtrend_htf(n=120, freq="1h", start="2026-10-01"):
    i = np.arange(n)
    high = 220 - 0.4 * i
    low = high - 4
    close = high - 1.5
    open_ = high - 0.5
    return add_indicators(pd.DataFrame({
        "dt": pd.date_range(start, periods=n, freq=freq, tz="UTC"),
        "open": open_, "high": high, "low": low, "close": close, "volume": 1000.0,
    }))


def _short_second_rs_frame(freq="1h") -> pd.DataFrame:
    """synth HS first break, reclaim inside neck, new RS, second break."""
    pts = [(0, 100), (100, 100), (110, 110), (116, 104), (124, 118), (132, 104), (138, 110), (146, 103)]
    path = []
    for (i0, p0), (i1, p1) in zip(pts, pts[1:]):
        for i in range(i0, i1):
            path.append(p0 + (p1 - p0) * (i - i0) / (i1 - i0))
    path.append(pts[-1][1])
    closes = np.array(path, dtype=float)
    closes[:100] += 0.15 * np.sin(np.arange(100))
    opens = np.r_[closes[0], closes[:-1]]
    highs = np.maximum(opens, closes) + 0.3
    lows = np.minimum(opens, closes) - 0.3
    highs[[111, 125, 139]] += 0.5
    extra = [
        (103.2, 105.2, 103.0, 104.8),
        (104.8, 106.0, 104.4, 105.6),
        (105.6, 107.2, 105.2, 106.8),
        (106.8, 108.6, 106.4, 108.1),
        (108.1, 108.2, 106.5, 106.9),
        (106.9, 107.0, 105.2, 105.6),
        (105.6, 105.8, 104.0, 104.3),
        (104.3, 104.4, 101.2, 101.5),
    ]
    opens = list(opens) + [b[0] for b in extra]
    highs = list(highs) + [b[1] for b in extra]
    lows = list(lows) + [b[2] for b in extra]
    closes = list(closes) + [b[3] for b in extra]
    n = len(closes)
    df = pd.DataFrame({
        "dt": pd.date_range("2026-11-01", periods=n, freq=freq, tz="UTC"),
        "open": opens, "high": highs, "low": lows, "close": closes, "volume": 1000.0,
    })
    return add_indicators(df)


def _ihs_second_rs_frame(freq="1h") -> pd.DataFrame:
    pts = [
        (0, 120), (80, 120),
        (90, 108), (98, 116), (108, 100), (116, 116), (122, 108),
        (127, 117.2), (134, 111.5), (141, 108.6), (149, 119.5),
    ]
    path = []
    for (i0, p0), (i1, p1) in zip(pts, pts[1:]):
        for i in range(i0, i1):
            path.append(p0 + (p1 - p0) * (i - i0) / (i1 - i0))
    path.append(pts[-1][1])
    closes = np.array(path, dtype=float)
    closes[:80] += 0.12 * np.sin(np.arange(80))
    opens = np.r_[closes[0], closes[:-1]]
    highs = np.maximum(opens, closes) + 0.25
    lows = np.minimum(opens, closes) - 0.25
    lows[90] -= 0.6
    lows[108] -= 0.8
    lows[122] -= 0.5
    lows[141] -= 0.55
    n = len(closes)
    return add_indicators(pd.DataFrame({
        "dt": pd.date_range("2026-11-01", periods=n, freq=freq, tz="UTC"),
        "open": opens, "high": highs, "low": lows, "close": closes, "volume": 1000.0,
    }))


def _entry_rs(events):
    return [(int(e["R"]), int(e["t"])) for e in events if e.get("kind") == "entry"]


@pytest.mark.parametrize("tf", TFS)
def test_short_same_head_new_rs_second_break(tf):
    freq = {"15m": "15min", "1h": "1h", "4h": "4h"}[tf]
    df = _short_second_rs_frame(freq)
    if tf == "15m":
        evs = S6.detect_15m("TESTUSDT", df, _downtrend_htf())
    else:
        evs = HTF.detect(df)
    entries = _entry_rs(evs)
    rs_ids = [r for r, _t in entries]
    assert len(set(rs_ids)) >= 2, entries
    assert rs_ids[0] != rs_ids[-1]
    # Same (H, RS) first break stays a single entry for that RS.
    assert rs_ids.count(rs_ids[0]) == 1
    assert rs_ids.count(rs_ids[-1]) == 1


@pytest.mark.parametrize("tf", TFS)
def test_ihs_same_head_new_rs_second_break(tf):
    freq = {"15m": "15min", "1h": "1h", "4h": "4h"}[tf]
    df = _ihs_second_rs_frame(freq)
    evs = IHS.detect(df, max_age_bars=48)
    entries = _entry_rs(evs)
    rs_ids = [r for r, _t in entries]
    assert len(set(rs_ids)) >= 2, entries
    assert rs_ids[0] != rs_ids[-1]
    assert rs_ids.count(rs_ids[0]) == 1
    heads = {int(e["H"]) for e in evs if e.get("kind") == "entry"}
    assert len(heads) == 1


def test_pattern_id_allows_new_rs_and_keeps_same_rs_idempotent():
    base = {
        "symbol": "BTCUSDT", "status": "可入场", "tier": "htf", "timeframe": "4h",
        "H_time": "2026-12-17 00:00", "R_time": "2026-12-18 20:00",
        "L_time": "2026-12-11 20:00",
    }
    first = SR.pattern_id(base)
    same = SR.pattern_id(dict(base))
    newer = SR.pattern_id(dict(base, R_time="2026-12-22 04:00"))
    assert first == same == PJ.pattern_id(base)
    assert newer != first
    assert newer == PJ.pattern_id(dict(base, R_time="2026-12-22 04:00"))
    v6 = {
        "symbol": "BTCUSDT", "status": "可入场", "tier": "v6", "timeframe": "15m",
        "H_time": "2026-12-17 00:00", "R_time": "2026-12-18 20:00",
    }
    assert SR.pattern_id(v6) == PJ.pattern_id(v6)
    assert SR.pattern_id(dict(v6, R_time="2026-12-22 04:00")) != SR.pattern_id(v6)
    k1 = PWP.pool_key({
        "exchange": "binance", "symbol": "BTCUSDT", "tf": "4h", "side": "long",
        "H_time": "2026-12-17 00:00", "R_time": "2026-12-18 20:00",
    })
    k2 = PWP.pool_key({
        "exchange": "binance", "symbol": "BTCUSDT", "tf": "4h", "side": "long",
        "H_time": "2026-12-17 00:00", "R_time": "2026-12-22 04:00",
    })
    assert k1 != k2
    df = _ihs_second_rs_frame("4h")
    row = {
        "H": 108, "R": 141, "status": "可入场",
    }
    sig_a = ILN.ihs_row_to_signal(
        dict(row, L=90, t=149, break_i=149, neck=118.0, break_level=118.0,
             stop=107.0, t1=130.0, t2=136.0, rr_est=1.5),
        df, exchange="binance", symbol="BTCUSDT", timeframe="4h",
    )
    sig_b = ILN.ihs_row_to_signal(
        dict(row, R=122, L=90, t=127, break_i=127, neck=116.0, break_level=116.0,
             stop=107.0, t1=130.0, t2=136.0, rr_est=1.5),
        df, exchange="binance", symbol="BTCUSDT", timeframe="4h",
    )
    assert sig_a["signal_id"] != sig_b["signal_id"]
    assert sig_a["signal_id"] == ILN.ihs_row_to_signal(
        dict(row, L=90, t=149, break_i=149, neck=118.0, break_level=118.0,
             stop=107.0, t1=130.0, t2=136.0, rr_est=1.5),
        df, exchange="binance", symbol="BTCUSDT", timeframe="4h",
    )["signal_id"]


def _attach_short_not_support(tf: str, mode: str = "not_support"):
    df = _short_second_rs_frame({"15m": "15min", "1h": "1h", "4h": "4h"}[tf])
    row = dict(
        L=111, H=125, R=150, lt=116, rt=132, y1=104.0, y2=104.0,
        break_i=len(df) - 1, _ev_t=len(df) - 1,
        status="可入场", symbol="BTCUSDT", exchange="binance", timeframe=tf,
        htf_short_support=dict(
            evaluated=True, supports_short=False, mode=mode,
            reason="高周期结构不支持做空",
        ),
        htf_supports_short=False, htf_mode=mode, htf_support_mode=mode,
        rr=1.8, official_entry=102.0, stop=109.0, target_1h=95.0,
    )
    FWG.attach(row, df, require_htf=False)
    return row


def _attach_long_not_support(tf: str, mode: str = "not_support"):
    df = _ihs_second_rs_frame({"15m": "15min", "1h": "1h", "4h": "4h"}[tf])
    row = dict(
        L=90, H=108, R=141, lt=98, rt=127, y1=116.25, y2=117.45,
        head_low=float(df["low"].iloc[108]),
        break_i=len(df) - 1, t=len(df) - 1,
        status="可入场", symbol="BTCUSDT", exchange="binance", timeframe=tf,
        pattern="ihs", side="long",
        htf_long_support=dict(
            evaluated=True, supports_long=False, mode=mode,
            reason="高周期结构不支持做多",
        ),
        htf_supports_long=False, htf_mode=mode, htf_support_mode=mode,
        watch_rr_ok=True, rr_est=1.8, neck_standard_angle_deg=-4.5,
    )
    IG.attach_ihs_structure_gate(row, df, require_htf=False)
    return row


def test_4h_daily_not_support_is_yellow_half_size_both_sides():
    short = _attach_short_not_support("4h")
    assert HSS.is_4h_daily_not_support_yellow(short, side="short")
    assert short.get("daily_headwind_yellow_text") == "日线逆风·黄牌"
    assert float(short["suggested_risk_u"]) == 5.0
    assert float(short["suggested_risk_u"]) <= 5.0
    assert NSP.may_enter_neck_break_notify_review(short) is True

    long = _attach_long_not_support("4h")
    assert HSS.is_4h_daily_not_support_yellow(long, side="long")
    assert long.get("daily_headwind_yellow_text") == "日线逆风·黄牌"
    assert float(long["suggested_risk_u"]) == min(50.0 * 0.5, 5.0)
    assert IG.may_enter_ihs_neck_break_notify_review(long) is True


@pytest.mark.parametrize("tf", ("15m", "1h"))
def test_15m_and_1h_not_support_still_hard_block(tf):
    short = _attach_short_not_support(tf)
    assert NSP.may_enter_neck_break_notify_review(short) is False
    long = _attach_long_not_support(tf)
    assert IG.may_enter_ihs_neck_break_notify_review(long) is False


def test_4h_still_up_remains_hard_block():
    short = _attach_short_not_support("4h", mode="still_up")
    short["htf_short_support"]["reason"] = "高周期仍看多：高低点抬升且未跌破抬升低点"
    FWG.attach(short, _short_second_rs_frame("4h"), require_htf=False)
    assert HSS.is_4h_daily_not_support_yellow(short, side="short") is False
    assert NSP.may_enter_neck_break_notify_review(short) is False


def _choch_long_1h():
    """Direct 1H that can pass CHOCH so the 15m red-card branch is reachable."""
    pts = []
    px = 320.0
    for _ in range(100):
        px -= 1.5
        pts.append(px)
    for _ in range(5):
        px += 0.5
        pts.append(px)
    for _ in range(8):
        px -= 1.1
        pts.append(px)
    for _ in range(12):
        px += 0.95
        pts.append(px)
    close = np.asarray(pts, dtype=float)
    open_ = np.r_[close[0], close[:-1]]
    return add_indicators(pd.DataFrame({
        "dt": pd.date_range("2026-07-01", periods=len(close), freq="1h", tz="UTC"),
        "open": open_, "high": np.maximum(open_, close) + 0.12,
        "low": np.minimum(open_, close) - 0.12, "close": close, "volume": 1000.0,
    }))


def test_15m_double_aligned_red_card_still_blocks():
    h1 = _choch_long_1h()
    asof = pd.Timestamp(h1["dt"].iloc[-1]) + pd.Timedelta(hours=1)
    direct = HSG.evaluate_direct_htf(h1, side="long", asof_ts=asof, bar_delta="1h")
    assert direct.get("ok") is True
    row = {"exchange": "binance", "symbol": "ONDOUSDT", "timeframe": "15m", "side": "long"}
    HSG.attach_htf_strict_gate(
        row, side="long", tf="15m", df_direct=h1, asof_ts=asof,
        direct_bar_delta="1h", mode="enforce",
        df_own_4h=_downtrend_htf(n=90, freq="4h", start="2026-06-01"),
        df_own_1d=_downtrend_htf(n=90, freq="1D", start="2026-03-01"),
        df_btc_4h=_downtrend_htf(n=90, freq="4h", start="2026-06-01"),
        df_btc_1d=_downtrend_htf(n=90, freq="1D", start="2026-03-01"),
    )
    assert row["htf_strict_blocked"] is True
    assert row.get("strict_gate") == "red_card"
    assert HSG.htf_strict_notify_blocked(row) is True


def test_4h_scheme_b_relaxes_only_when_daily_not_support():
    down = _downtrend_htf(n=80, freq="1D")
    asof = pd.Timestamp(down["dt"].iloc[-1]) + pd.Timedelta(days=1)
    # Without not_support, 4H CHOCH fail stays a hard block.
    bare = {"exchange": "binance", "symbol": "BTCUSDT", "timeframe": "4h", "side": "long"}
    HSG.attach_htf_strict_gate(
        bare, side="long", tf="4h", asof_ts=asof, df_direct=down, direct_bar_delta="1D",
        df_own_4h=_downtrend_htf(n=90, freq="4h"), df_own_1d=down,
        df_btc_4h=_downtrend_htf(n=90, freq="4h"), df_btc_1d=down, mode="enforce",
    )
    assert bare["htf_strict_blocked"] is True
    # With daily not_support, the same 4H headwind becomes a yellow card.
    row = {
        "exchange": "binance", "symbol": "BTCUSDT", "timeframe": "4h", "side": "long",
        "htf_mode": "not_support", "htf_support_mode": "not_support",
        "htf_supports_long": False,
        "htf_long_support": {"evaluated": True, "supports_long": False, "mode": "not_support"},
    }
    HSG.attach_htf_strict_gate(
        row, side="long", tf="4h", asof_ts=asof, df_direct=down, direct_bar_delta="1D",
        df_own_4h=_downtrend_htf(n=90, freq="4h"), df_own_1d=down,
        df_btc_4h=_downtrend_htf(n=90, freq="4h"), df_btc_1d=down, mode="enforce",
    )
    assert row["htf_strict_blocked"] is False
    assert row.get("daily_headwind_yellow_text") == "日线逆风·黄牌"
    assert float(row.get("suggested_risk_u") or 0) <= 5.0


def test_1h_headwind_yellow_halved_still_works():
    up_close = 100.0 + 1.2 * np.arange(80)
    open_ = np.r_[up_close[0], up_close[:-1]]
    up = add_indicators(pd.DataFrame({
        "dt": pd.date_range("2026-10-01", periods=80, freq="1h", tz="UTC"),
        "open": open_, "high": np.maximum(open_, up_close) + 0.3,
        "low": np.minimum(open_, up_close) - 0.3, "close": up_close, "volume": 1000.0,
    }))
    audit = HSG.evaluate_htf_strict(
        side="long", tf="1h",
        asof_ts=pd.Timestamp(up["dt"].iloc[-1]) + pd.Timedelta(hours=1),
        df_direct=up, direct_bar_delta="4h",
        df_own_4h=_downtrend_htf(n=90, freq="4h"),
        df_own_1d=_downtrend_htf(n=90, freq="1D"),
        df_btc_4h=_downtrend_htf(n=90, freq="4h"),
        df_btc_1d=_downtrend_htf(n=90, freq="1D"),
        mode="enforce",
    )
    assert audit["blocked"] is False
    assert audit["yellow"] is True
    assert "≤50% 减半档" in str(audit["yellow_text"])


def test_link_left_same_bar_still_rejected():
    bad = PQ.hard_structure_errors(dict(L=10, H=22, R=30, lt=10, rt=26, p0=10, v6_spans={"ls": 1}))
    assert bad
    assert any("同根" in x or "独立" in x or "跨度" in x for x in bad)


@pytest.mark.parametrize("exchange,sym,f4,f1d,neck,stop,angle", [
    ("binance", "BTCUSDT", "btcusdt_4h_20261223.csv", "btcusdt_1d_20261223.csv", 46759.78, 43848.48, -4.5),
    ("okx", "BTC-USDT-SWAP", "btc_usdt_swap_4h_20261223.csv", "btc_usdt_swap_1d_20261223.csv", 47091.70, 43854.48, -4.3),
])
def test_btc_4h_fixture_replay_new_rs_yellow(exchange, sym, f4, f1d, neck, stop, angle):
    df = _load_csv(f4)
    up = _load_csv(f1d)
    evs = IHS.detect(df, max_age_bars=1)
    hit = [
        e for e in evs
        if e.get("kind") == "entry"
        and to_shanghai(df["dt"].iloc[int(e["H"])]) == "2026-12-17 00:00"
        and to_shanghai(df["dt"].iloc[int(e["R"])]) == "2026-12-22 04:00"
        and to_shanghai(df["dt"].iloc[int(e["t"])]) == "2026-12-23 04:00"
    ]
    assert len(hit) == 1, [(e.get("kind"), e.get("R"), e.get("t"), e.get("status")) for e in evs]
    row = dict(hit[0])
    row.update(exchange=exchange, symbol=sym, timeframe="4h")
    last_close = pd.Timestamp(df["dt"].iloc[-1]) + pd.Timedelta(hours=4)
    IG.attach_ihs_structure_gate(
        row, df, df_htf=up, htf_ts=last_close, htf_bar_delta=pd.Timedelta(days=1), require_htf=True,
    )
    assert row.get("htf_mode") == "not_support"
    assert row.get("daily_headwind_yellow_text") == "日线逆风·黄牌"
    assert float(row.get("suggested_risk_u")) <= 5.0
    assert IG.may_enter_ihs_neck_break_notify_review(row) is True
    HSG.attach_htf_strict_gate(
        row, side="long", tf="4h", asof_ts=last_close, df_direct=up,
        direct_bar_delta=pd.Timedelta(days=1),
        df_own_4h=df, df_own_1d=up, df_btc_4h=df, df_btc_1d=up, mode="enforce",
    )
    row["may_enter_notify_review"] = IG.may_enter_ihs_neck_break_notify_review(row)
    assert row.get("htf_strict_blocked") is False
    assert row.get("may_enter_notify_review") is True
    assert to_shanghai(df["dt"].iloc[int(row["L"])]).startswith("2026-12-11")
    assert abs(float(row["neck"]) - neck) < 0.05
    assert abs(float(row["stop"]) - stop) < 0.05
    assert abs(float(row["neck_standard_angle_deg"]) - angle) < 0.05
    sig = ILN.ihs_row_to_signal(row, df, exchange=exchange, symbol=sym, timeframe="4h")
    assert "日线逆风·黄牌" in str(sig.get("notify_line"))
    assert float(sig.get("suggested_risk_u")) <= 5.0
    assert sig["R_time"] == "2026-12-22 04:00"
    assert sig["break_bar_shanghai"] == "2026-12-23 04:00"


def test_legacy_pushed_state_does_not_duplicate_or_block_new_rs():
    legacy = {
        "symbol": "BTCUSDT", "status": "可入场", "tier": "htf", "timeframe": "4h",
        "H_time": "2026-12-17 00:00", "R_time": "2026-12-18 20:00",
    }
    pushed = {
        "4h|BTCUSDT|可入场|2026-12-17 00:00": {
            "first_pushed": "2026-12-19 08:10:00",
            "symbol": "BTCUSDT", "status": "可入场",
        }
    }
    assert SR.resolve_pushed_key(legacy, pushed) == "4h|BTCUSDT|可入场|2026-12-17 00:00"
    newer = dict(legacy, R_time="2026-12-22 04:00")
    assert SR.resolve_pushed_key(newer, pushed) == SR.pattern_id(newer)
    assert SR.resolve_pushed_key(newer, pushed) not in pushed
    # Same RS after the new key is written stays idempotent.
    pushed[SR.pattern_id(legacy)] = {"first_pushed": "2026-12-19 08:10:00", "R_time": "2026-12-18 20:00"}
    assert SR.resolve_pushed_key(legacy, pushed) == SR.pattern_id(legacy)


def test_legacy_ihs_notify_state_does_not_duplicate_or_block_new_rs():
    df = _ihs_second_rs_frame("4h")
    old = ILN.ihs_row_to_signal(
        dict(L=90, H=108, R=122, t=127, break_i=127, status="可入场",
             neck=116.0, break_level=116.0, stop=107.0, t1=130.0, t2=136.0, rr_est=1.5),
        df, exchange="binance", symbol="BTCUSDT", timeframe="4h",
    )
    new = ILN.ihs_row_to_signal(
        dict(L=90, H=108, R=141, t=149, break_i=149, status="可入场",
             neck=118.0, break_level=118.0, stop=107.0, t1=130.0, t2=136.0, rr_est=1.5),
        df, exchange="binance", symbol="BTCUSDT", timeframe="4h",
    )
    state = {"pushed": {
        "ihs-long|binance|BTCUSDT|4h|" + str(old["H_time"]): {
            "first_pushed": "2026-11-22 08:10:00",
            "symbol": "BTCUSDT", "status": "可入场",
        }
    }}
    now = pd.Timestamp("2026-11-08 00:00", tz="Asia/Shanghai").to_pydatetime()
    fresh_old = ILN._fresh([old], state, now)
    fresh_new = ILN._fresh([new], state, now)
    assert fresh_old == []
    assert len(fresh_new) == 1
    assert fresh_new[0]["R_time"] == new["R_time"]


def test_legacy_prebreak_pool_migrates_without_duplicate_entry():
    item = {
        "exchange": "binance", "symbol": "NEARUSDT", "tf": "1h", "side": "long",
        "H_time": "2026-12-23 01:00", "R_time": "2026-12-23 13:00",
        "early_bird_sent": True,
    }
    pool = PWP.migrate_pool_keys({
        "binance|NEARUSDT|1h|long|2026-12-23 01:00": dict(item),
    })
    new_key = PWP.pool_key(item)
    assert new_key in pool
    assert "binance|NEARUSDT|1h|long|2026-12-23 01:00" not in pool
    key, prev = PWP.lookup_pool_item(pool, item)
    assert key == new_key
    assert prev.get("early_bird_sent") is True
    other = dict(item, R_time="2026-12-23 17:00")
    key2, prev2 = PWP.lookup_pool_item(pool, other)
    assert key2 == PWP.pool_key(other)
    assert prev2 == {}


def test_binance_btc_4h_short_does_not_emit_bogus_companion_reclaim_structures():
    df = _load_csv("btcusdt_4h_20261223.csv")
    evs = HTF.detect(df)
    stamps = []
    for e in evs:
        if e.get("kind") not in ("entry", "retest"):
            continue
        stamps.append((
            to_shanghai(df["dt"].iloc[int(e["R"])]),
            to_shanghai(df["dt"].iloc[int(e["t"])]),
            e.get("kind"),
        ))
    bogus_r = {"2026-12-15 20:00", "2026-12-17 08:00"}
    assert not any(r in bogus_r for r, _t, _k in stamps), stamps


def test_notify_router_merges_daily_and_strict_yellow_text():
    import notify_router as NR
    line = NR._weak_structure_line(
        {
            "daily_headwind_yellow_text": "日线逆风·黄牌",
            "htf_strict_yellow_text": "⚠️ 黄牌强警示：单侧逆风",
        },
        {},
    )
    assert "日线逆风·黄牌" in line
    assert "黄牌强警示" in line
