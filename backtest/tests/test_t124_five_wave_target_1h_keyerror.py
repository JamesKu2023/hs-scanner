"""T-124: missing target_1h must never crash live scan with KeyError.

Live hs-scan-chain on okx:TRUMP-USDT-SWAP failed with
``FAIL okx:TRUMP-USDT-SWAP scan: KeyError 'target_1h'`` after v6 printed
entry=0 retest=0. Reverse-incubating watch rows are geometry-only (no
target_1h / tp1 / t1); plot_setup then indexed row["target_1h"]. The same
missing-key hazard exists on five-wave 情形甲 lv["target_1h"] and on IHS
rows that only carry t1.

Five-wave remains annotate-only. Frozen gates (official SL = RS ± 0.5×ATR,
RR_MIN=1.0, standard angle, LINK 1/22/16) stay untouched.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

BT = Path(__file__).resolve().parents[1]
ROOT = BT.parent
for _p in (str(BT), str(ROOT / "research"), str(ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import five_wave_notify_gate as FWG  # noqa: E402
import ihs_notify_gate as IG  # noqa: E402
import neck_slope_priority as NSP  # noqa: E402
import reverse_relay as RR  # noqa: E402
import same_hr_ls as SHLS  # noqa: E402
import ihs_same_hr_ls as IHLS  # noqa: E402
import scan_15m as SC  # noqa: E402
from hs_backtest import add_indicators  # noqa: E402

TFS = ("15m", "1h", "4h")
TRUMP = "TRUMP-USDT-SWAP"


def _ohlc_frame(n=80, *, start=100.0, step=0.15, freq="15min"):
    close = start + step * np.arange(n)
    high = close + 0.8
    low = close - 0.8
    open_ = close.copy()
    df = pd.DataFrame(dict(
        dt=pd.date_range("2026-12-01", periods=n, freq=freq, tz="UTC"),
        open=open_, high=high, low=low, close=close,
        volume=np.full(n, 1000.0),
        open_time=(pd.date_range("2026-12-01", periods=n, freq=freq, tz="UTC").astype("int64") // 10**6),
    ))
    return add_indicators(df)


def _hs_short_watch_row(df, tf: str) -> dict:
    """Geometry-only reverse watch row, matching live WATCH_STRUCTURES_BUF."""
    n = len(df)
    L, H, R = n - 40, n - 22, n - 6
    lt, rt = n - 32, n - 14
    return dict(
        L=L, H=H, R=R, lt=lt, rt=rt,
        y1=float(df["low"].iloc[lt]), y2=float(df["low"].iloc[rt]),
        L_ms=int(df["open_time"].iloc[L]), H_ms=int(df["open_time"].iloc[H]),
        R_ms=int(df["open_time"].iloc[R]),
        lt_ms=int(df["open_time"].iloc[lt]), rt_ms=int(df["open_time"].iloc[rt]),
        side="short", pattern="hs", symbol=TRUMP, exchange="okx",
        timeframe=tf, tf=tf, status="反向孕育观察",
        reverse_incubating=True, observation_only=True,
    )


def _ihs_long_watch_row(df, tf: str) -> dict:
    n = len(df)
    L, H, R = n - 40, n - 22, n - 6
    lt, rt = n - 32, n - 14
    return dict(
        L=L, H=H, R=R, lt=lt, rt=rt,
        y1=float(df["high"].iloc[lt]), y2=float(df["high"].iloc[rt]),
        L_ms=int(df["open_time"].iloc[L]), H_ms=int(df["open_time"].iloc[H]),
        R_ms=int(df["open_time"].iloc[R]),
        lt_ms=int(df["open_time"].iloc[lt]), rt_ms=int(df["open_time"].iloc[rt]),
        side="long", pattern="ihs", symbol=TRUMP, exchange="okx",
        timeframe=tf, tf=tf, status="反向孕育观察",
        reverse_incubating=True, observation_only=True,
    )


def _jia_df():
    n = 30
    close = np.linspace(100.0, 96.0, n)
    df = pd.DataFrame(dict(
        open=close + 0.2, high=close + 0.6, low=close - 0.6, close=close,
        atr=np.full(n, 0.5), volume=np.full(n, 1000.0),
        vol_ma20=np.full(n, 800.0),
        dt=pd.date_range("2026-12-01", periods=n, freq="15min", tz="UTC"),
    ))
    return df


def test_jia_live_checks_missing_target_1h_no_longer_raises():
    """Reproduce the historical lv['target_1h'] KeyError and prove it is gone."""
    df = _jia_df()
    lv = dict(stop=107.0, current=101.0, break_level=102.0, target_15h=90.0)
    assert "target_1h" not in lv
    bad = FWG.jia_live_checks(df, lv, t=20, status="可入场")
    assert isinstance(bad, list)
    assert any("缺失" in x or "TP1" in x for x in bad)


def test_jia_live_checks_accepts_tp1_alias():
    df = _jia_df()
    lv = dict(stop=107.0, tp1=95.0, current=101.0, target_15h=90.0, break_level=102.0)
    bad = FWG.jia_live_checks(df, lv, t=20, status="可入场")
    assert isinstance(bad, list)
    assert not any("缺失" in x for x in bad)


def test_normalize_trade_levels_fills_target_1h_from_aliases():
    lv = FWG.normalize_trade_levels(dict(stop=10.0, t1=8.0, current=9.0, t2=7.5))
    assert lv["target_1h"] == 8.0
    assert lv["target_15h"] == 7.5
    assert FWG.resolve_level({"tp1": 1.25}, "target_1h", "tp1") == 1.25


@pytest.mark.parametrize("tf", TFS)
def test_short_reverse_watch_fill_and_plot_no_keyerror(tf, tmp_path):
    freq = {"15m": "15min", "1h": "1h", "4h": "4h"}[tf]
    df = _ohlc_frame(freq=freq)
    row = _hs_short_watch_row(df, tf)
    assert "target_1h" not in row
    RR.fill_missing_trade_levels(row, df)
    assert row.get("target_1h") is not None
    assert row.get("tp1") == row["target_1h"]
    assert row.get("stop") is not None
    # Frozen SL: short stop = RS high + 0.5×ATR(R)
    atr_r = float(df["atr"].iloc[int(row["R"])])
    assert row["stop"] == pytest.approx(float(df["high"].iloc[int(row["R"])]) + 0.5 * atr_r)
    out = tmp_path / f"short_{tf}.png"
    SC.plot_setup(df, dict(row), out, tf_label=tf)
    assert out.exists()


@pytest.mark.parametrize("tf", TFS)
def test_long_reverse_watch_fill_and_ihs_alias_parity(tf):
    freq = {"15m": "15min", "1h": "1h", "4h": "4h"}[tf]
    df = _ohlc_frame(start=80.0, step=-0.12, freq=freq)
    # Keep a valid IHS-like bowl: head low in the middle, shoulders higher.
    df = df.copy()
    H = len(df) - 22
    df.loc[df.index[H], "low"] = float(df["low"].min()) - 1.5
    df.loc[df.index[H], "close"] = float(df.loc[df.index[H], "low"]) + 0.2
    row = _ihs_long_watch_row(df, tf)
    assert "target_1h" not in row and "t1" not in row
    RR.fill_missing_trade_levels(row, df)
    assert row.get("target_1h") is not None
    assert row.get("t1") == row["target_1h"]
    atr_r = float(df["atr"].iloc[int(row["R"])])
    assert row["stop"] == pytest.approx(float(df["low"].iloc[int(row["R"])]) - 0.5 * atr_r)
    IG.attach_ihs_structure_gate(row, df, require_htf=False)
    assert row.get("target_1h") is not None
    gate = row.get("notify_structure_gate") or {}
    assert gate.get("passes") in (True, False)
    # Five-wave / structure audit must not raise; annotate-only on IHS.
    assert "结构门异常" not in (gate.get("blocks") or [])


@pytest.mark.parametrize("tf", TFS)
def test_plot_setup_missing_target_1h_does_not_raise(tf, tmp_path):
    freq = {"15m": "15min", "1h": "1h", "4h": "4h"}[tf]
    df = _ohlc_frame(freq=freq)
    row = _hs_short_watch_row(df, tf)
    out = tmp_path / f"missing_{tf}.png"
    SC.plot_setup(df, dict(row), out, tf_label=tf)
    assert out.exists()


@pytest.mark.parametrize("tf", TFS)
def test_short_attach_jia_missing_target_stays_annotate_only(tf, monkeypatch):
    freq = {"15m": "15min", "1h": "1h", "4h": "4h"}[tf]
    df = _ohlc_frame(freq=freq)
    row = dict(
        L=20, H=36, R=46, lt=28, rt=40, y1=float(df["low"].iloc[28]), y2=float(df["low"].iloc[40]),
        status="可入场", symbol=TRUMP, exchange="okx", timeframe=tf,
        official_entry=100.0, stop=104.0, target_1h=94.0,
        htf_short_support=dict(evaluated=True, supports_short=True, reason="fixture"),
    )

    def fake_eval(r, d):
        return dict(
            evaluated=True, passes=True, blocks=[], wave_blocks=[], row_blocks=[],
            rewrite_to_jia=True, notify_structure="jia",
            jia_structure=dict(L=20, H=36, R=46, lt=28, rt=40, break_i=50),
            wave_notes=[], wave_case=FWG.CASE_JIA, angle_passes=True,
        )

    monkeypatch.setattr(FWG, "evaluate_row", fake_eval)
    monkeypatch.setattr(
        FWG, "jia_trade_levels",
        lambda *a, **k: dict(stop=104.0, current=100.0, neck=99.0, break_level=99.0),
    )
    FWG.attach(row, df, require_htf=False)
    gate = row["notify_structure_gate"]
    assert gate.get("error") in (None, "")
    assert gate.get("passes") is True
    assert "结构门异常：不通知" not in (gate.get("blocks") or [])
    assert FWG.structure_gate_passes(row) is True
    # Original qualified row kept; rewrite skipped, not a five-wave veto.
    assert row["target_1h"] == 94.0
    assert NSP.may_enter_neck_break_notify_review(row) is True


def test_five_wave_annotate_only_and_frozen_gates_untouched():
    fw = Path(FWG.__file__).read_text(encoding="utf-8")
    ig = Path(IG.__file__).read_text(encoding="utf-8")
    nsp = Path(NSP.__file__).read_text(encoding="utf-8")
    assert "五浪未完成：不得放行" not in fw
    assert "五浪未完成：不得放行" not in ig
    assert "只标注、不拦截" in nsp
    assert float(SHLS.RR_MIN) == 1.0 and float(IHLS.RR_MIN) == 1.0
    assert float(SHLS.STOP_ATR) == 0.5 and float(IHLS.STOP_ATR) == 0.5
    assert tuple(float(v) for v in NSP.NECK_STANDARD_ANGLE_BAND) == (-6.0, 9.0)
    assert tuple(float(v) for v in IG.NECK_STANDARD_ANGLE_BAND) == (-9.0, 6.0)
    src_fill = Path(RR.__file__).read_text(encoding="utf-8")
    assert "0.5 * atr_r" in src_fill
    fill_src = src_fill.split("def fill_missing_trade_levels", 1)[1].split("def watch_to_incubating_row", 1)[0]
    assert "RR_MIN =" not in fill_src
    assert "STOP_ATR =" not in fill_src


def test_live_trump_watch_row_shape_fills_target():
    """Exact live watch-buf keys from okx:TRUMP-USDT-SWAP must gain target_1h."""
    df = _ohlc_frame(n=120, start=5.0, step=0.01)
    watch = dict(
        L=80, H=96, R=114, lt=86, rt=104,
        y1=float(df["low"].iloc[86]), y2=float(df["low"].iloc[104]),
        side="short", pattern="hs",
    )
    row = RR.watch_to_incubating_row(watch, exchange="okx", symbol=TRUMP, tf="15m")
    RR.fill_missing_trade_levels(row, df)
    assert "target_1h" in row and row["target_1h"] is not None
    assert RR.resolve_target_1h(row) == row["target_1h"]
