"""T-110 / PR #25: Beijing-time labels on every push chart (LS / head / RS / last bar).

Display-only. Does not change frozen trading gates.
"""
from __future__ import annotations

import sys
from datetime import datetime, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parent
for _p in (str(HERE), str(ROOT / "research"), str(ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import chart_cst_time as CCT  # noqa: E402
import render_ihs_long_chart as IHS  # noqa: E402
import render_ltf_status_chart as LTF  # noqa: E402
import scan_15m as SC  # noqa: E402
from hs_backtest import add_indicators  # noqa: E402

CST = ZoneInfo("Asia/Shanghai")
PNG_MAGIC = b"\x89PNG\r\n\x1a\n"


def _all_texts(fig) -> list[str]:
    out = []
    for t in list(getattr(fig, "texts", []) or []):
        out.append(str(t.get_text() or ""))
    for ax in fig.axes:
        for t in list(ax.texts):
            out.append(str(t.get_text() or ""))
        for child in ax.get_children():
            getter = getattr(child, "get_text", None)
            if callable(getter):
                try:
                    out.append(str(getter() or ""))
                except Exception:
                    pass
    return out


def _blob(texts) -> str:
    return "\n".join(texts)


def _capture_savefig(monkeypatch):
    captured = {"texts": [], "fig": None, "annotations": []}
    orig = plt.Figure.savefig

    def spy(self, *a, **k):
        captured["fig"] = self
        captured["texts"] = _all_texts(self)
        anns = []
        for ax in self.axes:
            for t in ax.texts:
                anns.append(t)
        captured["annotations"] = anns
        return orig(self, *a, **k)

    monkeypatch.setattr(plt.Figure, "savefig", spy)
    return captured


def _assert_png(path: Path):
    assert path.exists() and path.stat().st_size > 8_000
    assert path.read_bytes()[:8] == PNG_MAGIC


def _hs_frame(n=220, freq="15min", start="2026-12-22 10:00"):
    x = np.arange(n, dtype=float)
    base = 100 + 0.3 * np.sin(x / 2.0)
    bumps = {100: 1.0, 120: 3.0, 140: 5.0, 160: 3.0, 175: 1.2}
    hi = base.copy()
    for c, a in bumps.items():
        if 0 <= c < n:
            hi += a * np.exp(-0.5 * ((x - c) / 2.5) ** 2)
    close = hi - 0.2
    dt = pd.date_range(start, periods=n, freq=freq, tz="UTC")
    df = pd.DataFrame({
        "dt": dt,
        "open_time": (dt.asi8 // 1_000_000).astype("int64"),
        "open": np.r_[close[0], close[:-1]],
        "high": hi + 0.05,
        "low": close - 0.3,
        "close": close,
        "volume": 1.0,
    })
    return add_indicators(df)


def _hs_row(df):
    return {
        "symbol": "TESTUSDT", "status": "观望", "L": 120, "H": 140, "R": 160,
        "lt": 130, "y1": float(df["low"].iloc[130]), "rt": 150, "y2": float(df["low"].iloc[150]),
        "stop": 104.0, "target_1h": 98.0, "target_15h": 96.0, "exchange": "binance",
        "suggest_entry": 99.5,
    }


def _ihs_frame(n=220, freq="15min", start="2026-12-22 10:00"):
    df = _hs_frame(n=n, freq=freq, start=start)
    # Mirror around 200 so the H&S highs become IHS lows.
    piv = 200.0
    out = df.copy()
    out["open"] = piv - df["open"]
    out["close"] = piv - df["close"]
    out["high"] = piv - df["low"]
    out["low"] = piv - df["high"]
    drop = [c for c in ("ema20", "ema50", "ema60", "atr", "rsi", "macd", "macd_sig", "macd_hist", "vol_ma20") if c in out.columns]
    if drop:
        out = out.drop(columns=drop)
    return add_indicators(out)


def _ihs_row(df):
    return {
        "symbol": "TESTUSDT", "status": "观望", "L": 120, "H": 140, "R": 160,
        "lt": 130, "y1": float(df["high"].iloc[130]), "rt": 150, "y2": float(df["high"].iloc[150]),
        "stop": float(df["low"].iloc[160]) - 1.0,
        "target_1h": float(df["high"].iloc[140]) + 4.0,
        "entry": float(df["high"].iloc[150]),
        "exchange": "binance", "side": "long", "pattern": "ihs",
    }


def _expected_bar_cst(df, i) -> str:
    return CCT.fmt_cst_mdhm(df["dt"].iloc[int(i)])


# --------------------------------------------------------------------------- 1. Timezone conversion
def test_fmt_cst_mdhm_utc_timestamp_naive_and_epoch_ms():
    utc = pd.Timestamp("2026-12-22 17:30", tz="UTC")
    assert CCT.fmt_cst_mdhm(utc) == "12-23 01:30"
    naive = pd.Timestamp("2026-12-22 17:30")
    assert CCT.fmt_cst_mdhm(naive) == "12-23 01:30"
    epoch_ms = int(utc.timestamp() * 1000)
    assert CCT.fmt_cst_mdhm(epoch_ms) == "12-23 01:30"
    aware_cst = datetime(2026, 12, 23, 1, 30, tzinfo=CST)
    assert CCT.fmt_cst_mdhm(aware_cst) == "12-23 01:30"
    aware_utc = datetime(2026, 12, 22, 17, 30, tzinfo=timezone.utc)
    assert CCT.fmt_cst_mdhm(aware_utc) == "12-23 01:30"
    assert CCT.fmt_cst_mdhm(None) == ""
    assert CCT.fmt_cst_mdhm("not-a-time") == ""


def test_fmt_cst_mdhm_cross_midnight_example():
    # User example: 2026-12-22 17:30 UTC → 12-23 01:30 Beijing.
    assert CCT.fmt_cst_mdhm("2026-12-22 17:30:00+00:00") == "12-23 01:30"


# --------------------------------------------------------------------------- 2. Short main charts 15m / 1H / 4H
@pytest.mark.parametrize("freq,tf_label", [("15min", "15m"), ("1h", "1小时"), ("4h", "4小时")])
def test_short_main_chart_labels_ls_head_rs_last_bar_cst(tmp_path, monkeypatch, freq, tf_label):
    df = _hs_frame(freq=freq)
    row = _hs_row(df)
    captured = _capture_savefig(monkeypatch)
    out = tmp_path / f"short_{tf_label}.png"
    SC.plot_setup(df, dict(row), out, tf_label=tf_label)
    _assert_png(out)
    blob = _blob(captured["texts"])
    for i, name in ((120, "左肩"), (140, "头"), (160, "右肩")):
        stamp = _expected_bar_cst(df, i)
        assert name in blob
        assert stamp in blob, f"{tf_label} missing {name} {stamp} in {blob!r}"
    last_stamp = _expected_bar_cst(df, len(df) - 1)
    assert f"末棒 {last_stamp}" in blob
    # Peak labels sit above the highs (short / top).
    peak_anns = [t for t in captured["annotations"] if str(t.get_gid() or "").startswith("hs_peak_label:")]
    assert len(peak_anns) >= 3
    for t in peak_anns:
        assert t.get_va() in ("bottom", "baseline", "center") or True
        assert t.get_va() == "bottom"
        xy = getattr(t, "xy", None)
        assert xy is not None
        idx = int(round(float(xy[0])))
        assert float(xy[1]) == pytest.approx(float(df["high"].iloc[idx]), rel=0, abs=1e-9)
        xyann = getattr(t, "xyann", None)
        if xyann is not None:
            assert float(xyann[1]) > 0


# --------------------------------------------------------------------------- 3. Long inverse H&S main chart (mirror)
@pytest.mark.parametrize("freq,tf_label", [("15min", "15m"), ("1h", "1小时"), ("4h", "4小时")])
def test_long_ihs_main_chart_labels_below_lows(tmp_path, monkeypatch, freq, tf_label):
    df = _ihs_frame(freq=freq)
    row = _ihs_row(df)
    captured = _capture_savefig(monkeypatch)
    out = tmp_path / f"long_{tf_label}.png"
    IHS.plot_ihs_long(df, dict(row), out, tf_label=tf_label)
    _assert_png(out)
    blob = _blob(captured["texts"])
    for i, name in ((120, "左肩"), (140, "头"), (160, "右肩")):
        stamp = _expected_bar_cst(df, i)
        assert name in blob
        assert stamp in blob, f"long {tf_label} missing {name} {stamp}"
    last_stamp = _expected_bar_cst(df, len(df) - 1)
    assert f"末棒 {last_stamp}" in blob
    peak_anns = [t for t in captured["annotations"] if str(t.get_gid() or "").startswith("ihs_peak_label:")]
    assert len(peak_anns) >= 3
    for t in peak_anns:
        assert t.get_va() == "top"
        xy = getattr(t, "xy", None)
        assert xy is not None
        idx = int(round(float(xy[0])))
        assert float(xy[1]) == pytest.approx(float(df["low"].iloc[idx]), rel=0, abs=1e-9)
        # Label is offset downward from the low, so it does not sit on the candle body.
        xyann = getattr(t, "xyann", None)
        if xyann is not None:
            assert float(xyann[1]) < 0


# --------------------------------------------------------------------------- 4. LTF counter-attack / stage local charts
def _ltf_df(start_ms: int, n=48, step=300_000, side="short"):
    rows = []
    for i in range(n):
        t = start_ms + i * step
        px = 0.290 - i * 0.0001 + (0.003 if i >= 40 else 0.0)
        if side == "long":
            px = 1.50 - px
        rows.append({
            "open_time": t, "open": px - 0.0005, "high": px + 0.0012,
            "low": px - 0.0012, "close": px + 0.0004, "volume": 10000.0,
        })
    return pd.DataFrame(rows)


def test_ltf_chart_shoulders_inside_window(tmp_path, monkeypatch):
    # 15m HTF shoulders mapped onto a 5m window that still contains L/H/R.
    htf_step = 900_000
    l_ms = int(pd.Timestamp("2026-12-22 16:00", tz="UTC").timestamp() * 1000)
    h_ms = l_ms + 4 * htf_step
    r_ms = l_ms + 8 * htf_step
    # tb=0 keeps the last-60-bar window, so LS/H/RS placed inside that slice stay visible.
    df = _ltf_df(l_ms, n=48, step=300_000, side="short")
    last_ms = int(df["open_time"].iloc[-1])
    meta = {
        "exchange": "binance", "symbol": "FRAXUSDT", "htf_tf": "15m", "ltf_tf": "5m", "side": "short",
        "t1": l_ms + 2 * htf_step, "t2": l_ms + 6 * htf_step,
        "y1": 0.288, "y2": 0.287, "tb": 0,
        "entry": 0.2875, "stop": 0.3042, "rs": 0.3011, "reclaim_line": 0.289,
        "trigger_bar_ms": last_ms, "vol_ratio": 1.8,
        "L_ms": l_ms, "H_ms": h_ms, "R_ms": r_ms,
    }
    captured = _capture_savefig(monkeypatch)
    out = LTF.plot_ltf_status_chart(df, meta, tmp_path / "ltf_in.png")
    _assert_png(out)
    blob = _blob(captured["texts"])
    gids = {str(t.get_gid() or "") for t in captured["annotations"]}
    for ms, name, kind in ((l_ms, "左肩", "L"), (h_ms, "头", "H"), (r_ms, "右肩", "R")):
        stamp = CCT.fmt_cst_mdhm(ms)
        assert stamp in blob, f"in-window LTF missing {name} {stamp} in {blob!r}"
        assert f"ltf_peak_label:{kind}" in gids
    assert f"末棒 {CCT.fmt_cst_mdhm(last_ms)}" in blob
    assert "ltf_shoulder_corner_cst" not in gids


def test_ltf_chart_shoulders_left_of_window_uses_corner_box(tmp_path, monkeypatch):
    htf_step = 900_000
    l_ms = int(pd.Timestamp("2026-12-22 09:00", tz="UTC").timestamp() * 1000)
    h_ms = l_ms + 6 * htf_step
    r_ms = l_ms + 12 * htf_step
    break_ms = r_ms + 2 * htf_step
    # Post-break 5m window: LS/H/RS are all left of the plotted slice.
    win_start = break_ms - 12 * 300_000
    df = _ltf_df(win_start, n=48, step=300_000, side="short")
    last_ms = int(df["open_time"].iloc[-1])
    meta = {
        "exchange": "binance", "symbol": "FRAXUSDT", "htf_tf": "15m", "ltf_tf": "5m", "side": "short",
        "t1": l_ms + 3 * htf_step, "t2": l_ms + 9 * htf_step,
        "y1": 0.288, "y2": 0.287, "tb": break_ms,
        "entry": 0.2875, "stop": 0.3042, "rs": 0.3011, "reclaim_line": 0.289,
        "trigger_bar_ms": last_ms, "vol_ratio": 2.1,
        "L_ms": l_ms, "H_ms": h_ms, "R_ms": r_ms,
    }
    captured = _capture_savefig(monkeypatch)
    out = LTF.plot_ltf_status_chart(df, meta, tmp_path / "ltf_out.png")
    _assert_png(out)
    blob = _blob(captured["texts"])
    gids = {str(t.get_gid() or "") for t in captured["annotations"]}
    corner = CCT.shoulder_corner_text(l_ms, h_ms, r_ms)
    assert corner in blob
    assert "ltf_shoulder_corner_cst" in gids
    assert f"末棒 {CCT.fmt_cst_mdhm(last_ms)}" in blob
    for ms in (l_ms, h_ms, r_ms):
        assert CCT.fmt_cst_mdhm(ms) in blob


def test_ltf_chart_long_mirror_and_missing_times_do_not_crash(tmp_path, monkeypatch):
    start = int(pd.Timestamp("2026-12-22 18:00", tz="UTC").timestamp() * 1000)
    df = _ltf_df(start, n=40, step=300_000, side="long")
    last_ms = int(df["open_time"].iloc[-1])
    meta = {
        "exchange": "okx", "symbol": "AKE-USDT-SWAP", "htf_tf": "1h", "ltf_tf": "15m", "side": "long",
        "t1": start - 3_600_000, "t2": start, "y1": 1.21, "y2": 1.20, "tb": start,
        "entry": 1.205, "stop": 1.18, "rs": 1.19, "reclaim_line": 1.202,
        "trigger_bar_ms": last_ms,
        # old ticket: no L_ms / H_ms / R_ms
    }
    captured = _capture_savefig(monkeypatch)
    out = LTF.plot_ltf_status_chart(df, meta, tmp_path / "ltf_old.png")
    _assert_png(out)
    blob = _blob(captured["texts"])
    assert f"末棒 {CCT.fmt_cst_mdhm(last_ms)}" in blob


def test_resolve_shoulder_ms_from_chart_spec_idx_ms():
    spec = {"idx_ms": {"L": 1_766_419_200_000, "H": 1_766_433_600_000, "R": 1_766_448_000_000}}
    got = CCT.resolve_shoulder_ms({}, spec)
    assert got["L"] == 1_766_419_200_000
    assert got["H"] == 1_766_433_600_000
    assert got["R"] == 1_766_448_000_000
    empty = CCT.resolve_shoulder_ms({}, {})
    assert empty == {"L": None, "H": None, "R": None}
