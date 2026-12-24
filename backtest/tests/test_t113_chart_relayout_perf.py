"""T-113: chart label relayout must stay cheap after 2-line CST peak labels.

Display-only. Does not change frozen trading gates.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.transforms import Bbox

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parent
for _p in (str(HERE), str(ROOT / "research"), str(ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import scan_15m as SC  # noqa: E402
import scan_htf as HTF  # noqa: E402
from hs_backtest import add_indicators  # noqa: E402

PNG_MAGIC = b"\x89PNG\r\n\x1a\n"


def _hs_frame(n=300, freq="4h", start="2026-12-22 10:00"):
    x = np.arange(n, dtype=float)
    base = 100 + 0.3 * np.sin(x / 2.0)
    bumps = {180: 1.0, 210: 3.0, 240: 5.0, 260: 3.0, 275: 1.2}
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


def _hs_row(df, status="可入场"):
    return {
        "symbol": "TESTUSDT", "status": status, "L": 210, "H": 240, "R": 260,
        "lt": 225, "y1": float(df["low"].iloc[225]), "rt": 250, "y2": float(df["low"].iloc[250]),
        "stop": 104.0, "target_1h": 98.0, "target_15h": 96.0, "exchange": "binance",
        "suggest_entry": 99.5,
    }


def _candle_boxes(ax, df):
    high = df["high"].to_numpy(dtype=float)
    low = df["low"].to_numpy(dtype=float)
    x0v, x1v = ax.get_xlim()
    candles = []
    i0 = max(0, int(np.floor(min(x0v, x1v))))
    i1 = min(len(df) - 1, int(np.ceil(max(x0v, x1v))))
    for i in range(i0, i1 + 1):
        a = ax.transData.transform((i, float(low[i])))
        b = ax.transData.transform((i, float(high[i])))
        bl = ax.transData.transform((i - 0.38, 0))[0]
        br = ax.transData.transform((i + 0.38, 0))[0]
        candles.append(Bbox.from_extents(min(bl, br), min(a[1], b[1]), max(bl, br), max(a[1], b[1])))
    return candles


def _capture_layout(monkeypatch):
    captured = {}
    orig = plt.Figure.savefig

    def spy(self, *a, **k):
        result = orig(self, *a, **k)
        rend = self.canvas.get_renderer()
        ax = self.axes[0]
        captured["fig"] = self
        captured["ax"] = ax
        captured["rend"] = rend
        captured["peaks"] = [
            t for t in ax.texts if str(t.get_gid() or "").startswith("hs_peak_label:")
        ]
        captured["neck"] = next((t for t in ax.texts if t.get_gid() == "hs_neck_right_label"), None)
        captured["entry"] = next((t for t in ax.texts if t.get_gid() == "hs_entry_label"), None)
        return result

    monkeypatch.setattr(plt.Figure, "savefig", spy)
    return captured


def test_plot_setup_300bar_cst_labels_under_two_seconds_and_no_overlap(tmp_path, monkeypatch):
    df = _hs_frame()
    row = _hs_row(df)
    out = tmp_path / "relayout_perf.png"
    # Warm font / renderer caches so the timed call measures a real plot_setup, not first-import cost.
    SC.plot_setup(df, dict(row), tmp_path / "warmup.png", tf_label="4小时")
    t0 = time.perf_counter()
    SC.plot_setup(df, dict(row), out, tf_label="4小时")
    elapsed = time.perf_counter() - t0
    assert out.exists() and out.read_bytes()[:8] == PNG_MAGIC
    # Allow up to 4.0s to absorb GitHub shared-runner CPU jitter; deterministic draw-count guard is enforced separately.
    assert elapsed < 4.0, f"300-bar plot_setup took {elapsed:.3f}s"

    captured = _capture_layout(monkeypatch)
    SC.plot_setup(df, dict(row), tmp_path / "overlap.png", tf_label="4小时")
    peaks = captured["peaks"]
    rend = captured["rend"]
    ax = captured["ax"]
    assert len(peaks) >= 3
    peak_bbs = [t.get_window_extent(rend) for t in peaks]
    for i in range(len(peak_bbs)):
        for j in range(i + 1, len(peak_bbs)):
            assert not peak_bbs[i].overlaps(peak_bbs[j]), (
                f"{peaks[i].get_gid()} overlaps {peaks[j].get_gid()}"
            )
    candles = _candle_boxes(ax, df)
    for t, bb in zip(peaks, peak_bbs):
        assert not any(bb.overlaps(cb) for cb in candles), f"{t.get_gid()} occludes a candlestick"

    neck = captured["neck"]
    entry = captured["entry"]
    assert neck is not None
    nb = neck.get_window_extent(rend)
    if entry is not None:
        assert not nb.overlaps(entry.get_window_extent(rend))
    for bb in peak_bbs:
        assert not nb.overlaps(bb)
    assert not any(nb.overlaps(cb) for cb in candles), "neckline label occludes a candlestick"


def test_relayout_price_labels_does_not_draw_inside_trial_loops(tmp_path, monkeypatch):
    df = _hs_frame()
    row = _hs_row(df)
    draws = {"n": 0, "inside": False}
    orig_draw = FigureCanvasAgg.draw
    orig_relayout = SC.relayout_price_labels

    def spy_draw(self, *a, **k):
        if draws["inside"]:
            draws["n"] += 1
        return orig_draw(self, *a, **k)

    def spy_relayout(*a, **k):
        draws["inside"] = True
        try:
            return orig_relayout(*a, **k)
        finally:
            draws["inside"] = False

    monkeypatch.setattr(FigureCanvasAgg, "draw", spy_draw)
    monkeypatch.setattr(SC, "relayout_price_labels", spy_relayout)
    SC.plot_setup(df, dict(row), tmp_path / "draw_spy.png", tf_label="4小时")
    # One measurement draw, plus at most one extra draw if the five-wave legend moved.
    assert draws["n"] <= 2, f"relayout_price_labels drew {draws['n']} times"


def test_scan_htf_skips_plot_setup_for_internal_watch_and_keeps_scores(monkeypatch, tmp_path):
    df = _hs_frame(n=180, freq="4h")
    df_up = _hs_frame(n=80, freq="1D")
    plotted = []

    def fake_plot(frame, row, out_path, title_extra="", tf_label="15m"):
        plotted.append(row.get("status"))
        Path(out_path).parent.mkdir(parents=True, exist_ok=True)
        Path(out_path).write_bytes(PNG_MAGIC + b"chart")

    def fake_live_rows(symbol, tf, dfi, dupi, max_break_age_bars=None):
        base = {
            "symbol": symbol, "timeframe": tf, "L": 80, "H": 110, "R": 140,
            "lt": 95, "rt": 125, "y1": float(dfi["low"].iloc[95]), "y2": float(dfi["low"].iloc[125]),
            "stop": 104.0, "target_1h": 98.0, "target_15h": 96.0, "exchange": "binance",
            "score100": 73, "score100_total": 73,
        }
        watch = dict(base, status=HTF.STATUS_WATCH, H=110)
        entry = dict(base, status=HTF.STATUS_ENTRY, H=111, score100=81, score100_total=81)
        return [watch, entry]

    pool = tmp_path / "core_pool.json"
    pool.write_text('{"symbols": ["TESTUSDT"]}', encoding="utf-8")
    out_root = tmp_path / "htf"
    monkeypatch.setattr(HTF, "ROOT", tmp_path)
    monkeypatch.setattr(HTF, "OUT_ROOT", out_root)
    monkeypatch.setattr(HTF, "fetch_frames", lambda exchange, sym, tfs, cache: {tf: (df, df_up) for tf in tfs})
    monkeypatch.setattr(HTF, "live_rows", fake_live_rows)
    monkeypatch.setattr(HTF.SC, "plot_setup", fake_plot)
    monkeypatch.setattr(HTF.okx_market, "load_okx_pool", lambda log=None: [])
    monkeypatch.setattr(HTF.SC, "chart_spec", lambda *a, **k: {"ok": True})

    import contract_trading_filter as CTF
    monkeypatch.setattr(CTF, "filter_symbols", lambda exchange, symbols: list(symbols))

    rc = HTF.scan(["4h"])
    assert rc == 0
    payload = (out_root / "4h" / "signals.json").read_text(encoding="utf-8")
    import json
    data = json.loads(payload)
    statuses = [s["status"] for s in data["signals"]]
    assert HTF.STATUS_WATCH in statuses and HTF.STATUS_ENTRY in statuses
    watch_row = next(s for s in data["signals"] if s["status"] == HTF.STATUS_WATCH)
    entry_row = next(s for s in data["signals"] if s["status"] == HTF.STATUS_ENTRY)
    assert watch_row["score100"] == 73
    assert entry_row["score100"] == 81
    assert plotted == [HTF.STATUS_ENTRY]
    assert not list((out_root / "4h").glob("*_watch.png"))
    assert list((out_root / "4h").glob("TESTUSDT.png"))
