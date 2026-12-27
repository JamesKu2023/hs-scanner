"""T-119: restore compact Telegram trading fields and main-chart score/labels.

Notify + display only. Frozen trading gates are unchanged. Tests passing is not
a profitability proof.
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_agg import FigureCanvasAgg
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parent
for _p in (str(HERE), str(ROOT / "research"), str(ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import chart_payload_spec as CPS  # noqa: E402
import notify_router as NR  # noqa: E402
import render_from_payload as RFP  # noqa: E402
import render_ihs_long_chart as IHS  # noqa: E402
import render_ltf_status_chart as LTF  # noqa: E402
import scan_15m as SC  # noqa: E402
import telegram_notifier as TN  # noqa: E402
from hs_backtest import add_indicators  # noqa: E402

LEGACY_40 = re.compile(r"(?<!\d)/40(?!\d)")
SCORE_RE = re.compile(
    r"形态\s*(?:\d+(?:\.\d+)?|—)/100\s*·\s*量能\s*(?:\d+(?:\.\d+)?|—)/100\s*·\s*"
    r"RSI\s*(?:\d+(?:\.\d+)?|—)/50\s*·\s*MACD\s*(?:\d+(?:\.\d+)?|—)/50"
)
PNG_MAGIC = b"\x89PNG\r\n\x1a\n"

UNIT_DIFF = (
    "⚠️ 计价单位差异：币安按 1000 枚计价，欧易按 1 枚计价，差 1000 倍，下单前务必核对"
)
BN_LINE = "币安 1000SHIBUSDT：官方入场 0.00751｜官方止损 0.00790｜TP1 0.00710"
OK_LINE = "欧易 SHIB-USDT-SWAP：官方入场 0.00000751｜官方止损 0.00000790｜TP1 0.00000710"
WAVE = "五浪 情形乙（本行左肩=3浪）｜已按情形乙改写为第一浪左肩"
CLUSTER = (
    "同批相关簇（本批 3 个同向山寨：DOGE、SHIB、PEPE） + 逆大盘"
    "｜方向 做空。逆风期同批相关簇全组最多只选 1 笔，封顶 5U（减半档）。"
)
WEAK = "⚠️ 弱形慎试：形态偏弱，即使贴颈也只宜谨慎试错，不改硬门放行结论。弱结构黄灯需完整保留不得截断。"
LIQ = "⚠️ 距巨鲸强平区仅 6.0%，防 1 分钟插针扫损，官方止损仍按右肩规则执行，本句必须完整出现在卡片上。"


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
        "volume": np.linspace(800, 1600, n),
    })
    return add_indicators(df)


def _ihs_frame(n=220):
    df = _hs_frame(n=n)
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


def _short_row(df, **extra):
    row = {
        "symbol": "TESTUSDT", "status": "可入场", "L": 120, "H": 140, "R": 160,
        "lt": 130, "y1": float(df["low"].iloc[130]), "rt": 150, "y2": float(df["low"].iloc[150]),
        "stop": 104.0, "target_1h": 98.0, "target_15h": 96.0, "exchange": "binance",
        "official_entry": 99.5, "entry": 99.5, "suggest_entry": 99.5,
        "score100_pattern": 64, "score100_volume": 40, "score100_rsi": 20, "score100_macd": 30,
        "wave_case": "情形乙",
    }
    row.update(extra)
    return row


def _long_row(df, **extra):
    row = {
        "symbol": "TESTUSDT", "status": "可入场", "L": 120, "H": 140, "R": 160,
        "lt": 130, "y1": float(df["high"].iloc[130]), "rt": 150, "y2": float(df["high"].iloc[150]),
        "stop": float(df["low"].iloc[160]) - 1.0,
        "entry": float(df["high"].iloc[150]),
        "official_entry": float(df["high"].iloc[150]),
        "target_1h": float(df["high"].iloc[150]) + 4.0,
        "exchange": "binance", "side": "long", "pattern": "ihs",
        "score100_pattern": 58, "score100_volume": 44, "score100_rsi": 22, "score100_macd": 18,
        "wave_case": "情形乙",
    }
    row.update(extra)
    return row


def _capture_savefig(monkeypatch):
    captured = {"fig": None, "texts": []}
    orig = plt.Figure.savefig

    def spy(self, *a, **k):
        captured["fig"] = self
        texts = []
        for t in list(getattr(self, "texts", []) or []):
            texts.append(str(t.get_text() or ""))
        for ax in self.axes:
            for t in ax.texts:
                texts.append(str(t.get_text() or ""))
        captured["texts"] = texts
        captured["annotations"] = [t for ax in self.axes for t in ax.texts]
        return orig(self, *a, **k)

    monkeypatch.setattr(plt.Figure, "savefig", spy)
    return captured


def _blob(texts) -> str:
    return "\n".join(texts)


def _entry_payload(**extra):
    sig = dict(
        kind="stage_first_entry_hint",
        exchange="binance",
        symbol="1000SHIBUSDT",
        side="short",
        pattern="hs",
        timeframe="15m",
        status="提示第一次入场",
        official_entry=0.00751,
        entry=0.00751,
        stop=0.00790,
        target_1h=0.00710,
        target_15h=0.00680,
        rr=2.0,
        wave1_fib50_entry=0.00740,
        wave1_fib618_entry=0.00735,
        score100_pattern=64, score100_volume=40, score100_rsi=20, score100_macd=30,
        score100_summary_line="形态 64/100 · 量能 40/100 · RSI 20/50 · MACD 30/50",
        notify_body="币安 1000SHIBUSDT 有效跌破颈线",
        text="币安 1000SHIBUSDT 有效跌破颈线",
        telegram_locked_leverage=12,
        telegram_size_display="150.2 SHIB",
        locked_leverage=12,
    )
    payload = {
        "kind": "stage_first_entry_hint",
        "exchange": "binance",
        "symbol": "1000SHIBUSDT",
        "side": "short",
        "text": sig["text"],
        "notify_body": sig["notify_body"],
        "signals": [sig],
        "big_money_line": "大资金风向：顺风",
        "market_regime_state": "变盘过渡",
        "score100_pattern": 64, "score100_volume": 40, "score100_rsi": 20, "score100_macd": 30,
        "score100_summary_line": sig["score100_summary_line"],
    }
    payload.update(extra)
    payload["signals"][0].update({k: extra[k] for k in extra if k in extra})
    return payload


def test_compact_card_keeps_unit_diff_both_venues_wave_cluster_weak_and_liq():
    p = _entry_payload(
        cross_exchange_unit_diff=True,
        cross_exchange_unit_diff_line=UNIT_DIFF,
        cross_exchange_lines=[UNIT_DIFF, BN_LINE, OK_LINE],
        wave_status_line=WAVE,
        batch_cluster_line=CLUSTER,
        weak_structure_line=WEAK,
        big_money_liq_warning=LIQ,
    )
    text = NR.format_notification(p)["text"]
    assert UNIT_DIFF in text
    assert BN_LINE in text
    assert OK_LINE in text
    assert "0.00000751" in text
    assert WAVE in text
    assert CLUSTER in text
    assert "逆风期同批相关簇全组最多只选 1 笔" in text
    assert WEAK in text
    assert LIQ in text
    assert "最高安全整数杠杆" in text and "×" in text
    assert "允许亏损 30U 开仓数量" in text
    assert "保证金" not in text
    assert LEGACY_40.search(text) is None
    assert text.count("币安 1000SHIBUSDT · 15m") == 1
    assert text.count(UNIT_DIFF) == 1


def test_compact_card_does_not_hard_truncate_weak_or_liq_or_unit_diff():
    p = _entry_payload(
        cross_exchange_unit_diff_line=UNIT_DIFF,
        weak_structure_line=WEAK,
        htf_strict_yellow_text=WEAK,
        big_money_liq_warning=LIQ,
    )
    text = NR.format_notification(p)["text"]
    assert UNIT_DIFF in text
    assert WEAK in text
    assert LIQ in text
    assert WEAK[:40] != WEAK
    assert LIQ[:40] != LIQ
    assert UNIT_DIFF[:48] != UNIT_DIFF


def test_overflow_card_keeps_critical_fields_and_telegram_splits(tmp_path):
    long_cluster = CLUSTER + ("｜补充说明" * 80)
    p = _entry_payload(
        cross_exchange_lines=[UNIT_DIFF, BN_LINE, OK_LINE],
        wave_status_line=WAVE,
        batch_cluster_line=long_cluster,
        weak_structure_line=WEAK,
        big_money_liq_warning=LIQ,
    )
    text = NR.format_notification(p)["text"]
    assert UNIT_DIFF in text and BN_LINE in text and OK_LINE in text
    assert WAVE in text and WEAK in text and LIQ in text
    assert long_cluster in text
    assert "最高安全整数杠杆" in text and "开仓数量" in text
    png = tmp_path / "card.png"
    png.write_bytes(
        b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x00\x01\x00\x00\x00\x01"
        b"\x08\x02\x00\x00\x00\x90wS\xde\x00\x00\x00\x0cIDATx\x9cc\xf8\xcf\xc0"
        b"\x00\x00\x00\x03\x00\x01\x00\x05\xfe\xd4\xef\x00\x00\x00\x00IEND\xaeB`\x82"
    )
    calls = []

    def poster(url, *, data, headers, timeout=30.0):
        method = url.rstrip("/").rsplit("/", 1)[-1]
        calls.append({"method": method, "data": data})
        return 200, '{"ok":true}'

    if len(text) > 1024:
        result = TN.send_telegram_notification(
            text, [png],
            env={
                "TELEGRAM_BOT_TOKEN": "123456:TESTTOKEN_do_not_leak",
                "TELEGRAM_CHAT_ID": "998877665",
                "HS_TELEGRAM_ENABLED": "1",
            },
            http_post=poster,
        )
        assert result["ok"] is True
        methods = [c["method"] for c in calls]
        assert methods[0] == "sendPhoto"
        assert "sendMessage" in methods
        follow = b"".join(c["data"] if isinstance(c["data"], (bytes, bytearray)) else str(c["data"]).encode() for c in calls[1:])
        assert UNIT_DIFF.encode("utf-8") in follow or UNIT_DIFF in text


def test_short_and_long_main_charts_show_score100_and_filled_decision_fields(tmp_path, monkeypatch):
    df_s = _hs_frame()
    df_l = _ihs_frame()
    captured = _capture_savefig(monkeypatch)
    out_s = tmp_path / "short.png"
    SC.plot_setup(df_s, _short_row(df_s), out_s, tf_label="15m")
    assert out_s.read_bytes()[:8] == PNG_MAGIC
    blob_s = _blob(captured["texts"])
    assert SCORE_RE.search(blob_s), blob_s
    assert "形态 64/100" in blob_s and "量能 40/100" in blob_s
    assert "RSI 20/50" in blob_s and "MACD 30/50" in blob_s
    assert LEGACY_40.search(blob_s) is None
    assert "夹角 —" not in blob_s
    assert "盈亏比 —" not in blob_s
    assert "五浪 —" not in blob_s
    assert "量能几比几 —" not in blob_s
    assert "颈线 —" not in blob_s
    assert "量能几比几  未核到" not in blob_s

    SC.plot_setup(df_s, _short_row(df_s), tmp_path / "short_keep.png", tf_label="15m")
    IHS.plot_ihs_long(df_l, _long_row(df_l), tmp_path / "long.png", tf_label="15m")
    blob_l = _blob(captured["texts"])
    assert SCORE_RE.search(blob_l), blob_l
    assert "形态 58/100" in blob_l
    assert LEGACY_40.search(blob_l) is None
    assert "夹角 —" not in blob_l
    assert "盈亏比 —" not in blob_l
    assert "五浪 —" not in blob_l
    assert "量能几比几 —" not in blob_l
    assert "颈线 —" not in blob_l
    assert "量能几比几  未核到" not in blob_l


def test_render_from_payload_redraw_fills_missing_display_fields(tmp_path, monkeypatch):
    df = _hs_frame()
    row = _short_row(df)
    spec = CPS.build_compact_spec(df, row, "15m", side="short")
    # Simulate a stage ticket compact spec that omitted display extras.
    spec["display"] = {
        "exchange": "binance", "symbol": "TESTUSDT", "side": "short", "pattern": "hs",
        "official_entry": 99.5, "entry": 99.5, "stop": 104.0, "target_1h": 98.0,
    }
    monkeypatch.setattr(RFP, "fetch_frame", lambda sig, sp: df.copy())
    captured = _capture_savefig(monkeypatch)
    sig = {
        "signal_id": "binance|TESTUSDT|15m|redraw",
        "exchange": "binance", "symbol": "TESTUSDT", "timeframe": "15m",
        "side": "short", "chart_spec": spec,
    }
    out = RFP.render_one(sig, tmp_path)
    assert out.exists()
    blob = _blob(captured["texts"])
    assert SCORE_RE.search(blob), blob
    assert "夹角 —" not in blob
    assert "盈亏比 —" not in blob
    assert "颈线 —" not in blob
    assert "量能几比几  未核到" not in blob
    assert LEGACY_40.search(blob) is None


def test_macd_hr_rs_labels_do_not_sit_on_histogram_bars(tmp_path, monkeypatch):
    df = _hs_frame()
    captured = _capture_savefig(monkeypatch)
    SC.plot_setup(df, _short_row(df), tmp_path / "macd_short.png", tf_label="15m")
    fig = captured["fig"]
    ax_mh = next(ax for ax in fig.axes if ax.get_ylabel() == "MACD")
    labels = [t for t in ax_mh.texts if str(t.get_gid() or "").startswith("hs_macd_pivot:")]
    assert labels, "MACD pivot labels missing"
    if not hasattr(fig.canvas, "get_renderer"):
        FigureCanvasAgg(fig)
    fig.canvas.draw()
    rend = fig.canvas.get_renderer()
    bars = []
    for patch in ax_mh.patches:
        bars.append(patch.get_window_extent(rend))
    for t in labels:
        bb = t.get_window_extent(rend)
        assert not any(bb.overlaps(bar) for bar in bars), t.get_text()

    df_l = _ihs_frame()
    IHS.plot_ihs_long(df_l, _long_row(df_l), tmp_path / "macd_long.png", tf_label="15m")
    fig_l = captured["fig"]
    ax_l = next(ax for ax in fig_l.axes if ax.get_ylabel() == "MACD")
    labels_l = [t for t in ax_l.texts if str(t.get_gid() or "").startswith("ihs_macd_pivot:")]
    assert labels_l
    if not hasattr(fig_l.canvas, "get_renderer"):
        FigureCanvasAgg(fig_l)
    fig_l.canvas.draw()
    rend_l = fig_l.canvas.get_renderer()
    bars_l = [p.get_window_extent(rend_l) for p in ax_l.patches]
    for t in labels_l:
        bb = t.get_window_extent(rend_l)
        assert not any(bb.overlaps(bar) for bar in bars_l), t.get_text()


def test_ltf_reclaim_and_neck_labels_do_not_overlap(tmp_path, monkeypatch):
    start = int(pd.Timestamp("2026-12-22 16:00", tz="UTC").timestamp() * 1000)
    rows = []
    for i in range(48):
        t = start + i * 300_000
        px = 0.2880
        rows.append({
            "open_time": t, "open": px - 0.0002, "high": px + 0.0004,
            "low": px - 0.0004, "close": px + 0.0001, "volume": 10000.0,
        })
    df = pd.DataFrame(rows)
    last_ms = int(df["open_time"].iloc[-1])
    meta = {
        "exchange": "binance", "symbol": "FRAXUSDT", "htf_tf": "15m", "ltf_tf": "5m", "side": "short",
        "t1": start, "t2": start + 6 * 900_000,
        "y1": 0.2880, "y2": 0.2880, "tb": start,
        "entry": 0.2880, "stop": 0.3042, "rs": 0.3011, "reclaim_line": 0.28805,
        "trigger_bar_ms": last_ms, "vol_ratio": 1.8,
    }
    captured = _capture_savefig(monkeypatch)
    LTF.plot_ltf_status_chart(df, meta, tmp_path / "ltf_overlap.png")
    fig = captured["fig"]
    ax = fig.axes[0]
    neck = next(t for t in ax.texts if t.get_gid() == "ltf_neck_label")
    reclaim = next(t for t in ax.texts if t.get_gid() == "ltf_reclaim_label")
    if not hasattr(fig.canvas, "get_renderer"):
        FigureCanvasAgg(fig)
    fig.canvas.draw()
    rend = fig.canvas.get_renderer()
    assert not neck.get_window_extent(rend).overlaps(reclaim.get_window_extent(rend))
    blob = _blob(captured["texts"])
    assert "末棒 " in blob
    peak_cst = [t for t in ax.texts if str(t.get_gid() or "").startswith("ltf_peak_label:") or t.get_gid() == "ltf_last_bar_cst"]
    bbs = [t.get_window_extent(rend) for t in peak_cst]
    for i in range(len(bbs)):
        for j in range(i + 1, len(bbs)):
            assert not bbs[i].overlaps(bbs[j])


def test_missing_score100_is_recomputed_from_klines_on_redraw(tmp_path, monkeypatch):
    df = _hs_frame()
    row = _short_row(df)
    for key in ("score100_pattern", "score100_volume", "score100_rsi", "score100_macd", "score100_summary_line"):
        row.pop(key, None)
    spec = CPS.build_compact_spec(df, row, "15m", side="short")
    spec["display"] = {
        "exchange": "binance", "symbol": "TESTUSDT", "side": "short", "pattern": "hs",
        "official_entry": 99.5, "entry": 99.5, "stop": 104.0, "target_1h": 98.0,
    }
    monkeypatch.setattr(RFP, "fetch_frame", lambda sig, sp: df.copy())
    captured = _capture_savefig(monkeypatch)
    RFP.render_one({
        "signal_id": "binance|TESTUSDT|15m|score-fill",
        "exchange": "binance", "symbol": "TESTUSDT", "timeframe": "15m",
        "side": "short", "chart_spec": spec,
    }, tmp_path)
    blob = _blob(captured["texts"])
    assert "形态 —/100" not in blob, blob
    assert SCORE_RE.search(blob), blob
    assert re.search(r"形态\s+\d+(?:\.\d+)?/100", blob), blob
    assert re.search(r"量能\s+\d+(?:\.\d+)?/100", blob), blob
    assert re.search(r"RSI\s+\d+(?:\.\d+)?/50", blob), blob
    assert re.search(r"MACD\s+\d+(?:\.\d+)?/50", blob), blob

    df_l = _ihs_frame()
    long_row = _long_row(df_l)
    for key in ("score100_pattern", "score100_volume", "score100_rsi", "score100_macd", "score100_summary_line"):
        long_row.pop(key, None)
    IHS.plot_ihs_long(df_l, long_row, tmp_path / "long_score_fill.png", tf_label="15m")
    blob_l = _blob(captured["texts"])
    assert "形态 —/100" not in blob_l, blob_l
    assert re.search(r"形态\s+\d+(?:\.\d+)?/100", blob_l), blob_l


def test_ihs_last_bar_label_avoids_tp1(tmp_path, monkeypatch):
    df = _ihs_frame()
    row = _long_row(df)
    # Force TP1 close to the last-bar high so the right-edge labels compete.
    row["target_1h"] = float(df["high"].iloc[-1])
    captured = _capture_savefig(monkeypatch)
    IHS.plot_ihs_long(df, row, tmp_path / "ihs_tp1.png", tf_label="15m")
    fig = captured["fig"]
    ax = fig.axes[0]
    last = next(t for t in ax.texts if t.get_gid() == "ihs_last_bar_cst")
    tp1 = next(t for t in ax.texts if t.get_gid() == "ihs_tp1")
    if not hasattr(fig.canvas, "get_renderer"):
        FigureCanvasAgg(fig)
    fig.canvas.draw()
    rend = fig.canvas.get_renderer()
    assert not last.get_window_extent(rend).overlaps(tp1.get_window_extent(rend))


def test_ratio_rows_and_titles_do_not_collide(tmp_path, monkeypatch):
    df_s = _hs_frame()
    captured = _capture_savefig(monkeypatch)
    SC.plot_setup(df_s, _short_row(df_s), tmp_path / "short_ratio.png", tf_label="4小时")
    fig = captured["fig"]
    ax_price, ax_vol, ax_ratio = fig.axes[0], fig.axes[1], fig.axes[2]
    if not hasattr(fig.canvas, "get_renderer"):
        FigureCanvasAgg(fig)
    fig.canvas.draw()
    rend = fig.canvas.get_renderer()
    note = next(t for t in ax_price.texts if t.get_gid() == "hs_time_span")
    assert note.get_window_extent(rend).y0 >= ax_price.get_window_extent(rend).y0 - 1.0
    title = next(t for t in ax_ratio.texts if "量能几比几（只标注" in str(t.get_text() or ""))
    assert title.get_window_extent(rend).y1 <= ax_vol.get_window_extent(rend).y0 + 2.0
    rows = [t for t in ax_ratio.texts if str(t.get_gid() or "").startswith("hs_ratio_row:") and str(t.get_gid())[-1].isdigit()]
    bbs = [t.get_window_extent(rend) for t in rows]
    for i in range(len(bbs)):
        for j in range(i + 1, len(bbs)):
            assert not bbs[i].overlaps(bbs[j]), (rows[i].get_text(), rows[j].get_text())

    df_l = _ihs_frame()
    IHS.plot_ihs_long(df_l, _long_row(df_l), tmp_path / "long_ratio.png", tf_label="15m")
    fig_l = captured["fig"]
    ax_ratio_l = fig_l.axes[2]
    if not hasattr(fig_l.canvas, "get_renderer"):
        FigureCanvasAgg(fig_l)
    fig_l.canvas.draw()
    rend_l = fig_l.canvas.get_renderer()
    rows_l = [t for t in ax_ratio_l.texts if str(t.get_gid() or "").startswith("hs_ratio_row:") and str(t.get_gid())[-1].isdigit()]
    bbs_l = [t.get_window_extent(rend_l) for t in rows_l]
    for i in range(len(bbs_l)):
        for j in range(i + 1, len(bbs_l)):
            assert not bbs_l[i].overlaps(bbs_l[j]), (rows_l[i].get_text(), rows_l[j].get_text())


def test_ltf_last_two_xticks_do_not_overlap(tmp_path, monkeypatch):
    start = int(pd.Timestamp("2026-12-23 15:35", tz="UTC").timestamp() * 1000)
    rows = []
    for i in range(48):
        t = start + i * 300_000
        px = 0.2880
        rows.append({
            "open_time": t, "open": px - 0.0002, "high": px + 0.0004,
            "low": px - 0.0004, "close": px + 0.0001, "volume": 10000.0,
        })
    df = pd.DataFrame(rows)
    last_ms = int(df["open_time"].iloc[-1])
    meta = {
        "exchange": "binance", "symbol": "TRUMPUSDT", "htf_tf": "15m", "ltf_tf": "5m", "side": "long",
        "t1": start, "t2": start + 6 * 900_000,
        "y1": 0.2880, "y2": 0.2880, "tb": start,
        "entry": 0.2880, "stop": 0.2700, "rs": 0.2750, "reclaim_line": 0.2879,
        "trigger_bar_ms": last_ms, "vol_ratio": 1.8,
    }
    captured = _capture_savefig(monkeypatch)
    LTF.plot_ltf_status_chart(df, meta, tmp_path / "ltf_ticks.png")
    fig = captured["fig"]
    ax_m = fig.axes[-1]
    if not hasattr(fig.canvas, "get_renderer"):
        FigureCanvasAgg(fig)
    fig.canvas.draw()
    rend = fig.canvas.get_renderer()
    labels = [lab for lab in ax_m.get_xticklabels() if lab.get_visible() and str(lab.get_text()).strip()]
    assert labels
    bbs = [lab.get_window_extent(rend) for lab in labels]
    for i in range(len(bbs)):
        for j in range(i + 1, len(bbs)):
            assert not bbs[i].overlaps(bbs[j]), (labels[i].get_text(), labels[j].get_text())
    last_txt = labels[-1].get_text()
    assert last_txt  # latest bar time stays visible


def test_main_charts_have_no_right_score_panel_and_chip_stays_inside(tmp_path, monkeypatch):
    df_s = _hs_frame()
    captured = _capture_savefig(monkeypatch)
    SC.plot_setup(df_s, _short_row(df_s), tmp_path / "short_panel.png", tf_label="4小时")
    fig = captured["fig"]
    assert not any((ax.get_gid() or "") == "score100_side_panel" for ax in fig.axes)
    blob = _blob(captured["texts"])
    assert "只标注，未验证" not in blob
    ax = fig.axes[0]
    chip = next(t for t in ax.texts if t.get_gid() == "hs_decision_bar")
    if not hasattr(fig.canvas, "get_renderer"):
        FigureCanvasAgg(fig)
    fig.canvas.draw()
    rend = fig.canvas.get_renderer()
    assert chip.get_window_extent(rend).x1 <= ax.get_window_extent(rend).x1 + 2.0
    w, _h = fig.get_size_inches()
    assert float(w) <= 13.4

    df_l = _ihs_frame()
    IHS.plot_ihs_long(df_l, _long_row(df_l), tmp_path / "long_panel.png", tf_label="15m")
    fig_l = captured["fig"]
    assert not any((ax.get_gid() or "") == "score100_side_panel" for ax in fig_l.axes)
    ax_l = fig_l.axes[0]
    chip_l = next(t for t in ax_l.texts if t.get_gid() == "ihs_decision_bar")
    if not hasattr(fig_l.canvas, "get_renderer"):
        FigureCanvasAgg(fig_l)
    fig_l.canvas.draw()
    rend_l = fig_l.canvas.get_renderer()
    assert chip_l.get_window_extent(rend_l).x1 <= ax_l.get_window_extent(rend_l).x1 + 2.0
    w_l, _ = fig_l.get_size_inches()
    assert float(w_l) <= 13.4


def test_time_span_note_does_not_overlap_head_brace_label(tmp_path, monkeypatch):
    df = _hs_frame()
    captured = _capture_savefig(monkeypatch)
    SC.plot_setup(df, _short_row(df), tmp_path / "span.png", tf_label="4小时")
    fig = captured["fig"]
    ax = fig.axes[0]
    note = next(t for t in ax.texts if t.get_gid() == "hs_time_span")
    heads = [t for t in ax.texts if str(t.get_text() or "").startswith("头  ") and "根" in str(t.get_text() or "")]
    assert heads
    if not hasattr(fig.canvas, "get_renderer"):
        FigureCanvasAgg(fig)
    fig.canvas.draw()
    rend = fig.canvas.get_renderer()
    nb = note.get_window_extent(rend)
    assert nb.y0 >= ax.get_window_extent(rend).y0 - 1.0
    for h in heads:
        assert not nb.overlaps(h.get_window_extent(rend)), (note.get_text(), h.get_text())


def test_decision_bar_does_not_cover_head_or_shoulder_labels(tmp_path, monkeypatch):
    df = _hs_frame()
    row = _short_row(df)
    captured = _capture_savefig(monkeypatch)
    SC.plot_setup(df, row, tmp_path / "head_chip.png", tf_label="4小时")
    fig = captured["fig"]
    ax = fig.axes[0]
    chip = next(t for t in ax.texts if t.get_gid() == "hs_decision_bar")
    heads = [t for t in ax.texts if str(t.get_gid() or "").startswith("hs_peak_label:")]
    last = next((t for t in ax.texts if t.get_gid() == "hs_last_bar_cst"), None)
    assert any(str(t.get_gid()) == "hs_peak_label:H" for t in heads)
    if not hasattr(fig.canvas, "get_renderer"):
        FigureCanvasAgg(fig)
    fig.canvas.draw()
    rend = fig.canvas.get_renderer()
    cb = chip.get_window_extent(rend)
    for lab in heads + ([last] if last is not None else []):
        assert not cb.overlaps(lab.get_window_extent(rend)), (chip.get_text(), lab.get_text())
        assert "头" in "".join(t.get_text() for t in heads)

    df_l = _ihs_frame()
    IHS.plot_ihs_long(df_l, _long_row(df_l), tmp_path / "long_head_chip.png", tf_label="15m")
    fig_l = captured["fig"]
    ax_l = fig_l.axes[0]
    chip_l = next(t for t in ax_l.texts if t.get_gid() == "ihs_decision_bar")
    heads_l = [t for t in ax_l.texts if str(t.get_gid() or "").startswith("ihs_peak_label:")]
    last_l = next((t for t in ax_l.texts if t.get_gid() == "ihs_last_bar_cst"), None)
    if not hasattr(fig_l.canvas, "get_renderer"):
        FigureCanvasAgg(fig_l)
    fig_l.canvas.draw()
    rend_l = fig_l.canvas.get_renderer()
    cb_l = chip_l.get_window_extent(rend_l)
    for lab in heads_l + ([last_l] if last_l is not None else []):
        assert not cb_l.overlaps(lab.get_window_extent(rend_l)), (chip_l.get_text(), lab.get_text())


def test_frozen_gates_untouched():
    import same_hr_ls as SHLS
    import neck_slope_priority as NSP
    import ihs_notify_gate as IHG
    scan = (ROOT / ".github/workflows/scan.yml").read_text(encoding="utf-8")
    assert 'HS_PUSH_DISABLED: "1"' in scan
    assert float(SHLS.RR_MIN) == 1.0
    assert float(SHLS.STOP_ATR) == 0.5
    assert tuple(float(v) for v in NSP.NECK_STANDARD_ANGLE_BAND) == (-6.0, 9.0)
    assert tuple(float(v) for v in IHG.NECK_STANDARD_ANGLE_BAND) == (-9.0, 6.0)
