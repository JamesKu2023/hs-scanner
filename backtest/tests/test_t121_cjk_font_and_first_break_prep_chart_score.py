"""T-121: CJK chart fonts, first_break_prep scores/charts, and post-RS break guards.

Display + notify only. Frozen trading gates are unchanged. Tests passing is not
a profitability proof.
"""
from __future__ import annotations

import json
import re
import sys
import warnings
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import matplotlib

matplotlib.use("Agg")
import numpy as np
import pandas as pd
import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parent
for _p in (str(HERE), str(ROOT / "research"), str(ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import cjk_font as CJK  # noqa: E402
import first_break_prep as FBP  # noqa: E402
import notify_router as NR  # noqa: E402
import prebreak_watch_pool as PWP  # noqa: E402
import render_ihs_long_chart as IHS  # noqa: E402
import render_ltf_status_chart as LTF  # noqa: E402
import scan_15m as SC  # noqa: E402
import scan_runner as SR  # noqa: E402
import stage_tracking_followup as STF  # noqa: E402
import telegram_notifier as TN  # noqa: E402
from hs_backtest import add_indicators  # noqa: E402

CST = ZoneInfo("Asia/Shanghai")
PNG_MAGIC = b"\x89PNG\r\n\x1a\n"
CI_CHART_DIR = HERE / "ci_rendered_charts"
SCORE_DASH_RE = re.compile(r"形态\s*—/100|量能\s*—/100|RSI\s*—/50|MACD\s*—/50")
SCORE_NUM_RE = re.compile(
    r"形态\s*\d+(?:\.\d+)?/100\s*·\s*量能\s*\d+(?:\.\d+)?/100\s*·\s*"
    r"RSI\s*\d+(?:\.\d+)?/50\s*·\s*MACD\s*\d+(?:\.\d+)?/50"
)
TOKEN = "123456:TESTTOKEN_do_not_leak"
CHAT = "998877665"


def _ms(y, mo, d, h, m=0) -> int:
    return int(datetime(y, mo, d, h, m, tzinfo=CST).timestamp() * 1000)


def _glyph_warnings(caught) -> list[str]:
    out = []
    for w in caught:
        msg = str(getattr(w, "message", w))
        if "missing from font" in msg or "Glyph" in msg:
            out.append(msg)
    return out


def _assert_png(path: Path) -> None:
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


def _ihs_frame(n=220, freq="4h", start="2026-11-20 00:00"):
    df = _hs_frame(n=n, freq=freq, start=start)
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


def _hs_row(df, **extra):
    row = {
        "symbol": "GRAM-USDT-SWAP", "status": "可入场", "L": 120, "H": 140, "R": 160,
        "lt": 130, "y1": float(df["low"].iloc[130]), "rt": 150, "y2": float(df["low"].iloc[150]),
        "stop": 104.0, "target_1h": 98.0, "target_15h": 96.0, "exchange": "okx",
        "official_entry": float(df["low"].iloc[150]), "entry": float(df["low"].iloc[150]),
        "neck": float(df["low"].iloc[150]), "break_level": float(df["low"].iloc[150]),
        "rr": 1.5, "side": "short", "pattern": "hs", "timeframe": "15m", "tf": "15m",
        "current": float(df["close"].iloc[-1]), "close": float(df["close"].iloc[-1]),
        "htf_supports_short": True, "suggest_entry": 99.5,
    }
    row.update(extra)
    return row


def _ihs_row(df, **extra):
    row = {
        "symbol": "GRAM-USDT-SWAP", "status": "可入场", "L": 120, "H": 140, "R": 160,
        "lt": 130, "y1": float(df["high"].iloc[130]), "rt": 150, "y2": float(df["high"].iloc[150]),
        "stop": float(df["low"].iloc[160]) - 1.0,
        "target_1h": float(df["high"].iloc[140]) + 4.0,
        "entry": float(df["high"].iloc[150]),
        "official_entry": float(df["high"].iloc[150]),
        "neck": float(df["high"].iloc[150]),
        "break_level": float(df["high"].iloc[150]),
        "exchange": "okx", "side": "long", "pattern": "ihs",
        "timeframe": "4h", "tf": "4h", "rr": 1.6,
        "current": float(df["close"].iloc[-1]), "close": float(df["close"].iloc[-1]),
        "htf_supports_long": True,
    }
    row.update(extra)
    return row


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


def _tg_env():
    return {
        "TELEGRAM_BOT_TOKEN": TOKEN,
        "TELEGRAM_CHAT_ID": CHAT,
        "HS_TELEGRAM_ENABLED": "1",
        "HS_GROK_WEBHOOK_MODE": "binance_actionable_only",
    }


class _Recorder:
    def __init__(self):
        self.calls = []

    def __call__(self, url, *, data, headers, timeout=30.0):
        method = str(url).rstrip("/").rsplit("/", 1)[-1]
        self.calls.append({"method": method, "data": data, "headers": headers})
        return 200, '{"ok":true}'


def _assert_numeric_scores(text: str) -> None:
    assert text
    assert SCORE_DASH_RE.search(text) is None, text
    assert SCORE_NUM_RE.search(text), text


def _isolate_pool(tmp_path, monkeypatch, pool):
    state_path = tmp_path / "stage_tracking_followup_state.json"
    monkeypatch.setattr(STF, "STATE_PATH", state_path)
    state = {"emitted": {}, "tickets": {}, "delivered_tickets": {}, PWP.POOL_KEY: pool}
    state_path.write_text(json.dumps(state), encoding="utf-8")
    return state


def _bar(t, o, h, l, c, v=1000.0):
    return [int(t), float(o), float(h), float(l), float(c), float(v)]


# ---------------------------------------------------------------------------
# Defect 1: CJK fonts
# ---------------------------------------------------------------------------
def test_verify_cjk_font_ready_and_core_glyphs():
    assert CJK.verify_cjk_font_ready() is True
    assert CJK.active_font_path()
    assert CJK.active_font_name()


def test_main_and_ltf_charts_have_zero_missing_cjk_glyphs():
    CI_CHART_DIR.mkdir(parents=True, exist_ok=True)
    hs_df = _hs_frame(freq="15min")
    ihs_df = _ihs_frame(freq="4h")
    hs_row = _hs_row(hs_df)
    ihs_row = _ihs_row(ihs_df)
    hs_png = CI_CHART_DIR / "main_hs_short.png"
    ihs_png = CI_CHART_DIR / "main_4h_ihs_first_break_prep.png"
    ltf_png = CI_CHART_DIR / "ltf_5m_live.png"

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        SC.plot_setup(hs_df, dict(hs_row), hs_png, tf_label="15m")
        IHS.plot_ihs_long(ihs_df, dict(ihs_row), ihs_png, tf_label="4小时")
        htf_step = 900_000
        l_ms = int(pd.Timestamp("2026-12-22 16:00", tz="UTC").timestamp() * 1000)
        df_ltf = _ltf_df(l_ms, n=48, step=300_000, side="short")
        last_ms = int(df_ltf["open_time"].iloc[-1])
        meta = {
            "exchange": "okx", "symbol": "GRAM-USDT-SWAP", "htf_tf": "15m", "ltf_tf": "5m",
            "side": "short", "t1": l_ms + 2 * htf_step, "t2": l_ms + 6 * htf_step,
            "y1": 0.288, "y2": 0.287, "tb": 0, "entry": 0.2875, "stop": 0.3042,
            "rs": 0.3011, "reclaim_line": 0.289, "trigger_bar_ms": last_ms, "vol_ratio": 1.8,
            "L_ms": l_ms, "H_ms": l_ms + 4 * htf_step, "R_ms": l_ms + 8 * htf_step,
        }
        LTF.plot_ltf_status_chart(df_ltf, meta, ltf_png)
        bad = _glyph_warnings(caught)
    assert not bad, bad
    _assert_png(hs_png)
    _assert_png(ihs_png)
    _assert_png(ltf_png)


# ---------------------------------------------------------------------------
# Defect 2: first_break_prep scores + chart + sendPhoto
# ---------------------------------------------------------------------------
def _fixture_frame(name: str, end: int | None = None):
    df = pd.read_csv(HERE / "tests" / "fixtures" / name)
    if end:
        df = df.iloc[:end]
    df = df.reset_index(drop=True)
    df["dt"] = pd.to_datetime(df["open_time"].astype("int64"), unit="ms", utc=True)
    return add_indicators(df)


def _non_culled_prep_case(kind: str):
    """T-132：原合成 GRAM 夹具会被既有淘汰门判为形态淘汰（左肩回调越过左肩起点），
    淘汰票据按 T-132 不再绘图。这里改用仓库内真实、未淘汰的形态，保留「正常预备预警有图有分」的回归意图。
    """
    if kind == "ihs4h":
        import scan_ihs_long as SIL
        df = _fixture_frame("ake_usdt_swap_1h_20261219.csv")
        sh = pd.to_datetime(df["open_time"].astype("int64"), unit="ms", utc=True).dt.tz_convert("Asia/Shanghai")
        df = df[sh <= pd.Timestamp("2026-12-19 13:00", tz="Asia/Shanghai")].reset_index(drop=True)
        rows = [r for r in SIL.detect(df) if "可入场" in (r.get("status"), r.get("status_before_pr2"))]  # PR-2 F1: AKE rr_est≈4.25 被 RR_tp1<3.0 上限拦下属预期；本测试意图是图表/预备/淘汰口径，取拦截前状态
        assert rows
        row = dict(rows[-1])
        row.update(exchange="okx", symbol="AKE-USDT-SWAP", timeframe="4h", tf="4h", side="long", pattern="ihs")
        return df, row, "4小时"
    import scan_htf as HTF
    df = _fixture_frame("uni_4h_20261112.csv", 209)
    rows = [r for r in HTF.live_rows("X", "4h", df, None, nested=False) if r.get("L") == 176]
    assert rows
    tf = "1h" if kind == "hs1h" else "15m"
    row = dict(rows[0])
    row.update(exchange="okx", symbol="UNIUSDT", timeframe=tf, tf=tf, side="short", pattern="hs")
    return df, row, ("1小时" if tf == "1h" else "15m")


@pytest.mark.parametrize("kind", ["ihs4h", "hs15m", "hs1h"])
def test_first_break_prep_scores_chart_and_sendphoto(kind, tmp_path, monkeypatch):
    df, row, tf_label = _non_culled_prep_case(kind)

    monkeypatch.setattr(FBP, "fetch_prep_klines", lambda _row, tf=None: df)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        enriched = FBP.enrich_prep_row(dict(row), df=df, chart_dir=tmp_path)
        payload = FBP.build_prep_payload(dict(enriched))
        formatted = NR.format_notification(payload)
        bad = _glyph_warnings(caught)
    assert not bad, bad
    _assert_numeric_scores(payload.get("text") or "")
    _assert_numeric_scores(formatted.get("text") or "")
    assert "高周期顺逆风：" in (payload.get("text") or "")
    assert "顺逆风待核" not in (payload.get("text") or "")
    assert "高周期顺逆风：" in (formatted.get("text") or "")
    assert "顺逆风待核" not in (formatted.get("text") or "")
    chart = payload.get("chart_path") or payload.get("chart") or (payload.get("signals") or [{}])[0].get("chart_path")
    assert chart and Path(chart).is_file(), payload
    _assert_png(Path(chart))
    assert formatted.get("images"), formatted
    rec = _Recorder()
    sent = TN.send_telegram_notification(
        formatted["text"], formatted["images"], env=_tg_env(), http_post=rec,
    )
    assert sent["ok"] is True
    assert sent["method"] == "sendPhoto"
    assert rec.calls and rec.calls[0]["method"] == "sendPhoto"
    # Keep a CI copy of the live prep chart for visual audit.
    CI_CHART_DIR.mkdir(parents=True, exist_ok=True)
    dest = CI_CHART_DIR / f"prep_{kind}.png"
    dest.write_bytes(Path(chart).read_bytes())
    _ = tf_label


def test_scan_runner_rejects_unbroken_watch_first_break_prep(monkeypatch):
    posts = []
    logs = []
    monkeypatch.setattr(SR, "post_webhook", lambda payload, styles=None: posts.append(payload) or (200, "bearer", "ok"))
    monkeypatch.setattr(
        "notify_display_policy.load_stage_tracking_state",
        lambda: {"tickets": {}, "delivered_tickets": {}, "emitted": {}},
    )
    row = {
        "exchange": "okx", "symbol": "GRAM-USDT-SWAP", "timeframe": "4h", "tf": "4h",
        "side": "long", "pattern": "ihs", "status": "观望",
        "neck": 1.50, "official_entry": 1.50, "stop": 1.40, "target_1h": 1.70,
        "rr": 1.5, "current": 1.48, "close": 1.48, "high": 1.49, "low": 1.47,
        "H_time": "2026-12-23 12:00",
    }
    assert SR._post_15m_first_break_prep([row], log=logs.append) is True
    assert posts == []
    assert any("unbroken_watch" in str(x) for x in logs)


# ---------------------------------------------------------------------------
# Defect 3: prebreak pool must not fire on un-broken watch structures
# ---------------------------------------------------------------------------
def _watch_item(*, side: str, neck: float, rs_ms: int, symbol="GRAM-USDT-SWAP"):
    long = side == "long"
    return {
        "exchange": "okx",
        "symbol": symbol,
        "tf": "4h",
        "timeframe": "4h",
        "side": side,
        "pattern": "ihs" if long else "hs",
        "status": "观望",
        "H_time": "2026-12-22 00:00",
        "h_ms": rs_ms - 8 * 14_400_000,
        "rs_ms": rs_ms,
        "R_ms": rs_ms,
        "neck": neck,
        "break_level": neck,
        "official_entry": neck,
        "entry": neck,
        "stop": neck - 0.8 if long else neck + 0.8,
        "target_1h": neck + 1.6 if long else neck - 1.6,
        "tp1": neck + 1.6 if long else neck - 1.6,
        "current": neck - 0.05 if long else neck + 0.05,
        "close": neck - 0.05 if long else neck + 0.05,
        "high": neck + 0.02,
        "low": neck - 0.02,
        "rr": 1.75,
        "neck_standard_angle_deg": 1.0,
        "L": 120, "H": 140, "R": 160, "lt": 130, "rt": 150,
        "y1": neck, "y2": neck,
    }


def test_gram_4h_unbroken_ihs_watch_emits_zero_prep_or_early_bird(tmp_path, monkeypatch):
    rs_ms = _ms(2026, 12, 22, 16, 0)
    neck = 1.50
    item = _watch_item(side="long", neck=neck, rs_ms=rs_ms)
    key = PWP.pool_key(item)
    state = _isolate_pool(tmp_path, monkeypatch, {key: item})
    # Historical bars BEFORE RS traded above the neck during the prior downtrend.
    htf = []
    t0 = rs_ms - 20 * 14_400_000
    for i in range(20):
        t = t0 + i * 14_400_000
        htf.append(_bar(t, 1.62, 1.70, 1.58, 1.64, 5000.0))  # close > neck, but pre-RS
    htf.append(_bar(rs_ms, 1.48, 1.52, 1.44, 1.47, 5000.0))
    # After RS the structure is still an un-broken watch: close <= neck.
    for i in range(1, 6):
        t = rs_ms + i * 14_400_000
        htf.append(_bar(t, 1.47, 1.49, 1.43, 1.46, 5000.0))
    ltf = []
    ltf0 = rs_ms - 10 * 3_600_000
    for i in range(10):
        ltf.append(_bar(ltf0 + i * 3_600_000, 1.62, 1.68, 1.58, 1.63, 2200.0))
    for i in range(0, 8):
        ltf.append(_bar(rs_ms + i * 3_600_000, 1.47, 1.49, 1.44, 1.46, 1000.0))
    posts = []
    PWP.evaluate_pool(
        state=state,
        now_ms=rs_ms + 6 * 14_400_000,
        post_fn=lambda p: posts.append(p) or (200, "bearer", "ok"),
        injected={key: {"ltf_bars": ltf, "htf_bars": htf}},
    )
    assert posts == []
    assert not state[PWP.POOL_KEY][key].get("first_break_prep_sent")
    assert not state[PWP.POOL_KEY][key].get("early_bird_sent")


def test_hs_short_unbroken_watch_emits_zero_pushes(tmp_path, monkeypatch):
    rs_ms = _ms(2026, 12, 22, 16, 0)
    neck = 1.50
    item = _watch_item(side="short", neck=neck, rs_ms=rs_ms, symbol="BTC-USDT-SWAP")
    key = PWP.pool_key(item)
    state = _isolate_pool(tmp_path, monkeypatch, {key: item})
    htf = []
    t0 = rs_ms - 20 * 14_400_000
    for i in range(20):
        t = t0 + i * 14_400_000
        htf.append(_bar(t, 1.38, 1.42, 1.30, 1.34, 5000.0))  # close < neck, pre-RS
    htf.append(_bar(rs_ms, 1.52, 1.56, 1.48, 1.53, 5000.0))
    for i in range(1, 6):
        t = rs_ms + i * 14_400_000
        htf.append(_bar(t, 1.53, 1.57, 1.51, 1.54, 5000.0))  # still >= neck
    ltf = []
    ltf0 = rs_ms - 10 * 3_600_000
    for i in range(10):
        ltf.append(_bar(ltf0 + i * 3_600_000, 1.36, 1.40, 1.30, 1.33, 2200.0))
    for i in range(0, 8):
        ltf.append(_bar(rs_ms + i * 3_600_000, 1.53, 1.56, 1.51, 1.54, 1000.0))
    posts = []
    PWP.evaluate_pool(
        state=state,
        now_ms=rs_ms + 6 * 14_400_000,
        post_fn=lambda p: posts.append(p) or (200, "bearer", "ok"),
        injected={key: {"ltf_bars": ltf, "htf_bars": htf}},
    )
    assert posts == []
    assert not state[PWP.POOL_KEY][key].get("first_break_prep_sent")
    assert not state[PWP.POOL_KEY][key].get("early_bird_sent")


def test_missing_rs_ms_fail_closed_no_push(tmp_path, monkeypatch):
    item = _watch_item(side="long", neck=1.50, rs_ms=_ms(2026, 12, 22, 16, 0))
    item.pop("rs_ms", None)
    item.pop("R_ms", None)
    key = PWP.pool_key(item)
    state = _isolate_pool(tmp_path, monkeypatch, {key: item})
    rs_ms = _ms(2026, 12, 22, 16, 0)
    htf = [_bar(rs_ms + 14_400_000, 1.52, 1.60, 1.51, 1.58, 5000.0)]
    ltf = [
        _bar(rs_ms + 3_600_000, 1.51, 1.58, 1.50, 1.56, 2200.0),
        _bar(rs_ms + 7_200_000, 1.56, 1.62, 1.55, 1.60, 2200.0),
    ]
    posts = []
    PWP.evaluate_pool(
        state=state, now_ms=rs_ms + 2 * 14_400_000,
        post_fn=lambda p: posts.append(p) or (200, "bearer", "ok"),
        injected={key: {"ltf_bars": ltf, "htf_bars": htf}},
    )
    assert posts == []


def test_genuine_post_rs_breakout_sends_once_with_scores_chart_sendphoto(tmp_path, monkeypatch):
    df = _ihs_frame(freq="4h")
    rs_i = 160
    rs_ms = int(df["open_time"].iloc[rs_i])
    neck = float(df["high"].iloc[150])
    item = _watch_item(side="long", neck=neck, rs_ms=rs_ms)
    item.update({
        "L": 120, "H": 140, "R": 160, "lt": 130, "rt": 150,
        "y1": float(df["high"].iloc[130]), "y2": float(df["high"].iloc[150]),
        "stop": float(df["low"].iloc[160]) - 1.0,
        "target_1h": neck + 8.0, "tp1": neck + 8.0,
        "htf_supports_long": True,
        "current": neck + 0.05, "close": neck + 0.05,
    })
    # Keep every post-RS bar inside the neck except the latest closed 4H bar.
    df = df.copy()
    last_t = int(df["open_time"].iloc[-1])
    break_close = neck + 0.05
    df.loc[df.index[-1], "close"] = break_close
    df.loc[df.index[-1], "high"] = break_close + 0.04
    df.loc[df.index[-1], "open"] = neck - 0.02
    key = PWP.pool_key(item)
    state = _isolate_pool(tmp_path, monkeypatch, {key: item})
    htf = []
    for i in range(len(df)):
        t = int(df["open_time"].iloc[i])
        if t > rs_ms and t < last_t:
            htf.append(_bar(t, neck - 0.04, neck - 0.01, neck - 0.08, neck - 0.03, 5000.0))
        elif t == last_t:
            htf.append(_bar(t, neck - 0.02, break_close + 0.04, neck - 0.03, break_close, 8000.0))
        else:
            htf.append(_bar(
                t,
                float(df["open"].iloc[i]),
                float(df["high"].iloc[i]),
                float(df["low"].iloc[i]),
                float(df["close"].iloc[i]),
                float(df["volume"].iloc[i]),
            ))
    # LTF stays inside so early-bird does not preempt the HTF first-close prep.
    ltf = [
        _bar(last_t, neck - 0.04, neck - 0.01, neck - 0.06, neck - 0.02, 1000.0),
        _bar(last_t + 3_600_000, neck - 0.03, neck - 0.01, neck - 0.05, neck - 0.02, 1000.0),
    ]
    posts = []
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        PWP.evaluate_pool(
            state=state,
            now_ms=last_t + 60_000,
            post_fn=lambda p: posts.append(p) or (200, "bearer", "ok"),
            injected={key: {"ltf_bars": ltf, "htf_bars": htf, "htf_df": df}},
        )
        bad = _glyph_warnings(caught)
    assert not bad, bad
    assert len(posts) == 1
    payload = posts[0]
    assert payload.get("kind") == "first_break_prep"
    _assert_numeric_scores(payload.get("text") or "")
    assert "高周期顺逆风：" in (payload.get("text") or "")
    chart = payload.get("chart_path") or payload.get("chart")
    assert chart and Path(chart).is_file()
    _assert_png(Path(chart))
    formatted = NR.format_notification(payload)
    _assert_numeric_scores(formatted.get("text") or "")
    rec = _Recorder()
    sent = TN.send_telegram_notification(
        formatted["text"], formatted["images"], env=_tg_env(), http_post=rec,
    )
    assert sent["ok"] is True
    assert sent["method"] == "sendPhoto"
    assert rec.calls and rec.calls[0]["method"] == "sendPhoto"
    # Second evaluate must not resend.
    posts.clear()
    PWP.evaluate_pool(
        state=state,
        now_ms=last_t + 120_000,
        post_fn=lambda p: posts.append(p) or (200, "bearer", "ok"),
        injected={key: {"ltf_bars": ltf, "htf_bars": htf, "htf_df": df}},
    )
    assert posts == []
    CI_CHART_DIR.mkdir(parents=True, exist_ok=True)
    (CI_CHART_DIR / "genuine_post_rs_gram_4h_ihs.png").write_bytes(Path(chart).read_bytes())
