"""T-109 / PR #24 pack 2: scheme B HTF strict mirror gate (default enforce).

Does not change frozen trading gates. Tests passing is not a profitability proof.
CHOCH 0.3×ATR and EMA50 0.5×ATR are 未验证候选阈值.
"""
from __future__ import annotations

import io
import os
import sys
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parent
for _p in (str(HERE), str(ROOT / "research"), str(ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import htf_strict_gate as HSG  # noqa: E402
import htf_short_support as HSS  # noqa: E402
import stage_tracking_followup as STF  # noqa: E402
from hs_backtest import add_indicators  # noqa: E402


def _ohlc_from_close(close, *, wick=0.25, freq="1h", start="2026-10-01"):
    close = np.asarray(close, dtype=float)
    n = len(close)
    open_ = np.r_[close[0], close[:-1]]
    high = np.maximum(open_, close) + wick
    low = np.minimum(open_, close) - wick
    return pd.DataFrame({
        "dt": pd.date_range(start, periods=n, freq=freq, tz="UTC"),
        "open": open_, "high": high, "low": low, "close": close,
        "volume": np.full(n, 1000.0),
    })


def _asof_after(df, delta):
    return pd.Timestamp(df["dt"].iloc[-1]) + pd.Timedelta(delta)


def uptrend_frame(n=80, start_px=100.0, step=1.2, freq="1h"):
    close = start_px + step * np.arange(n)
    return add_indicators(_ohlc_from_close(close, wick=0.3, freq=freq))


def downtrend_frame(n=80, start_px=200.0, step=1.2, freq="1h"):
    close = start_px - step * np.arange(n)
    return add_indicators(_ohlc_from_close(close, wick=0.3, freq=freq))


def flip_ohlc(df, pivot=None):
    """Price-negate OHLC so long/short conclusions must mirror."""
    out = df.copy()
    if pivot is None:
        out["open"] = -df["open"].astype(float)
        out["close"] = -df["close"].astype(float)
        out["high"] = -df["low"].astype(float)
        out["low"] = -df["high"].astype(float)
    else:
        p = float(pivot)
        out["open"] = p - df["open"].astype(float)
        out["close"] = p - df["close"].astype(float)
        out["high"] = p - df["low"].astype(float)
        out["low"] = p - df["high"].astype(float)
    drop = [c for c in ("ema20", "ema50", "ema60", "atr", "rsi", "macd", "macd_sig", "macd_hist", "vol_ma20") if c in out.columns]
    if drop:
        out = out.drop(columns=drop)
    return out


def choch_long_frame():
    """Downtrend, stage new low, then CHOCH reclaim above LH / EMA20 but still below EMA50."""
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
    return _ohlc_from_close(pts, wick=0.12, freq="1h", start="2026-07-01")


def bear_stack_frame(n=80, freq="4h", start_px=200.0, start="2026-06-01"):
    close = start_px - 1.1 * np.arange(n)
    return add_indicators(_ohlc_from_close(close, wick=0.3, freq=freq, start=start))


def bull_stack_frame(n=80, freq="4h", start_px=80.0, start="2026-06-01"):
    close = start_px + 1.1 * np.arange(n)
    return add_indicators(_ohlc_from_close(close, wick=0.3, freq=freq, start=start))


def bounce_below_ema50_frame():
    """12-22 ONDO isomorphic 1H: local bounce / CHOCH, close still below EMA50."""
    return choch_long_frame()


@pytest.fixture(autouse=True)
def _reset_strict_state(monkeypatch):
    HSG.reset_round_cache()
    HSS.reset_htf_gate_block_log()
    monkeypatch.delenv("HS_HTF_STRICT_MODE", raising=False)
    yield
    HSG.reset_round_cache()
    HSS.reset_htf_gate_block_log()


def _eval(df, side, tf="15m", **kw):
    delta = kw.pop("direct_bar_delta", HSG.DIRECT_DELTA[HSG.DIRECT_TF[HSG._norm_tf(tf)]])
    asof = kw.pop("asof_ts", _asof_after(df, delta))
    return HSG.evaluate_htf_strict(
        side=side, tf=tf, asof_ts=asof, df_direct=df, direct_bar_delta=delta, **kw
    )


# --------------------------------------------------------------------------- 1. mirror
def test_direct_with_trend_long_short_mirror():
    up = uptrend_frame()
    down = flip_ohlc(up)
    long_up = HSG.evaluate_direct_htf(up, side="long", asof_ts=_asof_after(up, "1h"), bar_delta="1h")
    short_up = HSG.evaluate_direct_htf(up, side="short", asof_ts=_asof_after(up, "1h"), bar_delta="1h")
    long_dn = HSG.evaluate_direct_htf(down, side="long", asof_ts=_asof_after(down, "1h"), bar_delta="1h")
    short_dn = HSG.evaluate_direct_htf(down, side="short", asof_ts=_asof_after(down, "1h"), bar_delta="1h")
    assert long_up["ok"] is True and long_up["reason_code"] == "with_trend"
    assert short_up["ok"] is False
    assert short_dn["ok"] is True and short_dn["reason_code"] == "with_trend"
    assert long_dn["ok"] is False
    # Flip identity: long(original) == short(flipped)
    assert bool(long_up["ok"]) == bool(short_dn["ok"])
    assert long_up["reason_code"] == short_dn["reason_code"]
    assert long_up["mode"] == short_dn["mode"]
    assert bool(short_up["ok"]) == bool(long_dn["ok"])
    assert short_up["reason_code"] == long_dn["reason_code"]


def test_choch_and_full_gate_mirror_on_flipped_ohlc():
    raw = choch_long_frame()
    flipped = flip_ohlc(raw)
    asof_l = _asof_after(raw, "1h")
    asof_s = _asof_after(flipped, "1h")
    long_on_raw = HSG.evaluate_direct_htf(raw, side="long", asof_ts=asof_l, bar_delta="1h")
    short_on_flip = HSG.evaluate_direct_htf(flipped, side="short", asof_ts=asof_s, bar_delta="1h")
    short_on_raw = HSG.evaluate_direct_htf(raw, side="short", asof_ts=asof_l, bar_delta="1h")
    long_on_flip = HSG.evaluate_direct_htf(flipped, side="long", asof_ts=asof_s, bar_delta="1h")
    assert long_on_raw["reason_code"] == short_on_flip["reason_code"]
    assert long_on_raw["mode"] == short_on_flip["mode"]
    assert bool(long_on_raw["ok"]) == bool(short_on_flip["ok"])
    assert short_on_raw["reason_code"] == long_on_flip["reason_code"]
    assert bool(short_on_raw["ok"]) == bool(long_on_flip["ok"])

    own4 = bear_stack_frame(freq="4h")
    own1d = bear_stack_frame(freq="1D", start_px=220.0)
    btc4 = bear_stack_frame(freq="4h", start_px=40000.0)
    btc1d = bear_stack_frame(freq="1D", start_px=42000.0)
    long_full = HSG.evaluate_htf_strict(
        side="long", tf="15m", asof_ts=asof_l, df_direct=raw, direct_bar_delta="1h",
        df_own_4h=own4, df_own_1d=own1d, df_btc_4h=btc4, df_btc_1d=btc1d, mode="enforce",
    )
    short_full = HSG.evaluate_htf_strict(
        side="short", tf="15m", asof_ts=asof_s, df_direct=flipped, direct_bar_delta="1h",
        df_own_4h=flip_ohlc(own4), df_own_1d=flip_ohlc(own1d),
        df_btc_4h=flip_ohlc(btc4), df_btc_1d=flip_ohlc(btc1d), mode="enforce",
    )
    assert long_full["reason_code"] == short_full["reason_code"]
    assert long_full["blocked"] == short_full["blocked"]
    assert long_full["yellow"] == short_full["yellow"]
    assert long_full["mode"] == short_full["mode"]


def test_closed_bars_only_no_lookahead():
    up = uptrend_frame(n=80)
    # asof equals the last bar open: last bar is NOT yet closed.
    asof = pd.Timestamp(up["dt"].iloc[-1])
    audit = HSG.evaluate_direct_htf(up, side="long", asof_ts=asof, bar_delta="1h")
    assert audit["tf_end"] == len(up) - 2
    # A future spike on the unclosed bar must not change the closed-bar verdict.
    spiked = up.copy()
    spiked.loc[spiked.index[-1], "close"] = 1.0
    spiked.loc[spiked.index[-1], "low"] = 0.5
    again = HSG.evaluate_direct_htf(spiked, side="long", asof_ts=asof, bar_delta="1h")
    assert again["tf_end"] == audit["tf_end"]
    assert again["ok"] == audit["ok"]
    assert again["reason_code"] == audit["reason_code"]


# --------------------------------------------------------------------------- 2. three-mode switch
def test_strict_mode_default_is_enforce(monkeypatch):
    monkeypatch.delenv("HS_HTF_STRICT_MODE", raising=False)
    assert HSG.resolve_strict_mode() == "enforce"
    monkeypatch.setenv("HS_HTF_STRICT_MODE", "SHADOW")
    assert HSG.resolve_strict_mode() == "shadow"
    monkeypatch.setenv("HS_HTF_STRICT_MODE", "Off")
    assert HSG.resolve_strict_mode() == "off"
    monkeypatch.setenv("HS_HTF_STRICT_MODE", "ENFORCE")
    assert HSG.resolve_strict_mode() == "enforce"


def test_mode_off_skips_scheme_b_entirely():
    down = downtrend_frame()
    audit = _eval(down, "long", mode="off")
    assert audit["strict_mode"] == "off"
    assert audit["allow"] is True
    assert audit["blocked"] is False
    row = {"exchange": "binance", "symbol": "ONDOUSDT", "timeframe": "15m", "side": "long"}
    HSG.attach_htf_strict_gate(row, side="long", tf="15m", df_direct=down, asof_ts=_asof_after(down, "1h"),
                               direct_bar_delta="1h", mode="off")
    assert row["htf_strict_blocked"] is False
    assert HSG.htf_strict_notify_blocked(row) is False


def test_mode_shadow_logs_and_yellow_but_does_not_block():
    down = downtrend_frame()
    row = {"exchange": "binance", "symbol": "ETHUSDT", "timeframe": "15m", "side": "long"}
    buf = io.StringIO()
    with redirect_stdout(buf):
        HSG.attach_htf_strict_gate(
            row, side="long", tf="15m", df_direct=down, asof_ts=_asof_after(down, "1h"),
            direct_bar_delta="1h", mode="shadow",
        )
    assert row["htf_strict_would_block"] is True
    assert row["htf_strict_blocked"] is False
    assert HSG.htf_strict_notify_blocked(row) is False
    assert row.get("htf_strict_yellow") is True
    assert HSG.YELLOW_SIZE_HINT.split(" / ")[0] in str(row.get("htf_strict_yellow_text"))
    assert "同源批簇最多 1 笔" in str(row.get("htf_strict_yellow_text"))
    text = buf.getvalue()
    assert HSG.SHADOW_LOG_PREFIX in text
    assert "would_block=true" in text


def test_mode_enforce_hard_blocks_countertrend_without_choch():
    down = downtrend_frame()
    row = {"exchange": "okx", "symbol": "TAOUSDT", "timeframe": "15m", "side": "long"}
    buf = io.StringIO()
    with redirect_stdout(buf):
        HSG.attach_htf_strict_gate(
            row, side="long", tf="15m", df_direct=down, asof_ts=_asof_after(down, "1h"),
            direct_bar_delta="1h", mode="enforce",
        )
    assert row["htf_strict_blocked"] is True
    assert HSG.htf_strict_notify_blocked(row) is True
    lines = [ln for ln in buf.getvalue().splitlines() if ln.startswith(HSS.HTF_GATE_BLOCK_PREFIX)]
    assert len(lines) == 1
    line = lines[0]
    for key in ("exchange=", "sym=", "tf=", "side=", "htf_mode=", "htf_reason=", "has_atr=", "htf_ts=",
                "strict_gate=", "strict_mode="):
        assert key in line
    assert "strict_mode=enforce" in line
    assert "side=long" in line


# --------------------------------------------------------------------------- 3. 12-22 ONDO must-block
def _ondo_background():
    # Align history so 4H/1D have enough closed bars at the 1H asof (~2026-07-06).
    return dict(
        df_own_4h=bear_stack_frame(n=90, freq="4h", start_px=240.0, start="2026-06-20"),
        df_own_1d=bear_stack_frame(n=90, freq="1D", start_px=280.0, start="2026-04-01"),
        df_btc_4h=bear_stack_frame(n=90, freq="4h", start_px=90000.0, start="2026-06-20"),
        df_btc_1d=bear_stack_frame(n=90, freq="1D", start_px=92000.0, start="2026-04-01"),
    )


def test_1222_ondo_15m_ihs_red_card_must_block_and_ema50_exempt():
    h1 = bounce_below_ema50_frame()
    indi = HSG.ensure_strict_indicators(h1)
    asof = _asof_after(h1, "1h")
    # 1H local bounce has not stood above EMA50.
    assert float(indi["close"].iloc[-1]) <= float(indi["ema50"].iloc[-1])
    bg = _ondo_background()
    row = {
        "exchange": "binance", "symbol": "ONDOUSDT", "timeframe": "15m",
        "side": "long", "pattern": "ihs", "status": "可入场",
    }
    buf = io.StringIO()
    with redirect_stdout(buf):
        HSG.attach_htf_strict_gate(
            row, side="long", tf="15m", asof_ts=asof, df_direct=h1, direct_bar_delta="1h",
            mode="enforce", **bg,
        )
    assert row["htf_strict_blocked"] is True
    lines = [ln for ln in buf.getvalue().splitlines() if ln.startswith(HSS.HTF_GATE_BLOCK_PREFIX)]
    assert len(lines) == 1
    assert "sym=ONDOUSDT" in lines[0]
    assert "strict_mode=enforce" in lines[0]
    assert "strict_gate=red_card" in lines[0]

    direct = HSG.evaluate_direct_htf(h1, side="long", asof_ts=asof, bar_delta="1h")
    full = HSG.evaluate_htf_strict(
        side="long", tf="15m", asof_ts=asof, df_direct=h1, direct_bar_delta="1h",
        mode="enforce", **bg,
    )
    assert direct.get("ok") is True
    assert float(indi["close"].iloc[-1]) < float(indi["ema50"].iloc[-1])
    assert full["reason_code"] == "red_card"
    assert full["blocked"] is True

    # Exemption: direct 1H close stands above EMA50 → red card lifts.
    up = uptrend_frame()
    exempt_row = {
        "exchange": "binance", "symbol": "ONDOUSDT", "timeframe": "15m",
        "side": "long", "pattern": "ihs",
    }
    HSG.attach_htf_strict_gate(
        exempt_row, side="long", tf="15m", asof_ts=_asof_after(up, "1h"),
        df_direct=up, direct_bar_delta="1h", mode="enforce", **bg,
    )
    assert exempt_row["htf_strict_blocked"] is False
    # Resonance still present, so exemption pass carries a yellow caution.
    assert exempt_row.get("htf_strict_yellow") is True
    assert "≤50%" in str(exempt_row.get("htf_strict_yellow_text") or exempt_row.get("btc_line"))


def test_1222_ondo_short_mirror_red_card():
    h1_long = bounce_below_ema50_frame()
    h1_short = flip_ohlc(h1_long)
    bg_long = _ondo_background()
    asof_s = _asof_after(h1_short, "1h")
    short = HSG.evaluate_htf_strict(
        side="short", tf="15m", asof_ts=asof_s, df_direct=h1_short, direct_bar_delta="1h",
        df_own_4h=flip_ohlc(bg_long["df_own_4h"]),
        df_own_1d=flip_ohlc(bg_long["df_own_1d"]),
        df_btc_4h=flip_ohlc(bg_long["df_btc_4h"]),
        df_btc_1d=flip_ohlc(bg_long["df_btc_1d"]),
        mode="enforce",
    )
    long = HSG.evaluate_htf_strict(
        side="long", tf="15m", asof_ts=_asof_after(h1_long, "1h"), df_direct=h1_long,
        direct_bar_delta="1h", mode="enforce", **bg_long,
    )
    assert short["blocked"] == long["blocked"]
    assert short["reason_code"] == long["reason_code"]


# --------------------------------------------------------------------------- 4. yellow + missing semantics
def test_one_sided_headwind_is_yellow_not_block():
    up = uptrend_frame()
    # Own 4H/1D against a long, BTC not resonating.
    audit = HSG.evaluate_htf_strict(
        side="long", tf="15m", asof_ts=_asof_after(up, "1h"), df_direct=up, direct_bar_delta="1h",
        df_own_4h=bear_stack_frame(freq="4h"),
        df_own_1d=bear_stack_frame(freq="1D"),
        df_btc_4h=bull_stack_frame(freq="4h", start_px=40000.0),
        df_btc_1d=bull_stack_frame(freq="1D", start_px=41000.0),
        mode="enforce",
    )
    assert audit["direct"]["ok"] is True
    assert audit["blocked"] is False
    assert audit["allow"] is True
    assert audit["yellow"] is True
    assert "≤50% 减半档" in str(audit["yellow_text"])
    assert "同源批簇最多 1 笔" in str(audit["yellow_text"])

    # BTC-only headwind is also yellow.
    audit_btc = HSG.evaluate_htf_strict(
        side="long", tf="15m", asof_ts=_asof_after(up, "1h"), df_direct=up, direct_bar_delta="1h",
        df_own_4h=bull_stack_frame(freq="4h"),
        df_own_1d=bull_stack_frame(freq="1D"),
        df_btc_4h=bear_stack_frame(freq="4h", start_px=40000.0),
        df_btc_1d=bear_stack_frame(freq="1D", start_px=41000.0),
        mode="enforce",
    )
    assert audit_btc["blocked"] is False
    assert audit_btc["yellow"] is True


def test_background_missing_degrades_to_yellow_direct_missing_fail_closed():
    up = uptrend_frame()
    missing_bg = HSG.evaluate_htf_strict(
        side="long", tf="15m", asof_ts=_asof_after(up, "1h"), df_direct=up, direct_bar_delta="1h",
        df_own_4h=None, df_own_1d=None, df_btc_4h=None, df_btc_1d=None, mode="enforce",
    )
    assert missing_bg["blocked"] is False
    assert missing_bg["allow"] is True
    assert missing_bg["yellow"] is True
    assert missing_bg["reason_code"] == "yellow_bg_missing"
    assert "≤50% 减半档" in str(missing_bg["yellow_text"])
    assert "同源批簇最多 1 笔" in str(missing_bg["yellow_text"])

    row = {"exchange": "binance", "symbol": "BTCUSDT", "timeframe": "15m", "side": "short"}
    HSG.attach_htf_strict_gate(
        row, side="short", tf="15m", asof_ts=_asof_after(up, "1h"),
        df_direct=None, direct_bar_delta="1h", mode="enforce",
    )
    assert row["htf_strict_blocked"] is True
    assert row["strict_gate"] == "direct_missing"

    # Yellow text rides the PR #23 C-path onto tickets and stage notices.
    ticket = STF.ticket_from_signal_row(
        {
            "exchange": "binance", "symbol": "BTCUSDT", "timeframe": "15m",
            "side": "short", "pattern": "hs", "status": "可入场",
            "signal_id": "hs|binance|BTCUSDT|15m|2026-12-22 21:00|可入场",
            "entry": 100.0, "official_entry": 100.0, "stop": 102.0,
            "target_1h": 96.0, "target_15h": 94.0, "rs_high": 101.5,
            "htf_supports_short": True,
            "htf_strict_yellow": True,
            "htf_strict_yellow_text": missing_bg["yellow_text"],
            "chart_spec": {
                "y1": 100.0, "y2": 100.0,
                "idx_ms": {
                    "L": 1797537600000, "lt": 1797541200000,
                    "rt": 1797558300000, "R": 1797561900000, "break_i": 1797566400000,
                },
            },
        },
        delivered_ms=1797567840000,
    )
    assert ticket is not None
    line = STF.countertrend_warning_line(ticket)
    assert line is not None
    assert "≤50% 减半档" in line
    assert "同源批簇最多 1 笔" in line
    cand = STF.build_stage_candidate(
        kind="stage_first_entry_hint", x=ticket,
        stage="提示第一次入场（轻仓）", entry_hint="有效突破",
        situation="yellow", body="yellow-body", confirm_close_ms=1797567840000,
    )
    assert "≤50% 减半档" in cand["text"]
    assert "同源批簇最多 1 笔" in cand["text"]


def test_direct_frame_copy_does_not_pollute_cache():
    raw = _ohlc_from_close(np.linspace(100, 140, 80), wick=0.3)
    assert "ema50" not in raw.columns
    HSG.evaluate_direct_htf(raw, side="long", asof_ts=_asof_after(raw, "1h"), bar_delta="1h")
    assert "ema50" not in raw.columns
    assert "atr" not in raw.columns
