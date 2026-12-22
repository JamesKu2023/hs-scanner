"""T-108 / PR #23 pack 1 (A+C+D): HTF ATR fill, ticket warnings, gate-block logs.

A: missing HTF ATR is recomputed with the同源 ATR14 helper; K=1.5 swing filter
   stays on; long/short mirrors stay equivalent; ATR that cannot be computed
   fail-closes (never unit=None).
C: tickets persist HTF/EMA/BTC read-only fields; old tickets degrade; every
   stage notice can carry the counter-trend caution; review_hub_sync stays
   whitelist-safe.
D: short and long HTF blocks emit one structured [htf-gate-block] line.

Does not change frozen trading gates. Tests passing is not a profitability proof.
"""
from __future__ import annotations

import io
import json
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

import first_break_prep as FBP  # noqa: E402
import htf_long_support as HLS  # noqa: E402
import htf_short_support as HSS  # noqa: E402
import ihs_long_notify_path as IHS  # noqa: E402
import review_hub_sync as RHS  # noqa: E402
import stage_tracking_followup as STF  # noqa: E402
from hs_backtest import add_indicators, atr as atr14  # noqa: E402

LOG_KEYS = ("exchange=", "sym=", "tf=", "side=", "htf_mode=", "htf_reason=", "has_atr=", "htf_ts=")


def _zigzag(points):
    path = []
    for (i0, p0), (i1, p1) in zip(points, points[1:]):
        span = max(1, i1 - i0)
        for i in range(i0, i1):
            path.append(p0 + (p1 - p0) * (i - i0) / span)
    path.append(points[-1][1])
    return path


def _ohlc_from_close(close, *, wick=0.25, freq="1h", start="2026-12-01"):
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


def downtrend_micro_bounce_frame():
    """12-22 TAO/ETC/ETH isomorphic: HTF downtrend + micro rebound swings < 1.5u."""
    majors = [
        (0, 200), (8, 170), (14, 185), (22, 155), (28, 172), (36, 140),
        (42, 158), (50, 125), (56, 142), (64, 110),
    ]
    micros = []
    base, idx, amp = 110.0, 68, 0.4
    for k in range(8):
        px_h = base + amp * (k + 1)
        px_l = px_h - amp * 0.6
        micros.append((idx, px_h))
        idx += 3
        micros.append((idx, px_l))
        idx += 3
    return _ohlc_from_close(_zigzag(majors + micros), wick=0.25)


def uptrend_micro_pullback_frame():
    """Mirror of the 12-22 sample: HTF uptrend + micro pullbacks < 1.5u."""
    src = downtrend_micro_bounce_frame()
    out = src.copy()
    pivot = 220.0
    out["open"] = pivot - src["open"]
    out["close"] = pivot - src["close"]
    out["high"] = pivot - src["low"]
    out["low"] = pivot - src["high"]
    return out


def _legacy_eval_without_atr(df):
    """Reproduce the pre-fix silent unit=None path for the regression contrast."""
    high = df["high"].to_numpy(dtype=float)
    low = df["low"].to_numpy(dtype=float)
    end = len(df) - 1
    highs, lows = HSS._confirmed_swings(high, low, end, unit=None)
    return highs, lows


@pytest.fixture(autouse=True)
def _reset_gate_log():
    HSS.reset_htf_gate_block_log()
    yield
    HSS.reset_htf_gate_block_log()


# --------------------------------------------------------------------------- A
def test_missing_atr_is_recomputed_and_k15_filter_applies():
    raw = downtrend_micro_bounce_frame()
    assert "atr" not in raw.columns
    filled, had = HSS.ensure_htf_atr_frame(raw)
    assert had is False
    assert "atr" in filled.columns
    assert "atr" not in raw.columns  # original cache object untouched
    expect = atr14(raw["high"].to_numpy(float), raw["low"].to_numpy(float), raw["close"].to_numpy(float), 14)
    np.testing.assert_allclose(filled["atr"].to_numpy(float), expect, equal_nan=True)

    audit = HSS.evaluate_htf_support(raw)
    assert audit["evaluated"] is True
    assert audit["has_atr"] is False
    indi = add_indicators(raw)
    audit_i = HSS.evaluate_htf_support(indi)
    assert audit["supports_short"] == audit_i["supports_short"]
    assert audit["mode"] == audit_i["mode"]
    # Significant-swing filter must drop the micro bounce pivots.
    raw_h, raw_l = _legacy_eval_without_atr(raw)
    assert len(audit["swing_highs"]) < len(raw_h) or len(audit["swing_lows"]) < len(raw_l)


def test_long_short_mirror_strict_after_atr_fill():
    down = downtrend_micro_bounce_frame()
    up = uptrend_micro_pullback_frame()
    short_on_down = HSS.evaluate_htf_support(down)
    long_on_down = HLS.evaluate_htf_long_support(down)
    short_on_up = HSS.evaluate_htf_support(up)
    long_on_up = HLS.evaluate_htf_long_support(up)

    assert short_on_down["supports_short"] is True
    assert long_on_down["supports_long"] is False
    assert long_on_up["supports_long"] is True
    assert short_on_up["supports_short"] is False

    # Flip identity: long(original) == short(flipped)
    flipped = HLS._flip_htf_frame(down)
    assert "atr" not in down.columns
    short_flipped = HSS.evaluate_htf_support(flipped)
    assert bool(short_flipped["supports_short"]) == bool(long_on_down["supports_long"])

    indi = add_indicators(down)
    flipped_i = HLS._flip_htf_frame(indi)
    atr_f = flipped_i["atr"].to_numpy(dtype=float)
    assert np.isfinite(atr_f).any()
    assert np.nanmin(atr_f) >= 0
    long_i = HLS.evaluate_htf_long_support(indi)
    assert long_i["supports_long"] == long_on_down["supports_long"]
    assert long_i["mode"] == long_on_down["mode"]


def test_atr_missing_fail_closed_never_unit_none():
    short = _ohlc_from_close(np.linspace(100, 90, 8), wick=0.2)
    audit_s = HSS.evaluate_htf_support(short)
    audit_l = HLS.evaluate_htf_long_support(short)
    assert audit_s["evaluated"] is True
    assert audit_s["supports_short"] is False
    assert audit_s["mode"] == "atr_missing"
    assert "ATR" in str(audit_s["reason"])
    assert audit_l["evaluated"] is True
    assert audit_l["supports_long"] is False
    assert audit_l["mode"] == "atr_missing"

    nan_atr = downtrend_micro_bounce_frame()
    nan_atr["atr"] = np.nan
    # All-NaN atr is treated as missing and recomputed from OHLC.
    audit_nan = HSS.evaluate_htf_support(nan_atr)
    assert audit_nan["mode"] != "atr_missing" or audit_nan["supports_short"] is False
    if audit_nan["mode"] != "atr_missing":
        assert audit_nan["supports_short"] is True

    bad = downtrend_micro_bounce_frame()
    bad["high"] = np.nan
    bad["low"] = np.nan
    bad["close"] = np.nan
    audit_bad = HSS.evaluate_htf_support(bad)
    assert audit_bad["supports_short"] is False
    assert audit_bad["mode"] == "atr_missing"
    assert HLS.evaluate_htf_long_support(bad)["supports_long"] is False


def test_1222_tao_etc_eth_isomorphic_must_reject_long():
    raw = downtrend_micro_bounce_frame()
    # Pre-fix contrast: without ATR / K=1.5 the micro bounce is read as long support.
    flipped = HLS._flip_htf_frame(raw)
    high = flipped["high"].to_numpy(float)
    low = flipped["low"].to_numpy(float)
    highs, lows = HSS._confirmed_swings(high, low, len(flipped) - 1, unit=None)
    assert len(highs) >= 2 and len(lows) >= 2

    long_fixed = HLS.evaluate_htf_long_support(raw)
    assert long_fixed["supports_long"] is False
    assert long_fixed["mode"] in ("still_down", "not_support", "insufficient_swings")

    # Same sample with indicators already present stays rejected.
    long_indi = HLS.evaluate_htf_long_support(add_indicators(raw))
    assert long_indi["supports_long"] is False

    row = {"exchange": "binance", "symbol": "TAOUSDT", "timeframe": "15m"}
    HLS.attach_htf_long_support(row, raw)
    assert row["htf_supports_long"] is False
    assert HLS.htf_long_support_passes(row) is False


def test_ihs_cycle_cache_hit_fills_indicators_without_mutating_cache(tmp_path, monkeypatch):
    raw_up = downtrend_micro_bounce_frame()
    raw_tf = add_indicators(_ohlc_from_close(np.linspace(100, 110, 160), wick=0.4, freq="15min"))
    cache_file = tmp_path / "_cycle_bars_cache.pkl"
    import pickle
    import time
    cache_file.write_bytes(pickle.dumps({
        "ts": time.time(),
        "bars": {
            ("binance", "ETHUSDT", "15m"): raw_tf,
            ("binance", "ETHUSDT", "1h"): raw_up,
        },
    }, protocol=pickle.HIGHEST_PROTOCOL))

    seen = {}

    def fake_detect(df, max_age_bars=None):
        return [{
            "status": "可入场", "kind": "entry", "structure_id": "s1",
            "L": 80, "H": 100, "R": 120, "lt": 90, "rt": 110,
            "y1": 100.0, "y2": 100.0, "t": len(df) - 1, "break_i": len(df) - 1,
            "first_break_t": len(df) - 1, "neck": 100.0, "break_level": 100.0,
            "stop": 95.0, "t1": 112.0, "t2": 118.0, "rr_est": 2.4,
            "neck_standard_angle_deg": 0.0, "age": 0, "max_age_bars": max_age_bars,
            "ls_low": 96.0, "head_low": 92.0, "rs_low": 95.5, "head_height": 8.0,
        }]

    def fake_gate(r, df, *, df_htf=None, htf_ts=None, htf_bar_delta=None, require_htf=False):
        seen["cols"] = list(df_htf.columns) if df_htf is not None else []
        seen["atr_ok"] = df_htf is not None and "atr" in df_htf.columns
        r["notify_structure_gate"] = {"evaluated": True, "passes": True, "blocks": []}
        r["htf_supports_long"] = False
        r["htf_support_mode"] = "still_down"
        r["htf_support_reason"] = "高周期仍看空"
        return r["notify_structure_gate"]

    monkeypatch.setattr(IHS, "OUT_DIR", tmp_path)
    monkeypatch.setattr(IHS, "load_pools", lambda: {"binance": ["ETHUSDT"], "okx": []})
    monkeypatch.setattr(IHS.SIL, "detect", fake_detect)
    monkeypatch.setattr(IHS.IG, "attach_ihs_structure_gate", fake_gate)
    monkeypatch.setattr(IHS.IG, "filter_ihs_neck_break_notify_rows", lambda rows: [])
    IHS.scan_pool(timeframe="15m", log=lambda _m: None)

    assert seen.get("atr_ok") is True
    for col in ("atr", "ema20", "ema60", "rsi", "macd_hist"):
        assert col in seen["cols"]
    assert "atr" not in raw_up.columns  # cache object not polluted


# --------------------------------------------------------------------------- C
def _short_signal_row(**extra):
    row = {
        "exchange": "binance", "symbol": "BTCUSDT", "timeframe": "15m",
        "side": "short", "pattern": "hs", "status": "可入场",
        "signal_id": "hs|binance|BTCUSDT|15m|2026-12-18 07:30|可入场",
        "entry": 100.0, "official_entry": 100.0, "stop": 102.0,
        "target_1h": 96.0, "target_15h": 94.0, "rs_high": 101.5,
        "chart_spec": {
            "y1": 100.0, "y2": 100.0,
            "idx_ms": {
                "L": 1797537600000, "lt": 1797541200000,
                "rt": 1797558300000, "R": 1797561900000, "break_i": 1797566400000,
            },
        },
    }
    row.update(extra)
    return row


def _long_signal_row(**extra):
    row = {
        "exchange": "okx", "symbol": "KAITO-USDT-SWAP", "timeframe": "15m",
        "side": "long", "pattern": "ihs", "status": "可入场",
        "signal_id": "ihs-long|okx|KAITO-USDT-SWAP|15m|2026-12-18 07:30|可入场",
        "break_i": 50, "lt": 22, "rt": 41, "L": 18, "R": 45,
        "y1": 0.1121, "y2": 0.1115, "break_level": 0.111216,
        "break_bar_shanghai": "2026-12-18 12:00",
        "entry": 0.111216, "official_entry": 0.111216, "stop": 0.109057,
        "target_1h": 0.1152, "target_15h": 0.117192, "rs_low": 0.1095, "head_low": 0.1078,
    }
    row.update(extra)
    return row


def test_ticket_persists_htf_ema_btc_fields_and_old_tickets_degrade():
    ctx = dict(
        htf_supports_short=False, htf_supports_long=False,
        htf_mode="still_up", htf_reason="高周期仍看多",
        htf_ema_bias="多头排列", btc_wind="逆风",
        btc_line="BTC 日线多头（逆势做空提醒，注意仓位控制）",
    )
    tk_s = STF.ticket_from_signal_row(_short_signal_row(**ctx), delivered_ms=1797567840000)
    tk_l = STF.ticket_from_signal_row(
        _long_signal_row(htf_supports_long=False, htf_mode="still_down",
                         htf_reason="高周期仍看空", htf_ema_bias="空头排列",
                         btc_wind="逆风", btc_line="逆大盘做多"),
        delivered_ms=1797567840000,
    )
    assert tk_s is not None and tk_l is not None
    for key in ("htf_supports_short", "htf_supports_long", "htf_mode", "htf_ema_bias", "btc_wind", "btc_line"):
        assert key in tk_s
        assert tk_s[key] == ctx[key]
        assert tk_s["row"][key] == ctx[key]
    assert tk_l["htf_supports_long"] is False
    assert tk_l["htf_mode"] == "still_down"
    assert tk_l["btc_line"] == "逆大盘做多"

    old_short = STF.ticket_from_signal_row(_short_signal_row(), delivered_ms=1797567840000)
    old_long = STF.ticket_from_signal_row(_long_signal_row(), delivered_ms=1797567840000)
    assert old_short is not None and old_long is not None
    assert "htf_supports_short" not in old_short
    # Stage builder must not crash on legacy tickets missing the new keys.
    cand = STF.build_stage_candidate(
        kind="stage_first_entry_hint", x=old_short,
        stage="提示第一次入场（轻仓）", entry_hint="有效突破",
        situation="legacy", body="legacy-body", confirm_close_ms=1797567840000,
    )
    assert "legacy-body" in cand["text"]
    assert STF.countertrend_warning_line(old_short) is None


def test_all_stage_notices_passthrough_countertrend_warning():
    ticket = STF.ticket_from_signal_row(
        _short_signal_row(
            htf_supports_short=False, htf_mode="still_up",
            htf_reason="高周期仍看多：高低点抬升且未跌破抬升低点",
            htf_ema_bias="多头排列", btc_wind="逆风",
            btc_line="逆势做空提醒，注意仓位控制",
        ),
        delivered_ms=1797567840000,
    )
    kinds = (
        ("stage_first_entry_hint", "提示第一次入场（轻仓）"),
        ("stage_first_retest_entry", "首次回踩入场时机"),
        ("stage_second_entry_hint", "回攻颈线失败"),
        ("stage_neck_reclaim_warn", "回攻颈线成功"),
        ("stage_three_close_left", "已离开，不追市价"),
    )
    for kind, stage in kinds:
        cand = STF.build_stage_candidate(
            kind=kind, x=ticket, stage=stage, entry_hint=stage,
            situation=stage, body=f"{kind}-body", confirm_close_ms=1797567840000,
        )
        assert STF.COUNTERTREND_MARK in cand["text"]
        assert "只提醒，不拦单" in cand["text"]
        # Dedup key / kind stay unchanged.
        assert cand["kind"] == kind
        assert cand["_key"]

    prep = FBP.build_prep_text(_short_signal_row(
        htf_supports_short=False, htf_reason="高周期仍看多",
        btc_wind="逆风", timeframe="15m",
        neck=100.0, official_entry=100.0, stop=102.0, target_1h=96.0, rr=2.0,
    ))
    assert "首根破颈预备预警" in prep
    assert STF.COUNTERTREND_MARK in prep

    long_ticket = STF.ticket_from_signal_row(
        _long_signal_row(
            htf_supports_long=False, htf_reason="高周期仍看空",
            btc_line="逆大盘做多",
        ),
        delivered_ms=1797567840000,
    )
    long_cand = STF.build_stage_candidate(
        kind="stage_first_retest_entry", x=long_ticket,
        stage="首次回踩入场时机", entry_hint="首次回踩入场时机",
        situation="首次回踩入场时机", body="long-retest", confirm_close_ms=1797567840000,
    )
    assert STF.COUNTERTREND_MARK in long_cand["text"]


def test_review_hub_sync_accepts_new_ticket_fields(tmp_path):
    ticket = STF.ticket_from_signal_row(
        _short_signal_row(
            htf_supports_short=True, htf_mode="downtrend",
            htf_ema_bias="空头排列", btc_wind="顺风", btc_line="BTC 顺势配合",
        ),
        delivered_ms=1797567840000,
    )
    delivered = dict(ticket)
    delivered["row"] = dict(ticket.get("row") or {})
    item = {"event_id": ticket["event_id"], "delivered": delivered, "state": {"stage": "first_break_prep"}}
    stub = RHS.build_active_signal_stub(item, [item])
    assert stub is not None
    cleaned = RHS.whitelist_signal(stub)
    assert set(cleaned) <= RHS.ACTIVE_ALLOWED
    for banned in ("htf_supports_short", "htf_supports_long", "htf_mode", "btc_wind", "btc_line"):
        assert banned not in cleaned
    # Extra ticket keys must not break schema mapping.
    assert cleaned["symbol"] == "BTCUSDT"
    assert cleaned["direction"] in ("short", "long")
    dumped = json.dumps(cleaned, ensure_ascii=False)
    assert "htf_supports_short" not in dumped


# --------------------------------------------------------------------------- D
def _capture_block_log(fn):
    buf = io.StringIO()
    with redirect_stdout(buf):
        fn()
    lines = [ln for ln in buf.getvalue().splitlines() if ln.startswith(HSS.HTF_GATE_BLOCK_PREFIX)]
    return lines


def test_short_and_long_htf_block_emit_structured_log():
    up = uptrend_micro_pullback_frame()
    down = downtrend_micro_bounce_frame()

    def _short():
        row = {"exchange": "binance", "symbol": "ETHUSDT", "timeframe": "15m"}
        HSS.attach_htf_support(row, up)
        assert row["htf_supports_short"] is False

    def _long():
        row = {"exchange": "okx", "symbol": "TAOUSDT", "timeframe": "15m"}
        HLS.attach_htf_long_support(row, down)
        assert row["htf_supports_long"] is False

    short_lines = _capture_block_log(_short)
    long_lines = _capture_block_log(_long)
    assert len(short_lines) == 1
    assert len(long_lines) == 1
    for line, side, sym in (
        (short_lines[0], "short", "ETHUSDT"),
        (long_lines[0], "long", "TAOUSDT"),
    ):
        for key in LOG_KEYS:
            assert key in line
        assert f"side={side}" in line
        assert f"sym={sym}" in line
        assert "has_atr=false" in line
        assert "\n" not in line

    # Same coin / tf / side in one round stays one line.
    again = _capture_block_log(_short)
    assert again == []
