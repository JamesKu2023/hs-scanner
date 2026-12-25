"""T-129: IHS long (mirror space) entry-deviation ratio must use the REAL entry.

evaluate_ihs_long_ticket mirrors prices with y' = P - y, P = 2*hi + 1.0.
Price differences are preserved, but the mirrored official entry sits near ~1,
so |close - entry| / entry was diluted for low-priced coins. Example: STRK-like
entry 0.05585 with a 3.3% deviation (> 15% of the stop distance) became ~0.17%
in mirror space and was mislabelled 贴颈可入 instead of 已离开，不追市价.
"""

from __future__ import annotations

import sys
from pathlib import Path
from unittest import mock

import pytest

BACKTEST = Path(__file__).resolve().parents[1]
if str(BACKTEST) not in sys.path:
    sys.path.insert(0, str(BACKTEST))

import neck_proximity_action as NPA
import stage_tracking_followup as STF
from test_t128_ihs_long_price_unmirror_single_source import (  # noqa: E402
    STEP1H,
    _ms,
    _strk_1h_long_ticket,
)

PRICE_KEYS = ("y1", "y2", "stop", "entry", "tp1", "tp2", "rs", "rs_low", "head_low")
SCALES = {
    "meme_1e-5": 0.0002,     # entry ~1.1e-5
    "low_0.05": 1.0,         # entry 0.05585 (STRK-like)
    "normal_100": 1800.0,    # entry ~100.5
    "normal_3000": 54000.0,  # entry ~3016
    "high_1e5": 1.8e6,       # entry ~1.0e5
}


def _long_ticket(scale: float) -> dict:
    x = _strk_1h_long_ticket()
    for k in PRICE_KEYS:
        x[k] = x[k] * scale
    x["y1"] = x["y2"] = x["entry"]  # flat neck == official entry
    x["fib_ext"] = {k: v * scale for k, v in x["fib_ext"].items()}
    x["chart_spec"]["display"] = {
        k: (v * scale if isinstance(v, float) else v) for k, v in x["chart_spec"]["display"].items()
    }
    return x


def _long_bars(x: dict, dev: float) -> list:
    e = x["entry"]
    c = e * (1.0 + dev)  # long breaks upward
    w = e * 0.001
    tb = x["tb"]
    return [
        [x["rs_t"], e * 0.967, e * 0.985, x["rs_low"], e * 0.981, 1000.0],
        [tb, e * 0.985, c + w, e * 0.983, c, 1500.0],
        [tb + STEP1H, c, c + w, c - w, c, 1500.0],
        [tb + 2 * STEP1H, c, c + w, c - w, c, 1500.0],
    ]


def _mirror_to_short(x: dict, bars: list) -> tuple[dict, list]:
    """Reflect a long ticket/bars around 2*entry (no +1 offset) -> same-scale short."""
    p = 2.0 * x["entry"]
    y = dict(x)
    y.update(side="short", pattern="hs", symbol="MIRRORSHORT",
             signal_id="hs|binance|MIRRORSHORT|1h|x", source="main_scan")
    for k in ("y1", "y2", "stop", "entry", "tp1", "tp2", "rs"):
        y[k] = p - float(x[k])
    y.pop("rs_low", None)
    y.pop("head_low", None)
    y["rs_high"] = y["rs"]
    y["fib_ext"] = {k: p - v for k, v in x["fib_ext"].items()}
    y.pop("chart_spec", None)
    mb = [[b[0], p - b[1], p - b[3], p - b[2], p - b[4], b[5]] for b in bars]
    return y, mb


def _run(x: dict, bars: list):
    ts: dict = {}
    with mock.patch.object(STF, "format_size_block", return_value="仓位核算"):
        cands = STF.evaluate_ticket(x, bars, x["tb"] - 5 * STEP1H, ts)
    return cands, ts


def _action_kind(cands) -> str | None:
    kinds = [c.get("kind") for c in cands]
    for k in ("stage_first_entry_hint", "stage_three_close_left"):
        if k in kinds:
            return k
    return None


def _action_text(cands) -> str:
    for c in cands:
        if c.get("kind") in ("stage_first_entry_hint", "stage_three_close_left"):
            return str(c.get("text") or "")
    return ""


def test_low_price_ihs_long_3_3pct_deviation_is_left_not_neck_ok():
    x = _long_ticket(SCALES["low_0.05"])
    bars = _long_bars(x, 0.033)
    entry, stop = x["entry"], x["stop"]
    close = bars[-1][4]
    # Preconditions of the reported case: > 0.3% and > 15% of stop distance.
    assert abs(close - entry) / entry == pytest.approx(0.033)
    assert abs(close - entry) > 0.15 * abs(stop - entry)
    # Old mirror-space ratio (diluted by the +1.0 offset) would have said <= 0.3%.
    p = STF._pivot_for(x, bars)
    assert abs(close - entry) / (p - entry) < NPA.NEAR_REL
    assert NPA.classify_break_action(price=p - close, entry=p - entry, stop=p - stop,
                                     fib10=p - x["tp1"]) == "neck_ok"

    cands, _ = _run(x, bars)
    assert _action_kind(cands) == "stage_three_close_left", [c.get("kind") for c in cands]
    txt = _action_text(cands)
    assert "已离开，不追市价" in txt
    assert "贴颈可入" not in txt
    assert "不追多" in txt


@pytest.mark.parametrize("dev", [0.001, 0.0025])
def test_low_price_ihs_long_within_0_3pct_stays_neck_ok(dev):
    x = _long_ticket(SCALES["low_0.05"])
    cands, _ = _run(x, _long_bars(x, dev))
    assert _action_kind(cands) == "stage_first_entry_hint", [c.get("kind") for c in cands]
    assert "贴颈可入" in _action_text(cands)


@pytest.mark.parametrize("scale", list(SCALES.values()), ids=list(SCALES.keys()))
@pytest.mark.parametrize("dev", [0.001, 0.0025, 0.006, 0.008, 0.033])
def test_ihs_long_matches_short_side_at_every_price_magnitude(scale, dev):
    x = _long_ticket(scale)
    bars = _long_bars(x, dev)
    y, mb = _mirror_to_short(x, bars)
    long_c, _ = _run(x, bars)
    short_c, _ = _run(y, mb)
    assert _action_kind(short_c) is not None
    assert _action_kind(long_c) == _action_kind(short_c)


def test_low_price_ihs_long_price_fields_remain_unmirrored_single_source():
    x = _long_ticket(SCALES["low_0.05"])
    bars = _long_bars(x, 0.033)
    cands, _ = _run(x, bars)
    STF.attach_stage_chart_spec(x, cands, bars=bars)
    checked = 0
    for c in cands:
        for blob in [c] + [s for s in (c.get("signals") or []) if isinstance(s, dict)]:
            for k in ("official_entry", "entry"):
                if blob.get(k) is not None:
                    assert float(blob[k]) == pytest.approx(x["entry"])
                    checked += 1
            for k in ("official_stop", "stop"):
                if blob.get(k) is not None:
                    assert float(blob[k]) == pytest.approx(x["stop"])
    assert checked > 0
    assert "0.05585" in _action_text(cands)


def test_entry_denom_only_changes_ratio_when_supplied():
    # Legacy call (no entry_denom) keeps previous behaviour.
    assert NPA.near_official_entry(99.8, 100.0, 104.0) is True
    assert NPA.classify_break_action(price=96.0, entry=100.0, stop=104.0, fib10=90.0) == "left"
    # Mirror of entry 0.05585 / close +3.3% with P ~ 1.1257.
    p = 1.1257233333333334
    e, c, s = 0.05585333333333334, 0.05585333333333334 * 1.033, 0.05292392857142857
    assert NPA.near_official_entry(p - c, p - e, p - s) is True  # diluted (old)
    assert NPA.near_official_entry(p - c, p - e, p - s, entry_denom=e) is False
    assert NPA.classify_break_action(price=p - c, entry=p - e, stop=p - s,
                                     fib10=p - 0.06052555555555556, entry_denom=e) == "left"


def test_retest_zone_fallback_uses_real_entry_denom_when_no_fib618():
    p = 1.1257233333333334
    e = 0.05585333333333334
    c = e * 1.015
    assert NPA.in_retest_zone(p - c, p - e, None) is True  # diluted (old)
    assert NPA.in_retest_zone(p - c, p - e, None, entry_denom=e) is False
    # short-canon: close must be >= entry in mirror space -> mirrored close below mirrored entry
    assert STF._price_truly_back_in_retest_zone(p - c, p - e, None, entry_denom=e) is False
