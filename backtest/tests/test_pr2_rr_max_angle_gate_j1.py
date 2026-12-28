"""PR-2 P0: F1 RR_tp1 < 3.0 cap, F2 bilateral inclusive angle hard gate (Fail-Closed), J1 paper_journal cull sync.

Switches: HS_RR_TP1_MAX (default 3.0, <=0 disables), HS_HTF_ANGLE_HARD_GATE (default 1, 0 disables).
Passing these tests is not a profitability validation.
"""
from __future__ import annotations

import sys
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd
import pytest

HERE = Path(__file__).resolve().parents[1]
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import scan_runner  # noqa: E402,F401  (sets sys.path like other suites)
import same_hr_ls as SHLS  # noqa: E402
import scan_htf as SH  # noqa: E402
import scan_v6 as S6  # noqa: E402
import scan_ihs_long as SIL  # noqa: E402
import paper_journal as pj  # noqa: E402

TZ = ZoneInfo("Asia/Shanghai")


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch):
    monkeypatch.delenv("HS_RR_TP1_MAX", raising=False)
    monkeypatch.delenv("HS_HTF_ANGLE_HARD_GATE", raising=False)


# ------------------------------------------------------------------ F1
def test_rr_min_unchanged():
    assert float(SHLS.RR_MIN) == 1.0
    assert SHLS.rr_tp1_max() == 3.0


@pytest.mark.parametrize("rr", [1.0, 2.99])
def test_f1_rr_below_cap_passes(rr):
    assert SHLS.rr_tp1_within_max(rr) is True


@pytest.mark.parametrize("rr", [3.0, 3.5, 10.0])
def test_f1_rr_at_or_above_cap_blocked(rr):
    assert SHLS.rr_tp1_within_max(rr) is False


@pytest.mark.parametrize("val", ["0", "-1"])
def test_f1_env_disable_restores_old_behaviour(monkeypatch, val):
    monkeypatch.setenv("HS_RR_TP1_MAX", val)
    assert SHLS.rr_tp1_max() is None
    assert SHLS.rr_tp1_within_max(3.5) is True


def _short_row(rr, angle, status="可入场"):
    # short: rr = (entry - t1) / (stop - entry); entry 100, stop 102 -> t1 = 100 - 2*rr
    row = dict(status=status, side="short", official_entry=100.0 if status != "观望" else None,
               break_level=100.0, stop=102.0, target_1h=100.0 - 2.0 * rr, rr=rr)
    if angle is not None:
        row["neck_standard_angle_deg"] = angle
    return row


def _long_row(rr, angle, status="可入场"):
    # long: rr = (t1 - brk) / (brk - stop); brk 100, stop 98 -> t1 = 100 + 2*rr
    row = dict(status=status, side="long", pattern="ihs", rr_est=rr, break_level=100.0,
               neck=100.0, stop=98.0, t1=100.0 + 2.0 * rr, watch_rr_ok=True,
               may_enter_notify_review=True)
    if angle is not None:
        row["neck_standard_angle_deg"] = angle
    return row


@pytest.mark.parametrize("rr,blocked", [(1.0, False), (2.99, False), (3.0, True), (3.5, True)])
def test_f1_scan_htf_short(rr, blocked):
    why = SH._pr2_block_reason(_short_row(rr, 0.0), None)
    assert bool(why) is blocked
    if blocked:
        assert "rr_tp1_ge_max" in why


@pytest.mark.parametrize("rr,blocked", [(1.0, False), (2.99, False), (3.0, True), (3.5, True)])
def test_f1_scan_htf_long_mirror(rr, blocked):
    row = _long_row(rr, 0.0)
    row.update(official_entry=100.0, target_1h=100.0 + 2.0 * rr)
    why = SH._pr2_block_reason(row, None)
    assert bool(why) is blocked


def test_f1_scan_htf_uses_signal_rr_not_current_price_rr():
    # entry RR 2.0 but current-price RR drifted to 4.0 -> must not be blocked by F1
    row = _short_row(2.0, 0.0)
    row["rr"] = 4.0
    assert SH._pr2_block_reason(row, None) == ""


class _Sig:
    def __init__(self, rr, stop=102.0, target=96.0):
        self.rr, self.stop, self.target = rr, stop, target


@pytest.mark.parametrize("rr,blocked", [(1.0, False), (2.99, False), (3.0, True), (3.5, True)])
def test_f1_scan_v6_event(rr, blocked):
    import numpy as np
    high = np.array([10.0, 12.0, 11.0])
    ev = dict(kind="entry", sig=_Sig(rr), lt=0, y1=9.0, rt=2, y2=9.0, H=1, brk=100.0)
    assert bool(S6._pr2_event_block_reason(ev, high, high)) is blocked


@pytest.mark.parametrize("rr,blocked", [(1.0, False), (2.99, False), (3.0, True), (3.5, True)])
def test_f1_scan_ihs_long(rr, blocked):
    row = _long_row(rr, 0.0)
    SIL._pr2_apply_long_gates(row)
    assert bool(row.get("pr2_blocked")) is blocked
    if blocked:
        assert row["may_enter_notify_review"] is False
        assert row["status"] not in ("可入场", "已破位·等回踩")


def test_f1_rollback_allows_high_rr(monkeypatch):
    monkeypatch.setenv("HS_RR_TP1_MAX", "0")
    assert SH._pr2_block_reason(_short_row(3.5, 0.0), None) == ""
    row = _long_row(3.5, 0.0)
    SIL._pr2_apply_long_gates(row)
    assert not row.get("pr2_blocked")
    import numpy as np
    high = np.array([10.0, 12.0, 11.0])
    assert S6._pr2_event_block_reason(dict(kind="entry", sig=_Sig(3.5), lt=0, y1=9.0, rt=2, y2=9.0, H=1), high, high) == ""


def test_f1_pack_structure_watch_rr_ok_respects_cap():
    import inspect
    import ihs_same_hr_ls as IHLS
    assert "rr_tp1_within_max" in inspect.getsource(SHLS.pack_structure)
    assert "rr_tp1_within_max" in inspect.getsource(IHLS.pack_structure)


# ------------------------------------------------------------------ F2
@pytest.mark.parametrize("ang", [-6.0, -3.0, 0.0, 6.0, 9.0])
def test_f2_short_band_inclusive_passes(ang):
    assert SHLS.angle_hard_gate_reason(dict(neck_standard_angle_deg=ang), side="short") == ""


@pytest.mark.parametrize("ang", [-6.1, 9.1, -20.0, 15.0])
def test_f2_short_outside_blocked(ang):
    assert "angle_out_of_band" in SHLS.angle_hard_gate_reason(dict(neck_standard_angle_deg=ang), side="short")


@pytest.mark.parametrize("ang", [-9.0, -6.0, 0.0, 6.0])
def test_f2_long_band_inclusive_passes(ang):
    assert SHLS.angle_hard_gate_reason(dict(neck_standard_angle_deg=ang, side="long"), side="long") == ""


@pytest.mark.parametrize("ang", [-9.1, 6.1, 9.0, -15.0])
def test_f2_long_outside_blocked(ang):
    assert "angle_out_of_band" in SHLS.angle_hard_gate_reason(dict(neck_standard_angle_deg=ang, side="long"), side="long")


def test_f2_missing_angle_fail_closed():
    assert SHLS.angle_hard_gate_reason({}, side="short") == "angle_missing"
    assert SHLS.angle_hard_gate_reason({"neck_standard_angle_deg": None}, side="short") == "angle_missing"
    assert SHLS.angle_hard_gate_reason({"side": "long"}, side="long") == "angle_missing"
    assert SHLS.angle_hard_gate_reason({"neck_standard_angle_deg": float("nan")}, side="short") == "angle_missing"
    assert SH._pr2_block_reason(_short_row(1.5, None), None).startswith("angle_gate angle_missing")
    row = _long_row(1.5, None)
    SIL._pr2_apply_long_gates(row)
    assert row.get("pr2_blocked") is True


def test_f2_scan_paths_block_out_of_band():
    assert "angle_out_of_band" in SH._pr2_block_reason(_short_row(1.5, 9.1), None)
    assert SH._pr2_block_reason(_short_row(1.5, 9.0), None) == ""
    row = _long_row(1.5, -9.1)
    SIL._pr2_apply_long_gates(row)
    assert row.get("pr2_blocked") is True and row["status"] == "不合格"
    row = _long_row(1.5, -9.0)
    SIL._pr2_apply_long_gates(row)
    assert not row.get("pr2_blocked") and row["status"] == "可入场"


def test_f2_rollback(monkeypatch):
    monkeypatch.setenv("HS_HTF_ANGLE_HARD_GATE", "0")
    assert SHLS.angle_hard_gate_reason({}, side="short") == ""
    assert SHLS.angle_hard_gate_reason(dict(neck_standard_angle_deg=20.0), side="short") == ""
    assert SH._pr2_block_reason(_short_row(1.5, None), None) == ""
    row = _long_row(1.5, 12.0)
    SIL._pr2_apply_long_gates(row)
    assert not row.get("pr2_blocked")


def test_f2_bands_unchanged():
    import neck_slope_priority as NSP
    import ihs_notify_gate as IG
    assert tuple(float(v) for v in NSP.NECK_STANDARD_ANGLE_BAND) == (-6.0, 9.0)
    assert tuple(float(v) for v in IG.NECK_STANDARD_ANGLE_BAND) == (-9.0, 6.0)


# ------------------------------------------------------------------ J1
NOW = datetime(2026, 11, 11, 11, 2, tzinfo=TZ)


def _sig(symbol, **extra):
    d = {
        "symbol": symbol, "status": "可入场",
        "L_time": "2026-11-11 07:00", "H_time": "2026-11-11 08:00",
        "R_time": f"2026-11-11 08:30 {symbol}",
        "official_entry": 100.0, "official_entry_time": "2026-11-11 10:00",
        "stop": 102.0, "target_1h": 97.0, "target_15h": 95.5, "neck": 100.2, "current": 99.8,
    }
    d.update(extra)
    return d


def _bars():
    rows = []
    for i, ts in enumerate(["2026-11-11 10:00", "2026-11-11 10:15", "2026-11-11 10:30", "2026-11-11 10:45"]):
        rows.append({"dt": pd.Timestamp(ts, tz=TZ).tz_convert("UTC"), "open": 100.0, "high": 100.5,
                     "low": 99.0, "close": 99.5, "volume": 1.0})
    return pd.DataFrame(rows)


def _run(tmp_path, signals):
    paths = pj.JournalPaths.under(tmp_path, book=pj.BOOK_FORMAL)
    bars = _bars()
    return pj.update_from_scan({"signals": signals}, now=NOW, paths=paths,
                               fetch_klines_fn=lambda s, start_utc=None: bars.copy(), book=pj.BOOK_FORMAL)


@pytest.mark.parametrize("flag", [dict(pattern_cull=True), dict(notify_blocked_by_cull=True),
                                  dict(culled_pattern=True), dict(pattern_cull_status="淘汰")])
def test_j1_culled_signal_not_in_qualified_tier(tmp_path, flag):
    j = _run(tmp_path, [_sig("AAAUSDT"), _sig("BBBUSDT", **flag)])
    by = {t["symbol"]: t for t in j["trades"]}
    assert by["AAAUSDT"]["account_taken"] is True
    assert by["BBBUSDT"]["account_taken"] is False
    assert by["BBBUSDT"]["account_reason"] == "pattern_cull"
    qualified = [t for t in j["trades"] if t.get("account_taken")]
    assert [t["symbol"] for t in qualified] == ["AAAUSDT"]


def test_j1_previously_booked_trade_later_culled_leaves_qualified(tmp_path):
    j = _run(tmp_path, [_sig("CCCUSDT")])
    assert j["trades"][0]["account_taken"] is True
    j = _run(tmp_path, [_sig("CCCUSDT", pattern_cull=True)])
    assert len(j["trades"]) == 1
    assert j["trades"][0]["account_taken"] is False
    assert j["trades"][0]["account_reason"] == "pattern_cull"


def test_j1_uncullled_behaviour_unchanged(tmp_path):
    j = _run(tmp_path, [_sig("DDDUSDT", pattern_cull=False)])
    assert j["trades"][0]["account_taken"] is True
