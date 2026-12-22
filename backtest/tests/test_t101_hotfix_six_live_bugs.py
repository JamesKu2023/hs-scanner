"""Hotfix regression for the 2026-12-22 11:05–11:19 live bugs plus scan-chain #513 double-push.

Frozen gates (official stop, RR_MIN=1.0, angle, sizing, five-wave annotate-only) are not changed.
Short and long mirrors share the same checks.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from unittest import mock

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import entry_quant_confirm as EQ  # noqa: E402
import first_break_prep as FBP  # noqa: E402
import ihs_long_notify_path as ILN  # noqa: E402
import ltf_indicator_guard as LIG  # noqa: E402
import notify_idempotency as NI  # noqa: E402
import render_ihs_long_chart as RIC  # noqa: E402
import stage_tracking_followup as STF  # noqa: E402

STEP = 900_000
STEP_5M = 300_000
BASE = 1_800_000_000_000
PIVOT = 200.0


def _bar(t, o, h, l, c, v=1000.0):
    return [t, float(o), float(h), float(l), float(c), float(v)]


def _flip_bar(b, p=PIVOT):
    return [b[0], p - b[1], p - b[3], p - b[2], p - b[4], b[5]]


def _short_ticket(**over):
    d = dict(
        event_id="evt-t101-s",
        signal_id="hs|binance|TESTUSDT|15m",
        exchange="binance",
        symbol="TESTUSDT",
        tf="15m",
        step=STEP,
        side="short",
        pattern="hs",
        t1=BASE - 20 * STEP,
        y1=100.0,
        t2=BASE - 10 * STEP,
        y2=100.0,
        tb=BASE,
        rs_t=BASE - 5 * STEP,
        rs=103.0,
        stop=106.0,
        entry=100.0,
        tp1=94.0,
        tp2=90.0,
        delivered_ms=BASE,
        fib_ext={"1.0": 90.0, "1.272": 88.0, "1.618": 86.0},
        _disable_ltf_extreme_fetch=True,
        _retest_ltf_ok=True,
        row={"score100_summary_line": "形态 64/100｜量能 40/100｜RSI 20/50｜MACD 30/50", "score100_total": 154},
        score100_summary_line="形态 64/100｜量能 40/100｜RSI 20/50｜MACD 30/50",
        score100_total=154,
    )
    d.update(over)
    return d


def _long_ticket(**over):
    s = _short_ticket()
    d = dict(
        s,
        event_id="evt-t101-l",
        signal_id="ihs-long|binance|TESTUSDT|15m",
        side="long",
        pattern="ihs",
        y1=PIVOT - s["y1"],
        y2=PIVOT - s["y2"],
        stop=PIVOT - s["stop"],
        entry=PIVOT - s["entry"],
        tp1=PIVOT - s["tp1"],
        tp2=PIVOT - s["tp2"],
        rs=PIVOT - s["rs"],
        rs_low=PIVOT - s["rs"],
        head_low=PIVOT - 108.0,
        fib_ext={k: PIVOT - v for k, v in s["fib_ext"].items()},
        row={"side": "long", "pattern": "ihs", "score100_summary_line": s["score100_summary_line"], "score100_total": 154},
    )
    d.update(over)
    return d


def _left_bars_short(*, retest: bool):
    rows = [
        (100.2, 100.4, 99.4, 99.6),
        (99.6, 99.8, 98.0, 98.2),
        (98.2, 98.4, 97.5, 97.8),
        (97.8, 98.0, 97.0, 97.2),
        (97.2, 100.4, 97.1, 100.2) if retest else (97.2, 97.6, 96.8, 97.0),
    ]
    return [_bar(BASE + i * STEP, *ohlc) for i, ohlc in enumerate(rows)]


def _ok_ltf(*_a, **_kw):
    return {"ok": True, "score": 82, "reason_text": "LTF共振通过(82分)"}


# ---------------------------------------------------------------------------
# 1. first retest: never fire while price is still beyond official entry
# ---------------------------------------------------------------------------
def test_ihs_long_above_entry_without_retest_is_rejected_even_with_unmirrored_fib():
    x = _long_ticket()
    bars = [_flip_bar(b) for b in _left_bars_short(retest=False)]
    assert bars[-1][4] > x["entry"]
    ts = {
        "valid_break_confirmed": True,
        "valid_break_confirm_ms": BASE + 4 * STEP,
        "left_recorded": True,
        "wave1_fib618": {
            "rs_extreme": PIVOT - 103.0,
            "wave1_extreme": PIVOT - 97.0,
            "entry_618": PIVOT - 100.8,
            "entry_50": PIVOT - 100.2,
            "_unmirrored": True,
        },
    }
    cands = STF.evaluate_ticket(x, bars, 0, ts)
    assert "stage_first_retest_entry" not in [c.get("kind") for c in cands]
    assert not ts.get("first_retest_entry_hinted")


def test_short_below_entry_without_retest_is_rejected():
    x = _short_ticket()
    bars = _left_bars_short(retest=False)
    assert bars[-1][4] < x["entry"]
    ts = {
        "valid_break_confirmed": True,
        "valid_break_confirm_ms": BASE + 4 * STEP,
        "left_recorded": True,
        "wave1_fib618": {"entry_618": 100.8, "entry_50": 100.2, "rs_extreme": 103.0, "wave1_extreme": 97.0},
    }
    cands = STF.evaluate_ticket(x, bars, 0, ts)
    assert "stage_first_retest_entry" not in [c.get("kind") for c in cands]


def test_true_retest_into_entry_0618_with_ltf_confirm_passes_both_sides():
    ts_s = {
        "valid_break_confirmed": True,
        "valid_break_confirm_ms": BASE + 4 * STEP,
        "left_recorded": True,
        "wave1_fib618": {"entry_618": 100.8, "entry_50": 100.2, "rs_extreme": 103.0, "wave1_extreme": 97.0},
    }
    cs = STF.evaluate_ticket(_short_ticket(), _left_bars_short(retest=True), 0, ts_s)
    assert "stage_first_retest_entry" in [c.get("kind") for c in cs]

    ts_l = {
        "valid_break_confirmed": True,
        "valid_break_confirm_ms": BASE + 4 * STEP,
        "left_recorded": True,
        "wave1_fib618": {
            "rs_extreme": PIVOT - 103.0,
            "wave1_extreme": PIVOT - 97.0,
            "entry_618": PIVOT - 100.8,
            "entry_50": PIVOT - 100.2,
            "_unmirrored": True,
        },
    }
    cl = STF.evaluate_ticket(_long_ticket(), [_flip_bar(b) for b in _left_bars_short(retest=True)], 0, ts_l)
    assert "stage_first_retest_entry" in [c.get("kind") for c in cl]
    text = next(c["text"] for c in cl if c["kind"] == "stage_first_retest_entry")
    assert "首次回踩入场时机" in text


# ---------------------------------------------------------------------------
# 2. second entry: unentered tickets blocked; RR 0.81 rejected
# ---------------------------------------------------------------------------
def _retest_fail_bars_short():
    return [
        _bar(BASE - 2 * STEP, 102.0, 104.0, 101.0, 102.5),
        _bar(BASE - 1 * STEP, 102.5, 102.6, 100.2, 100.4),
        _bar(BASE + 0 * STEP, 100.4, 100.5, 98.8, 99.2),
        _bar(BASE + 1 * STEP, 99.2, 99.5, 98.5, 99.0),
        _bar(BASE + 2 * STEP, 99.0, 99.4, 98.4, 98.9),
        _bar(BASE + 3 * STEP, 98.9, 99.3, 98.2, 98.6),
        _bar(BASE + 4 * STEP, 98.6, 100.1, 98.5, 99.8, 400.0),
        _bar(BASE + 5 * STEP, 99.8, 99.9, 98.0, 98.1, 450.0),
    ]


def test_unentered_ticket_never_emits_second_entry_hint_both_sides():
    bars_s = _retest_fail_bars_short()
    ts_s = {"valid_break_confirmed": True, "left_recorded": True}
    ts_l = {"valid_break_confirmed": True, "left_recorded": True}
    with mock.patch.object(STF, "_ltf_gate_retest", side_effect=_ok_ltf):
        cs = STF.evaluate_ticket(_short_ticket(tp1=92.0, stop=105.5, rs=104.0), bars_s, BASE - STEP, ts_s)
        cl = STF.evaluate_ticket(
            _long_ticket(tp1=PIVOT - 92.0, stop=PIVOT - 105.5, rs=PIVOT - 104.0, rs_low=PIVOT - 104.0),
            [_flip_bar(b) for b in bars_s],
            BASE - STEP,
            ts_l,
        )
    assert "stage_second_entry_hint" not in [c.get("kind") for c in cs]
    assert "stage_second_entry_hint" not in [c.get("kind") for c in cl]
    assert not ts_s.get("second_entry_hinted")
    assert not ts_l.get("second_entry_hinted")


def test_second_entry_rr_081_is_rejected_both_sides():
    # close 98.1, stop 105.5, tp1 92.106 → RR ≈ 0.81
    bars_s = _retest_fail_bars_short()
    xs = _short_ticket(tp1=92.106, stop=105.5, rs=104.0, entry=100.0)
    xl = _long_ticket(tp1=PIVOT - 92.106, stop=PIVOT - 105.5, rs=PIVOT - 104.0, rs_low=PIVOT - 104.0, entry=100.0)
    rr = STF.standalone_rr_at(98.1, 105.5, 92.106)
    assert rr == pytest.approx(0.81, abs=0.01)
    ts_s = {"valid_break_confirmed": True, "first_entry_hinted": True, "first_entry_close_ms": BASE + 4 * STEP}
    ts_l = {"valid_break_confirmed": True, "first_entry_hinted": True, "first_entry_close_ms": BASE + 4 * STEP}
    with mock.patch.object(STF, "_ltf_gate_retest", side_effect=_ok_ltf):
        cs = STF.evaluate_ticket(xs, bars_s, BASE - STEP, ts_s)
        cl = STF.evaluate_ticket(xl, [_flip_bar(b) for b in bars_s], BASE - STEP, ts_l)
    assert "stage_second_entry_hint" not in [c.get("kind") for c in cs]
    assert "stage_second_entry_hint" not in [c.get("kind") for c in cl]


def test_second_entry_still_fires_when_entered_and_rr_ok():
    bars_s = _retest_fail_bars_short()
    xs = _short_ticket(tp1=90.0, stop=105.5, rs=104.0, entry=100.0)
    xl = _long_ticket(tp1=110.0, stop=94.5, rs=96.0, rs_low=96.0, entry=100.0, y1=100.0, y2=100.0)
    ts_s = {"valid_break_confirmed": True, "first_entry_hinted": True, "first_entry_close_ms": BASE + 4 * STEP}
    ts_l = {"valid_break_confirmed": True, "first_entry_hinted": True, "first_entry_close_ms": BASE + 4 * STEP}
    with mock.patch.object(STF, "_ltf_gate_retest", side_effect=_ok_ltf):
        cs = STF.evaluate_ticket(xs, bars_s, BASE - STEP, ts_s)
        cl = STF.evaluate_ticket(xl, [_flip_bar(b) for b in bars_s], BASE - STEP, ts_l)
    assert "stage_second_entry_hint" in [c.get("kind") for c in cs], [c.get("kind") for c in cs]
    assert "stage_second_entry_hint" in [c.get("kind") for c in cl], [c.get("kind") for c in cl]


# ---------------------------------------------------------------------------
# 3. LTF EMA > 25% deviation is dropped at every text/score entry
# ---------------------------------------------------------------------------
def _dirty_ema_bars(n=30, ema_px=6.11, last_px=4.83):
    bars = []
    for i in range(n - 1):
        bars.append(_bar(BASE + i * STEP_5M, ema_px, ema_px + 0.01, ema_px - 0.01, ema_px))
    bars.append(_bar(BASE + (n - 1) * STEP_5M, last_px, last_px + 0.01, last_px - 0.01, last_px))
    return bars


def test_dirty_ltf_ema_is_blank_at_every_entry():
    bars = _dirty_ema_bars()
    newest_first = list(reversed(bars))
    assert LIG.guard_ema(6.11, 4.83, name="EMA9") is None
    assert abs(6.11 - 4.83) / 4.83 > 0.25

    ind = STF.compute_ma_indicators(newest_first)
    assert ind is not None
    # BB20 stays near 6.11 after one 4.83 close and exceeds the 25% guard.
    assert ind["bb20"] is None
    line = STF.format_ltf_ma_evidence(_short_ticket(), ltf_bars=newest_first, side="short")
    assert "6.11" not in line
    assert "6.046" not in line
    # After the 4.83 print, slow EMAs can ease under 25%; the live dirty print
    # 6.11 vs 4.83 is still rejected by the raw guard, and BB20 stays blank.
    assert LIG.guard_ema(6.11, 4.83, name="EMA21") is None

    scored = EQ.score_indicators(newest_first, len(newest_first) - 1)
    joined = " ".join(scored[1])
    assert "6.11" not in joined

    first = EQ.score_first_entry(
        htf_bars=newest_first, complete_i=len(newest_first) - 1, neck=4.83,
        ltf_bundle={"5m": newest_first, "3m": newest_first},
    )
    blob = json.dumps(first, ensure_ascii=False)
    assert "6.11" not in blob

    # Live dirty print: EMA 6.11 vs last 4.83 is 26.5% and must be dropped.
    assert LIG.guard_ema(6.11, 4.83, name="EMA9") is None
    # After normalize, a still-dirty BB20/EMA print is blanked rather than echoed.
    assert "6.11" not in line


# ---------------------------------------------------------------------------
# 4. IHS high-vol warning kind and body share one direction
# ---------------------------------------------------------------------------
def _high_vol_bars_short():
    bars = [_bar(BASE - (20 - i) * STEP, 101.0, 101.2, 100.8, 101.0, 100.0) for i in range(20)]
    bars += [
        _bar(BASE + 0 * STEP, 100.4, 100.5, 98.8, 99.2, 100.0),
        _bar(BASE + 1 * STEP, 99.2, 99.6, 98.9, 99.4, 100.0),
        _bar(BASE + 2 * STEP, 99.4, 100.8, 99.3, 100.6, 400.0),  # rising + high volume
    ]
    return bars


def test_high_vol_warn_kind_and_body_agree_both_sides():
    xs = _short_ticket()
    xl = _long_ticket()
    ts_s = {"valid_break_confirmed": True, "first_entry_hinted": True}
    ts_l = {"valid_break_confirmed": True, "first_entry_hinted": True}
    cs = STF.evaluate_ticket(xs, _high_vol_bars_short(), BASE - STEP, ts_s)
    cl = STF.evaluate_ticket(xl, [_flip_bar(b) for b in _high_vol_bars_short()], BASE - STEP, ts_l)
    hs = [c for c in cs if c.get("kind") == "stage_high_vol_up_warn"]
    hl = [c for c in cl if c.get("kind") == "stage_high_vol_up_warn"]
    assert hs, [c.get("kind") for c in cs]
    assert hl, [c.get("kind") for c in cl]
    st = hs[0]["text"]
    lt = hl[0]["text"]
    assert "上升警示" in st and "下降警示" not in st
    assert "上升且成交量特别大" in st
    assert "下降警示" in lt and "上升警示" not in lt
    assert "下降且成交量特别大" in lt
    assert hl[0]["signals"][0]["status"] == "量能偏高的下降警示"
    assert hs[0]["signals"][0]["status"] == "量能偏高的上升警示"


# ---------------------------------------------------------------------------
# 5. IHS webhook keeps 100-score; chart header has angle/RR/wave/volume ratio
# ---------------------------------------------------------------------------
def test_ihs_webhook_keeps_score100_even_when_body_is_long():
    sig = {
        "score100_summary_line": "形态 64/100｜量能 40/100｜RSI 20/50｜MACD 30/50",
        "score100_total": 154,
        "notify_line": "概要：大周期首次突破颈线。\n" + ("很长的说明。" * 80),
        "notify_body": "概要：大周期首次突破颈线。\n" + ("很长的说明。" * 80),
    }
    out = ILN.attach_ihs_score100_text(sig)
    assert "100分评分" in out["notify_line"]
    assert "100分评分" in out["notify_body"]
    # Score sits near the front, so a tail cut cannot drop it.
    assert out["notify_body"].split("\n")[1].startswith("100分评分")
    prep = FBP.build_prep_text({
        "exchange": "binance", "symbol": "TAOUSDT", "side": "long", "pattern": "ihs",
        "neck": 167.5, "stop": 165.5, "target_1h": 171.8, "rr": 2.16,
        "score100_summary_line": sig["score100_summary_line"],
    })
    assert "100分评分" in prep


def test_ihs_chart_header_contains_angle_rr_wave_and_volume_ratio():
    row = {
        "exchange": "币安",
        "symbol": "TAOUSDT",
        "neck_standard_angle_deg": -1.5,
        "rr": 2.16,
        "wave_case": "情形甲",
        "intra_leg_legs": {
            "左肩↓": {"text": "左肩↓ 1.0万"},
            "头↓": {"text": "头↓ 1.3万（1 : 1.30）"},
        },
    }
    chip = RIC.ihs_decision_bar_text(row, "15m")
    assert "夹角 -1.5°" in chip
    assert "盈亏比 2.16" in chip
    assert "五浪 情形甲" in chip
    assert "量能几比几" in chip
    src = (HERE / "render_ihs_long_chart.py").read_text(encoding="utf-8")
    assert "ihs_decision_bar_text" in src
    assert "ihs_decision_bar" in src


# ---------------------------------------------------------------------------
# 6. Cross-workflow idempotency: stable keys, remote union, no dropped keys
# ---------------------------------------------------------------------------
def _phys_row(bar_open_ms, kind, notification_id, wake_key):
    return {
        "exchange": "binance",
        "symbol": "ETCUSDT",
        "timeframe": "15m",
        "side": "long",
        "pattern": "ihs",
        "signal_id": "ihs-long|binance|ETCUSDT|15m",
        "H_time": "1797884100000",
        "tb": "1797905700000",
        "rs_t": "1797903000000",
        "kind": kind,
        "bar_open_ms": bar_open_ms,
        "notification_id": notification_id,
        "wake_key": wake_key,
        "_key": wake_key,
    }


def test_once_kind_keys_do_not_drift_with_scan_bar():
    a = {"kind": "stage_first_retest_entry", "signals": [_phys_row(1797908400000, "stage_first_retest_entry", "nid-1", "wake-1")]}
    b = {"kind": "stage_first_retest_entry", "signals": [_phys_row(1797909300000, "stage_first_retest_entry", "nid-1", "wake-1")]}
    assert NI.keys_from_payload(a) == NI.keys_from_payload(b)
    assert NI.keys_from_payload(a)[0].endswith("|stage_first_retest_entry")
    warn_a = {"kind": "stage_high_vol_up_warn", "signals": [_phys_row(1797908400000, "stage_high_vol_up_warn", "nid-w", "wake-w")]}
    warn_b = {"kind": "stage_high_vol_up_warn", "signals": [_phys_row(1797909300000, "stage_high_vol_up_warn", "nid-w", "wake-w")]}
    assert NI.keys_from_payload(warn_a) != NI.keys_from_payload(warn_b)


def test_scan_chain_blocks_resend_after_stage_watch_wrote_earlier_bar(tmp_path, monkeypatch):
    path = tmp_path / "notify_idempotency.json"
    monkeypatch.setenv("HS_NOTIFY_IDEMPOTENCY_PATH", str(path))
    watch_payload = {
        "kind": "stage_first_retest_entry",
        "notification_id": "notification-1a89c7d610696bac679e96c8b25099fc",
        "_key": "stage|stage_first_retest_entry|06486caad8a29e59331246f3",
        "signals": [_phys_row(
            1797908400000, "stage_first_retest_entry",
            "notification-1a89c7d610696bac679e96c8b25099fc",
            "stage|stage_first_retest_entry|06486caad8a29e59331246f3",
        )],
    }
    NI.mark_payload_sent(watch_payload, path=path)
    chain_payload = {
        "kind": "stage_first_retest_entry",
        "notification_id": "notification-1a89c7d610696bac679e96c8b25099fc",
        "_key": "stage|stage_first_retest_entry|06486caad8a29e59331246f3",
        "signals": [_phys_row(
            1797909300000, "stage_first_retest_entry",
            "notification-1a89c7d610696bac679e96c8b25099fc",
            "stage|stage_first_retest_entry|06486caad8a29e59331246f3",
        )],
    }
    assert NI.payload_already_sent(chain_payload, path) is True

    second = {
        "kind": "stage_second_entry_hint",
        "notification_id": "notification-8046c8940635cbbf1a6283551b6c4460",
        "_key": "stage|stage_second_entry_hint|0ef9ac0a6e5a4a453e849084",
        "signals": [_phys_row(
            1797908400000, "stage_second_entry_hint",
            "notification-8046c8940635cbbf1a6283551b6c4460",
            "stage|stage_second_entry_hint|0ef9ac0a6e5a4a453e849084",
        )],
    }
    NI.mark_payload_sent(second, path=path)
    second_later = dict(second)
    second_later["signals"] = [_phys_row(
        1797909300000, "stage_second_entry_hint",
        "notification-8046c8940635cbbf1a6283551b6c4460",
        "stage|stage_second_entry_hint|0ef9ac0a6e5a4a453e849084",
    )]
    assert NI.payload_already_sent(second_later, path) is True


def _kind_payload(kind, bar_open_ms, nid, wake):
    return {
        "kind": kind,
        "notification_id": nid,
        "_key": wake,
        "signals": [_phys_row(bar_open_ms, kind, nid, wake)],
    }


def test_stable_phys_kind_key_only_blocks_once_kinds_across_bars(tmp_path, monkeypatch):
    """Bar-repeating kinds must not be blocked on a later candle; once-kinds must."""
    path = tmp_path / "notify_idempotency.json"
    monkeypatch.setenv("HS_NOTIFY_IDEMPOTENCY_PATH", str(path))
    bar1, bar2 = 1797908400000, 1797909300000

    for kind in ("stage_high_vol_up_warn", "stage_trail_stop_hint"):
        assert kind not in NI.ONCE_KINDS
        NI.mark_payload_sent(_kind_payload(kind, bar1, f"nid-{kind}-1", f"wake-{kind}-1"), path=path)
        later = _kind_payload(kind, bar2, f"nid-{kind}-2", f"wake-{kind}-2")
        assert NI.payload_already_sent(later, path) is False, kind
        same_bar = _kind_payload(kind, bar1, f"nid-{kind}-1b", f"wake-{kind}-1b")
        assert NI.payload_already_sent(same_bar, path) is True, kind
        assert NI.stable_key(NI.physical_key_of(later["signals"][0]), kind) not in NI.identity_keys_from_payload(later)

    for kind in (
        "stage_first_entry_hint",
        "stage_first_retest_entry",
        "stage_second_entry_hint",
        "first_break_prep",
    ):
        assert kind in NI.ONCE_KINDS
        NI.mark_payload_sent(_kind_payload(kind, bar1, f"nid-{kind}-1", f"wake-{kind}-1"), path=path)
        later = _kind_payload(kind, bar2, f"nid-{kind}-2", f"wake-{kind}-2")
        assert NI.payload_already_sent(later, path) is True, kind
        assert NI.stable_key(NI.physical_key_of(later["signals"][0]), kind) in NI.identity_keys_from_payload(later)


def test_union_merge_keeps_both_workflow_keys(tmp_path):
    local = {
        "version": 1,
        "entries": {
            "scan-chain-1115": {"at_ms": 2_000_000_000_100, "key": "scan-chain-1115"},
            "shared": {"at_ms": 2_000_000_000_100, "key": "shared"},
        },
    }
    remote = {
        "version": 1,
        "entries": {
            "stage-watch-1100": {"at_ms": 2_000_000_000_000, "key": "stage-watch-1100"},
            "shared": {"at_ms": 2_000_000_000_000, "key": "shared"},
        },
    }
    merged = NI.union_remote_keys(local, remote)
    assert set(merged["entries"]) == {"scan-chain-1115", "stage-watch-1100", "shared"}
    local_p = tmp_path / "local.json"
    remote_p = tmp_path / "remote.json"
    local_p.write_text(json.dumps(local), encoding="utf-8")
    remote_p.write_text(json.dumps(remote), encoding="utf-8")
    NI.merge_files(local_p, remote_p)
    kept = json.loads(local_p.read_text(encoding="utf-8"))
    assert set(kept["entries"]) == {"scan-chain-1115", "stage-watch-1100", "shared"}


def test_scan_chain_workflow_syncs_ledger_before_send_and_remerge_after_rebase():
    chain = (ROOT / ".github/workflows/scan_chain.yml").read_text(encoding="utf-8")
    assert "notify_idempotency.py sync-remote" in chain
    assert chain.count("notify_idempotency.py merge") >= 2
    assert "local_notify_idempotency.snapshot.json" in chain
    assert 'HS_PUSH_DISABLED: "1"' in (ROOT / ".github/workflows/scan.yml").read_text(encoding="utf-8")
