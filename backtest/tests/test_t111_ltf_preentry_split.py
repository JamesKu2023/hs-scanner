"""T-111 / PR #27: full-timeframe LTF pre-entry window + 40/60 micro-concession split.

Covers 15m→5m, 1H→15m, 4H→1H and strict long/short mirror invariance.
Candidate thresholds are 未验证候选参数. Tests passing is not a profitability proof.
Notify-only: never places orders. Frozen gates are not changed.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parent
for _p in (str(HERE), str(ROOT / "research"), str(ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import ltf_preentry_split as LPS  # noqa: E402
import first_break_prep as FBP  # noqa: E402
import notify_guard as NG  # noqa: E402
import stage_tracking_followup as STF  # noqa: E402
import same_hr_ls as SHLS  # noqa: E402
import ihs_same_hr_ls as ISHLS  # noqa: E402
import neck_slope_priority as NSP  # noqa: E402
import ihs_notify_gate as IHG  # noqa: E402

TF_STEP = {"15m": 900_000, "1h": 3_600_000, "4h": 14_400_000}
LTF_STEP = {"15m": 300_000, "1h": 900_000, "4h": 3_600_000}
T0 = 1_797_600_000_000
PIVOT = 200.0
NECK = 100.0
STOP_S = 110.0
TP_S = 90.0
# RR=1.0 ceiling = (110+90)/2 = 100.0


def _bar(t, o, h, l, c, v=1000.0):
    return [int(t), float(o), float(h), float(l), float(c), float(v)]


def _flip_bar(b, pivot=PIVOT):
    return [b[0], pivot - b[1], pivot - b[3], pivot - b[2], pivot - b[4], b[5]]


def _htf_pre(tf, n=22, px=101.0):
    step = TF_STEP[tf]
    return [_bar(T0 - (n - i) * step, px, px + 0.4, px - 0.4, px, 1000.0) for i in range(n)]


def _ltf_hist(tf, n=22, px=101.0):
    step = LTF_STEP[tf]
    return [_bar(T0 - (n - i) * step, px, px + 0.2, px - 0.2, px, 1000.0) for i in range(n)]


def _ticket(tf, side, **extra):
    step = TF_STEP[tf]
    tk = dict(
        event_id=f"evt-t111-{tf}-{side}",
        signal_id=f"sig-t111-{tf}-{side}",
        exchange="okx",
        symbol="TEST-USDT-SWAP",
        tf=tf,
        step=step,
        t1=T0 - 10 * step,
        y1=NECK,
        t2=T0 - 2 * step,
        y2=NECK,
        tb=T0,
        rs_t=T0 - 2 * step,
        delivered_ms=T0,
        neck=NECK,
        row={},
    )
    if side == "short":
        tk.update(side="short", pattern="hs", stop=STOP_S, rs=108.0, entry=NECK, tp1=TP_S, tp2=85.0,
                  fib_ext={"1.0": TP_S, "1.272": 87.28, "1.618": 83.82})
        tk["row"] = {"exchange": "okx", "symbol": "TEST-USDT-SWAP", "stop": STOP_S,
                     "official_entry": NECK, "target_1h": TP_S, "side": "short"}
    else:
        tk.update(side="long", pattern="ihs", stop=PIVOT - STOP_S, rs=PIVOT - 108.0,
                  rs_low=PIVOT - 108.0, entry=PIVOT - NECK, tp1=PIVOT - TP_S, tp2=PIVOT - 85.0,
                  y1=PIVOT - NECK, y2=PIVOT - NECK, neck=PIVOT - NECK,
                  fib_ext={"1.0": PIVOT - TP_S, "1.272": PIVOT - 87.28, "1.618": PIVOT - 83.82})
        tk["row"] = {"exchange": "okx", "symbol": "TEST-USDT-SWAP", "stop": tk["stop"],
                     "official_entry": tk["entry"], "target_1h": tk["tp1"], "side": "long",
                     "pattern": "ihs"}
    tk.update(extra)
    return tk


def _eval(tf, side, htf_post, ltf=None, ts=None, extra=None):
    x = _ticket(tf, side, **(extra or {}))
    bars = _htf_pre(tf) + [_bar(T0 + i * TF_STEP[tf], *r) for i, r in enumerate(htf_post)]
    if ltf is not None:
        x["_ltf_bars"] = _ltf_hist(tf) + [_bar(T0 + i * LTF_STEP[tf], *r) for i, r in enumerate(ltf)]
        x["_ltf_extreme_bars"] = x["_ltf_bars"]
    if side == "long":
        bars = [_flip_bar(b) for b in bars]
        if x.get("_ltf_bars"):
            x["_ltf_bars"] = [_flip_bar(b) for b in x["_ltf_bars"]]
            x["_ltf_extreme_bars"] = x["_ltf_bars"]
        # HTF pre for long should also be flipped: _htf_pre used unflipped then we flipped all bars.
    ts = ts if ts is not None else {}
    cands = STF.evaluate_ticket(x, bars, 0, ts)
    try:
        import notify_rr_text as RRT
        cands = RRT.annotate_stage_candidates(x, bars, ts, cands)
    except Exception:
        pass
    return cands, ts, x


# --------------------------------------------------------------------------- geometry
@pytest.mark.parametrize("tf", ["15m", "1h", "4h"])
def test_tf_pairs_match_existing_ltf_map(tf):
    ltf, ltf_step, htf_step = LPS.ltf_pair(tf)
    assert (ltf, ltf_step) == STF.EXTREME_LTF_MAP[tf]
    assert htf_step == TF_STEP[tf]


def test_dynamic_neckline_extension_and_rr_ceiling():
    nk = LPS.neck_at_time(0, 100.0, 10, 90.0, 5)
    assert nk == pytest.approx(95.0)
    assert LPS.rr_one_price(110.0, 90.0) == pytest.approx(100.0)
    assert LPS.rr_one_price(90.0, 110.0) == pytest.approx(100.0)


@pytest.mark.parametrize("side,neck,stop,tp1", [
    ("short", 100.0, 110.0, 90.0),
    ("long", 100.0, 90.0, 110.0),
])
def test_micro_concession_zone_is_2_to_5_pct_stop_distance(side, neck, stop, tp1):
    z = LPS.micro_concession_zone(side=side, neck=neck, stop=stop, entry=neck)
    dist = abs(stop - neck)
    assert z["ok"] is True
    assert z["param_mark"] == "未验证候选参数"
    width = abs(z["zone_far"] - z["zone_near"])
    assert width == pytest.approx(0.03 * dist)
    if side == "short":
        assert z["zone_hi"] < neck
        assert neck - z["zone_hi"] == pytest.approx(0.02 * dist)
        assert neck - z["zone_lo"] == pytest.approx(0.05 * dist)
    else:
        assert z["zone_lo"] > neck
        assert z["zone_lo"] - neck == pytest.approx(0.02 * dist)
        assert z["zone_hi"] - neck == pytest.approx(0.05 * dist)


def test_micro_concession_long_short_mirror():
    zs = LPS.micro_concession_zone(side="short", neck=100.0, stop=110.0, entry=100.0)
    zl = LPS.micro_concession_zone(side="long", neck=100.0, stop=90.0, entry=100.0)
    assert zs["zone_near"] == pytest.approx(PIVOT - zl["zone_near"])
    assert zs["zone_far"] == pytest.approx(PIVOT - zl["zone_far"])
    assert zs["limit_ref"] == pytest.approx(PIVOT - zl["limit_ref"])


# --------------------------------------------------------------------------- trigger vs wick
def _firm_short(t, close=98.6, vol=2000.0):
    # bearish real body, close firmly below neck 100
    return _bar(t, 99.6, 99.7, close - 0.1, close, vol)


def _wick_short(t):
    # wick pierces neck but close stays inside / above
    return _bar(t, 100.4, 100.6, 99.2, 100.3, 2500.0)


def test_ltf_two_bar_high_volume_body_triggers_single_wick_does_not():
    hist = _ltf_hist("15m")
    neck_fn = lambda t: NECK
    wick_seq = hist + [_wick_short(T0), _wick_short(T0 + 300_000)]
    assert LPS.find_ltf_two_bar_trigger(wick_seq, side="short", neck_fn=neck_fn, start_ms=T0) is None
    one = hist + [_firm_short(T0), _wick_short(T0 + 300_000)]
    assert LPS.find_ltf_two_bar_trigger(one, side="short", neck_fn=neck_fn, start_ms=T0) is None
    two = hist + [_firm_short(T0), _firm_short(T0 + 300_000, close=98.4)]
    hit = LPS.find_ltf_two_bar_trigger(two, side="short", neck_fn=neck_fn, start_ms=T0)
    assert hit is not None and hit["trigger"] == "ltf_two_bar_body"


def test_ltf_two_bar_long_mirror():
    hist = [_flip_bar(b) for b in _ltf_hist("15m")]
    neck_l = PIVOT - NECK
    neck_fn = lambda t: neck_l
    firm1 = _flip_bar(_firm_short(T0))
    firm2 = _flip_bar(_firm_short(T0 + 300_000, close=98.4))
    wick = _flip_bar(_wick_short(T0))
    assert LPS.find_ltf_two_bar_trigger(hist + [wick, wick], side="long", neck_fn=neck_fn, start_ms=T0) is None
    hit = LPS.find_ltf_two_bar_trigger(hist + [firm1, firm2], side="long", neck_fn=neck_fn, start_ms=T0)
    assert hit is not None


@pytest.mark.parametrize("tf", ["15m", "1h", "4h"])
@pytest.mark.parametrize("side", ["short", "long"])
def test_htf_first_close_opens_window_without_waiting_three_closes(tf, side):
    # Only the break bar itself; not 3 HTF closes.
    if side == "short":
        post = [(100.4, 100.5, 98.0, 98.6, 1800.0)]
    else:
        post = [(100.4, 100.5, 98.0, 98.6, 1800.0)]
    cands, ts, x = _eval(tf, side, post)
    kinds = [c.get("kind") for c in cands]
    assert LPS.KIND_WINDOW in kinds, kinds
    assert "stage_first_entry_hint" not in kinds
    assert ts.get("ltf_preentry_window_open") is True
    assert ts.get("valid_break_confirmed") is not True
    snap = ts.get("ltf_preentry_snapshot") or {}
    assert snap.get("official_stop") == pytest.approx(x["stop"])
    assert snap.get("never_ltf_narrow_stop") is not False
    win = [c for c in cands if c.get("kind") == LPS.KIND_WINDOW][0]
    text = win.get("text") or ""
    assert "只通知不下单" in text
    assert "未验证候选参数" in text
    assert "40/60" in text
    assert "官方止损" in text
    assert NG.audit_notification_text(text, LPS.KIND_WINDOW) == []


def test_plan_b_red_card_blocks_window():
    post = [(100.4, 100.5, 98.0, 98.6, 1800.0)]
    extra = {"htf_strict_blocked": True, "row": {"htf_strict_blocked": True, "stop": STOP_S,
                                                "official_entry": NECK, "target_1h": TP_S}}
    cands, ts, _x = _eval("15m", "short", post, extra=extra)
    assert LPS.KIND_WINDOW not in [c.get("kind") for c in cands]
    assert ts.get("ltf_preentry_window_open") is not True


# --------------------------------------------------------------------------- no-chase guards
def test_rr_ceiling_and_deviation_and_fib_forbid_chase():
    ceil = LPS.rr_one_price(STOP_S, TP_S)
    g1 = LPS.no_chase_guard(side="short", price=ceil - 0.2, neck=NECK, stop=STOP_S, tp1=TP_S, entry=NECK)
    assert g1["forbid_chase"] is True and "rr_ceiling" in g1["reasons"]
    # 15% of stop distance 10 = 1.5; price 98.4 is only 1.6 below neck → >15%
    g2 = LPS.no_chase_guard(side="short", price=98.4, neck=NECK, stop=STOP_S, tp1=TP_S, entry=NECK)
    assert g2["forbid_chase"] is True and "deviation_gt_15pct" in g2["reasons"]
    g3 = LPS.no_chase_guard(side="short", price=99.7, neck=NECK, stop=STOP_S, tp1=TP_S,
                            fib10=99.8, reached_fib10=True, entry=NECK)
    assert g3["forbid_chase"] is True and "fib10" in g3["reasons"]
    # long mirrors
    g1l = LPS.no_chase_guard(side="long", price=PIVOT - (ceil - 0.2), neck=PIVOT - NECK,
                             stop=PIVOT - STOP_S, tp1=PIVOT - TP_S, entry=PIVOT - NECK)
    assert g1l["forbid_chase"] is True and "rr_ceiling" in g1l["reasons"]
    g2l = LPS.no_chase_guard(side="long", price=PIVOT - 98.4, neck=PIVOT - NECK,
                             stop=PIVOT - STOP_S, tp1=PIVOT - TP_S, entry=PIVOT - NECK)
    assert "deviation_gt_15pct" in g2l["reasons"]


def test_near_neck_inside_concession_does_not_forbid_for_deviation():
    z = LPS.micro_concession_zone(side="short", neck=NECK, stop=STOP_S, entry=NECK)
    px = z["limit_ref"]
    g = LPS.no_chase_guard(side="short", price=px, neck=NECK, stop=STOP_S, tp1=TP_S, entry=NECK)
    assert "deviation_gt_15pct" not in g["reasons"]
    assert LPS.price_in_concession_zone(px, z)


# --------------------------------------------------------------------------- 40/60 + risk + leverage
def test_split_default_40_60_and_plan_b_caps_and_leverage_buffer():
    s = LPS.split_plan(tf="15m", side="short", neck=NECK, stop=STOP_S, tp1=TP_S,
                       entry_ref=99.65, yellow=False, tailwind=True)
    assert s["tranche1_frac"] == pytest.approx(0.40)
    assert s["tranche2_frac"] == pytest.approx(0.60)
    assert s["total_u"] == pytest.approx(10.0)
    assert s["tranche1_u"] + s["tranche2_u"] == pytest.approx(10.0)
    assert s["places_orders"] is False
    assert s["official_stop_locked"] is True
    lev = s["leverage"]
    assert lev["ok"] is True
    assert lev["leverage"] >= 1
    assert lev["liq_multiple"] + 1e-9 >= 1.25
    y = LPS.split_plan(tf="1h", side="long", neck=100.0, stop=90.0, tp1=110.0,
                       entry_ref=100.35, yellow=True, tailwind=False)
    assert y["total_u"] == pytest.approx(5.0)
    assert y["budget"]["basis"] == "plan_b_yellow"
    # 4H tailwind still capped at 10U because 10 < tier 50
    t = LPS.risk_budget_u(tf="4h", yellow=False, tailwind=True)
    assert t["total_u"] == pytest.approx(10.0)
    y4 = LPS.risk_budget_u(tf="4h", yellow=True, tailwind=False)
    assert y4["total_u"] == pytest.approx(5.0)


def test_stop_never_switches_to_ltf_narrow_stop():
    snap = LPS.evaluate_preentry(
        tf="15m", side="short", neck=NECK, stop=STOP_S, tp1=TP_S, entry=NECK, price=99.6,
        htf_bars=_htf_pre("15m") + [_bar(T0, 100.4, 100.5, 98.0, 98.6, 1800.0)],
        tb_ms=T0, t1=T0 - 10 * TF_STEP["15m"], y1=NECK, t2=T0 - 2 * TF_STEP["15m"], y2=NECK,
    )
    assert snap["official_stop"] == STOP_S
    assert snap["official_stop_locked"] is True
    assert snap["split"]["official_stop"] == STOP_S
    assert snap["stop_formula"] == "RS ± 0.5×ATR"


# --------------------------------------------------------------------------- reclaim cancel
def test_ltf_high_volume_body_reclaim_cancels_immediately():
    hist = _ltf_hist("15m")
    neck_fn = lambda t: NECK
    reclaim = _bar(T0 + 600_000, 99.2, 100.8, 99.1, 100.6, 2500.0)  # bullish body close back above neck
    hit = LPS.find_ltf_reclaim_cancel(hist + [_firm_short(T0), _firm_short(T0 + 300_000), reclaim],
                                      side="short", neck_fn=neck_fn, start_ms=T0)
    assert hit is not None and hit["reason"] == "ltf_body_reclaim"
    # long mirror: bearish body close back below neck
    reclaim_l = _flip_bar(reclaim)
    hit_l = LPS.find_ltf_reclaim_cancel(
        [_flip_bar(b) for b in hist] + [_flip_bar(_firm_short(T0)), _flip_bar(_firm_short(T0 + 300_000)), reclaim_l],
        side="long", neck_fn=lambda t: PIVOT - NECK, start_ms=T0,
    )
    assert hit_l is not None


@pytest.mark.parametrize("side", ["short", "long"])
def test_stage_tracking_emits_cancel_on_ltf_reclaim(side):
    post = [(100.4, 100.5, 98.0, 98.6, 1800.0)]
    ltf = [
        (99.6, 99.7, 98.5, 98.6, 2000.0),
        (98.6, 98.7, 98.3, 98.4, 2100.0),
        (99.2, 100.8, 99.1, 100.6, 2500.0),
    ]
    ts = {}
    cands1, ts, _x = _eval("15m", side, post, ltf=ltf[:2], ts=ts)
    assert LPS.KIND_WINDOW in [c.get("kind") for c in cands1]
    cands2, ts, _x = _eval("15m", side, post, ltf=ltf, ts=ts)
    assert LPS.KIND_CANCEL in [c.get("kind") for c in cands2]
    assert ts.get("ltf_preentry_cancelled") is True
    cancel = [c for c in cands2 if c.get("kind") == LPS.KIND_CANCEL][0]
    assert "只通知不下单" in (cancel.get("text") or "")
    assert NG.audit_notification_text(cancel.get("text") or "", LPS.KIND_CANCEL) == []


def test_fib10_and_timeout_cancel_remaining_tranche():
    snap = LPS.evaluate_preentry(
        tf="15m", side="short", neck=NECK, stop=STOP_S, tp1=TP_S, entry=NECK, price=99.6,
        fib10=90.0, reached_fib10=True,
        htf_bars=_htf_pre("15m") + [_bar(T0, 100.4, 100.5, 98.0, 98.6, 1800.0)],
        tb_ms=T0,
    )
    assert snap["cancel_reason"] == "fib10"
    snap2 = LPS.evaluate_preentry(
        tf="15m", side="short", neck=NECK, stop=STOP_S, tp1=TP_S, entry=NECK, price=99.6,
        htf_bars=_htf_pre("15m") + [_bar(T0, 100.4, 100.5, 98.0, 98.6, 1800.0)],
        tb_ms=T0, window_open_ms=T0, now_ms=T0 + LPS.WINDOW_TIMEOUT_HTF_BARS * TF_STEP["15m"],
    )
    assert snap2["cancel_reason"] == "window_timeout"


# --------------------------------------------------------------------------- mirror invariance of full snapshot
def test_full_snapshot_long_short_mirror_invariance():
    htf_s = _htf_pre("1h") + [_bar(T0, 100.4, 100.5, 98.0, 98.6, 1800.0)]
    ltf_s = _ltf_hist("1h") + [_firm_short(T0), _firm_short(T0 + 900_000, 98.4)]
    snap_s = LPS.evaluate_preentry(
        tf="1h", side="short", neck=NECK, stop=STOP_S, tp1=TP_S, entry=NECK, price=98.6,
        htf_bars=htf_s, ltf_bars=ltf_s, tb_ms=T0,
        t1=T0 - 10 * TF_STEP["1h"], y1=NECK, t2=T0 - 2 * TF_STEP["1h"], y2=NECK,
        row={"htf_supports_short": True},
    )
    htf_l = [_flip_bar(b) for b in htf_s]
    ltf_l = [_flip_bar(b) for b in ltf_s]
    snap_l = LPS.evaluate_preentry(
        tf="1h", side="long", neck=PIVOT - NECK, stop=PIVOT - STOP_S, tp1=PIVOT - TP_S,
        entry=PIVOT - NECK, price=PIVOT - 98.6,
        htf_bars=htf_l, ltf_bars=ltf_l, tb_ms=T0,
        t1=T0 - 10 * TF_STEP["1h"], y1=PIVOT - NECK, t2=T0 - 2 * TF_STEP["1h"], y2=PIVOT - NECK,
        row={"htf_supports_long": True},
    )
    flipped = LPS.flip_snapshot_prices(snap_s, PIVOT)
    assert snap_l["dynamic_neck"] == pytest.approx(flipped["dynamic_neck"])
    assert snap_l["official_stop"] == pytest.approx(flipped["official_stop"])
    assert snap_l["rr_ceiling"] == pytest.approx(flipped["rr_ceiling"])
    assert snap_l["micro_concession"]["limit_ref"] == pytest.approx(flipped["micro_concession"]["limit_ref"])
    assert snap_l["split"]["total_u"] == snap_s["split"]["total_u"]
    assert snap_l["trigger"] == snap_s["trigger"]
    assert snap_l["window_open"] == snap_s["window_open"]
    assert snap_l["forbid_chase"] == snap_s["forbid_chase"]


# --------------------------------------------------------------------------- notify / prep / frozen gates
def test_first_break_prep_keeps_wording_contract_and_adds_split_fields():
    row = {
        "exchange": "binance", "symbol": "AAAUSDT", "timeframe": "15m", "side": "short",
        "neck": 100, "official_entry": 100, "stop": 104, "target_1h": 94, "rr": 1.5,
        "t1": T0 - 1000, "y1": 100, "t2": T0, "y2": 100, "tb": T0, "tf": "15m",
    }
    payload = FBP.build_prep_payload(row)
    text = payload["text"]
    assert "未满 3 根确认，仅备挂颈线/0.50/0.618 观察，不追市价" in text
    assert "不追空" in text
    assert "盈亏比 1.50" in text
    assert "只通知不下单" in text
    assert "未验证候选参数" in text
    assert "40/60" in text
    sig = payload["signals"][0]
    assert sig.get("ltf_preentry_rr_ceiling") is not None
    assert isinstance(sig.get("ltf_preentry_split"), dict)
    assert sig["ltf_preentry_split"]["places_orders"] is False
    assert NG.audit_notification_text(text, "first_break_prep") == []
    long = dict(row, side="long", pattern="ihs", symbol="BBBUSDT", stop=96, target_1h=106,
                official_entry=100, neck=100)
    ltxt = FBP.build_prep_text(long)
    assert "倒头肩做多" in ltxt and "不追多" in ltxt
    assert FBP.is_15m({"timeframe": "15m"})
    assert not FBP.is_15m({"timeframe": "1h"})


def test_frozen_hard_gates_untouched():
    assert float(SHLS.RR_MIN) == 1.0 and float(ISHLS.RR_MIN) == 1.0
    assert float(SHLS.STOP_ATR) == 0.5 and float(ISHLS.STOP_ATR) == 0.5
    assert tuple(float(v) for v in NSP.NECK_STANDARD_ANGLE_BAND) == (-6.0, 9.0)
    assert tuple(float(v) for v in IHG.NECK_STANDARD_ANGLE_BAND) == (-9.0, 6.0)
    assert STF.T87_HTF_CONFIRM_N == {"15m": 3, "1h": 3}


def test_notify_only_no_order_placement_wording():
    lines = LPS.format_notify_lines(LPS.evaluate_preentry(
        tf="4h", side="short", neck=NECK, stop=STOP_S, tp1=TP_S, entry=NECK, price=99.7,
        htf_bars=[_bar(T0, 100.4, 100.5, 98.0, 98.6, 1800.0)], tb_ms=T0,
    ))
    blob = "\n".join(lines)
    assert "只通知不下单" in blob
    assert "下单成功" not in blob
    assert "稳赚" not in blob
