"""T-82 防回归：实盘样本回归。

- DOT OKX / 币安 1H（12-23 ~ 12-26）僵尸结构：扫描识别已有规则：右肩后出现更高高点即丢弃；预备池续评须复查同一规则；
- GRAM OKX 1H 左肩起点 = 颈线向左首次相交，左 14 根；
- ARBUSDT 币安 15m 左肩起点 = 05:30 颈线首次触碰棒，左 5 根（不再是左 2 根）。
"""
from __future__ import annotations

import copy
import json
import sys
from pathlib import Path

import pandas as pd

BT = Path(__file__).resolve().parents[1]
if str(BT) not in sys.path:
    sys.path.insert(0, str(BT))

import chart_payload_spec as CPS
import first_break_prep as FBP
import prebreak_watch_pool as PWP
import volume_score_annotate as VSA

FIX = Path(__file__).resolve().parent / "fixtures"


def _load(name):
    d = json.loads((FIX / f"t82_{name}.json").read_text())
    df = pd.DataFrame(d["bars"], columns=d["columns"])
    df["open_time"] = df["open_time"].astype("int64")
    df["dt"] = pd.to_datetime(df["open_time"], unit="ms", utc=True)
    p = d["payload"]
    sig = copy.deepcopy(p["signals"][0])
    spec = sig.get("chart_spec") or p.get("chart_spec")
    return df, sig, spec


def _bj(df, i):
    return df["dt"].iloc[int(i)].tz_convert("Asia/Shanghai").strftime("%m-%d %H:%M")


def _aligned(sig, df):
    prep = copy.deepcopy(sig)
    FBP.align_prep_row_to_df(prep, df)
    return prep


def _resolved(df, spec):
    row = CPS.resolve_indices(spec, df)
    row.setdefault("side", spec.get("side"))
    return row


def test_dot_okx_1h_zombie_structure_invalidated_by_post_rs_pierce():
    df, sig, spec = _load("dot_okx_1h")
    row = _resolved(df, spec)
    prep = copy.deepcopy(sig)
    FBP.align_prep_row_to_df(prep, df)
    assert PWP.post_rs_extreme_broken(prep, df, side="short") is True
    # 12-25 14:00 收盘时右肩后尚无更高高点，扫描仍识别；15:00 起扫描已丢弃。
    bj = df["dt"].dt.tz_convert("Asia/Shanghai").dt.strftime("%m-%d %H:%M")
    i14 = int(df.index[bj == "12-25 14:00"][0])
    i15 = int(df.index[bj == "12-25 15:00"][0])
    assert PWP.post_rs_extreme_broken(prep, df.iloc[: i14 + 1], side="short") is False
    assert PWP.post_rs_extreme_broken(prep, df.iloc[: i15 + 1], side="short") is True


def test_dot_binance_1h_zombie_structure_invalidated_by_post_rs_pierce():
    df, sig, spec = _load("dot_binance_1h")
    row = _resolved(df, spec)
    assert PWP.post_rs_extreme_broken(_aligned(sig, df), df, side="short") is True


def test_dot_okx_1h_left_origin_fixed_even_though_culled():
    df, sig, spec = _load("dot_okx_1h")
    row = _resolved(df, spec)
    adv = VSA.preferred_adv(VSA.volumes_for_row(df, row))
    assert adv["time_span"]["span_left"] == 20


def test_gram_okx_1h_left_origin_14_and_not_pierced():
    df, sig, spec = _load("gram_okx_1h")
    row = _resolved(df, spec)
    adv = VSA.preferred_adv(VSA.volumes_for_row(df, row))
    assert adv["time_span"]["span_left"] == 14
    assert PWP.post_rs_extreme_broken(_aligned(sig, df), df, side="short") is False


def test_arb_binance_15m_left_origin_at_0530():
    df, sig, spec = _load("arb_binance_15m")
    row = _resolved(df, spec)
    adv = VSA.preferred_adv(VSA.volumes_for_row(df, row))
    assert _bj(df, adv["p0"]) == "12-26 05:30"
    assert adv["time_span"]["span_left"] == 5
    assert PWP.post_rs_extreme_broken(_aligned(sig, df), df, side="short") is False


def test_post_rs_pierce_long_mirror():
    df, sig, spec = _load("gram_okx_1h")
    row = _resolved(df, spec)
    m = df.copy()
    for c in ("open", "close"):
        m[c] = 2.0 - df[c]
    m["high"] = 2.0 - df["low"]
    m["low"] = 2.0 - df["high"]
    lrow = dict(row, side="long", pattern="ihs", y1=2.0 - row["y1"], y2=2.0 - row["y2"])
    assert PWP.post_rs_extreme_broken(lrow, m, side="long") is False
    # force a dip below the right-shoulder low after R, before any break
    R = int(lrow["R"])
    rs_low = float(m["low"].iloc[R])
    j = R + 1
    m.loc[j, "low"] = rs_low - 0.01
    # ensure no close break before j: use bars up to j
    assert PWP.post_rs_extreme_broken(lrow, m.iloc[: j + 1].reset_index(drop=True), side="long") is True


def _pool_eval(name, tmp_path, monkeypatch):
    import prebreak_watch_pool as PWP
    import stage_tracking_followup as STF

    monkeypatch.setattr(STF, "STATE_PATH", tmp_path / "stage_state.json")
    monkeypatch.setattr(FBP, "_allow_live_kline_fetch", lambda: False)
    df, sig, spec = _load(name)
    item = copy.deepcopy(sig)
    item["tf"] = item.get("tf") or item.get("timeframe") or "1h"
    item["cancelled"] = False
    item["voided"] = False
    key = PWP.pool_key(item)
    state = {PWP.POOL_KEY: {key: item}}
    posts = []
    PWP.evaluate_pool(
        state=state,
        now_ms=int(df["open_time"].iloc[-1]) + 3_600_000,
        post_fn=lambda p: posts.append(p) or (200, "bearer", "ok"),
        injected={key: {"ltf_bars": [], "htf_bars": [], "htf_df": df}},
    )
    return state[PWP.POOL_KEY].get(key, {}), posts


def test_dot_okx_pool_reeval_voids_scan_dropped_structure(tmp_path, monkeypatch):
    got, posts = _pool_eval("dot_okx_1h", tmp_path, monkeypatch)
    assert got.get("voided") is True
    assert got.get("void_reason") == "post_rs_extreme_broken_scan_rule"
    assert posts == []


def test_gram_okx_pool_reeval_not_voided_by_scan_rule(tmp_path, monkeypatch):
    got, posts = _pool_eval("gram_okx_1h", tmp_path, monkeypatch)
    assert got.get("void_reason") != "post_rs_extreme_broken_scan_rule"
