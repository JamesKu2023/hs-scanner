"""T-135 封版：回撤锚点展示、五浪实线+虚线参考、双所净值百分比仓位参考。

只验证展示/标注。测试通过不是盈利验证。不改冻结硬门。
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parent
for _p in (str(HERE), str(ROOT), str(ROOT / "research")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import stage_tracking_followup as STF  # noqa: E402
import first_break_prep as FBP  # noqa: E402
import break_sizing_notify as BSN  # noqa: E402
import five_wave_reference_overlay as FWR  # noqa: E402

STEP = 3_600_000
T0 = 1_797_000_000_000


def _bar(i, o, h, l, c):
    return [T0 + i * STEP, o, h, l, c, 100.0]


def _x():
    return {"rs": 110.0, "stop": 112.0, "rs_t": T0, "tb": T0 + 2 * STEP, "step": STEP, "tf": "1h"}


def test_unconfirmed_extension_does_not_mark_extreme():
    # 破颈后单边下探，最低点就在最后一根，尚未回头确认
    bars = [
        _bar(0, 109, 110, 108, 109),
        _bar(1, 109, 109.5, 107, 107.5),
        _bar(2, 107.5, 108, 105, 105.5),
        _bar(3, 105.5, 106, 103, 103.5),
        _bar(4, 103.5, 104, 101, 101.5),
    ]
    assert STF.wave1_extreme_confirmed(_x(), bars) is False
    w1 = STF.compute_wave1_fib618(_x(), bars)
    assert w1 is not None
    assert w1["extreme_confirmed"] is False
    # 数值仍算出，供既有非展示逻辑沿用；展示层不得把它写成回撤价
    assert w1["entry_618"] > 0


def test_bounce_after_low_confirms_short_extreme():
    bars = [
        _bar(0, 109, 110, 108, 109),
        _bar(1, 109, 109.5, 107, 107.5),
        _bar(2, 107.5, 108, 104, 104.5),
        _bar(3, 104.5, 105, 100, 100.5),  # 破颈后低点
        _bar(4, 100.5, 103, 100.4, 102.5),
        _bar(5, 102.5, 104, 101.5, 103.5),
    ]
    assert STF.wave1_extreme_confirmed(_x(), bars) is True
    w1 = STF.compute_wave1_fib618(_x(), bars)
    assert w1["extreme_confirmed"] is True
    assert w1["wave1_extreme"] == 100.0
    assert abs(w1["entry_618"] - (100.0 + 0.618 * 10.0)) < 1e-9
    assert abs(w1["entry_50"] - (100.0 + 0.50 * 10.0)) < 1e-9


def test_prep_text_pending_until_confirmed_extreme():
    row = {
        "exchange": "okx", "symbol": "RAY-USDT-SWAP", "tf": "1h", "side": "long",
        "pattern": "ihs", "neck": 1.3329, "official_entry": 1.3329, "stop": 1.291,
        "tp1": 1.25, "fib_50": 1.31, "fib_618": 1.30,
    }
    text = FBP.build_prep_text(dict(row))
    assert "待形成有效极值" in text
    assert "0.50 1.31" not in text
    assert "仓位参考（双所账户总净值）：逆风黄牌 4% / 常规顺风 8% / 顶级共振 12%–15%" in text
    row2 = dict(row, wave1_extreme_confirmed=True)
    text2 = FBP.build_prep_text(row2)
    assert "待形成有效极值" not in text2
    assert "0.50" in text2 and "0.618" in text2


def test_break_sizing_display_pending_without_confirmed_extreme():
    sig = {
        "side": "short", "rs_high": 110.0, "wave1_low": 100.0, "stop": 112.0,
        "official_entry": 105.0, "entry": 105.0,
    }
    e618, meta = BSN.wave1_fib618_entry(sig)
    assert e618 is not None
    assert meta.get("extreme_confirmed") is not True


def test_equity_reference_constant_and_no_fixed_5u_display():
    assert "逆风黄牌 4%" in STF.EQUITY_PCT_REFERENCE
    assert "常规顺风 8%" in STF.EQUITY_PCT_REFERENCE
    assert "12%–15%" in STF.EQUITY_PCT_REFERENCE
    import notify_display_policy as NDP
    import market_regime as MR
    import big_money_bias as BMB
    assert "5U" not in NDP.CLUSTER_RISK
    assert "4%" in NDP.CLUSTER_RISK
    assert "5U" not in MR.YELLOW_CAP_TEXT
    assert "4%" in MR.YELLOW_CAP_TEXT
    assert "≤5U" not in BMB.__dict__.get("x", "")


def _is_dashed(artist) -> bool:
    ls = artist.get_linestyle()
    return ls not in ("-", "solid", "None", "none", " ", "")


def _texts(ax):
    out = [t.get_text() for t in ax.texts]
    return out


def test_main_wave_long_and_short_mirror_labels():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    n = 40
    high = [10 + (i % 5) * 0.2 for i in range(n)]
    low = [9 - (i % 3) * 0.2 for i in range(n)]
    # 倒头肩：H=12 低点、rt=18 右峰、R=24 右肩低点
    low[12], high[18], low[24] = 8.0, 11.5, 9.2
    row_l = {"H": 12, "rt": 18, "R": 24, "y2": 11.5}
    fig, ax = plt.subplots()
    ax.set_xlim(0, n + 10)
    ax.set_ylim(7, 13)
    assert FWR.draw_main_waves(ax, high, low, row_l, side="long") is True
    solid = [ln for ln in ax.lines if ln.get_gid() == FWR.MAIN_SOLID_GID]
    assert len(solid) == 1 and solid[0].get_linestyle() == "-"
    assert list(solid[0].get_xdata()) == [12, 18, 24]
    assert list(solid[0].get_ydata()) == [8.0, 11.5, 9.2]
    labels = _texts(ax)
    for want in ("0", "W1", "W2", "W3", "参考标注·非硬门"):
        assert want in labels, (want, labels)
    assert not any(t in ("4", "5", "起") for t in labels)
    assert not any("假想" in t for t in labels)
    arrows = [a for a in ax.texts if a.get_gid() == FWR.MAIN_W3_GID]
    assert len(arrows) == 1
    # 做多 W3 向上延伸
    assert arrows[0].xy[1] > 9.2
    assert not any(ln.get_gid() == FWR.HYP_GID for ln in ax.lines)
    plt.close(fig)

    # 头肩顶做空镜像：H 高点、rt 右谷、R 右肩高点
    high[12], low[18], high[24] = 12.5, 9.5, 11.8
    row_s = {"H": 12, "rt": 18, "R": 24, "y2": 9.5}
    fig, ax = plt.subplots()
    ax.set_xlim(0, n + 10)
    ax.set_ylim(7, 14)
    assert FWR.draw_main_waves(ax, high, low, row_s, side="short") is True
    solid = [ln for ln in ax.lines if ln.get_gid() == FWR.MAIN_SOLID_GID]
    assert list(solid[0].get_ydata()) == [12.5, 9.5, 11.8]
    labels = _texts(ax)
    for want in ("0", "W1", "W2", "W3", "参考标注·非硬门"):
        assert want in labels
    arrows = [a for a in ax.texts if a.get_gid() == FWR.MAIN_W3_GID]
    assert arrows[0].xy[1] < 11.8  # 做空 W3 向下延伸
    plt.close(fig)


def test_main_wave_not_drawn_before_right_shoulder():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots()
    high = [10.0] * 20
    low = [9.0] * 20
    assert FWR.draw_main_waves(ax, high, low, {"H": 5, "rt": 8}, side="long") is False
    assert not ax.lines and not ax.texts
    plt.close(fig)


def _ltf_meta(tb, rs_t):
    return {"tb": tb, "R_ms": rs_t, "htf_tf": "1h", "side": "long", "rs": 100.0}


STEP5 = 900_000


def test_ltf_pending_has_zero_dashed_waves():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    # 破颈后单边上行，最高点在最后一根：尚未回头确认
    n = 16
    ot = np.array([T0 + i * STEP5 for i in range(n)], dtype="int64")
    h = np.array([100 + i * 0.5 for i in range(n)], dtype=float)
    l = h - 0.4
    meta = _ltf_meta(int(ot[4]), int(ot[1]))
    fig, ax = plt.subplots()
    ax.plot(range(n), h)
    before = len(ax.lines)
    res = FWR.draw_ltf_subwaves(ax, meta, ot, h, l, side="long")
    assert res["confirmed"] is False and res["w1"] is None
    new_lines = ax.lines[before:]
    assert not any(ln.get_gid() in (FWR.LTF_SOLID_GID, FWR.HYP_GID) for ln in new_lines)
    assert not any(_is_dashed(ln) for ln in new_lines)
    labels = _texts(ax)
    assert "子浪待形成实极值·参考标注·非硬门" in labels
    assert not any(t in ("w1", "w2", "1", "2", "3", "4", "5") for t in labels)
    assert not any(c.get_gid() == FWR.HYP_GID for c in ax.lines)
    plt.close(fig)


def test_ltf_confirmed_marks_w1_and_pullback_w2():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    # 做多：破颈后冲高到第 8 根，随后回落（已收盘回头确认）
    highs = [100, 100.2, 100.1, 100.4, 101, 102, 103, 104, 105, 104.2, 103.6, 103.9, 103.2]
    lows = [x - 0.5 for x in highs]
    lows[11] = 102.6  # 回撤低点
    n = len(highs)
    ot = np.array([T0 + i * STEP5 for i in range(n)], dtype="int64")
    h = np.array(highs, dtype=float)
    l = np.array(lows, dtype=float)
    meta = _ltf_meta(int(ot[4]), int(ot[1]))
    fig, ax = plt.subplots()
    res = FWR.draw_ltf_subwaves(ax, meta, ot, h, l, side="long")
    assert res["confirmed"] is True
    assert res["w1"] == (8, 105.0)
    assert res["w2"][0] == 11 and abs(res["w2"][1] - 102.6) < 1e-9
    solid = [ln for ln in ax.lines if ln.get_gid() == FWR.LTF_SOLID_GID]
    assert len(solid) == 1 and solid[0].get_linestyle() == "-"
    assert not any(_is_dashed(ln) for ln in ax.lines)
    labels = _texts(ax)
    assert "w1" in labels and "w2" in labels and "0" in labels
    assert any("参考标注·非硬门" in t for t in labels)
    assert not any(t in ("3", "4", "5") for t in labels)
    plt.close(fig)

    # 做空镜像：破颈后下探到低点，随后反弹确认
    lows_s = [100, 99.8, 99.9, 99.6, 99, 98, 97, 96, 95, 95.8, 96.4, 96.1, 96.8]
    highs_s = [x + 0.5 for x in lows_s]
    highs_s[11] = 97.4
    h = np.array(highs_s, dtype=float)
    l = np.array(lows_s, dtype=float)
    meta = dict(_ltf_meta(int(ot[4]), int(ot[1])), side="short", rs=100.5)
    fig, ax = plt.subplots()
    res = FWR.draw_ltf_subwaves(ax, meta, ot, h, l, side="short")
    assert res["confirmed"] is True
    assert res["w1"] == (8, 95.0)
    assert res["w2"][0] == 11
    labels = _texts(ax)
    assert "w1" in labels and "w2" in labels
    assert not any(_is_dashed(ln) for ln in ax.lines)
    plt.close(fig)


def test_legacy_reference_entry_draws_nothing():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots()
    ax.set_xlim(-1, 12)
    FWR.draw_reference(ax, side="long", last_x=3)
    assert not ax.lines and not ax.texts
    plt.close(fig)


def _ltf_dots(ax):
    out = {}
    for coll in ax.collections:
        gid = coll.get_gid() or ""
        if gid.startswith("five_wave_ltf_dot:"):
            off = coll.get_offsets()
            out[gid.split(":", 1)[1]] = (float(off[0][0]), float(off[0][1]))
    return out


def _confirmed_long_series():
    import numpy as np
    highs = [100, 100.2, 100.1, 100.4, 101, 102, 103, 104, 105, 104.2, 103.6, 103.9, 103.2]
    lows = [x - 0.5 for x in highs]
    lows[1] = 99.1
    lows[11] = 102.6
    n = len(highs)
    ot = np.array([T0 + i * STEP5 for i in range(n)], dtype="int64")
    return ot, np.array(highs, dtype=float), np.array(lows, dtype=float)


def _confirmed_short_series():
    import numpy as np
    lows_s = [100, 99.8, 99.9, 99.6, 99, 98, 97, 96, 95, 95.8, 96.4, 96.1, 96.8]
    highs_s = [x + 0.5 for x in lows_s]
    highs_s[1] = 100.9
    highs_s[11] = 97.4
    n = len(lows_s)
    ot = np.array([T0 + i * STEP5 for i in range(n)], dtype="int64")
    return ot, np.array(highs_s, dtype=float), np.array(lows_s, dtype=float)


def test_ltf_rs_inside_window_marks_true_zero_long_and_short():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ot, h, l = _confirmed_long_series()
    meta = _ltf_meta(int(ot[4]), int(ot[1]))
    fig, ax = plt.subplots()
    res = FWR.draw_ltf_subwaves(ax, meta, ot, h, l, side="long")
    assert res["rs_outside"] is False
    assert res["origin"] is not None and res["origin"][2] is True
    assert res["origin"][0] == 1.0
    assert abs(res["origin"][1] - float(l[1])) < 1e-9
    dots = _ltf_dots(ax)
    assert "0" in dots and dots["0"][0] == 1.0
    assert abs(dots["0"][1] - float(l[1])) < 1e-9
    solid = [ln for ln in ax.lines if ln.get_gid() == FWR.LTF_SOLID_GID]
    assert len(solid) == 1
    assert list(solid[0].get_xdata())[0] == 1.0
    assert "w1" in dots and "w2" in dots
    labels = _texts(ax)
    assert "0" in labels and "w1" in labels and "w2" in labels
    assert not any("右肩在窗外" in t for t in labels)
    plt.close(fig)

    ot, h, l = _confirmed_short_series()
    meta = dict(_ltf_meta(int(ot[4]), int(ot[1])), side="short", rs=0.16625714285714285, stop=0.16625714285714285)
    fig, ax = plt.subplots()
    res = FWR.draw_ltf_subwaves(ax, meta, ot, h, l, side="short")
    assert res["rs_outside"] is False
    assert res["origin"][0] == 1.0 and res["origin"][2] is True
    assert abs(res["origin"][1] - float(h[1])) < 1e-9
    dots = _ltf_dots(ax)
    assert dots["0"][0] == 1.0
    assert abs(dots["0"][1] - float(h[1])) < 1e-9
    assert abs(dots["0"][1] - 0.16625714285714285) > 1e-6
    solid = [ln for ln in ax.lines if ln.get_gid() == FWR.LTF_SOLID_GID]
    assert list(solid[0].get_xdata())[0] == 1.0
    labels = _texts(ax)
    assert "0" in labels and "w1" in labels and "w2" in labels
    plt.close(fig)


def test_ltf_rs_before_window_draws_no_left_edge_zero_long_and_short():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    # 右肩早于图窗左缘超过一个主周期，确保不与窗内棒重叠。
    ot, h, l = _confirmed_long_series()
    rs_before = int(ot[0]) - 2 * 3_600_000
    meta = dict(_ltf_meta(int(ot[4]), rs_before), rs=69.4, rs_low=64.222)
    fig, ax = plt.subplots()
    ax.set_xlim(-0.8, len(ot) + 8)
    xlim_before = ax.get_xlim()
    res = FWR.draw_ltf_subwaves(ax, meta, ot, h, l, side="long")
    assert res["confirmed"] is True
    assert res["rs_outside"] is True
    assert res["origin"] is None
    assert res["w1"] == (8, 105.0)
    assert res["w2"][0] == 11
    dots = _ltf_dots(ax)
    assert "0" not in dots
    assert "w1" in dots and "w2" in dots
    assert all(abs(xy[0]) > 1e-9 for xy in dots.values())
    solid = [ln for ln in ax.lines if ln.get_gid() == FWR.LTF_SOLID_GID]
    assert len(solid) == 1
    xs = list(solid[0].get_xdata())
    assert xs[0] != 0.0 and min(xs) > 0.0
    assert list(solid[0].get_xdata()) == [8.0, 11.0]
    labels = _texts(ax)
    assert "0" not in labels
    assert "w1" in labels and "w2" in labels
    assert any("右肩在窗外" in t for t in labels)
    assert ax.get_xlim() == xlim_before
    plt.close(fig)

    ot, h, l = _confirmed_short_series()
    stop = 0.16625714285714285
    meta = dict(_ltf_meta(int(ot[4]), rs_before), side="short", rs=stop, stop=stop)
    fig, ax = plt.subplots()
    res = FWR.draw_ltf_subwaves(ax, meta, ot, h, l, side="short")
    assert res["confirmed"] is True
    assert res["rs_outside"] is True
    assert res["origin"] is None
    dots = _ltf_dots(ax)
    assert "0" not in dots
    assert "w1" in dots and "w2" in dots
    assert all(abs(xy[1] - stop) > 1e-6 for xy in dots.values())
    solid = [ln for ln in ax.lines if ln.get_gid() == FWR.LTF_SOLID_GID]
    xs = list(solid[0].get_xdata())
    assert min(xs) > 0.0
    assert all(abs(y - stop) > 1e-6 for y in solid[0].get_ydata())
    labels = _texts(ax)
    assert "0" not in labels
    assert "w1" in labels and "w2" in labels
    assert any("右肩在窗外" in t for t in labels)
    plt.close(fig)


def test_render_meta_prefers_true_shoulder_extreme_not_stop():
    import render_from_payload as RFP

    long_sig = {
        "side": "long", "pattern": "ihs", "rs": 69.4, "stop": 63.78,
        "rs_low": 64.222,
    }
    long_spec = {"side": "long", "pattern": "ihs", "display": {"rs_low": 64.222, "stop": 63.78}}
    assert RFP.resolve_ltf_rs_extreme(long_sig, long_spec) == 64.222

    # 做多：layer 优先于票面
    layered = dict(long_sig, rs_low=60.0, t90_reclaim_layer={"rs_low": 64.5})
    assert RFP.resolve_ltf_rs_extreme(layered, long_spec) == 64.5

    stop = 0.16625714285714285
    short_sig = {
        "side": "short", "pattern": "hs", "rs": stop, "stop": stop,
        "rs_t": T0,
    }
    short_spec = {"side": "short", "pattern": "hs", "tf": "1h", "display": {"stop": stop},
                  "idx_ms": {"R": T0}}
    # rs_high 为空且没有小周期数据：不得把等于 stop 的票面 rs 当作右肩极值
    got = RFP.resolve_ltf_rs_extreme(short_sig, short_spec)
    assert got is None

    short_with_high = dict(short_sig, rs_high=0.1648)
    assert RFP.resolve_ltf_rs_extreme(short_with_high, short_spec) == 0.1648

    df = pd.DataFrame({
        "open_time": [T0, T0 + 900_000, T0 + 1_800_000, T0 + 2_700_000, T0 + 3_600_000],
        "high": [0.1640, 0.1648, 0.1642, 0.1639, 0.1630],
        "low": [0.1630, 0.1635, 0.1631, 0.1628, 0.1620],
    })
    got = RFP.resolve_ltf_rs_extreme(short_sig, short_spec, df)
    assert got == 0.1648
    assert got != stop

    long_missing = {
        "side": "long", "pattern": "ihs", "rs": 63.78, "stop": 63.78, "rs_t": T0,
    }
    long_missing_spec = {"side": "long", "pattern": "ihs", "tf": "1h", "idx_ms": {"R": T0}}
    df_l = pd.DataFrame({
        "open_time": [T0, T0 + 900_000, T0 + 1_800_000, T0 + 2_700_000],
        "high": [65.0, 65.2, 64.8, 64.6],
        "low": [64.4, 64.222, 64.3, 64.25],
    })
    assert RFP.resolve_ltf_rs_extreme(long_missing, long_missing_spec, df_l) == 64.222
