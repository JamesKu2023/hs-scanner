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


def test_hypothetical_overlay_label_and_solid_real_path(tmp_path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots()
    ax.plot([0, 1, 2, 3], [1, 2, 1.5, 2.2])
    ax.plot([0, 1, 2], [1.2, 1.8, 1.4], linestyle="--", gid="hs_five_wave_path")
    ax.set_xlim(-1, 12)
    FWR.mark_real_waves_solid(ax, "hs_five_wave_path")
    solid = [ln for ln in ax.lines if ln.get_gid() == FWR.SOLID_GID]
    assert solid and solid[0].get_linestyle() == "-"
    FWR.draw_reference(ax, side="long", last_x=3)
    gids = [ln.get_gid() for ln in ax.lines] + [t.get_gid() for t in ax.texts]
    assert FWR.HYP_GID in gids
    assert any(t.get_text() == "假想参考·非预测/非硬门" for t in ax.texts)
    fig.savefig(tmp_path / "overlay.png")
    plt.close(fig)
