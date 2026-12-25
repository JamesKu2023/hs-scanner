"""T-134: 倒头肩做多量能展示的破颈镜像回归。

只验证展示/标注口径。量能仍是「只标注、不是通知门、未验证」。
测试通过不是盈利验证。头肩顶做空结果必须保持原样。
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parent
for _p in (str(HERE), str(ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import volume_score_annotate as VSA  # noqa: E402

RAY_FIXTURE = HERE / "tests" / "fixtures" / "ray_usdt_swap_1h_20261225.json"

# OKX RAY-USDT-SWAP 1H 倒头肩，索引按 13:00 已收盘切片。
RAY_ITEM = {
    "exchange": "okx",
    "symbol": "RAY-USDT-SWAP",
    "tf": "1h",
    "timeframe": "1h",
    "side": "long",
    "pattern": "ihs",
    "L": 283,
    "H": 289,
    "R": 296,
    "lt": 284,
    "rt": 295,
    "y1": 1.3104,
    "y2": 1.3294,
    "official_entry": 1.3328545454545453,
    "stop": 1.290975,
    "rs_low": 1.3003,
    "head_low": 1.2483,
}
RAY_MS = {
    "L": 1798120800000,
    "H": 1798142400000,
    "R": 1798167600000,
    "lt": 1798124400000,
    "rt": 1798164000000,
}
PRE_BREAK_MS = 1798171200000   # 12:00 收盘，尚未站上颈线
BREAK_MS = 1798174800000       # 13:00 收盘站上颈线


def _ray_df(cut_ms: int) -> tuple[pd.DataFrame, dict]:
    raw = json.loads(RAY_FIXTURE.read_text())
    df = pd.DataFrame(raw, columns=["open_time", "open", "high", "low", "close", "volume"])
    df = df[df.open_time <= cut_ms].reset_index(drop=True)
    item = dict(RAY_ITEM)
    for key, ms in RAY_MS.items():
        hit = df.index[df.open_time == ms].tolist()
        assert hit, key
        item[key] = int(hit[0])
    return df, item


def _short_hs() -> tuple[pd.DataFrame, dict]:
    seq = [
        (100, 101, 99, 100.5, 10),
        (100.5, 103, 100, 102.5, 12),
        (102.5, 106, 102, 105, 14),
        (105, 108, 104.5, 107, 16),
        (107, 107.2, 104, 104.5, 11),
        (104.5, 105, 102, 102.5, 9),
        (102.5, 106, 102.2, 105.5, 13),
        (105.5, 110, 105, 109, 18),
        (109, 112, 108.5, 111, 20),
        (111, 111.2, 107, 107.5, 15),
        (107.5, 108, 103, 103.5, 12),
        (103.5, 106, 103.2, 105.5, 11),
        (105.5, 109, 105, 108, 10),
        (108, 108.2, 105.5, 106, 8),
        (106, 106.5, 104, 104.4, 9),
        (104.4, 104.8, 102.6, 103.0, 10),
        (103.0, 103.2, 100.5, 101.0, 14),
        (101.0, 101.5, 99.0, 99.5, 13),
        (99.5, 100.2, 98.2, 98.8, 11),
        (98.8, 101.0, 98.6, 100.6, 12),
        (100.6, 102.4, 100.2, 102.0, 15),
        (102.0, 103.5, 101.6, 103.1, 16),
        (103.1, 103.2, 101.0, 101.4, 9),
        (101.4, 101.6, 99.4, 99.8, 10),
        (99.8, 100.0, 98.0, 98.4, 11),
        (98.4, 99.6, 98.2, 99.2, 8),
    ]
    df = pd.DataFrame(seq, columns=["open", "high", "low", "close", "volume"])
    row = dict(L=3, H=8, R=12, lt=5, rt=10, y1=102.0, y2=103.0, side="short", pattern="hs", stop=112.5)
    return df, row


def _mirror_long(df: pd.DataFrame, row: dict) -> tuple[pd.DataFrame, dict]:
    mirrored = pd.DataFrame({
        "open": -df["open"],
        "high": -df["low"],
        "low": -df["high"],
        "close": -df["close"],
        "volume": df["volume"] * 10000,
    })
    long_row = dict(row)
    long_row["side"] = "long"
    long_row["pattern"] = "ihs"
    long_row["y1"] = -float(row["y1"])
    long_row["y2"] = -float(row["y2"])
    if row.get("stop") is not None:
        long_row["stop"] = -float(row["stop"])
    return mirrored, long_row


def test_ray_ihs_long_break_is_first_close_above_neck_after_right_shoulder():
    df, item = _ray_df(BREAK_MS)
    brk = VSA.first_close_break_index(df, item)
    assert brk == 298
    assert brk > item["R"]
    assert brk != item["rt"]
    # 右颈棒收盘仍在颈线下方，不能被当成破颈。
    assert float(df.close.iloc[item["rt"]]) < float(item["y2"])


def test_ray_ihs_long_after_break_right_shoulder_leg_has_real_volume():
    df, item = _ray_df(BREAK_MS)
    adv = VSA.preferred_adv(VSA.volumes_for_row(df, item))
    assert adv["break_i"] == 298
    rd = adv["rs_down"]
    assert rd["missing"] is False
    assert rd.get("missing_reason") != "start_after_end"
    assert rd["start"] == item["R"]
    assert rd["end"] == 298
    expect = float(df.volume.iloc[item["R"]: 299].sum())
    assert rd["volume"] == expect
    assert rd["volume"] > 0
    row3 = adv["comparisons"]["row3"]["text"]
    assert "未核到 : 83.8万" not in row3
    assert row3.startswith("右肩↓ : 头↓")
    assert "未核到" not in row3.split("=")[0]


def test_ray_ihs_long_before_break_stays_unfinished_and_does_not_invent_volume():
    df, item = _ray_df(PRE_BREAK_MS)
    assert VSA.first_close_break_index(df, item) is None
    adv = VSA.preferred_adv(VSA.volumes_for_row(df, item))
    assert adv["break_i"] is None
    assert adv["rs_down"]["missing"] is True
    assert adv["vrd"] is None
    row4 = adv["comparisons"]["row4"]["text"]
    assert "第一波未结束" in row4
    assert "不编造完成量" in row4
    assert adv["rebound"]["volume"] is None


def test_stored_right_neck_index_is_not_accepted_as_ihs_long_break():
    df, item = _ray_df(BREAK_MS)
    item = dict(item)
    item["break_i"] = item["rt"]
    assert VSA.first_close_break_index(df, item) == 298


def test_mirrored_long_post_break_segments_follow_short_geometry():
    df, row = _short_hs()
    short = VSA.preferred_adv(VSA.volumes_for_row(df, row))
    mdf, lrow = _mirror_long(df, row)
    long = VSA.preferred_adv(VSA.volumes_for_row(mdf, lrow))
    assert long["break_i"] == short["break_i"] == 15
    assert long["rs_down"]["start"] == short["rs_down"]["start"]
    assert long["rs_down"]["end"] == short["rs_down"]["end"]
    assert long["rs_down"]["missing"] is False
    assert long["rs_down"]["volume"] == short["rs_down"]["volume"] * 10000
    assert long["rebound"]["start"] == short["rebound"]["start"]
    assert long["rebound"]["end"] == short["rebound"]["end"]
    assert long["rebound"]["status"] == short["rebound"]["status"]
    assert long["reb_down"]["status"] == short["reb_down"]["status"]


def test_short_head_shoulders_volume_annotation_unchanged():
    df, row = _short_hs()
    adv = VSA.preferred_adv(VSA.volumes_for_row(df, row))
    assert VSA.first_close_break_index(df, row) == 15
    assert adv["break_i"] == 15
    assert adv["rs_down"] == {
        "volume": 37.0,
        "bar_count": 4,
        "mean": 9.25,
        "start": 12,
        "end": 15,
        "missing": False,
        "missing_reason": None,
        "rebound_high": None,
    }
    assert adv["rebound"]["start"] == 24
    assert adv["rebound"]["end"] == 24
    assert adv["rebound"]["status"] == "第一波未结束"
    assert adv["comparisons"]["row3"]["text"] == "右肩↓ : 头↓  0.0万 : 0.0万  =  0.79:1  未加分（右肩下跌量没有更大）"
    assert adv["comparisons"]["row4"]["text"] == "反扑↑ : 右肩↑  第一波未结束  （不编造完成量）"

    pre = df.iloc[:15].reset_index(drop=True)
    pre_adv = VSA.preferred_adv(VSA.volumes_for_row(pre, row))
    assert pre_adv["break_i"] is None
    assert pre_adv["rs_down"]["missing"] is True
    assert pre_adv["comparisons"]["row4"]["text"] == "反扑↑ : 右肩↑  反扑未结束/无  （不编造完成量）"
