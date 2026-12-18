"""T-45/T-46：全套 K 线形态标注进入通知文案（做空 & 倒头肩做多）。只展示，不作通知门。"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))

import candle_pattern_labels as CPL  # noqa: E402
import scan_runner as SR  # noqa: E402

LABS = {"p0": "看涨吞没", "L": "射击之星、看跌孕线", "H": "黄昏星", "lt": "锤子线",
        "rt": "看跌吞没", "R": "长上影" and "上吊线", "break_i": "三只乌鸦"}


def test_catalog_covers_full_talib_plus_tweezers():
    cat = CPL.implemented_catalog()
    assert len([k for k in cat if k.startswith("CDL")]) == 61
    assert "TWEEZER_TOP" in cat and "TWEEZER_BOTTOM" in cat


def test_short_line_and_payload():
    sig = {"symbol": "X", "status": "可入场", "note": "原文", "candle_pattern_labels": dict(LABS)}
    out = SR.summarize(sig)
    assert out["candle_pattern_labels"] == LABS
    body = out["notify_body"]
    assert body.startswith("原文") or "原文" in body
    assert CPL.NOTIFY_LINE_PREFIX in body
    for s in ("起点：看涨吞没", "左肩：射击之星", "头：黄昏星", "左谷：锤子线", "右谷：看跌吞没", "破位：三只乌鸦"):
        assert s in body
    # idempotent on second presentation pass
    SR.apply_notify_presentation(out)
    assert out["notify_body"].count(CPL.NOTIFY_LINE_PREFIX) == 1
    # annotation never changes status / gates
    assert out["status"] == "可入场"


def test_no_hits_no_line():
    out = SR.summarize({"symbol": "X", "status": "可入场", "note": "原文", "candle_pattern_labels": {}})
    assert CPL.NOTIFY_LINE_PREFIX not in out["notify_body"]
    out2 = SR.summarize({"symbol": "X", "status": "可入场", "note": "原文"})
    assert CPL.NOTIFY_LINE_PREFIX not in out2["notify_body"]


def test_htf_summary_carries_line():
    out = SR.summarize_htf({"symbol": "X", "status": "可入场", "note": "原文", "timeframe": "1h",
                            "candle_pattern_labels": {"H": "黄昏星"}})
    assert "头：黄昏星" in out["notify_body"]


def test_ihs_long_mirror_names_and_text():
    row = {"signal_id": "ihs-long|binance|X|15m|t|可入场", "side": "long", "pattern": "ihs",
           "candle_pattern_labels": {"lt": "射击之星", "H": "启明星"},
           "notify_body": "【做多·倒头肩】X", "notify_line": "【做多·倒头肩】X"}
    CPL.append_candle_pattern_notify_text(row, fields=("notify_body", "notify_line"))
    assert "左颈：射击之星" in row["notify_body"] and "头：启明星" in row["notify_line"]
    src = (HERE / "ihs_long_notify_path.py").read_text()
    assert '"candle_pattern_labels": row.get("candle_pattern_labels")' in src
    assert "append_candle_pattern_notify_text(sig" in src


def test_annotation_does_not_gate():
    src = (HERE / "scan_runner.py").read_text()
    i = src.index("append_candle_pattern_notify_text(out")
    seg = src[i - 400:i + 200]
    assert "return False" not in seg
