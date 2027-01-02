from __future__ import annotations

import json
from pathlib import Path

from research_lab.cli import main
from research_lab.data_loader import FundingEvent
from research_lab.tests.conftest import write_bars_csv, write_funding_csv
from research_lab.tests.helpers import constant_bars
from research_lab.tests.test_v51_short import _v51_setup


def test_cli_end_to_end_synthetic(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    out_dir = tmp_path / "out"
    trials = tmp_path / "trials.csv"
    bars, btc_daily, sym_daily, _i = _v51_setup()
    write_bars_csv(data_dir / "AAAUSDT_4h.csv", bars)
    write_bars_csv(data_dir / "AAAUSDT_1d.csv", sym_daily)
    write_bars_csv(data_dir / "BTCUSDT_1d.csv", btc_daily)
    write_bars_csv(data_dir / "BTCUSDT_4h.csv", constant_bars(len(bars), bars[0].open_time, "4h", 40000.0, width=20.0))
    write_funding_csv(
        data_dir / "AAAUSDT_funding.csv",
        [FundingEvent(bars[10].open_time, 0.0001), FundingEvent(bars[20].open_time, -0.00005)],
    )
    write_funding_csv(data_dir / "BTCUSDT_funding.csv", [FundingEvent(bars[10].open_time, 0.0001)])

    rc = main(
        [
            "--data-dir",
            str(data_dir),
            "--symbols",
            "AAAUSDT",
            "--strategies",
            "v5.1-SHORT,donchian_trend",
            "--tf",
            "4h",
            "--out-dir",
            str(out_dir),
            "--append-trials-csv",
            str(trials),
            "--robustness",
        ]
    )
    assert rc == 0
    report = json.loads((out_dir / "gate_report.json").read_text(encoding="utf-8"))
    assert "reports" in report
    assert report["reports"]
    md = (out_dir / "gate_report.md").read_text(encoding="utf-8")
    assert "verdict" in md
    assert trials.is_file()
    text = trials.read_text(encoding="utf-8")
    assert "internal_reconciliation_error_u" in text
    for payload in report["reports"]:
        assert payload["metrics"]["internal_reconciliation_error_u"] == 0.0
        assert payload["verdict"] in {"PASS", "FAIL_GATE"}


def test_cli_list_strategies(capsys) -> None:
    rc = main(["--list-strategies"])
    assert rc == 0
    out = capsys.readouterr().out
    assert "v5.1-SHORT" in out
    assert "donchian_trend" in out
