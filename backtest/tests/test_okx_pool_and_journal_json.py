"""P0/P1 regressions from live #449/#450 after PR #8.

- load_okx_pool() must not raise NameError for missing `os`
- notify_delivery.atomic() must persist pandas.Timestamp payloads
- scan_health exchange-skip warnings stay non-fatal
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
import pytest

HERE = Path(__file__).resolve().parents[1]
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import notify_delivery as ND  # noqa: E402
import okx_market  # noqa: E402
import scan_health as SH  # noqa: E402


def _reset_pool_memo():
    okx_market._POOL_MEMO["key"] = None
    okx_market._POOL_MEMO["syms"] = None


def _write_pool(path: Path, inst_id: str = "BTC-USDT-SWAP") -> None:
    path.write_text(
        json.dumps({"symbols": [{"instId": inst_id}]}, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )


@pytest.fixture
def pool_env(tmp_path, monkeypatch):
    _reset_pool_memo()
    monkeypatch.setattr(
        okx_market,
        "build_okx_pool",
        lambda: {"symbols": [{"instId": "ETH-USDT-SWAP"}]},
    )
    try:
        import contract_trading_filter as CTF
        monkeypatch.setattr(CTF, "filter_symbols", lambda exchange, syms: list(syms))
    except Exception:
        pass
    yield tmp_path
    _reset_pool_memo()


def test_load_okx_pool_no_nameerror_when_ready_flag_set(pool_env, monkeypatch):
    pool = pool_env / "okx_pool.json"
    _write_pool(pool, "BTC-USDT-SWAP")
    monkeypatch.setenv("HS_OKX_POOL_READY", "1")

    def boom():
        raise AssertionError("same-round ready flag must reuse the existing pool")

    monkeypatch.setattr(okx_market, "build_okx_pool", boom)
    out = okx_market.load_okx_pool(path=pool, max_age=0, log=lambda *_: None)
    assert out == ["BTC-USDT-SWAP"]


def test_load_okx_pool_no_nameerror_when_ready_flag_unset(pool_env, monkeypatch):
    pool = pool_env / "okx_pool.json"
    _write_pool(pool, "BTC-USDT-SWAP")
    monkeypatch.delenv("HS_OKX_POOL_READY", raising=False)
    out = okx_market.load_okx_pool(path=pool, max_age=0, log=lambda *_: None)
    assert out == ["ETH-USDT-SWAP"]
    assert pool.exists()


def test_atomic_serializes_pandas_timestamp(tmp_path):
    dest = tmp_path / "journal_job.json"
    payload = {
        "asof": pd.Timestamp("2026-12-21T12:47:00Z"),
        "nested": {"H_time": pd.Timestamp("2026-12-21 20:45:00", tz="Asia/Shanghai")},
        "rows": [{"t": pd.Timestamp("2026-12-21")}],
    }
    ND.atomic(dest, payload)
    saved = json.loads(dest.read_text(encoding="utf-8"))
    assert "2026-12-21" in str(saved["asof"])
    assert "2026-12-21" in str(saved["nested"]["H_time"])
    assert "2026-12-21" in str(saved["rows"][0]["t"])


def test_queue_journal_atomic_accepts_timestamp_payload(tmp_path):
    import paper_journal as PJ

    store = ND.Store(tmp_path / "notify_runtime")
    data = {
        "asof_utc": pd.Timestamp("2026-12-21T12:47:00Z"),
        "signals": [{"symbol": "BTCUSDT", "H_time": pd.Timestamp("2026-12-21")}],
    }
    paths = PJ.JournalPaths(
        out_dir=tmp_path,
        json_path=tmp_path / "paper_journal.json",
        csv_path=tmp_path / "paper_journal.csv",
        md_path=tmp_path / "paper_journal.md",
    )
    result = ND.queue_journal(store, data, paths, "formal")
    assert result["deferred"] is True
    job = tmp_path / "notify_runtime" / "jobs" / "formal.json"
    saved = json.loads(job.read_text(encoding="utf-8"))
    assert "2026-12-21" in str(saved["data"]["asof_utc"])


def test_okx_skip_fails_health_when_okx_scanned_zero():
    report = SH.evaluate(
        scan_seconds=40,
        htf_tfs=[],
        fetch_stats={
            "failed": 0,
            "scanned": 100,
            "coverage": {
                "15m": {
                    "okx_ok": False,
                    "okx_scanned": 0,
                    "binance_scanned": 100,
                    "okx_error": "NameError: name 'os' is not defined",
                }
            },
        },
        webhook_errors=[],
    )
    assert report["ok"] is False
    assert any("okx_ok=False and okx_scanned=0" in r for r in report["reasons"])
    assert any("OKX side skipped" in w for w in report["warnings"])
    assert SH.FETCH_FAIL_COUNT_MAX == 12
    assert SH.FETCH_FAIL_RATE_MAX == 0.12
    assert SH.SCAN_SEC_15M_MAX == 180.0
    assert SH.SCAN_SEC_HTF_MAX == 360.0
