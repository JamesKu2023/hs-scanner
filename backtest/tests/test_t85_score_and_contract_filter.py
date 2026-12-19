"""T-85: 100-point score fields in webhook payloads + non-TRADING / non-live contract filter
+ notify_runtime 0700. Display / data-source guards only; no gate, stop, RR or angle change."""
from __future__ import annotations

import json
import os
import stat
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent.parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))


def test_summarize_carries_score100_fields():
    import scan_runner as SR
    sig = {"symbol": "DGAI-USDT-SWAP", "exchange": "okx", "timeframe": "4h", "status": "可入场",
           "H_time": "2026-12-13 08:00", "score100_total": 155.0, "score100_summary_line": "形态 45/100",
           "score100_pattern": 45.0, "score100_volume": 40.0, "score100_rsi": 35.0, "score100_macd": 35.0,
           "score100_passed": True}
    out = SR.summarize(sig)
    assert out["score100"] == 155.0
    assert out["score100_total"] == 155.0
    assert out["score100_summary_line"] == "形态 45/100"
    assert out["score100_pattern"] == 45.0


def test_summarize_without_score_adds_no_keys_and_keeps_official_fields():
    import scan_runner as SR
    sig = {"symbol": "BTCUSDT", "status": "可入场", "H_time": "x", "stop": 1.0, "rr": 2.0}
    out = SR.summarize(sig)
    assert not any(k.startswith("score100") for k in out)
    assert out["stop"] == 1.0 and out["rr"] == 2.0


def test_summarize_keeps_not_passed_summary_line():
    import scan_runner as SR
    sig = {"symbol": "X", "status": "可入场", "score100_total": None,
           "score100_summary_line": "形态 0/100｜未过门不计分", "score100_passed": False}
    out = SR.summarize(sig)
    assert out["score100_summary_line"].endswith("未过门不计分")
    assert out["score100_passed"] is False


def test_htf_scan_copies_only_score_keys_source():
    src = (HERE / "scan_htf.py").read_text(encoding="utf-8")
    assert 'if _k.startswith("score100") and _k not in r' in src
    assert "notify_blocked_by_cull\" ]" not in src


def test_touch_score_falls_back_to_total():
    src = (HERE / "intrabar_touch_runner.py").read_text(encoding="utf-8")
    assert 'row.get("score100_total")' in src
    src2 = (HERE / "intrabar_touch_notify.py").read_text(encoding="utf-8")
    assert '"score100_total"' in src2


def test_ihs_long_signal_has_score_value():
    src = (HERE / "ihs_long_notify_path.py").read_text(encoding="utf-8")
    assert '"score100_total": row.get("score100_total")' in src


def _fake_maps(monkeypatch, bn, okx):
    import contract_trading_filter as CTF
    CTF._CACHE.update({"binance": None, "okx": None})
    monkeypatch.setattr(CTF, "_binance_live_map", lambda: bn)
    monkeypatch.setattr(CTF, "_okx_live_map", lambda: okx)
    return CTF


def test_filter_rejects_settling_and_keeps_trading(monkeypatch):
    CTF = _fake_maps(monkeypatch, {"BTCUSDT": True, "MOVRUSDT": False, "PNUTUSDT": False},
                     {"BTC-USDT-SWAP": True, "OLD-USDT-SWAP": False})
    assert CTF.is_tradable("binance", "BTCUSDT")
    assert not CTF.is_tradable("binance", "MOVRUSDT")
    assert CTF.is_tradable("binance", "UNKNOWNTESTUSDT")  # unknown stays unchanged
    assert CTF.filter_symbols("binance", [{"symbol": "BTCUSDT"}, {"symbol": "MOVRUSDT"}, "PNUTUSDT"]) == [{"symbol": "BTCUSDT"}]
    assert CTF.filter_symbols("okx", ["BTC-USDT-SWAP", "OLD-USDT-SWAP"]) == ["BTC-USDT-SWAP"]


def test_binance_fetch_refuses_non_trading_without_spot_fallback(monkeypatch):
    import binance_data as BD
    CTF = _fake_maps(monkeypatch, {"MOVRUSDT": False, "BTCUSDT": True}, {})
    called = []
    monkeypatch.setattr(BD, "_spot", lambda *a, **k: called.append("spot"))
    monkeypatch.setattr(BD, "_fapi", lambda *a, **k: called.append("fapi"))
    with pytest.raises(BD.SourceUnavailable):
        BD.fetch("MOVRUSDT", "15m", 10)
    assert called == []


def test_snapshot_fallback_when_api_unreachable(monkeypatch):
    import contract_trading_filter as CTF
    CTF._CACHE.update({"binance": None, "okx": None})
    monkeypatch.setattr(CTF, "_binance_live_map", lambda: None)
    assert not CTF.is_tradable("binance", "MOVRUSDT")
    assert CTF.is_tradable("binance", "BTCUSDT")


def test_committed_pools_have_no_settling_contracts():
    root = HERE.parent
    snap = json.loads((root / "contract_status_snapshot.json").read_text())
    bad = set(snap["binance"]["not_tradable"])
    core = json.loads((root / "core_pool.json").read_text())
    syms = [s["symbol"] if isinstance(s, dict) else s for s in core["symbols"]]
    assert not (set(syms) & bad)
    perp = set(json.loads((root / "perp_symbols.json").read_text())["symbols"])
    assert not (perp & bad)


def test_watchlist_drops_non_trading(monkeypatch, tmp_path):
    import intrabar_touch_runner as ITR
    _fake_maps(monkeypatch, {"MOVRUSDT": False, "BTCUSDT": True}, {})
    p = tmp_path / "wl.json"
    p.write_text(json.dumps({"structures": [
        {"exchange": "binance", "symbol": "MOVRUSDT"}, {"exchange": "binance", "symbol": "BTCUSDT"}]}))
    got = ITR.load_watchlist(p)
    assert [e["symbol"] for e in got] == ["BTCUSDT"]


def test_notify_runtime_root_tightened_to_0700(tmp_path):
    import notify_delivery as ND
    root = tmp_path / "notify_runtime"
    root.mkdir()
    os.chmod(root, 0o755)
    ND.Store(root)
    assert stat.S_IMODE(root.stat().st_mode) == 0o700
