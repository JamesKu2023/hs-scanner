"""Regression: wait-loop intrabar watch must be importable/compilable and never break the chain."""
from __future__ import annotations

import py_compile
import runpy
import sys
from pathlib import Path
from unittest import mock

import pytest

HERE = Path(__file__).resolve().parent
BACKTEST = HERE.parent
WATCH = BACKTEST / "gha_intrabar_watch.py"


def test_gha_intrabar_watch_compiles():
    py_compile.compile(str(WATCH), doraise=True)


def test_exception_path_returns_zero_and_logs(monkeypatch, tmp_path, capsys):
    """Even if run_once blows up, main returns 0 so the parent wait loop continues."""
    import importlib.util

    # Isolate modules under a temp state with a watchlist present
    state_scan = tmp_path / "state" / "scan_out"
    state_scan.mkdir(parents=True)
    (state_scan / "intrabar_watchlist.json").write_text("[]\n", encoding="utf-8")

    spec = importlib.util.spec_from_file_location("gha_intrabar_watch_under_test", WATCH)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None

    # Point ROOT/STATE to tmp
    monkeypatch.setattr(sys, "path", [str(BACKTEST)] + sys.path)

    # Load then patch paths before main
    spec.loader.exec_module(mod)
    monkeypatch.setattr(mod, "ROOT", tmp_path)
    monkeypatch.setattr(mod, "STATE_SCAN", state_scan)
    monkeypatch.setattr(mod, "LOCAL_SCAN", tmp_path / "backtest" / "scan_out")

    class Boom:
        @staticmethod
        def push_disabled():
            return True

        @staticmethod
        def is_quiet_hours():
            return False

        @staticmethod
        def post_webhook(*_a, **_k):
            raise AssertionError("must not post")

    class BoomITN:
        @staticmethod
        def run_once(**_kwargs):
            raise RuntimeError("forced failure for chain safety")

    monkeypatch.setitem(sys.modules, "scan_runner", Boom)
    monkeypatch.setitem(sys.modules, "intrabar_touch_notify", BoomITN)

    rc = mod.main()
    assert rc == 0
    out = capsys.readouterr().out
    assert "[intrabar-watch] error:" in out
    assert "forced failure for chain safety" in out


def test_skip_without_watchlist_returns_zero(monkeypatch, tmp_path):
    import importlib.util

    state_scan = tmp_path / "state" / "scan_out"
    state_scan.mkdir(parents=True)
    # no watchlist file

    spec = importlib.util.spec_from_file_location("gha_intrabar_watch_skip", WATCH)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    monkeypatch.setattr(mod, "ROOT", tmp_path)
    monkeypatch.setattr(mod, "STATE_SCAN", state_scan)
    monkeypatch.setattr(mod, "LOCAL_SCAN", tmp_path / "backtest" / "scan_out")
    assert mod.main() == 0
