"""T-126: default main-chat webhook routes Binance + OKX actionable nodes.

Notify-only. Default HS_GROK_WEBHOOK_MODE is dual_actionable_only: Binance,
OKX, and cross-exchange merged actionable nodes go to the main-chat webhook
and Telegram. Observation / watch / prep-only / non-actionable notices stay
Telegram-only. Explicit binance_actionable_only remains an opt-in filter.

Frozen gates (official SL, TP1, RR_MIN=1.0, angle/proportion) stay untouched.
HS_PUSH_DISABLED: "1" in scan.yml stays untouched.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parent
for _p in (str(HERE), str(ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import ihs_notify_gate as IHG  # noqa: E402
import ihs_same_hr_ls as ISHLS  # noqa: E402
import neck_slope_priority as NSP  # noqa: E402
import notify_router as NR  # noqa: E402
import same_hr_ls as SHLS  # noqa: E402

TOKEN = "123456:TESTTOKEN_do_not_leak"
CHAT = "998877665"
RR = "\n盈亏比参考：盈亏比 1.98（入场参考 0.7787 → 官方 TP1 0.64775，官方止损 0.844918）"


def _env(**extra):
    env = {
        "TELEGRAM_BOT_TOKEN": TOKEN,
        "TELEGRAM_CHAT_ID": CHAT,
        "HS_TELEGRAM_ENABLED": "1",
        # Legacy dual_actionable_only exchange-scope contract;
        # T-91 curated Signal Room gate is verified in test_t91_three_tier_signal_room_route.py.
        "HS_SIGNAL_ROOM_CURATED_GATE": "0",
    }
    env.update(extra)
    return env


def _binance_payload(kind="signals", **extra):
    p = {
        "kind": kind,
        "exchange": "binance",
        "symbol": "BTCUSDT",
        "text": f"币安 BTCUSDT 有效跌破颈线，提示第一次入场。{RR}",
        "signals": [{
            "kind": kind,
            "exchange": "binance",
            "symbol": "BTCUSDT",
            "status": "可入场",
            "notify_body": f"币安 BTCUSDT 有效跌破颈线，提示第一次入场。{RR}",
        }],
    }
    p.update(extra)
    return p


def _okx_payload(kind="signals", **extra):
    p = {
        "kind": kind,
        "exchange": "okx",
        "symbol": "BTC-USDT-SWAP",
        "text": f"欧易 BTC-USDT-SWAP 有效跌破颈线，提示第一次入场。{RR}",
        "signals": [{
            "kind": kind,
            "exchange": "okx",
            "symbol": "BTC-USDT-SWAP",
            "status": "可入场",
            "notify_body": f"欧易 BTC-USDT-SWAP 有效跌破颈线，提示第一次入场。{RR}",
        }],
    }
    p.update(extra)
    return p


def _merged_payload(kind="signals"):
    p = _binance_payload(kind)
    p["signals"].append({
        "kind": kind,
        "exchange": "okx",
        "symbol": "BTC-USDT-SWAP",
        "status": "可入场",
        "notify_body": "对照欧易" + RR,
    })
    p["cross_exchange_peers"] = [{"exchange": "okx", "symbol": "BTC-USDT-SWAP"}]
    return p


def _observation_payload(exchange="binance"):
    factory = _okx_payload if exchange == "okx" else _binance_payload
    p = factory("stage_reverse_incubating")
    p["text"] = "反向孕育观察：旧票已触 fib 1.0，反向头肩尚未破颈，不是入场信号。"
    p["signals"][0]["status"] = "反向孕育观察"
    p["signals"][0]["notify_body"] = p["text"]
    return p


def _watch_payload(exchange="binance"):
    factory = _okx_payload if exchange == "okx" else _binance_payload
    p = factory("watch")
    p["text"] = "观望：结构未确认，继续观察。"
    p["signals"][0]["status"] = "观望"
    p["signals"][0]["watch_only"] = True
    p["signals"][0]["notify_body"] = p["text"]
    p["watch_only"] = True
    return p


def _prep_only_payload(exchange="binance"):
    factory = _okx_payload if exchange == "okx" else _binance_payload
    p = factory("forming")
    p["text"] = "预备观察：形态尚未给出可执行节点，不是入场信号。"
    p["signals"][0]["status"] = "forming"
    p["signals"][0]["observe_only"] = True
    p["signals"][0]["non_actionable"] = True
    p["signals"][0]["notify_body"] = p["text"]
    p["observe_only"] = True
    return p


def _non_actionable_payload(exchange="binance"):
    factory = _okx_payload if exchange == "okx" else _binance_payload
    p = factory("stage_reverse_incubating")
    p["text"] = "仅观察通知，不是入场信号。"
    p["signals"][0]["status"] = "反向孕育观察"
    p["signals"][0]["non_actionable"] = True
    p["signals"][0]["notify_body"] = p["text"]
    return p


def test_default_mode_is_dual_actionable_only():
    assert NR.DEFAULT_GROK_MODE == "dual_actionable_only"
    assert "dual_actionable_only" in NR.GROK_MODES
    assert "binance_actionable_only" in NR.GROK_MODES
    assert NR.grok_webhook_mode({}) == "dual_actionable_only"
    assert NR.grok_webhook_mode({"HS_GROK_WEBHOOK_MODE": ""}) == "dual_actionable_only"
    assert NR.grok_webhook_mode({"HS_GROK_WEBHOOK_MODE": "binance_actionable_only"}) == "binance_actionable_only"
    d = NR.decide_channels(_binance_payload(), env=_env())
    assert d["mode"] == "dual_actionable_only"


@pytest.mark.parametrize("kind", [
    "signals",
    "valid_break_confirm",
    "stage_first_entry_hint",
    "stage_fib_1.0",
    "stage_tp1",
    "stage_stop",
])
def test_default_routes_binance_actionable_to_webhook_and_telegram(kind):
    d = NR.decide_channels(_binance_payload(kind), env=_env())
    assert d["blocked"] is False
    assert d["send_telegram"] is True
    assert d["send_grok"] is True
    assert d["reason"] == "binance_actionable"


@pytest.mark.parametrize("kind", [
    "signals",
    "valid_break_confirm",
    "stage_first_entry_hint",
    "stage_fib_1.0",
    "stage_tp1",
    "stage_stop",
])
def test_default_routes_okx_actionable_to_webhook_and_telegram(kind):
    d = NR.decide_channels(_okx_payload(kind), env=_env())
    assert d["blocked"] is False
    assert d["send_telegram"] is True
    assert d["send_grok"] is True
    assert d["reason"] == "okx_actionable"


def test_default_routes_merged_binance_okx_actionable_to_webhook_and_telegram():
    d = NR.decide_channels(_merged_payload("signals"), env=_env())
    assert d["blocked"] is False
    assert d["send_telegram"] is True
    assert d["send_grok"] is True
    assert d["reason"] == "binance_actionable"


@pytest.mark.parametrize("exchange", ["binance", "okx"])
@pytest.mark.parametrize("builder", [
    _observation_payload,
    _watch_payload,
    _prep_only_payload,
    _non_actionable_payload,
])
def test_default_keeps_observation_watch_prep_non_actionable_telegram_only(exchange, builder):
    d = NR.decide_channels(builder(exchange), env=_env())
    assert d["blocked"] is False
    assert d["send_telegram"] is True
    assert d["send_grok"] is False
    assert d["reason"] == "observation"


@pytest.mark.parametrize("kind", [
    "signals",
    "stage_first_entry_hint",
    "stage_fib_1.0",
    "stage_stop",
])
def test_explicit_binance_actionable_only_filters_okx_actionable_from_webhook(kind):
    env = _env(HS_GROK_WEBHOOK_MODE="binance_actionable_only")
    d_okx = NR.decide_channels(_okx_payload(kind), env=env)
    assert d_okx["send_telegram"] is True
    assert d_okx["send_grok"] is False
    assert d_okx["reason"] == "okx_only"
    d_bn = NR.decide_channels(_binance_payload(kind), env=env)
    assert d_bn["send_telegram"] is True
    assert d_bn["send_grok"] is True
    d_merged = NR.decide_channels(_merged_payload(kind), env=env)
    assert d_merged["send_telegram"] is True
    assert d_merged["send_grok"] is True


def test_workflow_defaults_and_frozen_hard_gates_untouched():
    scan = (ROOT / ".github" / "workflows" / "scan.yml").read_text(encoding="utf-8")
    tests = (ROOT / ".github" / "workflows" / "tests.yml").read_text(encoding="utf-8")
    chain = (ROOT / ".github" / "workflows" / "scan_chain.yml").read_text(encoding="utf-8")
    fast = (ROOT / ".github" / "workflows" / "stage-watch-fast.yml").read_text(encoding="utf-8")
    assert 'HS_PUSH_DISABLED: "1"' in scan
    assert "HS_GROK_WEBHOOK_MODE" not in scan
    assert "binance_actionable_only" not in chain
    assert "binance_actionable_only" not in fast
    assert "HS_GROK_WEBHOOK_MODE: ${{ vars.HS_GROK_WEBHOOK_MODE }}" in chain
    assert "HS_GROK_WEBHOOK_MODE: ${{ vars.HS_GROK_WEBHOOK_MODE }}" in fast
    assert "tests/test_t126_dual_exchange_actionable_webhook_route.py" in tests
    assert float(SHLS.RR_MIN) == 1.0 and float(ISHLS.RR_MIN) == 1.0
    assert float(SHLS.STOP_ATR) == 0.5 and float(ISHLS.STOP_ATR) == 0.5
    assert tuple(float(v) for v in NSP.NECK_STANDARD_ANGLE_BAND) == (-6.0, 9.0)
    assert tuple(float(v) for v in IHG.NECK_STANDARD_ANGLE_BAND) == (-9.0, 6.0)
    src = Path(NR.__file__).read_text(encoding="utf-8")
    assert 'DEFAULT_GROK_MODE = "dual_actionable_only"' in src
    assert "RR_MIN =" not in src
    assert "STOP_ATR =" not in src
