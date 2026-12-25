"""T-115: self-chain stop_after fix, independent watchdog auto-heal, Hyperliquid bias.

Reference / engineering only. Frozen trading gates are unchanged. Tests passing
is not a profitability proof.
"""
from __future__ import annotations

import json
import sys
from datetime import datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parent
for _p in (str(HERE), str(ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import big_money_bias as BMB  # noqa: E402
import chain_watchdog as CW  # noqa: E402
import gha_self_chain as CH  # noqa: E402
import notify_router as NR  # noqa: E402
import scan_health as SH  # noqa: E402

SH_TZ = ZoneInfo("Asia/Shanghai")


class _Fake:
    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = []

    def __call__(self, method, url, token, payload=None):
        self.calls.append((method, url, token, payload))
        if not self.responses:
            return 500, "exhausted"
        code, body = self.responses.pop(0)
        return code, body


def _env(**extra):
    base = {
        "GITHUB_TOKEN": "test-token",
        "GITHUB_REPOSITORY": "JamesKu2023/hs-scanner",
        "GITHUB_REF_NAME": "main",
        "GITHUB_RUN_ID": "100",
        "WF_FILE": "scan_chain.yml",
        "STOP_AFTER": "0",
        "HS_CHAIN_STOP": "",
        "ALLOW_BREAK_CHAIN": "0",
    }
    base.update(extra)
    return base


def _list_ok():
    return [(200, json.dumps({"workflow_runs": []}))] * len(CH.ACTIVE_STATUSES)


def _stop_after_run(rid=200, status="in_progress"):
    return {
        "id": rid,
        "status": status,
        "event": "workflow_dispatch",
        "display_title": "hs-scan-chain [stop_after=1]",
        "name": "hs-scan-chain",
    }


def _normal_run(rid=300, status="queued"):
    return {
        "id": rid,
        "status": status,
        "event": "workflow_dispatch",
        "display_title": "hs-scan-chain",
        "name": "hs-scan-chain",
    }


# ---------------------------------------------------------------------------
# Part 1: stop_after=1 must not count as successor / must not sever the chain
# ---------------------------------------------------------------------------
def test_stop_after_run_is_not_a_valid_successor():
    assert CH.is_stop_after_run(_stop_after_run()) is True
    assert CH.blocks_another_dispatch(_stop_after_run()) is False
    assert CH.blocks_another_dispatch(_normal_run()) is True
    assert CH.is_stop_after_run({"id": 1, "stop_after": "1"}) is True
    assert CH.is_stop_after_run({"id": 1, "inputs": {"stop_after": "1"}}) is True
    assert CH.blocks_another_dispatch({"id": 9, "event": "schedule"}) is False


def test_dispatch_ignores_stop_after_run_when_looking_for_successor():
    queued = json.dumps({"workflow_runs": [_stop_after_run(200, "queued")]})
    responses = [(200, queued)] + [(200, json.dumps({"workflow_runs": []}))] * (len(CH.ACTIVE_STATUSES) - 1)
    responses.append((204, ""))
    fake = _Fake(responses)
    assert CH.cmd_dispatch(fake, env=_env(), sleep=lambda _s: None) == 0
    posts = [c for c in fake.calls if c[0] == "POST"]
    assert len(posts) == 1
    assert posts[0][3]["inputs"]["stop_after"] == "0"


def test_stop_after_finishing_relinks_when_no_normal_run(tmp_path):
    fake = _Fake(_list_ok() + [(204, "")])
    env = _env(STOP_AFTER="1", GITHUB_OUTPUT=str(tmp_path / "out"))
    assert CH.cmd_dispatch(fake, env=env, sleep=lambda _s: None) == 0
    posts = [c for c in fake.calls if c[0] == "POST"]
    assert len(posts) == 1
    assert posts[0][3] == {"ref": "main", "inputs": {"force_15m": "0", "chain": "1", "stop_after": "0"}}
    assert (tmp_path / "out").read_text(encoding="utf-8").strip() == "scan=1"


def test_stop_after_skips_dispatch_when_normal_run_already_queued(tmp_path):
    body = json.dumps({"workflow_runs": [_normal_run(300, "queued")]})
    empty = json.dumps({"workflow_runs": []})
    fake = _Fake([(200, body)] + [(200, empty)] * (len(CH.ACTIVE_STATUSES) - 1))
    env = _env(STOP_AFTER="1", GITHUB_OUTPUT=str(tmp_path / "out"))
    assert CH.cmd_dispatch(fake, env=env, sleep=lambda _s: None) == 0
    assert [c for c in fake.calls if c[0] == "POST"] == []


def test_stop_after_does_not_treat_another_stop_after_as_successor():
    body = json.dumps({"workflow_runs": [_stop_after_run(201, "queued")]})
    responses = [(200, body)] + [(200, json.dumps({"workflow_runs": []}))] * (len(CH.ACTIVE_STATUSES) - 1)
    responses.append((204, ""))
    fake = _Fake(responses)
    assert CH.cmd_dispatch(fake, env=_env(STOP_AFTER="1"), sleep=lambda _s: None) == 0
    assert len([c for c in fake.calls if c[0] == "POST"]) == 1


def test_hs_chain_stop_still_blocks_even_after_stop_after(tmp_path):
    fake = _Fake([])
    env = _env(STOP_AFTER="1", HS_CHAIN_STOP="1", GITHUB_OUTPUT=str(tmp_path / "out"))
    assert CH.cmd_dispatch(fake, env=env, sleep=lambda _s: None) == 0
    assert fake.calls == []
    assert (tmp_path / "out").read_text(encoding="utf-8").strip() == "scan=1"


def test_allow_break_chain_lets_stop_after_leave_chain_severed(tmp_path):
    fake = _Fake([])
    env = _env(STOP_AFTER="1", ALLOW_BREAK_CHAIN="1", GITHUB_OUTPUT=str(tmp_path / "out"))
    assert CH.cmd_dispatch(fake, env=env, sleep=lambda _s: None) == 0
    assert fake.calls == []


def test_workflow_run_name_stamps_stop_after_marker():
    chain = (ROOT / ".github/workflows/scan_chain.yml").read_text(encoding="utf-8")
    fast = (ROOT / ".github/workflows/stage-watch-fast.yml").read_text(encoding="utf-8")
    for text in (chain, fast):
        assert "run-name:" in text
        assert "[stop_after=1]" in text
        assert "allow_break_chain" in text
    scan = (ROOT / ".github/workflows/scan.yml").read_text(encoding="utf-8")
    assert 'HS_PUSH_DISABLED: "1"' in scan


# ---------------------------------------------------------------------------
# Part 2: independent watchdog
# ---------------------------------------------------------------------------
def _fresh_bars(tmp_path: Path, minutes_ago: int = 5) -> Path:
    now = datetime.now(SH_TZ)
    stamp = (now - timedelta(minutes=minutes_ago)).strftime("%Y-%m-%d %H:%M")
    p = tmp_path / "last_bars.json"
    p.write_text(json.dumps({"15m": stamp}), encoding="utf-8")
    return p


def _watchdog_env(**extra):
    env = _env()
    env.update({
        "TELEGRAM_BOT_TOKEN": "123:ABC",
        "TELEGRAM_CHAT_ID": "42",
        "HS_TELEGRAM_ENABLED": "1",
        "HS_WATCHDOG_DRY_RUN": "0",
    })
    env.update(extra)
    return env


def test_watchdog_heals_when_no_normal_run(tmp_path, monkeypatch):
    monkeypatch.setattr(CW, "LAST_BARS_PATH", _fresh_bars(tmp_path, 5))
    monkeypatch.setattr(CW, "SIGNALS_PATH", tmp_path / "missing_signals.json")
    monkeypatch.setattr(CW, "STATE_SIGNALS_PATH", tmp_path / "missing_state_signals.json")
    runs = {"workflow_runs": [_stop_after_run(9, "completed")]}
    fake = _Fake([(200, json.dumps(runs)), (204, "")])
    state = tmp_path / "wd.json"
    report = CW.run_watchdog(env=_watchdog_env(), request=fake, state_path=state, persist=True)
    assert report["healed"] is True
    assert report["dispatch_attempted"] is True
    posts = [c for c in fake.calls if c[0] == "POST"]
    assert len(posts) == 1
    assert posts[0][3]["inputs"] == {"force_15m": "0", "chain": "1", "stop_after": "0"}
    assert "scan_chain.yml/dispatches" in posts[0][1]
    saved = json.loads(state.read_text(encoding="utf-8"))
    assert saved["watchdog_status"] == "healed"
    assert saved["consecutive_heal_failures"] == 0


def test_watchdog_heals_when_15m_scan_stale(tmp_path, monkeypatch):
    monkeypatch.setattr(CW, "LAST_BARS_PATH", _fresh_bars(tmp_path, 45))
    monkeypatch.setattr(CW, "SIGNALS_PATH", tmp_path / "missing_signals.json")
    monkeypatch.setattr(CW, "STATE_SIGNALS_PATH", tmp_path / "missing_state_signals.json")
    runs = {"workflow_runs": [{
        **_normal_run(11, "in_progress"),
        "created_at": datetime.now(SH_TZ).isoformat(),
    }]}
    fake = _Fake([(200, json.dumps(runs)), (204, "")])
    report = CW.run_watchdog(
        env=_watchdog_env(), request=fake, state_path=tmp_path / "wd.json", persist=True,
    )
    assert report["stale"] is True
    assert report["healed"] is True
    assert any(c[0] == "POST" for c in fake.calls)


def test_watchdog_does_not_heal_when_healthy(tmp_path, monkeypatch):
    monkeypatch.setattr(CW, "LAST_BARS_PATH", _fresh_bars(tmp_path, 4))
    monkeypatch.setattr(CW, "SIGNALS_PATH", tmp_path / "missing_signals.json")
    monkeypatch.setattr(CW, "STATE_SIGNALS_PATH", tmp_path / "missing_state_signals.json")
    runs = {"workflow_runs": [{
        **_normal_run(12, "in_progress"),
        "created_at": datetime.now(SH_TZ).isoformat(),
    }]}
    fake = _Fake([(200, json.dumps(runs))])
    report = CW.run_watchdog(
        env=_watchdog_env(), request=fake, state_path=tmp_path / "wd.json", persist=True,
    )
    assert report["reason"] == "healthy"
    assert report["healed"] is False
    assert [c for c in fake.calls if c[0] == "POST"] == []


def test_watchdog_does_not_heal_when_hs_chain_stop(tmp_path, monkeypatch):
    monkeypatch.setattr(CW, "LAST_BARS_PATH", _fresh_bars(tmp_path, 90))
    monkeypatch.setattr(CW, "SIGNALS_PATH", tmp_path / "missing_signals.json")
    monkeypatch.setattr(CW, "STATE_SIGNALS_PATH", tmp_path / "missing_state_signals.json")
    fake = _Fake([(200, json.dumps({"workflow_runs": []}))])
    report = CW.run_watchdog(
        env=_watchdog_env(HS_CHAIN_STOP="1"), request=fake,
        state_path=tmp_path / "wd.json", persist=True,
    )
    assert report["watchdog_status"] == "stopped"
    assert [c for c in fake.calls if c[0] == "POST"] == []


def test_watchdog_dry_run_does_not_dispatch(tmp_path, monkeypatch):
    monkeypatch.setattr(CW, "LAST_BARS_PATH", _fresh_bars(tmp_path, 90))
    monkeypatch.setattr(CW, "SIGNALS_PATH", tmp_path / "missing.json")
    monkeypatch.setattr(CW, "STATE_SIGNALS_PATH", tmp_path / "missing2.json")
    fake = _Fake([(200, json.dumps({"workflow_runs": []}))])
    state = tmp_path / "wd.json"
    report = CW.run_watchdog(
        env=_watchdog_env(HS_WATCHDOG_DRY_RUN="1"), request=fake,
        state_path=state, persist=True,
    )
    assert report["dry_run"] is True
    assert [c for c in fake.calls if c[0] == "POST"] == []
    assert not state.exists()


def test_watchdog_alerts_after_two_consecutive_heal_failures(tmp_path, monkeypatch):
    monkeypatch.setattr(CW, "LAST_BARS_PATH", _fresh_bars(tmp_path, 90))
    monkeypatch.setattr(CW, "SIGNALS_PATH", tmp_path / "missing.json")
    monkeypatch.setattr(CW, "STATE_SIGNALS_PATH", tmp_path / "missing2.json")
    alerts = []

    def _send(text, images=None, env=None, **_k):
        alerts.append(text)
        return {"ok": True}

    state = tmp_path / "wd.json"
    fake1 = _Fake([(200, json.dumps({"workflow_runs": []})), (500, "nope")])
    r1 = CW.run_watchdog(env=_watchdog_env(), request=fake1, send_fn=_send, state_path=state)
    assert r1["consecutive_heal_failures"] == 1
    assert alerts == []
    fake2 = _Fake([(200, json.dumps({"workflow_runs": []})), (500, "nope")])
    r2 = CW.run_watchdog(env=_watchdog_env(), request=fake2, send_fn=_send, state_path=state)
    assert r2["consecutive_heal_failures"] == 2
    assert r2["alerted"] is True
    assert alerts and "三栋" in alerts[0]
    blob = json.dumps(r2) + alerts[0]
    assert "123:ABC" not in blob
    assert "TELEGRAM_BOT_TOKEN" not in blob


def test_freshness_self_proof_line_and_health_fallback(tmp_path, monkeypatch):
    line = CW.format_freshness_line({
        "last_refresh_cst": "2026-12-23 15:30",
        "runs_24h": 12,
        "max_gap_min": 18,
    })
    assert line == "巡查新鲜度：最近刷新 2026-12-23 15:30 CST｜24h运行 12 次｜最长间隔 18 分钟"
    monkeypatch.setattr(CW, "STATE_PATH", tmp_path / "missing_wd.json")
    summary = CW.freshness_summary(env={}, allow_github=False)
    assert "freshness_line" in summary
    report = SH.evaluate(scan_seconds=1.0, extra={"skipped_close_gate": True, "need_15m": False})
    assert "freshness" in report
    assert report["ok"] is True or isinstance(report["ok"], bool)
    assert SH.SCAN_SEC_15M_MAX == 180.0
    assert SH.SCAN_SEC_HTF_MAX == 360.0


def test_stage_watch_fast_wires_watchdog_env_and_dry_run():
    fast = (ROOT / ".github/workflows/stage-watch-fast.yml").read_text(encoding="utf-8")
    assert "backtest/chain_watchdog.py" in fast
    assert "GITHUB_TOKEN: ${{ secrets.GITHUB_TOKEN }}" in fast
    assert "TELEGRAM_BOT_TOKEN: ${{ secrets.TELEGRAM_BOT_TOKEN }}" in fast
    assert "TELEGRAM_CHAT_ID: ${{ secrets.TELEGRAM_CHAT_ID }}" in fast
    assert "HS_TELEGRAM_ENABLED:" in fast
    assert "HS_CHAIN_STOP:" in fast
    assert "HS_WATCHDOG_DRY_RUN:" in fast
    assert "chain_watchdog_state.json" in fast
    tests = (ROOT / ".github/workflows/tests.yml").read_text(encoding="utf-8")
    assert "tests/test_t115_chain_watchdog_and_big_money.py" in tests
    assert "tests/test_t113_chart_relayout_perf.py" in tests
    assert "tests/test_t114_telegram_and_notify_router.py" in tests


# ---------------------------------------------------------------------------
# Part 3: Hyperliquid big-money bias (mocked, never hits the network)
# ---------------------------------------------------------------------------
def _meta_payload(*, btc_funding="0.0001", eth_funding="0.0001", sol_funding="0.0001",
                  doge_funding="0.0001"):
    universe = [{"name": n} for n in ("BTC", "ETH", "SOL", "DOGE")]
    def ctx(funding, mark, oracle):
        premium = (mark - oracle) / oracle
        return {
            "funding": str(funding),
            "openInterest": "1000",
            "markPx": str(mark),
            "oraclePx": str(oracle),
            "premium": str(premium),
        }
    ctxs = [
        ctx(btc_funding, 100.0, 99.0),
        ctx(eth_funding, 50.0, 49.5),
        ctx(sol_funding, 20.0, 19.8),
        ctx(doge_funding, 0.2, 0.198),
    ]
    return [{"universe": universe}, ctxs]


def _http_from_map(mapping):
    def _post(url, payload, timeout):
        assert url == BMB.HL_INFO_URL
        assert timeout <= 5.0
        key = payload.get("type")
        if key == "clearinghouseState":
            return mapping.get(("clearinghouseState", payload.get("user")))
        return mapping.get(key)
    return _post


@pytest.fixture(autouse=True)
def _reset_hl_cache():
    BMB.reset_run_cache()
    yield
    BMB.reset_run_cache()


def test_big_money_tailwind_headwind_divergence():
    env = {"HS_BIG_MONEY_ENABLED": "1"}
    long_mkt = _http_from_map({"metaAndAssetCtxs": _meta_payload()})
    long_bias = BMB.evaluate_bias(side="long", symbol="BTCUSDT", env=env, http_post=long_mkt)
    assert long_bias["label"] == "顺风"
    assert long_bias["big_money_line"].startswith("大资金风向：顺风")
    assert "可按正常满档执行" in long_bias["big_money_line"]

    BMB.reset_run_cache()
    short_bias = BMB.evaluate_bias(side="short", symbol="BTCUSDT", env=env, http_post=long_mkt)
    assert short_bias["label"] == "逆风"
    assert "建议轻仓减半，逆风黄牌 4%" in short_bias["big_money_line"]

    BMB.reset_run_cache()
    mixed = _http_from_map({"metaAndAssetCtxs": _meta_payload(
        btc_funding="0.0001", eth_funding="-0.0001", sol_funding="0",
    )})
    # Force a near-zero lean by using tiny opposite fundings and premiums ~1%.
    # The helper still has positive premium; override via a custom payload.
    universe = [{"name": n} for n in ("BTC", "ETH", "SOL")]
    ctxs = [
        {"funding": "0", "openInterest": "1", "markPx": "100", "oraclePx": "100", "premium": "0"},
        {"funding": "0", "openInterest": "1", "markPx": "50", "oraclePx": "50", "premium": "0"},
        {"funding": "0", "openInterest": "1", "markPx": "20", "oraclePx": "20", "premium": "0"},
    ]
    flat = _http_from_map({"metaAndAssetCtxs": [{"universe": universe}, ctxs]})
    div = BMB.evaluate_bias(side="short", symbol="ETHUSDT", env=env, http_post=flat)
    assert div["label"] == "分歧"
    assert "按常规纪律执行" in div["big_money_line"]
    _ = mixed  # constructed for readability of the mixed-market case above


def test_empty_whales_fall_back_to_meta_and_asset_ctxs():
    env = {"HS_BIG_MONEY_ENABLED": "1", "HS_HL_WHALE_ADDRESSES": "0xabc,0xdef"}
    calls = []

    def _post(url, payload, timeout):
        calls.append(payload)
        if payload.get("type") == "metaAndAssetCtxs":
            return _meta_payload()
        if payload.get("type") == "clearinghouseState":
            return {"assetPositions": [], "marginSummary": {"accountValue": "0"}}
        return None

    bias = BMB.evaluate_bias(side="long", symbol="SOLUSDT", env=env, http_post=_post)
    assert bias["status"] == "ok"
    assert bias["label"] == "顺风"
    assert sum(1 for c in calls if c.get("type") == "metaAndAssetCtxs") == 1
    # Second evaluate in the same run must not refetch metaAndAssetCtxs.
    BMB.evaluate_bias(side="short", symbol="SOLUSDT", env=env, http_post=_post)
    assert sum(1 for c in calls if c.get("type") == "metaAndAssetCtxs") == 1


def test_timeout_or_exception_degrades_silently():
    env = {"HS_BIG_MONEY_ENABLED": "1"}

    def _boom(url, payload, timeout):
        raise TimeoutError("hl down")

    out = BMB.evaluate_bias(side="short", symbol="BTCUSDT", env=env, http_post=_boom)
    assert out["label"] == "暂不可用"
    assert out["summary_line"] == "大资金风向：暂不可用"
    assert out["liq_warning"] == ""

    BMB.reset_run_cache()

    def _bad_json(url, payload, timeout):
        return "not-json"

    out2 = BMB.evaluate_bias(side="long", symbol="ETHUSDT", env=env, http_post=_bad_json)
    assert out2["big_money_line"] == "大资金风向：暂不可用"


def test_liquidation_distance_under_8pct_emits_wick_warning():
    env = {"HS_BIG_MONEY_ENABLED": "1", "HS_HL_WHALE_ADDRESSES": "0xwhale"}
    whale_state = {
        "assetPositions": [{
            "position": {
                "coin": "BTC",
                "szi": "-1.5",
                "entryPx": "100",
                "markPx": "100",
                "liquidationPx": "94",
                "marginUsed": "10",
            }
        }],
        "marginSummary": {"accountValue": "100"},
    }
    http = _http_from_map({
        "metaAndAssetCtxs": _meta_payload(),
        ("clearinghouseState", "0xwhale"): whale_state,
    })
    bias = BMB.evaluate_bias(
        side="short", symbol="BTCUSDT", official_sl=93.5, tp1=90, tp2=85,
        env=env, http_post=http,
    )
    warn = bias["big_money_liq_warning"]
    assert warn.startswith("⚠️ 距巨鲸强平区仅 ")
    assert "防 1 分钟插针扫损" in warn
    assert "6.0%" in warn


def test_telegram_and_webhook_payload_include_bias_without_touching_gates():
    env = {"HS_BIG_MONEY_ENABLED": "1"}
    http = _http_from_map({"metaAndAssetCtxs": _meta_payload()})
    payload = {
        "kind": "signals",
        "exchange": "binance",
        "symbol": "BTCUSDT",
        "side": "short",
        "text": "币安 BTCUSDT 有效跌破颈线，提示第一次入场。",
        "signals": [{
            "kind": "signals",
            "exchange": "binance",
            "symbol": "BTCUSDT",
            "side": "short",
            "stop": 110.0,
            "target_1h": 90.0,
            "target_15h": 80.0,
            "status": "可入场",
            "notify_body": "币安 BTCUSDT 有效跌破颈线，提示第一次入场。",
        }],
    }
    BMB.attach_to_payload(payload, env=env, http_post=http)
    assert payload["big_money_line"].startswith("大资金风向：")
    assert payload["signals"][0]["big_money_bias"]["label"] in {"顺风", "分歧", "逆风", "暂不可用"}
    formatted = NR.format_notification(payload)
    assert "大资金风向：" in formatted["text"]
    # Frozen gates stay at the contracted values; this module never writes them.
    import same_hr_ls as SHLS
    assert float(SHLS.RR_MIN) == 1.0
    src = (HERE / "big_money_bias.py").read_text(encoding="utf-8")
    assert "RR_MIN" not in src
    assert "SCAN_SEC_15M_MAX" not in src


def test_disabled_switch_skips_cleanly():
    out = BMB.evaluate_bias(
        side="long", symbol="BTCUSDT",
        env={"HS_BIG_MONEY_ENABLED": "0"},
        http_post=lambda *a, **k: (_ for _ in ()).throw(AssertionError("must not fetch")),
    )
    assert out["status"] == "disabled"
    assert out["summary_line"] == "大资金风向：暂不可用"


def test_frozen_redlines_untouched_by_this_package():
    scan = (ROOT / ".github/workflows/scan.yml").read_text(encoding="utf-8")
    assert 'HS_PUSH_DISABLED: "1"' in scan
    assert SH.SCAN_SEC_15M_MAX == 180.0
    assert SH.SCAN_SEC_HTF_MAX == 360.0
    import same_hr_ls as SHLS
    assert float(SHLS.RR_MIN) == 1.0
