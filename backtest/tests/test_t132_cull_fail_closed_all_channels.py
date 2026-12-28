"""T-132: 形态淘汰全渠道 Fail-Closed 回归（OKX JTO-USDT-SWAP 4H 倒头肩 2026-12-25 12:00 错推 Telegram）。

只验证通知/绘图/入池出口拦截，不改任何策略或风控硬门。测试通过不是盈利验证。
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parent
for _p in (str(HERE), str(ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import first_break_prep as FBP  # noqa: E402
import notify_guard as NG  # noqa: E402
import notify_router as NR  # noqa: E402
import prebreak_watch_pool as PWP  # noqa: E402
import scan_htf as HTF  # noqa: E402
import stage_tracking_followup as STF  # noqa: E402
import telegram_notifier as TN  # noqa: E402
from hs_backtest import add_indicators  # noqa: E402

FIX = HERE / "tests" / "fixtures"
H4 = 14_400_000

# 线上预备池原样票据（state/stage_tracking/stage_tracking_followup_state.json，2026-12-25）
JTO_POOL_ITEM = {
    "exchange": "okx", "symbol": "JTO-USDT-SWAP", "tf": "4h", "timeframe": "4h",
    "side": "long", "pattern": "ihs", "status": "观望",
    "L": 460, "H": 490, "R": 509, "lt": 475, "rt": 508, "y1": 0.1628, "y2": 0.168,
    "H_time": "2026-12-22 00:00", "neck": 0.16815757575757576,
    "break_level": 0.16815757575757576, "official_entry": 0.16815757575757576,
    "entry": 0.16815757575757576, "stop": 0.15615357142857142, "target_1h": 0.20191515151515152,
    "rs_low": 0.159, "head_low": 0.1344, "current": 0.1656, "rr": 2.8121929009980424,
    "L_time": "2026-12-17 00:00", "R_time": "2026-12-25 04:00",
    "L_ms": 1797436800000, "H_ms": 1797868800000, "R_ms": 1798142400000,
    "lt_ms": 1797652800000, "rt_ms": 1798128000000,
    "registered_bar_ms": 1798142400000, "rs_ms": 1798142400000, "h_ms": 1797868800000,
    "early_bird_sent": False, "first_break_prep_sent": False, "cancelled": False,
}
TG_ENV = {"TELEGRAM_BOT_TOKEN": "123456:TESTTOKEN_do_not_leak", "TELEGRAM_CHAT_ID": "998877665",
          "HS_TELEGRAM_ENABLED": "1"}


class _Recorder:
    def __init__(self):
        self.calls = []

    def __call__(self, url, *, data, headers, timeout=30.0):
        self.calls.append(str(url).rstrip("/").rsplit("/", 1)[-1])
        return 200, '{"ok":true}'


def _load(name: str, end: int | None = None, cut: str | None = None):
    df = pd.read_csv(FIX / name)
    df["dt"] = pd.to_datetime(df["open_time"].astype("int64"), unit="ms", utc=True)
    if cut:
        df = df[df["dt"].dt.tz_convert("Asia/Shanghai") <= pd.Timestamp(cut, tz="Asia/Shanghai")]
    if end:
        df = df.iloc[:end]
    return add_indicators(df.reset_index(drop=True))


def _jto_df():
    return _load("jto_usdt_swap_4h_20261225.csv")


@pytest.fixture
def offline_prep(monkeypatch, tmp_path):
    df = _jto_df()
    monkeypatch.setattr(FBP, "fetch_prep_klines", lambda _row, tf=None: df)
    monkeypatch.setattr(FBP, "_prep_chart_dir", lambda chart_dir=None: tmp_path)
    return df


def _jto_enriched(df):
    row = dict(JTO_POOL_ITEM)
    return FBP.enrich_prep_row(row, df=df, chart_dir=None)


def test_jto_4h_cull_flags_survive_gate_restore(offline_prep):
    e = _jto_enriched(offline_prep)
    assert e["pattern_cull"] is True
    # 修复前：attach_prep_scores 还原入池旧值，把 notify_blocked_by_cull 抹成 None
    assert e["notify_blocked_by_cull"] is True
    assert e["pattern_cull_status"] == "形态淘汰·纵横不对称"
    assert e["status"] == "观望"
    assert [e[k] for k in ("score100_pattern", "score100_volume", "score100_rsi", "score100_macd")] == [0.0, 0.0, 0.0, 0.0]
    assert FBP.prep_row_cull_reason(e) == "pattern_cull"


def test_jto_4h_culled_prep_is_not_charted(offline_prep, tmp_path):
    payload = FBP.build_prep_payload(dict(JTO_POOL_ITEM))
    sig = payload["signals"][0]
    assert not payload.get("chart_path") and not payload.get("chart")
    assert not sig.get("chart_path") and not sig.get("chart")
    assert list(tmp_path.glob("*.png")) == []
    assert "形态 0/100 · 量能 0/100 · RSI 0/50 · MACD 0/50" in payload["text"]


def test_jto_4h_culled_blocked_on_guard_router_and_telegram(offline_prep):
    payload = FBP.build_prep_payload(dict(JTO_POOL_ITEM))
    g = NG.apply_runtime_guard(json.loads(json.dumps(payload)))
    assert g["blocked"] is True
    d = NR.decide_channels(json.loads(json.dumps(payload)), env=TG_ENV)
    assert d["blocked"] is True and d["send_telegram"] is False and d["send_grok"] is False
    assert d["reason"] in ("pattern_cull", "disqualified")
    rec = _Recorder()
    res = NR.send_telegram_for_payload(payload, env=TG_ENV, http_post=rec)
    assert res["ok"] is False and res["skipped"] is True
    assert rec.calls == []
    # 最终 Telegram 出口只拿到文案：四项评分全 0 也必须拒发
    formatted = NR.format_notification(payload)
    rec2 = _Recorder()
    out = TN.send_telegram_notification(formatted["text"], formatted.get("images") or [], env=TG_ENV, http_post=rec2)
    assert out["ok"] is False and str(out["error"]).startswith("tg_cull_guard:")
    assert rec2.calls == []


def test_jto_4h_culled_pool_item_not_sent_and_marked(offline_prep, tmp_path, monkeypatch):
    monkeypatch.setattr(STF, "STATE_PATH", tmp_path / "stage_state.json")
    item = dict(JTO_POOL_ITEM)
    key = PWP.pool_key(item)
    state = {"emitted": {}, "tickets": {}, "delivered_tickets": {}, PWP.POOL_KEY: {key: item}}
    r_ms = item["R_ms"]
    htf = [
        [r_ms, 0.1600, 0.1660, 0.1590, 0.1656, 1.0],
        [r_ms + H4, 0.1656, 0.1700, 0.1650, 0.1690, 1.0],
    ]
    posts = []
    logs = []
    rep = PWP.evaluate_pool(
        state=state,
        now_ms=r_ms + 2 * H4 + 60_000,
        post_fn=lambda p: posts.append(p) or (200, "bearer", "ok"),
        injected={key: {"ltf_bars": [], "htf_bars": htf, "htf_df": offline_prep}},
        log=logs.append,
    )
    assert posts == [], "culled JTO first_break_prep must not reach any channel"
    assert rep.get("culled") == 1
    assert state[PWP.POOL_KEY][key].get("culled_pattern") is True
    assert any("[tg-cull-guard]" in str(x) for x in logs)
    # 下一轮不再重复评估发送
    PWP.evaluate_pool(
        state=state, now_ms=r_ms + 2 * H4 + 120_000,
        post_fn=lambda p: posts.append(p) or (200, "bearer", "ok"),
        injected={key: {"ltf_bars": [], "htf_bars": htf, "htf_df": offline_prep}},
    )
    assert posts == []


def test_culled_watch_row_is_not_ingested(monkeypatch):
    df = _load("uni_4h_20261112.csv", end=209)
    rows = [r for r in HTF.live_rows("X", "4h", df, None, nested=False) if r.get("L") == 176]
    assert rows
    base = dict(rows[0])
    base.update(exchange="okx", symbol="UNIUSDT", tf="4h", timeframe="4h", side="short", pattern="hs", status="观望")
    monkeypatch.setattr(PWP, "_watch_row_from_htf", lambda *a, **k: [dict(base)])
    monkeypatch.setattr(PWP, "_watch_row_from_ihs", lambda *a, **k: [])
    monkeypatch.setattr(PWP, "_watch_still_unbroken", lambda *a, **k: True)
    monkeypatch.setattr(PWP, "resolve_rs_ms", lambda row: row.get("rs_ms") or row.get("R_ms") or 1)

    monkeypatch.setattr(PWP, "_cull_reason_on_frame", lambda *a, **k: "")
    pool_ok = {}
    assert PWP.ingest_frame(pool_ok, exchange="okx", symbol="UNIUSDT", tf="4h", df=df) == 1

    monkeypatch.setattr(PWP, "_cull_reason_on_frame", lambda *a, **k: "pattern_cull")
    pool_bad = {}
    logs = []
    assert PWP.ingest_frame(pool_bad, exchange="okx", symbol="UNIUSDT", tf="4h", df=df, log=logs.append) == 0
    assert pool_bad == {}
    assert any("ingest skip culled" in str(x) for x in logs)


def test_ingest_cull_probe_uses_existing_cull_decision():
    df = _load("uni_4h_20261112.csv", end=209)
    rows = [r for r in HTF.live_rows("X", "4h", df, None, nested=False) if r.get("L") == 176]
    row = dict(rows[0])
    row.update(exchange="okx", symbol="UNIUSDT", tf="4h", timeframe="4h", side="short", pattern="hs")
    assert PWP._cull_reason_on_frame(row, df) == ""
    culled = dict(row, pattern_cull=True)
    assert PWP._cull_reason_on_frame(culled, df) in ("pattern_cull", "")
    # 已带淘汰标记的行，冻结门本身也拒绝入池
    assert PWP._passes_frozen_gates(dict(row, pattern_cull=True)) is False
    assert PWP._passes_frozen_gates(dict(row, status="形态淘汰·纵横不对称")) is False


def test_normal_first_break_prep_not_harmed(monkeypatch, tmp_path):
    df = _load("ake_usdt_swap_1h_20261219.csv", cut="2026-12-19 13:00")
    import scan_ihs_long as SIL
    rows = [r for r in SIL.detect(df) if "可入场" in (r.get("status"), r.get("status_before_pr2"))]  # PR-2 F1: AKE rr_est≈4.25 被 RR_tp1<3.0 上限拦下属预期；本测试意图是图表/预备/淘汰口径，取拦截前状态
    assert rows
    row = dict(rows[-1])
    row.update(exchange="okx", symbol="AKE-USDT-SWAP", timeframe="1h", tf="1h", side="long", pattern="ihs")
    monkeypatch.setattr(FBP, "fetch_prep_klines", lambda _row, tf=None: df)
    payload = FBP.build_prep_payload(row)
    sig = payload["signals"][0]
    assert sig.get("pattern_cull") is False
    assert NG.payload_cull_reason(payload) == ""
    chart = payload.get("chart_path") or sig.get("chart_path")
    assert chart and Path(chart).is_file()
    assert NG.apply_runtime_guard(json.loads(json.dumps(payload)))["blocked"] is False
    d = NR.decide_channels(json.loads(json.dumps(payload)), env=TG_ENV)
    assert d["blocked"] is False and d["send_telegram"] is True
    formatted = NR.format_notification(payload)
    rec = _Recorder()
    out = TN.send_telegram_notification(formatted["text"], formatted.get("images") or [], env=TG_ENV, http_post=rec)
    assert out["ok"] is True and rec.calls


def test_system_health_messages_not_harmed():
    texts = [
        "【紧急】三栋：hs-scan-chain 自动修复连续失败\n原因：健康自检超时 215.4s > 180s\n连续失败：2 次",
        "hs-scan-chain 心跳正常，最近一轮 12:00 北京时间",
        "形态 —/100 · 量能 —/100 · RSI —/50 · MACD —/50",
    ]
    for t in texts:
        assert NG.telegram_text_cull_reason(t) == ""
        rec = _Recorder()
        out = TN.send_telegram_notification(t, [], env=TG_ENV, http_post=rec)
        assert out["ok"] is True, (t, out)
        assert rec.calls == ["sendMessage"]
    health = {"kind": "chain_watchdog", "text": texts[0]}
    assert NG.payload_cull_reason(health) == ""
    assert NG.four_scores_all_zero(health) is False
    # 只有部分为 0 不算全 0
    partial = {"score100_pattern": 0.0, "score100_volume": 30.0, "score100_rsi": 5.0, "score100_macd": 30.0}
    assert NG.four_scores_all_zero(partial) is False


def test_review_hub_skips_culled_ticket():
    import review_hub_sync as RHS
    culled_meta = {"event_id": "e-cull", "symbol": "JTO-USDT-SWAP", "pattern_cull": True,
                   "pattern_cull_status": "形态淘汰·纵横不对称"}
    ok_meta = {"event_id": "e-ok", "symbol": "AKE-USDT-SWAP", "pattern_cull": False}
    assert RHS._ticket_pattern_culled(culled_meta, {}) is True
    assert RHS._ticket_pattern_culled(ok_meta, {}) is False
    assert RHS._ticket_pattern_culled({"symbol": "X"}, {"status": "形态淘汰·纵横不对称"}) is True
