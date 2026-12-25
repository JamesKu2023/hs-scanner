"""T-133：1H/4H 预备池倒头肩做多夹角门 [-9.0°, +6.0°]（含边界）。

线上缺陷：OKX RAY-USDT-SWAP 1H 倒头肩标准夹角 +9.0°，超出倒头肩镜像区间，
但预备池入池门用做空口径取 head_high，倒头肩票算不出角度而被跳过夹角检查。
统筹口径：倒头肩重算后仍算不出角度 → Fail-Closed 拦截。做空 [-6.0°, +9.0°] 不动。
只通知不下单；测试通过不是盈利验证。
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "research"))

import ihs_notify_gate as IG  # noqa: E402
import prebreak_watch_pool as PWP  # noqa: E402

H1 = 3_600_000

# 线上预备池原样票据（state/stage_tracking/stage_tracking_followup_state.json，2026-12-25 14:01）
RAY_POOL_ITEM = {
    "exchange": "okx", "symbol": "RAY-USDT-SWAP", "tf": "1h", "timeframe": "1h",
    "side": "long", "pattern": "ihs", "status": "观望",
    "L": 285, "H": 291, "R": 298, "lt": 286, "rt": 297, "y1": 1.3104, "y2": 1.3294,
    "H_time": "2026-12-25 04:00", "neck": 1.3328545454545453,
    "break_level": 1.3328545454545453, "official_entry": 1.3328545454545453,
    "entry": 1.3328545454545453, "stop": 1.290975, "target_1h": 1.4174090909090906,
    "rs_low": 1.3003, "head_low": 1.2483, "head_height": 0.08455454545454533,
    "current": 1.3287, "rr": 2.0189938676941486,
    "L_time": "2026-12-24 22:00", "R_time": "2026-12-25 11:00",
    "L_ms": 1798120800000, "H_ms": 1798142400000, "R_ms": 1798167600000,
    "lt_ms": 1798124400000, "rt_ms": 1798164000000,
    "registered_bar_ms": 1798171200000, "rs_ms": 1798167600000, "h_ms": 1798142400000,
    "early_bird_sent": False, "first_break_prep_sent": False, "cancelled": False,
}


def _ray(**kw):
    row = dict(RAY_POOL_ITEM)
    row.update(kw)
    return row


def _with_angle(monkeypatch, theta):
    monkeypatch.setattr(IG, "rounded_standard_neck_angle_deg_ihs", lambda *a, **k: theta)


def test_ray_standard_angle_is_plus_9_and_outside_ihs_band():
    assert IG.NECK_STANDARD_ANGLE_BAND == (-9.0, 6.0)
    assert PWP._ihs_pool_angle(RAY_POOL_ITEM) == 9.0
    assert "angle_out_of_band" in PWP._ihs_angle_block_reason(RAY_POOL_ITEM)


def test_ray_rejected_at_ingest_gate():
    logs = []
    assert PWP._passes_frozen_gates(_ray(), log=logs.append) is False
    assert any("[angle-gate]" in str(x) for x in logs)


def test_ray_not_ingested_into_pool(monkeypatch):
    monkeypatch.setattr(PWP, "_watch_row_from_htf", lambda *a, **k: [])
    monkeypatch.setattr(PWP, "_watch_row_from_ihs", lambda *a, **k: [_ray()])
    monkeypatch.setattr(PWP, "_watch_still_unbroken", lambda *a, **k: True)
    monkeypatch.setattr(PWP, "_cull_reason_on_frame", lambda *a, **k: "")
    pool = {}
    assert PWP.ingest_frame(pool, exchange="okx", symbol="RAY-USDT-SWAP", tf="1h", df=None) == 0
    assert pool == {}


def _eval(item, *, trigger):
    key = PWP.pool_key(item)
    state = {"emitted": {}, "tickets": {}, "delivered_tickets": {}, PWP.POOL_KEY: {key: item}}
    r_ms = int(item["R_ms"])
    if trigger == "htf_first_close":
        htf = [
            [r_ms, 1.3158, 1.3201, 1.3003, 1.3124, 1.0],
            [r_ms + H1, 1.3128, 1.3298, 1.3128, 1.3287, 1.0],
            [r_ms + 2 * H1, 1.3286, 1.3788, 1.3283, 1.3565, 1.0],
        ]
        ltf = []
    else:
        htf = [[r_ms, 1.3158, 1.3201, 1.3003, 1.3124, 1.0]]
        ltf = [
            [r_ms + H1, 1.3200, 1.3300, 1.3190, 1.3290, 1000.0],
            [r_ms + H1 + 900_000, 1.3340, 1.3560, 1.3335, 1.3550, 3000.0],
            [r_ms + H1 + 1_800_000, 1.3550, 1.3700, 1.3540, 1.3680, 3200.0],
        ]
    posts = []
    logs = []
    rep = PWP.evaluate_pool(
        state=state,
        now_ms=r_ms + 2 * H1 + 60_000,
        post_fn=lambda p: posts.append(p) or (200, "bearer", "ok"),
        injected={key: {"ltf_bars": ltf, "htf_bars": htf}},
        log=logs.append,
    )
    return state[PWP.POOL_KEY][key], posts, logs, rep


def _spy_enrich(monkeypatch):
    import first_break_prep as FBP

    calls = []
    orig = FBP.enrich_prep_row

    def _wrap(*a, **k):
        calls.append(1)
        return orig(*a, **k)

    monkeypatch.setattr(FBP, "enrich_prep_row", _wrap)
    return calls


def test_control_in_band_ray_geometry_would_trigger_first_break_prep(monkeypatch):
    # 同一组 K 线、同一票据，只把夹角换成门内值：证明触发条件本身成立。
    _with_angle(monkeypatch, 3.0)
    item, posts, logs, rep = _eval(_ray(), trigger="htf_first_close")
    assert posts and posts[0].get("kind") == "first_break_prep", (posts, logs, rep)


def test_control_in_band_ray_geometry_would_trigger_early_bird(monkeypatch):
    _with_angle(monkeypatch, 3.0)
    item, posts, logs, rep = _eval(_ray(), trigger="ltf")
    assert posts and posts[0].get("kind") == PWP.EARLY_KIND, (posts, logs, rep)


@pytest.mark.parametrize("trigger", ["htf_first_close", "ltf"])
def test_ray_pool_item_blocked_before_chart_and_send(monkeypatch, trigger):
    calls = _spy_enrich(monkeypatch)
    item, posts, logs, rep = _eval(_ray(), trigger=trigger)
    assert posts == []
    assert calls == [], "出带倒头肩票不得进入 enrich/绘图"
    assert item.get("blocked_angle") is True
    assert not item.get("first_break_prep_sent") and not item.get("early_bird_sent")
    assert rep.get("blocked_angle") == 1
    assert any("[angle-gate]" in str(x) for x in logs)


@pytest.mark.parametrize("theta", [11.8, -13.3, -19.8, 6.1, -9.1, 9.0])
def test_out_of_band_ihs_angles_blocked(monkeypatch, theta):
    _with_angle(monkeypatch, theta)
    assert PWP._passes_frozen_gates(_ray()) is False
    for trigger in ("htf_first_close", "ltf"):
        _item, posts, _logs, _rep = _eval(_ray(), trigger=trigger)
        assert posts == [], (theta, trigger)


@pytest.mark.parametrize("theta", [-9.0, 6.0, 0.0, -6.0, 3.6])
def test_in_band_ihs_angles_pass_including_bounds(monkeypatch, theta):
    _with_angle(monkeypatch, theta)
    assert PWP._ihs_angle_block_reason(_ray()) == ""
    assert PWP._passes_frozen_gates(_ray()) is True
    _item, posts, logs, rep = _eval(_ray(), trigger="htf_first_close")
    assert posts and posts[0].get("kind") == "first_break_prep", (theta, logs, rep)


def test_ihs_missing_angle_is_fail_closed():
    bare = _ray()
    for k in ("lt", "rt", "y1", "y2", "head_low"):
        bare.pop(k, None)
    assert PWP._ihs_pool_angle(bare) is None
    assert PWP._ihs_angle_block_reason(bare) == "angle_missing"
    assert PWP._passes_frozen_gates(bare) is False
    for trigger in ("htf_first_close", "ltf"):
        item, posts, _logs, _rep = _eval(dict(bare), trigger=trigger)
        assert posts == []
        assert item.get("blocked_angle") is True


def test_ihs_stored_angle_used_only_when_formula_cannot_compute():
    bare = _ray(neck_standard_angle_deg=1.0)
    for k in ("lt", "rt", "y1", "y2", "head_low"):
        bare.pop(k, None)
    assert PWP._ihs_angle_block_reason(bare) == ""
    # 公式可算时以公式为准：RAY 公式 +9.0 不被存值 +1.0 覆盖
    assert PWP._ihs_angle_block_reason(_ray(neck_standard_angle_deg=1.0)).startswith("angle_out_of_band")


def _short(**kw):
    row = {
        "exchange": "binance", "symbol": "BTCUSDT", "tf": "1h", "timeframe": "1h",
        "side": "short", "pattern": "hs", "status": "观望", "rr": 2.0,
    }
    row.update(kw)
    return row


@pytest.mark.parametrize("theta,ok", [(-6.0, True), (9.0, True), (0.0, True), (-6.1, False), (9.1, False)])
def test_short_band_unchanged(theta, ok):
    assert PWP._passes_frozen_gates(_short(neck_standard_angle_deg=theta)) is ok


def test_short_missing_angle_keeps_existing_behaviour():
    # 做空缺角度仍沿用原口径（不凭缺失新增否决）
    assert PWP._passes_frozen_gates(_short()) is True
