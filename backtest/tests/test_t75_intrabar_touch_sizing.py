"""T-74 part 3: intrabar first-touch notices carry the same 15/30/50 sizing block as close-break notices."""
from __future__ import annotations

import sys
from pathlib import Path
from unittest import mock

BT = Path(__file__).resolve().parents[1]
if str(BT) not in sys.path:
    sys.path.insert(0, str(BT))

import break_sizing_notify as BSN  # noqa: E402
import intrabar_touch_notify as ITN  # noqa: E402
import scan_runner as SR  # noqa: E402


def _ev(side):
    base = dict(kind="touch", side=side, pattern=("ihs" if side == "long" else "hs"),
                exchange="binance", symbol="MORPHOUSDT", touch_bar_shanghai="2026-12-18 16:45",
                neck=1.4440, official_entry=1.4440, open=1.441, high=1.447, low=1.440, close=1.444)
    base["official_stop"] = 1.4309642857 if side == "long" else 1.456
    return base


def _run_with_capture(monkeypatch, tmp_path, side):
    sent = []
    monkeypatch.setattr(ITN, "enabled", lambda: True)
    monkeypatch.setattr(ITN, "LAST_RUN", tmp_path / "last.json")
    monkeypatch.setattr(ITN, "LEDGER", tmp_path / "ledger.json")
    monkeypatch.setattr(ITN, "OUT_DIR", tmp_path)
    monkeypatch.setattr(ITN.ITR, "load_watchlist", lambda *a, **k: [{"exchange": "binance", "symbol": "MORPHOUSDT"}])
    monkeypatch.setattr(ITN.ITR, "run_intrabar_check", lambda **k: {"events": [_ev(side)], "errors": []})

    def post(body):
        sent.append(body)
        return 200, "bearer", ""
    ITN.run_once(post_fn=post, force=True)
    assert len(sent) == 1
    return sent[0]


def test_touch_notice_has_three_tier_sizing_under_binance_451_both_sides(monkeypatch, tmp_path):
    monkeypatch.setenv("HS_SIM_FAPI_451", "1")
    monkeypatch.setenv("CALC_SPEC_CACHE_TTL_S", "0")  # stale repo cache must still be used
    for side in ("long", "short"):
        BSN._CACHE.clear()
        body = _run_with_capture(monkeypatch, tmp_path, side)
        sig = body["signals"][0]
        for f in ("notify_body", "notify_line", "note"):
            txt = sig[f]
            assert "四档综合加仓核算（15m 稳健档(10/20/35/50)" in txt, (side, f)
            assert "最高安全整数杠杆（锁定）" in txt and "第一档" in txt and "保证金" not in txt and "预估强平价" in txt
            assert "核算失败" not in txt
        assert sig["t57_sizing_status"] == "ok"
        assert body["notify_lines"] == [sig["notify_line"]]
        # scan_runner.post_webhook applies presentation (notify_body = note) then attaches again:
        SR.apply_notify_presentation(sig, None)
        assert "最高安全整数杠杆（锁定）" in sig["notify_body"]
        BSN.attach_to_payload(body)
        assert sig["notify_body"].count("最高安全整数杠杆（锁定）") == 1
        assert body["notify_lines"][0] == sig["notify_line"]


def test_touch_notice_sizing_failure_writes_real_reason_not_truncation(monkeypatch, tmp_path):
    for side in ("long", "short"):
        with mock.patch.object(BSN, "fetch_block_with_reason", return_value=(None, "CalcError: NOT_FOUND MORPHOUSDT")):
            body = _run_with_capture(monkeypatch, tmp_path, side)
        sig = body["signals"][0]
        assert sig["t57_sizing_status"] == "failed"
        for f in ("notify_body", "notify_line", "note"):
            assert "核算失败（CalcError: NOT_FOUND MORPHOUSDT；非报文截断）" in sig[f]
            assert "截断，" not in sig[f]
        assert body["notify_lines"] == [sig["notify_line"]]
        SR.apply_notify_presentation(sig, None)
        assert "核算失败（CalcError: NOT_FOUND MORPHOUSDT" in sig["notify_body"]
