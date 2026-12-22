"""T-57 acceptance: cumulative target-total-loss (15/30/50) add-on sizing. Offline; network mocked."""
import json, subprocess, sys, time, unittest
from decimal import Decimal as D
from pathlib import Path
from unittest import mock
import runpy

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
import stage_tracking_followup as S  # noqa: E402
import break_sizing_notify as B  # noqa: E402

def _position_calc_dir() -> Path:
    """Repo-relative position_calc first (GitHub Actions checkout), then box production path."""
    _repo = Path(__file__).resolve().parents[2] / "position_calc"
    return _repo if (_repo / "three_stage.py").exists() else Path("/workspace/trading/position_calc")


_PC_DIR = _position_calc_dir()
TS = runpy.run_path(str(_PC_DIR / "three_stage.py"))
CALC = runpy.run_path(str(_PC_DIR / "calc.py"))


def market(exchange="binance", ct=D(1), lot=D("0.1")):
    Inst, Tier, MB = CALC["Instrument"], CALC["Tier"], CALC["MarketBundle"]
    if exchange == "okx":
        inst = Inst(exchange="okx", symbol="ALGO-USDT-SWAP", ct_val=D(10), ct_mult=D(1), lot_sz=D(1), min_sz=D(1),
                    tick_sz=D("0.00001"), max_lever=D(50), min_notional=None, qty_unit="contracts")
        tiers = [Tier(tier=1, min_sz=D(0), max_sz=D(1000000), mmr=D("0.01"), max_lever=D(50))]
    else:
        inst = Inst(exchange="binance", symbol="ALGOUSDT", ct_val=D(1), ct_mult=D(1), lot_sz=lot, min_sz=lot,
                    tick_sz=D("0.00001"), max_lever=D(50), min_notional=None, qty_unit="coins")
        tiers = [Tier(tier=1, min_sz=D(0), max_sz=D(1000000), mmr=D("0.01"), max_lever=D(50))]
    return MB(instrument=inst, tiers=tiers, last_price=D("0.096"), funding_rate_abs=D(0), funding_rate_signed="0",
              funding_ts_ms=None, fetched_at_bj="", sources={})


def build(exchange="binance", side="short", entry="0.096194", stop="0.097815", existing=None):
    m = market(exchange)
    ass = CALC["Assumptions"](taker_fee_rate=CALC["DEFAULT_TAKER"][exchange], slippage_bps=CALC["DEFAULT_SLIPPAGE_BPS"],
                              funding_settlements=0, funding_rate_abs=D(0), extra_headroom_usdt=CALC["DEFAULT_EXTRA_HEADROOM"])
    rows = []
    for name, cash in TS["STAGES"]:
        res = CALC["compute"](m, side, D(entry), D(stop), D(cash), ass)
        rows.append(dict(stage=name, cash_loss=cash, ok=True, base_qty=res.base_qty, mmr=res.mmr, tier=res.tier,
                         size=res.size, size_unit=res.size_unit, leverage=res.leverage,
                         initial_margin=res.initial_margin, notional_entry=res.notional_entry,
                         estimated_liq_price=res.estimated_liq_price))
    out = dict(exchange=exchange, symbol=m.instrument.symbol, side=side, entry=entry, stop=stop, stages=rows,
               locked_leverage=TS["_locked_leverage"](rows))
    TS["enrich_locked_and_combined"](out, m, side, entry, stop, ass.taker_fee_rate)
    TS["build_cumulative_plan"](out, m, side, entry, stop, ass, existing=existing)
    return out


class T57Plan(unittest.TestCase):
    def test_targets_are_total_loss(self):
        out = build()
        self.assertNotIn("cumulative_error", out)
        p = out["cumulative_plan"]
        self.assertEqual([x["target_total_loss"] for x in p], ["15", "30", "50"])
        s1 = D(p[0]["standalone"]["est_stop_loss"])
        self.assertLessEqual(s1, D(15)); self.assertGreater(s1, D("14.9"))
        t2 = p[1]["if_prior_filled"]; t3 = p[2]["if_prior_filled"]
        self.assertTrue(t2["need_add"]); self.assertTrue(t3["need_add"])
        # add tops total up to target, never above
        self.assertLessEqual(D(t2["combined"]["total_est_stop_loss"]), D(30))
        self.assertGreater(D(t2["combined"]["total_est_stop_loss"]), D("29.9"))
        self.assertLessEqual(D(t3["combined"]["total_est_stop_loss"]), D(50))
        self.assertGreater(D(t3["combined"]["total_est_stop_loss"]), D("49.9"))
        # combined size equals standalone size for the same target (same entry)
        self.assertEqual(D(t2["combined"]["size"]), D(p[1]["standalone"]["size"]))
        self.assertEqual(D(t3["combined"]["size"]), D(p[2]["standalone"]["size"]))
        for t in (t2, t3):
            self.assertGreaterEqual(D(t["combined"]["liq_mult"]), D("1.25"))
            self.assertFalse(t["combined"]["need_add_margin"])

    def test_okx_and_long(self):
        out = build("okx", entry="0.096254", stop="0.097837")
        self.assertNotIn("cumulative_error", out)
        self.assertIn("张", out["cumulative_plan"][0]["standalone"]["size_display"])
        out = build(side="long", stop="0.0945")
        self.assertNotIn("cumulative_error", out)
        self.assertTrue(out["cumulative_plan"][1]["if_prior_filled"]["need_add"])
        self.assertGreaterEqual(D(out["cumulative_plan"][2]["if_prior_filled"]["combined"]["liq_mult"]), D("1.25"))

    def test_existing_position_topup_and_no_add(self):
        out = build(existing={"qty": "20000", "entry": None, "margin": None})
        tg = {t["target_total_loss"]: t for t in out["existing_plan"]["targets"]}
        self.assertGreater(D(tg["15"]["prior_loss"]), D(30))
        self.assertFalse(tg["15"]["need_add"]); self.assertFalse(tg["30"]["need_add"])
        self.assertEqual(D(tg["30"]["add_size"]), 0)
        self.assertTrue(tg["50"]["need_add"])
        self.assertLessEqual(D(tg["50"]["combined"]["total_est_stop_loss"]), D(50))
        out = build("okx", entry="0.096254", stop="0.097837",
                    existing={"qty": "500", "entry": "0.0963", "margin": None})
        t = out["existing_plan"]["targets"][0]
        self.assertTrue(t["need_add"])
        self.assertEqual(D(t["combined"]["size"]), D(500) + D(t["add_size"]))
        self.assertNotEqual(D(t["combined"]["avg_entry"]), D("0.096254"))

    def test_text_has_required_wording_and_formula(self):
        out = build()
        t = TS["format_cumulative_text"](out)
        for w in ("目标总可亏15", "目标总可亏30", "目标总可亏50", "前序未成交", "若第一档（可亏15）已成交",
                  "若前序已成交", "需要加仓，还需加", "合并仓", "锁定安全杠杆", "手动核算公式", "只通知不下单"):
            self.assertIn(w, t)
        t30 = TS["format_cumulative_text"](out, stage_cash="30")
        self.assertIn("目标总可亏30", t30); self.assertNotIn("第一档 轻仓", t30); self.assertNotIn("目标总可亏50", t30)


def live_json():
    out = build()
    return out


class T57Tracking(unittest.TestCase):
    def setUp(self):
        S._SIZE_CACHE.clear()

    def _proc(self, data):
        m = mock.Mock(); m.returncode = 0; m.stdout = json.dumps(data, ensure_ascii=False, default=str)
        return m

    def test_tracking_uses_cumulative_text(self):
        data = live_json()
        X = dict(exchange="binance", symbol="ALGOUSDT", entry=0.096194, stop=0.097815)
        with mock.patch.object(S.subprocess, "run", return_value=self._proc(data)):
            t15 = S.format_size_block(X, "15")
            t30 = S.format_size_block(X, "30")
            t50 = S.format_size_block(X, "50")
        self.assertIn("第一档 轻仓（目标总可亏15）", t15)
        self.assertIn("① 前序未成交", t30); self.assertIn("② 若第一档（可亏15）已成交", t30)
        self.assertIn("② 若前序已成交", t50)
        self.assertIn("手动核算公式", t50)


class T57BreakNotice(unittest.TestCase):
    def setUp(self):
        B._CACHE.clear()

    def _proc(self):
        m = mock.Mock(); m.returncode = 0; m.stdout = json.dumps(live_json(), ensure_ascii=False, default=str); m.stderr = ""
        return m

    def test_short_close_break_payload_gets_block(self):
        payload = {"kind": "signals", "signals": [dict(signal_id="binance|ALGOUSDT|v6-15m|x|已破位·等回踩",
                   exchange="binance", symbol="ALGOUSDT", official_entry=0.096194, stop=0.097815,
                   notify_body="原文")]}
        with mock.patch.object(B.subprocess, "run", return_value=self._proc()) as m:
            n = B.attach_to_payload(payload)
            B.attach_to_payload(payload)  # idempotent
        self.assertEqual(n, 1)
        self.assertEqual(m.call_args.kwargs["timeout"], B.TIMEOUT_S)
        self.assertLessEqual(B.TIMEOUT_S, 6)
        body = payload["signals"][0]["notify_body"]
        self.assertTrue(body.startswith("原文"))
        self.assertEqual(sum(body.count(m) for m in B.MARKS), 1)
        self.assertIn("目标总可亏50", body)

    def test_long_ihs_and_touch(self):
        payload = {"signals": [
            dict(signal_id="ihs-long|okx|ALGO-USDT-SWAP|15m|x|可入场", exchange="okx", symbol="ALGO-USDT-SWAP",
                 side="long", entry=0.096, stop=0.0975, notify_body="多", notify_line="多"),
            dict(signal_id="touch|binance|ALGOUSDT|15m|short|x|touch", exchange="binance", symbol="ALGOUSDT",
                 side="short", neck=0.096194, official_stop=0.097815, notify_body="触线"),
        ]}
        with mock.patch.object(B.subprocess, "run", return_value=self._proc()) as m:
            self.assertEqual(B.attach_to_payload(payload), 2)
        self.assertIn("long", m.call_args_list[0].args[0])
        self.assertTrue(any(m in payload["signals"][0]["notify_line"] for m in B.MARKS))
        self.assertTrue(any(m in payload["signals"][1]["notify_body"] for m in B.MARKS))

    def test_stage_payload_and_missing_stop_skipped(self):
        payload = {"kind": "stage_first_entry_hint", "signals": [dict(signal_id="stage_x", stop=1, entry=1)]}
        with mock.patch.object(B.subprocess, "run", return_value=self._proc()) as m:
            self.assertEqual(B.attach_to_payload(payload), 0)
        self.assertEqual(m.call_count, 0)
        sig = dict(signal_id="touch|x", neck=0.1, notify_body="触线")
        with mock.patch.object(B.subprocess, "run", return_value=self._proc()) as m:
            self.assertFalse(B.attach_to_signal(sig))
        self.assertEqual(sig["notify_body"], "触线")

    def test_timeout_and_errors_never_block(self):
        logs = []
        for exc in (subprocess.TimeoutExpired("x", 6), OSError("net")):
            sig = dict(signal_id="binance|A", exchange="binance", symbol="A", official_entry=1, stop=1.1, notify_body="原文")
            with mock.patch.object(B.subprocess, "run", side_effect=exc):
                self.assertEqual(B.attach_to_payload({"signals": [sig]}, log=logs.append), 0)
            # 2026-12-19 09:57：核算失败也不阻断通知；正文只多出一行具体盈亏比（原文保留）
            self.assertTrue(sig["notify_body"].startswith("原文"))
            self.assertIn("盈亏比参考：盈亏比", sig["notify_body"])
        bad = mock.Mock(); bad.returncode = 1; bad.stdout = "oops"; bad.stderr = ""
        sig = dict(signal_id="binance|A", exchange="binance", symbol="A", official_entry=1, stop=1.1, notify_body="原文")
        with mock.patch.object(B.subprocess, "run", return_value=bad):
            B.attach_to_payload({"signals": [sig]}, log=logs.append)
        self.assertTrue(sig["notify_body"].startswith("原文"))
        self.assertIn("盈亏比参考：盈亏比", sig["notify_body"])
        self.assertTrue(any("超时" in x for x in logs))
        self.assertEqual(B.attach_to_payload(None), 0)


if __name__ == "__main__":
    unittest.main(verbosity=2)


# ---------------------------------------------------------------- T-57b
def _mkt(exchange="binance"):
    return market(exchange)


class T57bScenarios(unittest.TestCase):
    def test_stage2_two_scenarios_different_prices(self):
        m = _mkt()
        p1, p2, stop = "0.096194", "0.0955", "0.097815"
        s1 = TS["_single"](m, "short", p1, stop, "15", TS["_assumptions"](m, "binance"))
        sp = TS["scenario_plan"](m, "binance", "short", "30", p2, stop,
                                prior={"size": s1["size"], "avg": p1}, locked="22")
        c1 = sp["official"]["case1_entered"]; c2 = sp["official"]["case2_not_entered"]
        self.assertEqual(D(c1["prior_avg"]), D(p1))
        self.assertEqual(D(c1["price"]), D(p2))
        self.assertTrue(c1["need_add"])
        self.assertLessEqual(D(c1["combined"]["total_est_stop_loss"]), D(30))
        self.assertGreater(D(c1["combined"]["total_est_stop_loss"]), D("29.8"))
        comb_avg = D(c1["combined"]["avg_entry"])
        self.assertTrue(D(p2) < comb_avg < D(p1))
        # case 2 standalone at P2 equals prior+add approximately (same stop), and differs from P1 sizing
        self.assertEqual(D(c2["price"]), D(p2))
        self.assertLessEqual(D(c2["est_stop_loss"]), D(30))
        self.assertLess(D(c2["size"]), D(build()["cumulative_plan"][1]["standalone"]["size"]))
        t = TS["format_scenario_text"](sp, "binance", "ALGOUSDT")
        for w in ("情况一（前面已入场）", "情况二（前面未入场，本次首次单开）", "本次触发参考价 0.0955",
                  "不拆分布止损", "只通知不下单"):
            self.assertIn(w, t)

    def test_stage3_uses_recorded_combined_and_no_add_when_over(self):
        m = _mkt()
        sp = TS["scenario_plan"](m, "binance", "short", "50", "0.0948", "0.097815",
                                prior={"size": "14000", "avg": "0.0959", "basis": "按已记录第一、二档合并"}, locked="22")
        c1 = sp["official"]["case1_entered"]
        self.assertEqual(D(c1["prior_avg"]), D("0.0959"))
        self.assertTrue(c1["need_add"])
        self.assertLessEqual(D(c1["combined"]["total_est_stop_loss"]), D(50))
        self.assertIn("按已记录第一、二档合并", TS["format_scenario_text"](sp, "binance", "ALGOUSDT"))
        big = TS["scenario_plan"](m, "binance", "short", "50", "0.0948", "0.097815",
                                 prior={"size": "60000", "avg": "0.0959"}, locked="22")
        c1b = big["official"]["case1_entered"]
        self.assertFalse(c1b["need_add"])
        self.assertEqual(D(c1b["add_size"]), 0)
        self.assertIn("无需加仓", TS["format_scenario_text"](big, "binance", "ALGOUSDT"))

    def test_stage3_tight_stop_short_and_long_mirror(self):
        m = _mkt()
        sp = TS["scenario_plan"](m, "binance", "short", "50", "0.0948", "0.097815",
                                prior={"size": "14000", "avg": "0.0959"}, locked="22", tight_stop="0.0972")
        self.assertTrue(sp["tight_valid"])
        self.assertIn("tight", sp)
        self.assertGreater(D(sp["tight"]["case2_not_entered"]["size"]), D(sp["official"]["case2_not_entered"]["size"]))
        t = TS["format_scenario_text"](sp, "binance", "ALGOUSDT")
        self.assertIn("收紧保护止损参考（只紧不松）", t)
        self.assertIn("仅作保护参考，绝不放宽于官方止损", t)
        # looser than official -> rejected
        bad = TS["scenario_plan"](m, "binance", "short", "50", "0.0948", "0.097815", tight_stop="0.0985")
        self.assertFalse(bad["tight_valid"]); self.assertNotIn("tight", bad)
        # long mirror
        lp = TS["scenario_plan"](m, "binance", "long", "50", "0.0980", "0.0945",
                                prior={"size": "14000", "avg": "0.0965"}, locked="22", tight_stop="0.0952")
        self.assertTrue(lp["tight_valid"])
        lbad = TS["scenario_plan"](m, "binance", "long", "50", "0.0980", "0.0945", tight_stop="0.0940")
        self.assertFalse(lbad["tight_valid"])

    def test_tracking_tight_stop_helper_short_long(self):
        bars = [[i * 900000, 1, 1.01, 0.99, 1.0, 1] for i in range(20)]
        x = {"stop": 1.05}
        ts = S.tight_protection_stop(x, bars, {"last_fail_high": 1.02}, 1.0, "short")
        self.assertIsNotNone(ts); self.assertLess(ts, 1.05); self.assertGreater(ts, 1.0)
        self.assertIsNone(S.tight_protection_stop(x, bars, {"last_fail_high": 1.06}, 1.0, "short"))
        tl = S.tight_protection_stop({"stop": 0.95}, bars, {"last_fail_low": 0.98}, 1.0, "long")
        self.assertIsNotNone(tl); self.assertGreater(tl, 0.95); self.assertLess(tl, 1.0)
        self.assertIsNone(S.tight_protection_stop({"stop": 0.95}, bars, {"last_fail_low": 0.94}, 1.0, "long"))

    def test_tracking_records_and_rewrites_stage_blocks(self):
        m = _mkt()
        s1 = TS["_single"](m, "short", "0.0961", "0.097815", "15", TS["_assumptions"](m, "binance"))
        sp30 = TS["scenario_plan"](m, "binance", "short", "30", "0.0955", "0.097815",
                                  prior={"size": s1["size"], "avg": "0.0961"}, locked="22")
        sp30["_exchange"] = "binance"
        step = 900000
        bars = [[0, 0, 0, 0, 0.0963], [step, 0, 0, 0, 0.0961], [2 * step, 0, 0, 0, 0.0955]]
        x = dict(exchange="binance", symbol="ALGOUSDT", entry=0.096194, stop=0.097815, tp1=0.090, step=step, tf="15m")
        st = {"first_entry_hinted": True}
        c15 = {"kind": "stage_first_entry_hint", "text": "正文\n三档综合加仓核算 old", "signals": [
            {"confirm_close_ms": 2 * step, "text": "正文\n三档综合加仓核算 old"}]}
        fake15 = {"locked_leverage": "22", "cumulative_plan": [{"target_total_loss": "15", "standalone": {"ok": True, "size": s1["size"]}}]}
        with mock.patch.object(S, "run_three_stage", return_value=(fake15, None)):
            S.t57b_apply(x, bars, st, [c15])
        self.assertEqual(st["t57b_stages"]["15"]["price"], 0.0961)
        self.assertEqual(st["t57b_stages"]["15"]["size"], s1["size"])
        c30 = {"kind": "stage_second_entry_hint", "text": "正文\n三档综合加仓核算 old", "signals": [
            {"confirm_close_ms": 3 * step, "text": "正文\n三档综合加仓核算 old"}]}
        with mock.patch.object(S, "_run_scenario", return_value=(sp30, None)) as mm:
            S.t57b_apply(x, bars, st, [c30])
        args = mm.call_args.args
        self.assertEqual(args[2], 0.0955)  # real trigger price P2
        self.assertEqual(args[3]["avg"], 0.0961)  # recorded P1
        self.assertIn("情况一（前面已入场）", c30["text"])
        self.assertIn("情况二（前面未入场", c30["signals"][0]["text"])
        self.assertNotIn("old", c30["text"])
        self.assertEqual(st["t57b_stages"]["30"]["price"], 0.0955)
        self.assertIn("combined_avg", st["t57b_stages"]["30"])

    def test_break_notice_mentions_later_recalc(self):
        B._CACHE.clear()
        m = mock.Mock(); m.returncode = 0; m.stdout = json.dumps(live_json(), ensure_ascii=False, default=str); m.stderr = ""
        sig = dict(signal_id="binance|ALGOUSDT|x", exchange="binance", symbol="ALGOUSDT", official_entry=0.096194,
                   stop=0.097815, notify_body="原文")
        with mock.patch.object(B.subprocess, "run", return_value=m):
            B.attach_to_payload({"signals": [sig]})
        self.assertIn("后续若触发正式仓/第一加仓/第二次重仓节点", sig["notify_body"])
        self.assertIn("不拆分布止损", sig["notify_body"])
