"""T-51 acceptance: three-stage sizing block in stage tracking notices. Offline (subprocess mocked)."""
import json, subprocess, sys, time, unittest
from pathlib import Path
from unittest import mock

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
import stage_tracking_followup as S  # noqa: E402
import notify_status_line as NSL  # noqa: E402
def _position_calc_dir() -> Path:
    """Repo-relative position_calc first (GitHub Actions checkout), then box production path."""
    _repo = Path(__file__).resolve().parents[2] / "position_calc"
    return _repo if (_repo / "three_stage.py").exists() else Path("/workspace/trading/position_calc")


_PC_DIR = _position_calc_dir()
sys.path.insert(0, str(_PC_DIR))


def fake_data(exchange="okx", need_add=False):
    unit = "contracts" if exchange == "okx" else "coins"
    def row(stage, cash, size, lev):
        disp = f"{size} 张（{size} 币）" if exchange == "okx" else f"{size} 币"
        return dict(stage=stage, cash_loss=cash, ok=True, size=str(size), size_unit=unit, size_display=disp,
                    leverage=str(lev), initial_margin="30", margin_at_locked="33.0", liq_at_locked="0.1034",
                    liq_mult_at_locked="2.03", estimated_liq_price="0.1034")
    comb = []
    for st, lab, cum in (("轻仓", "轻仓后", 6885), ("加仓", "轻仓＋加仓后", 20656), ("二次加仓", "三笔合并后", 43607)):
        comb.append(dict(after_stage=st, label=lab, cum_size=str(cum), cum_margin="97.79",
                         estimated_liq_price="0.1030", liq_mult="1.80" if need_add else "2.03",
                         need_add_margin=need_add, suggested_add_margin="12.5" if need_add else "0"))
    return dict(exchange=exchange, locked_leverage="21",
                stages=[row("轻仓", "15", 6885, 21), row("加仓", "30", 13771, 22), row("二次加仓", "50", 22951, 21)],
                combined=comb)


def proc(data, rc=0):
    m = mock.Mock()
    m.returncode = rc
    m.stdout = json.dumps(data, ensure_ascii=False)
    return m


X = dict(exchange="okx", symbol="WIF-USDT-SWAP", entry=0.099422, stop=0.101396, event_id="evt-t", signal_id="sig-t", tf="15m")


class T51(unittest.TestCase):
    def setUp(self):
        S._SIZE_CACHE.clear()

    def test_each_stage_has_size_locked_margin_liq(self):
        for cash, word, size in (("15", "轻仓（第一次入场", "6885 张"), ("30", "加仓（第二次入场", "13771 张"), ("50", "二次加仓（第三次入场", "22951 张")):
            S._SIZE_CACHE.clear()
            with mock.patch.object(S.subprocess, "run", return_value=proc(fake_data())):
                t = S.format_size_block(X, cash)
            self.assertIn(word, t)
            self.assertIn("建议数量：" + size, t)
            self.assertIn("锁定安全杠杆：21×", t)
            self.assertNotIn("保证金", t)
            self.assertIn("预估强平价：0.1034", t)
            self.assertIn("只通知不下单", t)

    def test_combined_only_from_second_stage_and_add_margin_hint(self):
        with mock.patch.object(S.subprocess, "run", return_value=proc(fake_data())):
            self.assertNotIn("合并仓", S.format_size_block(X, "15"))
        S._SIZE_CACHE.clear()
        with mock.patch.object(S.subprocess, "run", return_value=proc(fake_data(need_add=True))):
            t = S.format_size_block(X, "30")
        self.assertIn("合并仓（轻仓＋加仓后", t)
        self.assertIn("累计 20656 张", t)
        self.assertIn("请注意强平风险", t)
        self.assertNotIn("保证金", t)
        S._SIZE_CACHE.clear()
        with mock.patch.object(S.subprocess, "run", return_value=proc(fake_data(need_add=True))):
            t = S.format_size_block(X, "50")
        self.assertIn("累计 43607 张", t)

    def test_old_price_diff_field_no_longer_triggers_false_hint(self):
        d = fake_data()
        for r in d["stages"]:
            r["liq_vs_stop_distance"] = "0.002"  # price difference, old buggy comparison < 2.0
        d.pop("combined")
        with mock.patch.object(S.subprocess, "run", return_value=proc(d)):
            t = S.format_size_block(X, "30")
        self.assertNotIn("请注意强平风险", t)
        self.assertNotIn("保证金", t)

    def test_timeout_degrades(self):
        with mock.patch.object(S.subprocess, "run", side_effect=subprocess.TimeoutExpired("x", 12)) as m:
            t0 = time.time()
            t = S.format_size_block(X, "15")
        self.assertIn("暂未取到", t)
        self.assertIn("超时", t)
        self.assertEqual(m.call_args.kwargs.get("timeout"), S.SIZE_FETCH_TIMEOUT_S)
        self.assertLessEqual(S.SIZE_FETCH_TIMEOUT_S, 15)

    def test_exception_and_bad_output_degrade(self):
        with mock.patch.object(S.subprocess, "run", side_effect=OSError("boom")):
            self.assertIn("暂未取到", S.format_size_block(X, "30"))
        bad = mock.Mock(); bad.returncode = 1; bad.stdout = "not json"
        with mock.patch.object(S.subprocess, "run", return_value=bad):
            self.assertIn("暂未取到", S.format_size_block(X, "50"))
        self.assertIn("缺入场或止损", S.format_size_block(dict(exchange="okx", symbol="X"), "15"))

    def test_side_passed_and_cache(self):
        with mock.patch.object(S.subprocess, "run", return_value=proc(fake_data())) as m:
            S.format_size_block(dict(X, side="long"), "15")
            S.format_size_block(dict(X, side="long"), "30")
        self.assertEqual(m.call_count, 1)  # cached for same ticket
        self.assertIn("long", m.call_args.args[0])
        S._SIZE_CACHE.clear()
        with mock.patch.object(S.subprocess, "run", return_value=proc(fake_data())) as m:
            S.format_size_block(X, "15")
        self.assertIn("short", m.call_args.args[0])

    def test_candidate_opens_with_three_status_lines(self):
        with mock.patch.object(S.subprocess, "run", return_value=proc(fake_data())):
            c = S.build_stage_candidate(kind="k", x=X, stage="提示第一次入场（轻仓，可亏15）",
                                        entry_hint="第一次入场（轻仓，可亏15）", situation="连续 3 根收盘在颈下",
                                        body="正文", confirm_close_ms=1797400000000, stage_cash="15")
        lines = c["text"].split("\n")
        self.assertTrue(lines[0].startswith("概要："))
        self.assertTrue(lines[1].startswith("阶段："))
        self.assertTrue(lines[2].startswith("入场提示："))
        self.assertTrue(lines[3].startswith("当前："))
        self.assertNotIn("持仓未知", c["text"])
        self.assertIn("建议数量：6885 张", c["text"])
        self.assertFalse(c["signals"][0]["chase_allowed"])

    def test_three_stage_combined_math_offline(self):
        import runpy
        from decimal import Decimal as D
        ns = runpy.run_path(str(_PC_DIR / "three_stage.py"))
        calc = runpy.run_path(str(_PC_DIR / "calc.py"))
        Tier = calc["Tier"]; Inst = calc["Instrument"]; MB = calc["MarketBundle"]
        inst = Inst(exchange="okx", symbol="WIF-USDT-SWAP", ct_val=D(1), ct_mult=D(1), lot_sz=D(1), min_sz=D(1),
                    tick_sz=D("0.000001"), max_lever=D(50), min_notional=None, qty_unit="contracts")
        tiers = [Tier(tier=1, min_sz=D(0), max_sz=D(120000), mmr=D("0.0065"), max_lever=D(50))]
        market = MB(instrument=inst, tiers=tiers, last_price=D("0.1"), funding_rate_abs=D(0), funding_rate_signed="0",
                    funding_ts_ms=None, fetched_at_bj="", sources={})
        # fabricate: locked 40x would be unsafe combined -> expect add-margin suggestion
        rows = []
        for st, cash, size in (("轻仓", "15", 6885), ("加仓", "30", 13771), ("二次加仓", "50", 22951)):
            rows.append(dict(stage=st, cash_loss=cash, ok=True, size=str(size), base_qty=str(size), mmr="0.0065", tier=1,
                             notional_entry=str(D(size) * D("0.099422")), leverage="40"))
        out = dict(stages=rows, locked_leverage="40")
        ns["enrich_locked_and_combined"](out, market, "short", "0.099422", "0.101396", D("0.0005"))
        self.assertNotIn("combined_error", out)
        self.assertEqual(len(out["combined"]), 3)
        last = out["combined"][-1]
        self.assertTrue(last["need_add_margin"])
        self.assertGreater(D(last["suggested_add_margin"]), 0)
        # verify suggested margin restores >= 2x
        q = D(last["cum_base_qty"]); m = D(last["cum_margin"]) + D(last["suggested_add_margin"])
        liq = calc["okx_liq_price"]("short", D("0.099422"), q, m, D("0.0065"), D("0.0005"))
        mult = (liq - D("0.099422")) / (D("0.101396") - D("0.099422"))
        self.assertGreaterEqual(mult, D("1.999"))
        out2 = dict(stages=[dict(r) for r in rows], locked_leverage="21")
        ns["enrich_locked_and_combined"](out2, market, "short", "0.099422", "0.101396", D("0.0005"))
        self.assertFalse(out2["combined"][-1]["need_add_margin"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
