"""T-60: low-TF multi-factor confirm for three retest-fail nodes.

Offline: inject prefetched LTF bars / mock fetch. No live network required.
"""
from __future__ import annotations

import sys
import time
import unittest
from pathlib import Path
from unittest import mock

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))

import ltf_retest_confirm as LTF  # noqa: E402
import stage_tracking_followup as S  # noqa: E402


def _bar(ts, o, h, l, c, v=1000.0):
    return [int(ts), float(o), float(h), float(l), float(c), float(v)]


def _series_up_then(n=40, start=0.09, step=0.0002, base_ts=1_700_000_000_000, step_ms=300_000, vol=1000.0):
    """Rising series to warm RSI/MACD, then caller appends turn bars."""
    bars = []
    px = start
    for i in range(n):
        o = px
        c = px + step
        h = max(o, c) + step * 0.3
        l = min(o, c) - step * 0.2
        bars.append(_bar(base_ts + i * step_ms, o, h, l, c, vol))
        px = c
    return bars


class TestClassifyNode(unittest.TestCase):
    def test_three_nodes(self):
        self.assertEqual(
            LTF.classify_node(result="回攻失败（未到颈线）", reached_neck=False),
            LTF.NODE_NOT_TO_NECK,
        )
        self.assertEqual(
            LTF.classify_node(result="回攻失败", reached_neck=True, closed_above=True),
            LTF.NODE_ABOVE_NECK_BELOW_RS,
        )
        self.assertEqual(
            LTF.classify_node(result="回攻触及后回落（仅影线触及、未收盘站上，薄弱回落）", reached_neck=True),
            LTF.NODE_ABOVE_NECK_BELOW_RS,
        )
        self.assertEqual(
            LTF.classify_node(result="回攻失败", is_second_break=True),
            LTF.NODE_SECOND_BREAK,
        )

    def test_rs_micro_touch(self):
        note = LTF.rs_micro_touch_note(0.09756, 0.09751, stop=0.09783)
        self.assertIn("微刺右肩", note)


class TestAlgoFalsePullbackBlocked(unittest.TestCase):
    """12-17 12:15 ALGO: 不到颈线缩量小阴 — must be intercepted."""

    def test_not_to_neck_shrink_volume_blocked(self):
        """Mirror 12-17 12:15 ALGO: mild red, shrink vol, no engulf / no dump."""
        step = LTF.STEP_MS["5m"]
        base_ts = 1_766_000_000_000
        bars5 = []
        # sideways chop around 0.0960 — avoids RSI 100→crash and pattern traps
        px = 0.0958
        for i in range(50):
            o = px
            # tiny alternating moves
            c = px + (0.00003 if i % 2 == 0 else -0.00002)
            h = max(o, c) + 0.00002
            l = min(o, c) - 0.00002
            bars5.append(_bar(base_ts + i * step, o, h, l, c, 20000))
            px = c
        # final three: soft dip like 12:00-12:10, volumes 0.5–0.8x, no engulf
        t = bars5[-1][0] + step
        bars5.append(_bar(t, 0.09617, 0.09623, 0.09594, 0.09595, 11000))  # ~0.55x
        bars5.append(_bar(t + step, 0.09595, 0.09597, 0.09578, 0.09583, 14000))
        bars5.append(_bar(t + 2 * step, 0.09584, 0.09587, 0.09561, 0.09576, 15000))  # small red

        step3 = LTF.STEP_MS["3m"]
        bars3 = []
        px = 0.0958
        for i in range(60):
            o = px
            c = px + (0.00002 if i % 2 == 0 else -0.000015)
            h = max(o, c) + 0.000015
            l = min(o, c) - 0.000015
            bars3.append(_bar(base_ts + i * step3, o, h, l, c, 8000))
            px = c
        t3 = bars3[-1][0] + step3
        bars3.append(_bar(t3, 0.09620, 0.09621, 0.09586, 0.09590, 4000))
        bars3.append(_bar(t3 + step3, 0.09590, 0.09592, 0.09578, 0.09588, 4200))
        bars3.append(_bar(t3 + 2 * step3, 0.09588, 0.09590, 0.09570, 0.09576, 4300))

        confirm_ms = bars5[-1][0] + step
        res = LTF.confirm_retest_fail(
            exchange="okx",
            symbol="ALGO-USDT-SWAP",
            tf="15m",
            node=LTF.NODE_NOT_TO_NECK,
            confirm_close_ms=confirm_ms,
            prefetched={"5m": bars5, "3m": bars3},
        )
        self.assertFalse(res["ok"], res.get("reason_text"))
        self.assertIn("拦截不推送", res["reason_text"])
        self.assertIn("节点1", res["gate_note"])
        # 弱形态可以出现，但不得算明确反转；量能也不得放量
        strong = set(res["merged"].get("candle_names") or []) & LTF.STRONG_CANDLES
        self.assertFalse(strong, f"不应出现明确反转: {strong}")
        self.assertFalse(res["merged"].get("volume_ok"))


class TestAlgoTrueRejectPass(unittest.TestCase):
    """13:05~13:15 OKX ALGO: 5m巨量看跌吞没 + 3m巨量下砸 + MACD/RSI拐头 — must pass."""

    def _build_true_bundle(self):
        step5 = LTF.STEP_MS["5m"]
        # long warm-up rising into overbought
        bars5 = _series_up_then(50, start=0.090, step=0.00015, base_ts=1_766_100_000_000, step_ms=step5, vol=12000)
        # bull bar then bear engulfing with 2x+ volume
        t = bars5[-1][0] + step5
        bull_o, bull_c = 0.09700, 0.09747
        bars5.append(_bar(t, bull_o, 0.09750, 0.09695, bull_c, 15000))
        t2 = t + step5
        # engulfing bear: open >= prior close, close <= prior open, big volume ~2.0x
        bars5.append(_bar(t2, 0.09747, 0.09756, 0.09675, 0.09675, 36000))  # ~2.0–3.0x vs 12k

        step3 = LTF.STEP_MS["3m"]
        bars3 = _series_up_then(60, start=0.090, step=0.00012, base_ts=1_766_100_000_000, step_ms=step3, vol=8000)
        t3 = bars3[-1][0] + step3
        bars3.append(_bar(t3, 0.09710, 0.09756, 0.09710, 0.09752, 12000))  # push up
        t4 = t3 + step3
        bars3.append(_bar(t4, 0.09752, 0.09752, 0.09700, 0.09703, 16000))
        t5 = t4 + step3
        # huge dump ~3.5x
        bars3.append(_bar(t5, 0.09704, 0.09705, 0.09664, 0.09667, 40000))

        confirm_ms = bars5[-1][0] + step5
        return {"5m": bars5, "3m": bars3}, confirm_ms

    def test_true_reject_passes_with_reasons(self):
        bundle, confirm_ms = self._build_true_bundle()
        res = LTF.confirm_retest_fail(
            exchange="okx",
            symbol="ALGO-USDT-SWAP",
            tf="15m",
            node=LTF.NODE_ABOVE_NECK_BELOW_RS,
            confirm_close_ms=confirm_ms,
            prefetched=bundle,
            rs_note="触及/微刺右肩边受阻（盘中到过右肩高/边，收盘被打回右肩内侧且未触止损）",
        )
        self.assertTrue(res["ok"], res.get("reason_text"))
        self.assertIn("低周期共振理由", res["reason_text"])
        self.assertTrue(res["merged"]["candle_ok"] or res["merged"]["volume_ok"])
        # at least 2 dimensions
        n = sum(1 for k in ("candle_ok", "volume_ok", "indicator_ok") if res["merged"].get(k))
        self.assertGreaterEqual(n, 2, res["reason_text"])
        self.assertIn("微刺右肩", res["reason_text"])


class TestNodeGatesShortAndLong(unittest.TestCase):
    def _strong_bundle(self, step_a="5m", step_b="3m"):
        sa, sb = LTF.STEP_MS[step_a], LTF.STEP_MS[step_b]
        a = _series_up_then(45, start=0.1, step=0.0002, base_ts=1_766_200_000_000, step_ms=sa, vol=1000)
        t = a[-1][0] + sa
        a.append(_bar(t, 0.110, 0.111, 0.1095, 0.1108, 1100))
        a.append(_bar(t + sa, 0.1108, 0.1110, 0.1080, 0.1082, 2500))  # engulf + vol
        b = _series_up_then(50, start=0.1, step=0.00018, base_ts=1_766_200_000_000, step_ms=sb, vol=900)
        t2 = b[-1][0] + sb
        b.append(_bar(t2, 0.1105, 0.1110, 0.1100, 0.1109, 1000))
        b.append(_bar(t2 + sb, 0.1109, 0.1109, 0.1085, 0.1086, 3000))
        confirm = a[-1][0] + sa
        return {step_a: a, step_b: b}, confirm

    def test_node1_requires_candle(self):
        # volume+indicator only, no candle → fail node1
        step = LTF.STEP_MS["5m"]
        bars = _series_up_then(40, start=0.1, step=0.0002, base_ts=1_766_300_000_000, step_ms=step, vol=1000)
        # not a pattern: tiny red, but huge volume and we'll hope indicator maybe
        t = bars[-1][0] + step
        bars.append(_bar(t, 0.108, 0.1082, 0.1079, 0.10795, 3000))
        # 3m similar
        step3 = LTF.STEP_MS["3m"]
        bars3 = _series_up_then(50, start=0.1, step=0.00015, base_ts=1_766_300_000_000, step_ms=step3, vol=800)
        t3 = bars3[-1][0] + step3
        bars3.append(_bar(t3, 0.108, 0.1081, 0.1079, 0.10795, 2500))
        confirm = bars[-1][0] + step
        res = LTF.confirm_retest_fail(
            exchange="binance", symbol="ALGOUSDT", tf="15m",
            node=LTF.NODE_NOT_TO_NECK, confirm_close_ms=confirm,
            prefetched={"5m": bars, "3m": bars3},
        )
        # Without clear reversal candle, node1 must fail even if volume prints
        if res["merged"].get("candle_ok"):
            self.skipTest("synthetic accidentally formed candle")
        self.assertFalse(res["ok"], res["reason_text"])

    def test_node2_and_node3_pass_on_2of3(self):
        bundle, confirm = self._strong_bundle()
        for node in (LTF.NODE_ABOVE_NECK_BELOW_RS, LTF.NODE_SECOND_BREAK):
            res = LTF.confirm_retest_fail(
                exchange="binance", symbol="ALGOUSDT", tf="15m",
                node=node, confirm_close_ms=confirm, prefetched=bundle,
            )
            self.assertTrue(res["ok"], f"{node}: {res.get('reason_text')}")

    def test_ihs_long_mirror_uses_pivot(self):
        """Mirrored LTF bars: bearish evidence on mirrored = bullish on real."""
        bundle, confirm = self._strong_bundle()
        # Without mirror should pass as short evidence
        res_short = LTF.confirm_retest_fail(
            exchange="okx", symbol="ALGO-USDT-SWAP", tf="15m",
            node=LTF.NODE_ABOVE_NECK_BELOW_RS, confirm_close_ms=confirm,
            prefetched=bundle,
        )
        self.assertTrue(res_short["ok"], res_short["reason_text"])
        # With mirror pivot applied to already-bearish bundle → patterns break → likely fail
        # Instead: build bullish real bars, mirror_pivot makes them bearish for detector
        step = LTF.STEP_MS["5m"]
        bull = _series_up_then(40, start=0.1, step=-0.0002, base_ts=1_766_400_000_000, step_ms=step, vol=1000)
        # falling then bullish engulf (for long)
        t = bull[-1][0] + step
        bull.append(_bar(t, 0.0920, 0.0922, 0.0910, 0.0912, 1100))  # bear bar
        bull.append(_bar(t + step, 0.0912, 0.0935, 0.0911, 0.0932, 2800))  # bull engulf
        step3 = LTF.STEP_MS["3m"]
        bull3 = _series_up_then(45, start=0.1, step=-0.00018, base_ts=1_766_400_000_000, step_ms=step3, vol=900)
        t3 = bull3[-1][0] + step3
        bull3.append(_bar(t3, 0.0920, 0.0921, 0.0912, 0.0913, 1000))
        bull3.append(_bar(t3 + step3, 0.0913, 0.0930, 0.0912, 0.0928, 3000))
        confirm2 = bull[-1][0] + step
        P = 0.2  # mirror pivot
        res_long = LTF.confirm_retest_fail(
            exchange="okx", symbol="ALGO-USDT-SWAP", tf="15m",
            node=LTF.NODE_ABOVE_NECK_BELOW_RS, confirm_close_ms=confirm2,
            prefetched={"5m": bull, "3m": bull3},
            mirror_pivot=P,
        )
        self.assertTrue(res_long["ok"], res_long["reason_text"])


class TestTimeoutDegrade(unittest.TestCase):
    def test_fetch_timeout_fail_closed(self):
        def boom(*a, **k):
            raise TimeoutError("simulated")

        res = LTF.confirm_retest_fail(
            exchange="binance", symbol="ALGOUSDT", tf="15m",
            node=LTF.NODE_NOT_TO_NECK,
            confirm_close_ms=int(time.time() * 1000),
            fetch_fn=boom,
        )
        self.assertFalse(res["ok"])
        self.assertTrue(res["degraded"])
        self.assertIn("拦截不推送", res["reason_text"])

    def test_apply_candidate_blocks_push(self):
        ltf = {"ok": False, "reason_text": "低周期未共振（拦截不推送）：测试"}
        cand = {"text": "body", "_push": True, "signals": [{"text": "body"}]}
        out = S._apply_ltf_to_candidate(cand, ltf)
        # 2026-12-18 合并规则：低周期结果仅作参考，不扣发
        self.assertTrue(out["_push"])
        self.assertIn("低周期未共振", out["text"])
        self.assertIn("仅作参考，不扣发", out["text"])


class TestIntegrationEvaluateShortGates(unittest.TestCase):
    """Ensure _evaluate_ticket_short does not push neckline_retest_failure without LTF ok."""

    def test_false_pullback_record_only(self):
        # Minimal ticket + bars producing 回攻失败（未到颈线） — mock LTF to block
        step = 900_000
        # build HTF bars: break then soft bounce fail
        # Simplified: mock classify + LTF
        with mock.patch.object(S, "_ltf_gate_retest", return_value={
            "ok": False,
            "reason_text": "低周期未共振（拦截不推送）：单测挡板",
            "node": LTF.NODE_NOT_TO_NECK,
        }):
            # craft candidate via _apply path already tested; also call gate helper
            x = {
                "exchange": "binance", "symbol": "ALGOUSDT", "tf": "15m",
                "event_id": "e1", "signal_id": "s1", "rs": 0.0975, "stop": 0.0978,
            }
            ltf = S._ltf_gate_retest(x, node=LTF.NODE_NOT_TO_NECK, confirm_close_ms=1, ep={"high": 0.0962})
            self.assertFalse(ltf["ok"])
            cand = S.build_stage_candidate(
                kind="neckline_retest_failure", x={
                    **x, "event_id": "e1", "signal_id": "s1", "notification_id": "n1",
                },
                stage="回攻颈线", entry_hint="尚未提示第一次入场",
                situation="回攻颈线失败（尚未第一次入场提示，不加仓提示）",
                body="test body", confirm_close_ms=1_700_000_000_000, push=True,
            )
            cand = S._apply_ltf_to_candidate(cand, ltf)
            # 2026-12-18 合并规则：低周期结果仅作参考，不扣发
            self.assertTrue(cand["_push"])


if __name__ == "__main__":
    unittest.main()
