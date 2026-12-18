# 观察档纸面记账（near-miss，未验证，不下单）

更新时间：2026-12-18 14:50:26（北京时间）
观察档权益：1.0218（起始 1.0000，每笔按 0.5% 风险）
已平 7 笔，平均 +1.862R，PF —。

本账本与正式账本（paper_journal.json）完全分开：不计入正式统计、不触发正式熔断。
15m 纸面亏损不再停发观察提醒；观察单仍在这里记账。

## 当前未平（1）

| 合约 | 状态 | 提醒 | 差的条件 | 官方入场 | 止损 | 1.0H | 1.5H | 已实现/盯市 |
|---|---|---|---|---|---|---|---|---|
| 币安 JCTUSDT | 持有中 | 已推 | 右肩没有 MACD 转弱（无死叉、无柱体连缩、无头对左肩背离） | 0.004811 | 0.005933 | 0.001824 | 0.000144 | +3.020R |

## 最近已平（最多 20 笔）

| 合约 | 平仓时间 | 差的条件 | 触价 | pnl_R |
|---|---|---|---|---|
| 币安 XRPUSDT | 2026-11-15 04:00 | neck_flat | target_1.5H | +2.010R |
| 欧易 ARB-USDT-SWAP | 2026-11-15 00:00 | rs_macd | target_1.5H | +1.938R |
| 欧易 LINK-USDT-SWAP | 2026-11-15 00:00 | rs_macd | target_1.5H | +2.027R |
| 币安 ARBUSDT | 2026-11-15 00:00 | rs_macd | target_1.5H | +2.591R |
| 欧易 XRP-USDT-SWAP | 2026-11-13 10:45 | rs_macd | target_1.5H | +1.705R |
| 币安 XRPUSDT | 2026-11-13 10:45 | rs_macd | target_1.5H | +1.741R |
| 币安 ARIAUSDT | 2026-11-13 03:15 | rs_macd | stop_breakeven | +1.024R |

## 文件

- 源数据：`scan_out/paper_watch_journal.json`
- 表格：`scan_out/paper_watch_trades.csv`
- 本快照：`scan_out/paper_watch_journal.md`

绝不自动下单。
