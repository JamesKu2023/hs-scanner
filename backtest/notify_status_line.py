#!/usr/bin/env python3
"""Status header for break notices and tracking notices.

三栋 t534u 2026-12-16 20:11：不用他每次申报持仓。状态写跟踪阶段和入场提示。
不改门、止损或送达。
"""
from __future__ import annotations

STAGES = {
    "第一次通知（跌破颈线）",
    "提示第一次入场（轻仓，可亏15）",
    "第一次入场条件成立但已离开颈线，不追",
    "不入场（三根确认时已到斐波那契1.0～1.272）",
    "回攻颈线",
    "回攻颈线失败（提示第二次入场，加仓，可亏30）",
    "回攻颈线失败（已到斐波那契后不再入场）",
    "回攻颈线失败",
    "回攻颈线失败（已第二次入场后）",
    "回攻颈线成功",
    "回攻颈线成功（继续跟踪）",
    "回攻颈线成功（继续跟踪，单根站上仅记录）",
    "回攻颈线成功（持仓风险警告）",
    "回攻后越过右肩",
    "提示第三次入场（二次加仓，可亏50）",
    "提示第三次入场（反攻右肩失败，二次加仓可亏50）",
    "第一指引位（斐波那契1.0）",
    "第二指引位（斐波那契1.272）",
    "第三指引位（斐波那契1.618）",
    "量能偏高的上升警示",
    "量能偏高的下降警示",
    "建议离场",
    "建议离场（时间托底）",
    "部分止盈并建议离场（跨度滞留）",
    "建议离场（跨度滞留）",
    "提示第二次入场（分支B·反攻右肩失败，可亏35）",
    "提示第三次入场（分支B·收盘二次破颈，可亏30）",
    "提示第四次入场（分支B·破前极值，可亏20）",
    "建议离场（反攻右肩失败/止损）",
    "盘中打穿右肩防线（未收盘预警）",
    "破位失效",
    "提示第一次入场（轻仓）",
    "贴颈可入",
    "已离开，不追市价",
    "空间近尽，慎挂/放弃",
    "已兑现放弃",
    "首次回踩入场时机",
    "首根破颈预备预警",
    "回攻颈线失败（加仓至正式仓）",
    "提示第一加仓（顺势破前极值）",
    "提示加仓至正式仓（分支B·收盘二次破颈）",
    "提示第二次重仓加仓（分支B·破前极值）",
    "小周期前置回踩窗口",
    "小周期前置回踩窗口撤销",
    "反向孕育观察",
    "关旧开新",
    "旧票 20% 底仓强制离场提醒",
}


def status_header(*, stage: str, entry_hint: str, situation: str, summary: str | None = None) -> str:
    stage = (stage or "").strip()
    entry_hint = (entry_hint or "").strip()
    situation = (situation or "").strip()
    summary = (summary or "").strip()
    if stage not in STAGES:
        raise ValueError(f"stage must be one of {sorted(STAGES)}")
    if not entry_hint or not situation:
        raise ValueError("entry_hint and situation required")
    head = (
        f"阶段：{stage}\n"
        f"入场提示：{entry_hint}\n"
        f"当前：{situation}"
    )
    if summary:
        if not summary.startswith("概要："):
            summary = "概要：" + summary
        return summary + "\n" + head
    return head


def prepend_status(body: str, **kwargs) -> str:
    header = status_header(**kwargs)
    body = body or ""
    if body.startswith(("概要：", "阶段：")):
        return body
    return header + "\n" + body


if __name__ == "__main__":
    print(prepend_status(
        "示例",
        stage="第一次通知（跌破颈线）",
        entry_hint="尚未提示第一次入场",
        situation="已破位，开始跟踪",
    ))
