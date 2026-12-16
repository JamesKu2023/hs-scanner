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
    "回攻颈线",
    "回攻颈线失败（提示第二次入场，加仓，可亏30）",
    "回攻颈线成功",
    "回攻后越过右肩",
    "第一指引位（斐波那契1.0）",
    "第二指引位（斐波那契1.272）",
    "第三指引位（斐波那契1.618）",
    "建议离场",
    "破位失效",
}


def status_header(*, stage: str, entry_hint: str, situation: str) -> str:
    stage = (stage or "").strip()
    entry_hint = (entry_hint or "").strip()
    situation = (situation or "").strip()
    if stage not in STAGES:
        raise ValueError(f"stage must be one of {sorted(STAGES)}")
    if not entry_hint or not situation:
        raise ValueError("entry_hint and situation required")
    return (
        f"阶段：{stage}\n"
        f"入场提示：{entry_hint}\n"
        f"当前：{situation}"
    )


def prepend_status(body: str, **kwargs) -> str:
    header = status_header(**kwargs)
    body = body or ""
    if body.startswith("阶段："):
        return body
    return header + "\n" + body


if __name__ == "__main__":
    print(prepend_status(
        "示例",
        stage="第一次通知（跌破颈线）",
        entry_hint="尚未提示第一次入场",
        situation="已破位，开始跟踪",
    ))
