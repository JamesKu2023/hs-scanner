#!/usr/bin/env python3
"""Manual-only Telegram live verification helper.

Never invoked by CI, tests.yml, or scripts/preflight_dry_run.py.
Does not read or write state/, and never sends a Grok Bot webhook.

  python3 scripts/verify_telegram_push.py --dry-run
  python3 scripts/verify_telegram_push.py --live-test
"""
from __future__ import annotations

import argparse
import os
import sys
import tempfile
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[1]
BT = ROOT / "backtest"
if str(BT) not in sys.path:
    sys.path.insert(0, str(BT))

CST = ZoneInfo("Asia/Shanghai")


def _beijing_now() -> str:
    return datetime.now(CST).strftime("%Y-%m-%d %H:%M:%S")


def _write_chart(path: Path, stamp: str) -> Path:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager

    font = None
    for fp in (
        "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc",
        "/usr/share/fonts/truetype/wqy/wqy-microhei.ttc",
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.ttc",
    ):
        if Path(fp).is_file():
            font = font_manager.FontProperties(fname=fp)
            break

    fig, ax = plt.subplots(figsize=(8, 4.2), dpi=120)
    xs = list(range(12))
    ys = [100 + ((i * 3) % 7) - 2 for i in xs]
    ax.plot(xs, ys, color="#1f77b4", linewidth=1.8)
    title = f"HS Telegram 人工核验图  北京时间 {stamp}"
    if font is not None:
        ax.set_title(title, fontproperties=font)
        ax.set_xlabel("K线序号", fontproperties=font)
        ax.set_ylabel("价格", fontproperties=font)
    else:
        ax.set_title(f"HS Telegram verify  Beijing {stamp}")
        ax.set_xlabel("bar")
        ax.set_ylabel("px")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)
    return path


def _message(stamp: str) -> str:
    return (
        "🛠️ 【系统｜通道核验】\n"
        "👉 决策提示：这是维护者签核消息，不是开仓信号。\n"
        f"北京时间 {stamp}\n"
        "【人工核验】Telegram 直推通道测试\n"
        "这是一条中文通知正文，附图为实时北京时间标注图。\n"
        "本消息仅用于维护者签核，不触发 Grok Bot webhook，不改 state/，不下单。"
    )


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--dry-run", action="store_true", help="只生成文案与图，不访问 Telegram")
    g.add_argument("--live-test", action="store_true", help="向已配置的 Telegram 会话发送 1 条真实核验")
    args = ap.parse_args()

    stamp = _beijing_now()
    text = _message(stamp)
    tmp = Path(tempfile.mkdtemp(prefix="hs-tg-verify-"))
    chart = _write_chart(tmp / "beijing_verify.png", stamp)

    token_set = bool(os.environ.get("TELEGRAM_BOT_TOKEN", "").strip())
    chat_set = bool(os.environ.get("TELEGRAM_CHAT_ID", "").strip())
    print(
        f"[verify-telegram] stamp={stamp} chart={chart.name} "
        f"token={'set' if token_set else 'missing'} chat={'set' if chat_set else 'missing'} "
        f"mode={'live-test' if args.live_test else 'dry-run'}",
        flush=True,
    )
    print(text, flush=True)

    if args.dry_run:
        print("[verify-telegram] dry-run complete; no Telegram send, no Grok webhook, state/ untouched", flush=True)
        return 0

    import telegram_notifier as TN

    if not TN.telegram_enabled():
        print("[verify-telegram] live-test refused: TELEGRAM_BOT_TOKEN / TELEGRAM_CHAT_ID missing or HS_TELEGRAM_ENABLED=0", flush=True)
        return 2
    result = TN.send_telegram_notification(text, [chart], log=print)
    safe = {k: result.get(k) for k in ("ok", "skipped", "method", "chunks", "images", "error")}
    print("[verify-telegram] " + TN.redact_secrets(str(safe)), flush=True)
    return 0 if result.get("ok") else 1


if __name__ == "__main__":
    raise SystemExit(main())
