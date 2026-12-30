"""External baseline reconciliation against a reference trades CSV."""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

from research_lab.engine import BacktestResult, Trade


def _f(row: Mapping[str, str], *keys: str, default: float | None = None) -> float | None:
    for key in keys:
        if key in row and str(row[key]).strip() != "":
            return float(row[key])
    return default


def _s(row: Mapping[str, str], *keys: str, default: str = "") -> str:
    for key in keys:
        if key in row and str(row[key]).strip() != "":
            return str(row[key]).strip()
    return default


def load_baseline_trades(path: Path | str) -> list[dict[str, Any]]:
    path = Path(path)
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        for raw in reader:
            rows.append(
                {
                    "symbol": _s(raw, "symbol", "sym", "Symbol"),
                    "side": _s(raw, "side", "direction", default="short"),
                    "entry_time_ms": _f(raw, "entry_time_ms", "entry_ot", "entry_time", "entry_ts"),
                    "exit_time_ms": _f(raw, "exit_time_ms", "exit_time", "exit_ts"),
                    "entry_price": _f(raw, "entry_price", "entry_px", "entry"),
                    "exit_price": _f(raw, "exit_price", "exit_px", "exit"),
                    "net_pnl_u": _f(raw, "net_pnl_u", "net_u", "pnl", "net_pnl"),
                    "net_r": _f(raw, "net_r", "r", "R"),
                    "qty": _f(raw, "qty", "init_qty", "size"),
                }
            )
    return rows


def _trade_key(symbol: str, entry_time_ms: float | None, side: str) -> tuple[str, int, str]:
    return (symbol, int(entry_time_ms or 0), side)


def reconcile_baseline(
    result: BacktestResult,
    baseline_trades: Sequence[Mapping[str, Any]],
    *,
    baseline_final_equity: float | None = None,
) -> dict[str, Any]:
    lab = [
        {
            "symbol": t.symbol,
            "side": t.side,
            "entry_time_ms": t.entry_time_ms,
            "exit_time_ms": t.exit_time_ms,
            "entry_price": t.entry_price,
            "exit_price": t.exit_price,
            "net_pnl_u": t.net_pnl_u,
            "net_r": t.net_r,
            "qty": t.init_qty,
        }
        for t in result.trades
        if t.exit_time_ms is not None
    ]
    base = list(baseline_trades)
    lab_sum_r = sum(float(t["net_r"] or 0.0) for t in lab)
    base_sum_r = sum(float(t.get("net_r") or 0.0) for t in base)
    first_diff: dict[str, Any] | None = None
    n = max(len(lab), len(base))
    for i in range(n):
        left = lab[i] if i < len(lab) else None
        right = base[i] if i < len(base) else None
        if left is None or right is None:
            first_diff = {"index": i, "lab": left, "baseline": right, "reason": "count_mismatch"}
            break
        reasons = []
        if str(left["symbol"]) != str(right.get("symbol") or ""):
            reasons.append("symbol")
        if right.get("entry_time_ms") is not None and int(left["entry_time_ms"]) != int(right["entry_time_ms"]):
            reasons.append("entry_time_ms")
        if right.get("net_r") is not None and abs(float(left["net_r"]) - float(right["net_r"])) > 1e-6:
            reasons.append("net_r")
        if right.get("net_pnl_u") is not None and abs(float(left["net_pnl_u"]) - float(right["net_pnl_u"])) > 1e-6:
            reasons.append("net_pnl_u")
        if reasons:
            first_diff = {"index": i, "lab": left, "baseline": right, "reason": ",".join(reasons)}
            break
    equity_diff = None
    if baseline_final_equity is not None:
        equity_diff = result.final_equity - float(baseline_final_equity)
        if abs(equity_diff) < 1e-9:
            equity_diff = 0.0
    return {
        "baseline_trade_count_diff": len(lab) - len(base),
        "lab_trade_count": len(lab),
        "baseline_trade_count": len(base),
        "baseline_final_equity_diff_u": equity_diff,
        "lab_final_equity": result.final_equity,
        "baseline_sum_r_diff": lab_sum_r - base_sum_r,
        "lab_sum_r": lab_sum_r,
        "baseline_sum_r": base_sum_r,
        "first_diff": first_diff,
        "matched": first_diff is None and len(lab) == len(base) and abs(lab_sum_r - base_sum_r) < 1e-6,
    }


def write_trades_csv(path: Path | str, trades: Iterable[Trade]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "trade_id",
        "symbol",
        "strategy",
        "side",
        "entry_time_ms",
        "exit_time_ms",
        "entry_price",
        "exit_price",
        "qty",
        "net_pnl_u",
        "net_r",
        "fees_u",
        "funding_u",
        "exit_reason",
        "tp1_hit",
    ]
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for t in trades:
            writer.writerow(
                {
                    "trade_id": t.trade_id,
                    "symbol": t.symbol,
                    "strategy": t.strategy,
                    "side": t.side,
                    "entry_time_ms": t.entry_time_ms,
                    "exit_time_ms": t.exit_time_ms,
                    "entry_price": t.entry_price,
                    "exit_price": t.exit_price,
                    "qty": t.init_qty,
                    "net_pnl_u": t.net_pnl_u,
                    "net_r": t.net_r,
                    "fees_u": t.fees_u,
                    "funding_u": t.funding_u,
                    "exit_reason": t.exit_reason,
                    "tp1_hit": t.tp1_hit,
                }
            )
