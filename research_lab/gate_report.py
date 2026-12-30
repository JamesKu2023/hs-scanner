"""Automated gate judge, metrics, and ±20% parameter-neighborhood robustness."""

from __future__ import annotations

import csv
import json
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

from research_lab.engine import BacktestResult, run_backtest
from research_lab.portfolio import RiskConfig


MS_PER_WEEK = 7 * 86_400_000
BJ = timezone(timedelta(hours=8))


@dataclass
class GateConfig:
    year_2024_min: float = 0.0  # 2024 >= 0 by default
    year_2025_min_exclusive: bool = True
    year_2026_min_exclusive: bool = True
    strict_all_years_positive: bool = False
    min_expectancy_r: float = 0.15
    max_drawdown_pct: float = 20.0
    min_net_r_ex_top2: float = 0.0  # strictly greater
    min_trades: int = 25
    years: tuple[int, ...] = (2024, 2025, 2026)


def _max_drawdown_pct(curve: Sequence[Any], init_equity: float) -> float:
    peak = init_equity
    max_dd = 0.0
    for pt in curve:
        eq = float(pt.equity)
        if eq > peak:
            peak = eq
        if peak > 0:
            dd = (peak - eq) / peak * 100.0
            if dd > max_dd:
                max_dd = dd
    return max_dd


def _trade_year(trade: Any, year_tz: str) -> int:
    if year_tz == "bj_entry":
        return datetime.fromtimestamp(trade.entry_time_ms / 1000.0, tz=BJ).year
    stamp = trade.exit_time_ms if trade.exit_time_ms is not None else trade.entry_time_ms
    return datetime.fromtimestamp(stamp / 1000.0, tz=timezone.utc).year


def compute_metrics(result: BacktestResult, year_tz: str = "utc_exit") -> dict[str, Any]:
    closed = [t for t in result.trades if t.exit_time_ms is not None]
    n = len(closed)
    wins = sum(1 for t in closed if t.net_pnl_u > 0)
    net_rs = [t.net_r for t in closed]
    net_r = sum(net_rs)
    expectancy = (net_r / n) if n else 0.0
    ranked = sorted(net_rs, reverse=True)
    net_r_ex_top2 = sum(ranked[2:]) if n > 2 else (0.0 if n <= 2 else sum(ranked[2:]))
    if n <= 2:
        net_r_ex_top2 = 0.0 if n == 0 else sum(ranked[2:])
    start = result.start_ms
    end = result.end_ms
    weeks = 0.0
    if start is not None and end is not None and end > start:
        weeks = (end - start) / MS_PER_WEEK
    trades_per_week = (n / weeks) if weeks > 0 else 0.0
    yearly: dict[str, float] = {"2024": 0.0, "2025": 0.0, "2026": 0.0}
    for t in closed:
        year = str(_trade_year(t, year_tz))
        yearly[year] = yearly.get(year, 0.0) + t.net_r
    total_return_pct = (
        (result.final_equity - result.init_equity) / result.init_equity * 100.0
        if result.init_equity
        else 0.0
    )
    recon = getattr(result, "internal_reconciliation_error_u", result.reconciliation_error_u)
    if abs(recon) < 1e-9:
        recon = 0.0
    return {
        "trades": n,
        "trades_per_week": trades_per_week,
        "win_rate": (wins / n) if n else 0.0,
        "net_r": net_r,
        "expectancy_r": expectancy,
        "net_r_ex_top2": net_r_ex_top2,
        "total_return_pct": total_return_pct,
        "max_drawdown_pct": _max_drawdown_pct(result.equity_curve, result.init_equity),
        "yearly_net_r": yearly,
        "total_fees_u": result.total_fees_u,
        "total_funding_u": result.total_funding_u,
        "reconciliation_error_u": recon,
        "internal_reconciliation_error_u": recon,
        "year_tz": year_tz,
        "init_equity": result.init_equity,
        "final_equity": result.final_equity,
        "rejected_count": len(result.rejected),
        "breaker_reasons": list(result.breaker_reasons),
        "tf_breakdown": getattr(result, "tf_breakdown", None),
    }


def judge_gates(metrics: Mapping[str, Any], cfg: GateConfig | None = None) -> dict[str, Any]:
    cfg = cfg or GateConfig()
    yearly = metrics.get("yearly_net_r") or {}
    failures: list[str] = []

    def year_val(year: int) -> float:
        return float(yearly.get(str(year), yearly.get(year, 0.0)) or 0.0)

    y2024 = year_val(2024)
    y2025 = year_val(2025)
    y2026 = year_val(2026)
    if cfg.strict_all_years_positive:
        if not (y2024 > 0 and y2025 > 0 and y2026 > 0):
            failures.append("years_not_strictly_positive")
    else:
        if y2024 < cfg.year_2024_min:
            failures.append("year_2024_negative")
        if cfg.year_2025_min_exclusive:
            if not (y2025 > 0):
                failures.append("year_2025_not_positive")
        elif y2025 < 0:
            failures.append("year_2025_negative")
        if cfg.year_2026_min_exclusive:
            if not (y2026 > 0):
                failures.append("year_2026_not_positive")
        elif y2026 < 0:
            failures.append("year_2026_negative")

    if float(metrics.get("expectancy_r", 0.0)) < cfg.min_expectancy_r:
        failures.append("expectancy_r")
    if float(metrics.get("max_drawdown_pct", 0.0)) >= cfg.max_drawdown_pct:
        failures.append("max_drawdown_pct")
    if not (float(metrics.get("net_r_ex_top2", 0.0)) > cfg.min_net_r_ex_top2):
        failures.append("net_r_ex_top2")
    if int(metrics.get("trades", 0)) < cfg.min_trades:
        failures.append("trades")
    recon = float(metrics.get("internal_reconciliation_error_u", metrics.get("reconciliation_error_u", 0.0)))
    if abs(recon) >= 1e-6:
        failures.append("reconciliation")

    verdict = "PASS" if not failures else "FAIL_GATE"
    return {"verdict": verdict, "failures": failures, "gates": {
        "year_2024": y2024,
        "year_2025": y2025,
        "year_2026": y2026,
        "expectancy_r": metrics.get("expectancy_r"),
        "max_drawdown_pct": metrics.get("max_drawdown_pct"),
        "net_r_ex_top2": metrics.get("net_r_ex_top2"),
        "trades": metrics.get("trades"),
        "internal_reconciliation_error_u": recon,
        "reconciliation_error_u": recon,
    }}


def metrics_table_markdown(rows: Sequence[Mapping[str, Any]]) -> str:
    headers = [
        "label",
        "verdict",
        "trades",
        "trades_per_week",
        "win_rate",
        "net_r",
        "expectancy_r",
        "net_r_ex_top2",
        "total_return_pct",
        "max_drawdown_pct",
        "net_r_2024",
        "net_r_2025",
        "net_r_2026",
        "total_fees_u",
        "total_funding_u",
        "internal_reconciliation_error_u",
    ]
    lines = ["| " + " | ".join(headers) + " |", "| " + " | ".join("---" for _ in headers) + " |"]
    for row in rows:
        m = row.get("metrics", row)
        yearly = m.get("yearly_net_r") or {}
        vals = [
            str(row.get("label", "")),
            str(row.get("verdict", "")),
            str(m.get("trades", "")),
            f"{float(m.get('trades_per_week', 0.0)):.4f}",
            f"{float(m.get('win_rate', 0.0)):.4f}",
            f"{float(m.get('net_r', 0.0)):.4f}",
            f"{float(m.get('expectancy_r', 0.0)):.4f}",
            f"{float(m.get('net_r_ex_top2', 0.0)):.4f}",
            f"{float(m.get('total_return_pct', 0.0)):.4f}",
            f"{float(m.get('max_drawdown_pct', 0.0)):.4f}",
            f"{float(yearly.get('2024', 0.0)):.4f}",
            f"{float(yearly.get('2025', 0.0)):.4f}",
            f"{float(yearly.get('2026', 0.0)):.4f}",
            f"{float(m.get('total_fees_u', 0.0)):.6f}",
            f"{float(m.get('total_funding_u', 0.0)):.6f}",
            f"{float(m.get('internal_reconciliation_error_u', m.get('reconciliation_error_u', 0.0))):.8f}",
        ]
        lines.append("| " + " | ".join(vals) + " |")
    return "\n".join(lines) + "\n"


def _numeric_param_items(params: Mapping[str, Any]) -> list[tuple[str, float]]:
    skip = {"tf"}
    out: list[tuple[str, float]] = []
    for k, v in params.items():
        if k in skip or isinstance(v, bool):
            continue
        if isinstance(v, (int, float)):
            out.append((k, float(v)))
    return out


def perturb_value(original: Any, factor: float) -> Any:
    if isinstance(original, bool) or not isinstance(original, (int, float)):
        return original
    raw = float(original) * factor
    if isinstance(original, int):
        perturbed = int(round(raw))
        if perturbed == original:
            if original == 0:
                # Keep a zero cooldown at 0 on the down shock; step to 1 on the up shock.
                perturbed = 0 if factor < 1.0 else 1
            else:
                perturbed = original + (1 if factor > 1 else -1)
        if original >= 0:
            perturbed = max(0, perturbed)
        elif original >= 1:
            perturbed = max(1, perturbed)
        return perturbed
    if isinstance(original, float) and original >= 0:
        return max(0.0, raw)
    return raw


def run_neighborhood(
    *,
    market: Any,
    strategy_mod: Any,
    base_params: Mapping[str, Any],
    risk: RiskConfig,
    gate_cfg: GateConfig | None = None,
    factors: tuple[float, float] = (0.8, 1.2),
) -> dict[str, Any]:
    """Re-run the strategy at ±20% on each numeric parameter."""
    gate_cfg = gate_cfg or GateConfig()
    base_result = run_backtest(market, [(strategy_mod, dict(base_params))], risk)
    base_metrics = compute_metrics(base_result)
    base_judge = judge_gates(base_metrics, gate_cfg)
    neighbors: list[dict[str, Any]] = []
    fragile = False
    for key, _ in _numeric_param_items(base_params):
        original = base_params[key]
        for factor in factors:
            new_params = dict(base_params)
            new_params[key] = perturb_value(original, factor)
            if new_params[key] == original:
                continue
            result = run_backtest(market, [(strategy_mod, new_params)], risk)
            metrics = compute_metrics(result)
            judged = judge_gates(metrics, gate_cfg)
            flipped = judged["verdict"] != base_judge["verdict"]
            sign_flip = (metrics["net_r"] > 0) != (base_metrics["net_r"] > 0) and base_metrics["trades"] > 0
            neighbor_fragile = flipped or sign_flip or (
                base_judge["verdict"] == "PASS" and judged["verdict"] != "PASS"
            )
            if neighbor_fragile:
                fragile = True
            neighbors.append(
                {
                    "param": key,
                    "factor": factor,
                    "value": new_params[key],
                    "metrics": metrics,
                    "verdict": judged["verdict"],
                    "failures": judged["failures"],
                    "fragile": neighbor_fragile,
                }
            )
    return {
        "base_verdict": base_judge["verdict"],
        "base_metrics": base_metrics,
        "fragile": fragile,
        "neighbors": neighbors,
    }


def append_trials_csv(path: Path | str, rows: Sequence[Mapping[str, Any]]) -> None:
    path = Path(path)
    fieldnames = [
        "timestamp_utc",
        "label",
        "strategies",
        "symbols",
        "tf",
        "verdict",
        "trades",
        "trades_per_week",
        "win_rate",
        "net_r",
        "expectancy_r",
        "net_r_ex_top2",
        "total_return_pct",
        "max_drawdown_pct",
        "net_r_2024",
        "net_r_2025",
        "net_r_2026",
        "total_fees_u",
        "total_funding_u",
        "internal_reconciliation_error_u",
        "fragile",
    ]
    exists = path.is_file()
    path.parent.mkdir(parents=True, exist_ok=True)
    now = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    with path.open("a", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        if not exists:
            writer.writeheader()
        for row in rows:
            m = row.get("metrics", {})
            yearly = m.get("yearly_net_r") or {}
            writer.writerow(
                {
                    "timestamp_utc": now,
                    "label": row.get("label", ""),
                    "strategies": row.get("strategies", ""),
                    "symbols": row.get("symbols", ""),
                    "tf": row.get("tf", ""),
                    "verdict": row.get("verdict", ""),
                    "trades": m.get("trades", ""),
                    "trades_per_week": m.get("trades_per_week", ""),
                    "win_rate": m.get("win_rate", ""),
                    "net_r": m.get("net_r", ""),
                    "expectancy_r": m.get("expectancy_r", ""),
                    "net_r_ex_top2": m.get("net_r_ex_top2", ""),
                    "total_return_pct": m.get("total_return_pct", ""),
                    "max_drawdown_pct": m.get("max_drawdown_pct", ""),
                    "net_r_2024": yearly.get("2024", ""),
                    "net_r_2025": yearly.get("2025", ""),
                    "net_r_2026": yearly.get("2026", ""),
                    "total_fees_u": m.get("total_fees_u", ""),
                    "total_funding_u": m.get("total_funding_u", ""),
                    "internal_reconciliation_error_u": m.get(
                        "internal_reconciliation_error_u", m.get("reconciliation_error_u", "")
                    ),
                    "fragile": row.get("fragile", ""),
                }
            )


def write_report(
    out_dir: Path | str,
    payload: Mapping[str, Any],
    markdown: str,
) -> tuple[Path, Path]:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    json_path = out / "gate_report.json"
    md_path = out / "gate_report.md"
    json_path.write_text(json.dumps(payload, indent=2, default=str) + "\n", encoding="utf-8")
    md_path.write_text(markdown, encoding="utf-8")
    return json_path, md_path


def build_payload(
    *,
    label: str,
    result: BacktestResult,
    gate_cfg: GateConfig | None = None,
    robustness: Mapping[str, Any] | None = None,
    year_tz: str = "utc_exit",
    baseline_gate_cfg: GateConfig | None = None,
) -> dict[str, Any]:
    metrics = compute_metrics(result, year_tz=year_tz)
    judged = judge_gates(metrics, gate_cfg)
    payload = {
        "label": label,
        "verdict": judged["verdict"],
        "failures": judged["failures"],
        "metrics": metrics,
        "gates": judged["gates"],
        "year_tz": year_tz,
        "internal_reconciliation_error_u": metrics["internal_reconciliation_error_u"],
        "strategies": result.strategies,
        "symbols": result.symbols,
        "tf": result.tf,
        "robustness": robustness,
        "trades": [
            {
                "trade_id": t.trade_id,
                "symbol": t.symbol,
                "strategy": t.strategy,
                "side": t.side,
                "entry_time_ms": t.entry_time_ms,
                "exit_time_ms": t.exit_time_ms,
                "entry_price": t.entry_price,
                "exit_price": t.exit_price,
                "net_pnl_u": t.net_pnl_u,
                "net_r": t.net_r,
                "fees_u": t.fees_u,
                "funding_u": t.funding_u,
                "exit_reason": t.exit_reason,
                "tp1_hit": t.tp1_hit,
                "tf": getattr(t, "tf", ""),
            }
            for t in result.trades
        ],
        "tf_breakdown": getattr(result, "tf_breakdown", None),
    }
    if baseline_gate_cfg is not None:
        base_metrics = compute_metrics(result, year_tz="bj_entry")
        base_judge = judge_gates(base_metrics, baseline_gate_cfg)
        payload["baseline_metrics"] = base_metrics
        payload["baseline_verdict"] = base_judge["verdict"]
        payload["baseline_failures"] = base_judge["failures"]
    return payload
