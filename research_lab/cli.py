"""CLI for the isolated research_lab backtesting workbench."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from research_lab.data_loader import DEFAULT_DATA_DIR, DataError, list_symbols, load_market, parse_timestamp_ms
from research_lab.engine import run_backtest
from research_lab.gate_report import (
    GateConfig,
    append_trials_csv,
    build_payload,
    compute_metrics,
    judge_gates,
    metrics_table_markdown,
    run_neighborhood,
    write_report,
)
from research_lab.portfolio import RiskConfig
from research_lab.strategies import get_strategy, list_strategies, resolve_params


def _parse_symbols(text: str | None, data_dir: str, tf: str) -> list[str]:
    if text:
        return [s.strip().upper() for s in text.split(",") if s.strip()]
    found = list_symbols(data_dir, tf)
    if not found:
        raise DataError(f"no symbols found in {data_dir} for tf={tf}")
    return found


def _parse_strategies(text: str) -> list[str]:
    names = [s.strip() for s in text.split(",") if s.strip()]
    if not names:
        raise ValueError("at least one strategy is required")
    return names


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="research_lab",
        description="Isolated multi-strategy backtest and gate-evaluation workbench",
    )
    p.add_argument("--data-dir", default=DEFAULT_DATA_DIR, help="Directory of SYMBOL_tf.csv files")
    p.add_argument("--symbols", default=None, help="Comma-separated symbols; default = all in data-dir")
    p.add_argument("--strategies", default="v5.1-SHORT", help="Comma-separated strategy names")
    p.add_argument("--tf", default="4h", choices=["1h", "2h", "4h", "1d"])
    p.add_argument("--start", default=None, help="Inclusive start timestamp (ms or ISO)")
    p.add_argument("--end", default=None, help="Inclusive end timestamp (ms or ISO)")
    p.add_argument("--init-equity", type=float, default=10_000.0)
    p.add_argument("--risk-pct", type=float, default=0.02)
    p.add_argument("--max-notional-mult", type=float, default=3.0)
    p.add_argument("--max-concurrent", type=int, default=2)
    p.add_argument("--max-unprotected", type=int, default=1)
    p.add_argument("--strict-years", action="store_true", help="Require 2024/2025/2026 all strictly > 0")
    p.add_argument("--robustness", action="store_true", help="Run ±20%% parameter neighborhood")
    p.add_argument("--portfolio", action="store_true", help="Combine strategies in one book")
    p.add_argument("--out-dir", default=None, help="Output directory for JSON/Markdown reports")
    p.add_argument("--append-trials-csv", default=None, help="Append a trials row to this CSV path")
    p.add_argument("--list-strategies", action="store_true")
    p.add_argument("--params-json", default=None, help="JSON object of strategy param overrides")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.list_strategies:
        names = sorted({getattr(m, "NAME") for m in list_strategies().values()})
        print("\n".join(names))
        return 0

    data_dir = args.data_dir
    try:
        symbols = _parse_symbols(args.symbols, data_dir, args.tf)
        strategy_names = _parse_strategies(args.strategies)
    except (DataError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    start_ms = parse_timestamp_ms(args.start) if args.start else None
    end_ms = parse_timestamp_ms(args.end) if args.end else None
    overrides: dict[str, Any] = {}
    if args.params_json:
        overrides = json.loads(args.params_json)

    try:
        market = load_market(data_dir, symbols, args.tf, start_ms=start_ms, end_ms=end_ms)
    except DataError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    risk = RiskConfig(
        risk_pct=args.risk_pct,
        max_notional_mult=args.max_notional_mult,
        max_concurrent=args.max_concurrent,
        max_unprotected_positions=args.max_unprotected,
        init_equity=args.init_equity,
        max_open_risk_pct=max(args.risk_pct, 0.02),
    )
    gate_cfg = GateConfig(strict_all_years_positive=args.strict_years)

    loaded = []
    for name in strategy_names:
        mod = get_strategy(name)
        params = resolve_params(mod, overrides.get(getattr(mod, "NAME", name), overrides) if overrides else None)
        # If overrides is a flat dict of params, apply to every strategy.
        if overrides and getattr(mod, "NAME", name) not in overrides and not any(
            isinstance(v, dict) for v in overrides.values()
        ):
            params = resolve_params(mod, overrides)
        loaded.append((mod, params, getattr(mod, "NAME", name)))

    reports: list[dict[str, Any]] = []
    table_rows: list[dict[str, Any]] = []

    runs: list[tuple[str, list[tuple[Any, dict[str, Any]]]]] = []
    if args.portfolio or len(loaded) == 1:
        runs.append(("+".join(n for _, _, n in loaded), [(m, p) for m, p, _ in loaded]))
    else:
        for mod, params, name in loaded:
            runs.append((name, [(mod, params)]))
        runs.append(("portfolio:" + "+".join(n for _, _, n in loaded), [(m, p) for m, p, _ in loaded]))

    for label, strat_pairs in runs:
        result = run_backtest(market, strat_pairs, risk)
        robustness = None
        fragile = False
        if args.robustness and len(strat_pairs) == 1:
            robustness = run_neighborhood(
                market=market,
                strategy_mod=strat_pairs[0][0],
                base_params=strat_pairs[0][1],
                risk=risk,
                gate_cfg=gate_cfg,
            )
            fragile = bool(robustness.get("fragile"))
        payload = build_payload(label=label, result=result, gate_cfg=gate_cfg, robustness=robustness)
        payload["fragile"] = fragile
        reports.append(payload)
        table_rows.append(
            {
                "label": label,
                "verdict": payload["verdict"],
                "metrics": payload["metrics"],
            }
        )

    markdown = metrics_table_markdown(table_rows)
    out_dir = Path(args.out_dir) if args.out_dir else Path("research_lab") / "output"
    combined = {"reports": reports, "table_markdown": markdown}
    json_path, md_path = write_report(out_dir, combined, markdown)
    print(markdown)
    print(f"wrote {json_path}")
    print(f"wrote {md_path}")
    for payload in reports:
        print(f"{payload['label']}: {payload['verdict']} failures={payload['failures']}")

    if args.append_trials_csv:
        append_trials_csv(
            args.append_trials_csv,
            [
                {
                    "label": r["label"],
                    "strategies": ",".join(r["strategies"]),
                    "symbols": ",".join(r["symbols"]),
                    "tf": r["tf"],
                    "verdict": r["verdict"],
                    "metrics": r["metrics"],
                    "fragile": r.get("fragile", False),
                }
                for r in reports
            ],
        )
        print(f"appended {args.append_trials_csv}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
