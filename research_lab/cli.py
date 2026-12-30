"""CLI for the isolated research_lab backtesting workbench."""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import replace
from pathlib import Path
from typing import Any

from research_lab.data_loader import (
    DEFAULT_DATA_DIR,
    DataError,
    list_symbols,
    load_market,
    load_market_multi,
    parse_timestamp_ms,
)
from research_lab.engine import run_backtest
from research_lab.multitf import run_multitf_backtest
from research_lab.gate_report import (
    GateConfig,
    append_trials_csv,
    build_payload,
    metrics_table_markdown,
    run_neighborhood,
    write_report,
)
from research_lab.profiles import V51_BASELINE_12_SYMBOLS, load_profile
from research_lab.reconcile import load_baseline_trades, reconcile_baseline, write_trades_csv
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
    p.add_argument("--tfs", default=None, help="Comma-separated timeframes for a unified multi-TF book, e.g. 4h,2h")
    p.add_argument("--cooldown-bars", type=int, default=None, help="Cross-leg symbol cooldown in base-timeframe bars")
    p.add_argument("--start", default=None, help="Inclusive start timestamp (ms or ISO)")
    p.add_argument("--end", default=None, help="Inclusive end timestamp (ms or ISO)")
    p.add_argument("--profile", default="default", choices=["default", "v51_baseline_12"])
    p.add_argument("--init-equity", type=float, default=None)
    p.add_argument("--risk-pct", type=float, default=None)
    p.add_argument("--max-notional-mult", type=float, default=None)
    p.add_argument("--max-concurrent", type=int, default=None)
    p.add_argument("--max-unprotected", type=int, default=None)
    p.add_argument("--max-open-risk-pct", type=float, default=None)
    p.add_argument("--equity-mode", choices=["mtm", "realized"], default=None)
    p.add_argument("--funding-mode", choices=["strict", "bar_close"], default=None)
    p.add_argument("--year-tz", choices=["utc_exit", "bj_entry"], default=None)
    p.add_argument("--strict-years", action="store_true", help="Require 2024/2025/2026 all strictly > 0")
    p.add_argument("--robustness", action="store_true", help="Run ±20%% parameter neighborhood")
    p.add_argument("--portfolio", action="store_true", help="Combine strategies in one book")
    p.add_argument("--out-dir", default=None, help="Output directory for JSON/Markdown reports")
    p.add_argument("--append-trials-csv", default=None, help="Append a trials row to this CSV path")
    p.add_argument("--reconcile-baseline", default=None, help="Baseline trades.csv for external reconciliation")
    p.add_argument("--baseline-final-equity", type=float, default=None)
    p.add_argument("--write-trades-csv", default=None, help="Write lab trades to this CSV path")
    p.add_argument("--list-strategies", action="store_true")
    p.add_argument("--params-json", default=None, help="JSON object of strategy param overrides")
    return p


def _risk_from_args(args: argparse.Namespace):
    risk = load_profile(args.profile)
    updates: dict[str, Any] = {}
    if args.init_equity is not None:
        updates["init_equity"] = args.init_equity
    if args.risk_pct is not None:
        updates["risk_pct"] = args.risk_pct
    if args.max_notional_mult is not None:
        updates["max_notional_mult"] = args.max_notional_mult
    if args.max_concurrent is not None:
        updates["max_concurrent"] = args.max_concurrent
    if args.max_unprotected is not None:
        updates["max_unprotected_positions"] = args.max_unprotected
        updates["enforce_unprotected_cap"] = True
    if args.max_open_risk_pct is not None:
        updates["max_open_risk_pct"] = args.max_open_risk_pct
    if args.equity_mode is not None:
        updates["equity_mode"] = args.equity_mode
    if args.funding_mode is not None:
        updates["funding_mode"] = args.funding_mode
    if args.year_tz is not None:
        updates["year_tz"] = args.year_tz
    if args.cooldown_bars is not None:
        updates["cooldown_bars"] = args.cooldown_bars
    if updates:
        risk = replace(risk, **updates)
    if args.profile == "default" and args.max_open_risk_pct is None and args.risk_pct is not None:
        risk = replace(risk, max_open_risk_pct=max(args.risk_pct, risk.max_open_risk_pct))
    return risk


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.list_strategies:
        names = sorted({getattr(m, "NAME") for m in list_strategies().values()})
        print("\n".join(names))
        return 0

    data_dir = args.data_dir
    tfs = [t.strip() for t in args.tfs.split(",") if t.strip()] if args.tfs else []
    multi_tf = len(tfs) > 1
    primary_tf = tfs[0] if tfs else args.tf
    try:
        if args.symbols:
            symbols = _parse_symbols(args.symbols, data_dir, primary_tf)
        elif args.profile == "v51_baseline_12":
            symbols = list(V51_BASELINE_12_SYMBOLS)
        else:
            symbols = _parse_symbols(None, data_dir, primary_tf)
        strategy_names = _parse_strategies(args.strategies)
    except (DataError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    start_ms = parse_timestamp_ms(args.start) if args.start else None
    end_ms = parse_timestamp_ms(args.end) if args.end else None
    overrides: dict[str, Any] = {}
    if args.params_json:
        overrides = json.loads(args.params_json)

    markets = None
    try:
        if multi_tf:
            markets = load_market_multi(data_dir, symbols, tfs, start_ms=start_ms, end_ms=end_ms)
            market = markets[tfs[0]]
        else:
            market = load_market(data_dir, symbols, primary_tf, start_ms=start_ms, end_ms=end_ms)
    except DataError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    risk = _risk_from_args(args)
    # New-strategy default book keeps the unified strict three-year-positive gate.
    # The baseline profile reports both the unified judge and the original 2024>=0 judge.
    if args.profile == "v51_baseline_12":
        gate_cfg = GateConfig(strict_all_years_positive=True)
        baseline_gate = GateConfig(strict_all_years_positive=False)
    else:
        gate_cfg = GateConfig(strict_all_years_positive=True if args.strict_years or args.profile == "default" else False)
        baseline_gate = None

    loaded = []
    for name in strategy_names:
        mod = get_strategy(name)
        params = resolve_params(mod, overrides.get(getattr(mod, "NAME", name), overrides) if overrides else None)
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

    last_result = None
    for label, strat_pairs in runs:
        if multi_tf and markets is not None:
            result = run_multitf_backtest(markets, strat_pairs, risk)
        else:
            result = run_backtest(market, strat_pairs, risk)
        last_result = result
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
        payload = build_payload(
            label=label,
            result=result,
            gate_cfg=gate_cfg,
            robustness=robustness,
            year_tz=risk.year_tz,
            baseline_gate_cfg=baseline_gate,
        )
        payload["fragile"] = fragile
        payload["profile"] = risk.profile
        payload["equity_mode"] = risk.equity_mode
        payload["funding_mode"] = risk.funding_mode
        payload["tfs"] = tfs or [primary_tf]
        if result.tf_breakdown:
            payload["tf_breakdown"] = result.tf_breakdown
        if args.reconcile_baseline:
            baseline_rows = load_baseline_trades(args.reconcile_baseline)
            payload["baseline_reconciliation"] = reconcile_baseline(
                result,
                baseline_rows,
                baseline_final_equity=args.baseline_final_equity,
            )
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
        if payload.get("tf_breakdown"):
            for tf_name, leg in payload["tf_breakdown"].items():
                print(f"  {tf_name}: trades={leg['trades']} net_r={leg['net_r']:.4f}")
        recon = payload.get("baseline_reconciliation")
        if recon:
            print(
                "baseline_reconciliation: "
                f"trade_count_diff={recon['baseline_trade_count_diff']} "
                f"final_equity_diff_u={recon['baseline_final_equity_diff_u']} "
                f"sum_r_diff={recon['baseline_sum_r_diff']}"
            )
            if recon.get("first_diff"):
                print(f"first_diff={json.dumps(recon['first_diff'], default=str)}")

    if args.write_trades_csv and last_result is not None:
        write_trades_csv(args.write_trades_csv, last_result.trades)
        print(f"wrote {args.write_trades_csv}")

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
