# research_lab

Isolated, auditable multi-strategy backtesting and portfolio evaluation workbench.

This package is research-only:

- It lives entirely under `research_lab/` and does not import production scanner, notification, or risk modules.
- It uses the Python standard library only.
- It never places orders or writes to exchanges.

## Data

`--data-dir` defaults to `/workspace/backtest_3y_data_20261229/binance_um`.

Expected files:

- `{SYMBOL}_{tf}.csv` with columns `open_time, close_time, open, high, low, close, volume`
- `{SYMBOL}_funding.csv` with columns `funding_time, funding_rate`

Supported bars: `1h`, `2h`, `4h`, `1d`. If `{SYMBOL}_2h.csv` is absent, 2h bars are resampled deterministically from 1h.

Daily lookups are zero-lookahead: a 1d bar is visible only when `close_time <=` the decision bar's `close_time`.

## Run

From the repository root:

```bash
python3 -m research_lab.cli \
  --data-dir /workspace/backtest_3y_data_20261229/binance_um \
  --symbols BTCUSDT,ETHUSDT \
  --strategies v5.1-SHORT,donchian_trend \
  --tf 4h \
  --risk-pct 0.02 \
  --robustness \
  --out-dir research_lab/output
```

Useful flags:

- `--portfolio` combines strategies in one book
- `--strict-years` requires 2024/2025/2026 net R all `> 0`
- `--append-trials-csv path.csv` appends one row per run
- `--list-strategies` prints registered plugin names
- `--risk-pct 0.025` matches the v5.1-SHORT benchmark risk budget
- `--profile v51_baseline_12` switches to the original 12-coin matching book
- `--equity-mode {mtm,realized}`, `--funding-mode {strict,bar_close}`, `--year-tz {utc_exit,bj_entry}`
- `--max-unprotected`, `--max-open-risk-pct`
- `--tfs 4h,2h` runs a unified multi-timeframe account book
- `--cooldown-bars N` locks a symbol across timeframe legs after a stop-out
- `--reconcile-baseline trades.csv` compares lab trades with an external baseline

## Strategies

Each plugin under `research_lab/strategies/` declares `NAME`, `DEFAULT_PARAMS`, and:

```python
generate_signals(symbol, bars, closed_1d_fn, btc_regime_fn, params) -> list[SignalIntent]
```

Built-in plugins:

- `v5.1-SHORT` (`v51_short.py`): short-only compression breakdown with BTC daily regime, symbol daily EMA stack, TP1 / fee-covered breakeven / 10-bar Donchian trail
- `donchian_trend` (`donchian_trend.py`): 3-parameter template (Donchian N, ATR multiple, daily EMA period)

## Execution and risk

- Signal on bar `i` close fills at bar `i+1` open with `ENTRY_SLIP = 0.00025`
- Same-bar stop and target: stop is resolved first
- Costs: taker `0.0005`, maker `0.0002`, stop slip `0.0005`, plus 8h funding cashflows in `(entry_time, exit_time]`
- Isolated liquidation headroom: stop must sit at least `1.25x` inside the estimated liquidation price
- Default gates: 2% risk, 3x notional cap, 1 unprotected position, 2 concurrent after breakeven, 1 position per symbol, 48h pause after 5 consecutive full losses or 12% monthly drawdown

## Gate verdict

`PASS` requires all of:

- 2024 net R `>= 0`, 2025 `> 0`, 2026 `> 0` (or all three `> 0` with `--strict-years`)
- expectancy `>= 0.15R`
- max drawdown `< 20%`
- net R excluding the top 2 trades `> 0`
- at least 25 trades
- equity reconciliation error `< 1e-6`

`--robustness` re-runs each numeric strategy parameter at `±20%` and flags fragile neighborhoods.

## Tests

```bash
python3 -m pytest -q research_lab/tests
```

Tests use synthetic bars and funding only. They do not read `/workspace/...` market dumps.
