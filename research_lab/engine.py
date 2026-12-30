"""Zero-lookahead multi-strategy execution engine with full cost accounting."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Callable, Mapping, Sequence

from datetime import datetime, timedelta, timezone

from research_lab.costs import ENTRY_SLIP, MAKER_FEE, STOP_SLIP, TAKER_FEE
from research_lab.data_loader import Bar, FundingEvent, MarketData, make_closed_1d_fn
from research_lab.indicators import atr_wilder, btc_regime, ema_series
from research_lab.portfolio import (
    CircuitBreaker,
    OpenRiskView,
    RiskConfig,
    gate_new_entry,
    size_position,
)

BJ = timezone(timedelta(hours=8))
from research_lab.strategies.base import SignalIntent


@dataclass
class Fill:
    time_ms: int
    qty: float
    price: float
    fee: float
    reason: str
    liquidity: str


@dataclass
class Trade:
    trade_id: int
    symbol: str
    strategy: str
    side: str
    signal_bar_index: int
    signal_time_ms: int
    entry_bar_index: int
    entry_time_ms: int
    entry_price: float
    qty: float
    init_qty: float
    stop_price: float
    init_stop: float
    tp1_price: float | None
    tp1_r: float | None
    tp1_frac: float
    be_buffer_pct: float
    trail_donchian_n: int | None
    cooldown_bars: int
    risk_u: float
    notional: float
    open_risk_u: float = 0.0
    tp1_hit: bool = False
    moved_to_be: bool = False
    exit_time_ms: int | None = None
    exit_price: float | None = None
    exit_reason: str | None = None
    fees_u: float = 0.0
    funding_u: float = 0.0
    price_pnl_u: float = 0.0
    net_pnl_u: float = 0.0
    net_r: float = 0.0
    fills: list[Fill] = field(default_factory=list)
    meta: dict[str, Any] = field(default_factory=dict)
    trail_mode: str = "donchian"
    atr_mult: float = 2.0
    funded_through_ms: int = 0
    tf: str = ""

    @property
    def unprotected(self) -> bool:
        return not self.moved_to_be

    @property
    def remaining_notional(self) -> float:
        return abs(self.qty) * self.entry_price


@dataclass
class EquityPoint:
    time_ms: int
    equity: float
    cash: float
    unrealized: float


@dataclass
class BacktestResult:
    trades: list[Trade]
    equity_curve: list[EquityPoint]
    init_equity: float
    final_equity: float
    cash: float
    total_fees_u: float
    total_funding_u: float
    reconciliation_error_u: float
    internal_reconciliation_error_u: float
    rejected: list[dict[str, Any]]
    breaker_reasons: list[str]
    symbols: list[str]
    strategies: list[str]
    tf: str
    start_ms: int | None
    end_ms: int | None
    tf_breakdown: dict[str, Any] | None = None

    def closed_trades(self) -> list[Trade]:
        return [t for t in self.trades if t.exit_time_ms is not None]


def apply_entry_slip(open_price: float, side: str) -> float:
    if side == "long":
        return open_price * (1.0 + ENTRY_SLIP)
    return open_price * (1.0 - ENTRY_SLIP)


def apply_stop_slip(stop_price: float, side: str) -> float:
    if side == "long":
        return stop_price * (1.0 - STOP_SLIP)
    return stop_price * (1.0 + STOP_SLIP)


def funding_cashflow(side: str, qty: float, mark: float, rate: float) -> float:
    """USDT cashflow for one funding print. Positive rate: longs pay shorts."""
    notional = abs(qty) * mark
    if side == "long":
        return -rate * notional
    return rate * notional


def _signed_pnl(side: str, qty: float, entry: float, exit_price: float) -> float:
    if side == "long":
        return qty * (exit_price - entry)
    return qty * (entry - exit_price)


def _fee(notional: float, liquidity: str) -> float:
    rate = MAKER_FEE if liquidity == "maker" else TAKER_FEE
    return abs(notional) * rate


class BtcRegimeLookup:
    def __init__(self, daily: Sequence[Bar]):
        self.daily = list(daily)
        closes = [b.close for b in self.daily]
        self._ema20 = ema_series(closes, 20)
        self._ema50 = ema_series(closes, 50)

    def __call__(self, bar_close_time: int) -> str:
        idx = -1
        for i, bar in enumerate(self.daily):
            if bar.close_time <= bar_close_time:
                idx = i
            else:
                break
        if idx < 50:
            return "range"
        e20 = self._ema20[idx]
        e50 = self._ema50[idx]
        if e20 is None or e50 is None or idx < 20:
            return "range"
        prev = self.daily[idx - 20].close
        if prev == 0:
            return "range"
        ret20 = self.daily[idx].close / prev - 1.0
        return btc_regime(self.daily[idx].close, float(e20), float(e50), ret20)


def _index_by_open(bars: Sequence[Bar]) -> dict[int, int]:
    return {b.open_time: i for i, b in enumerate(bars)}


def _donchian_high(bars: Sequence[Bar], i: int, n: int) -> float:
    start = max(0, i - n + 1)
    return max(float(bars[j].high) for j in range(start, i + 1))


def _donchian_low(bars: Sequence[Bar], i: int, n: int) -> float:
    start = max(0, i - n + 1)
    return min(float(bars[j].low) for j in range(start, i + 1))


def _bar_hits_stop(bar: Bar, side: str, stop: float) -> bool:
    if side == "long":
        return bar.low <= stop
    return bar.high >= stop


def _bar_hits_target(bar: Bar, side: str, target: float) -> bool:
    if side == "long":
        return bar.high >= target
    return bar.low <= target


def _gap_through_stop(bar: Bar, side: str, stop: float) -> bool:
    if side == "long":
        return bar.open <= stop
    return bar.open >= stop


class Engine:
    def __init__(
        self,
        market: MarketData,
        strategies: Sequence[tuple[Any, Mapping[str, Any]]],
        risk: RiskConfig | None = None,
    ):
        self.market = market
        self.strategies = list(strategies)
        self.risk = risk or RiskConfig()
        self.btc_regime_fn = BtcRegimeLookup(market.btc_daily)
        self._atr_cache: dict[str, list[float | None]] = {}

    def _atr(self, symbol: str) -> list[float | None]:
        if symbol not in self._atr_cache:
            self._atr_cache[symbol] = atr_wilder(self.market.symbols[symbol].bars, 14)
        return self._atr_cache[symbol]

    def run(self) -> BacktestResult:
        symbols = list(self.market.symbols)
        open_times = sorted({b.open_time for sd in self.market.symbols.values() for b in sd.bars})
        index_maps = {sym: _index_by_open(self.market.symbols[sym].bars) for sym in symbols}

        cash = float(self.risk.init_equity)
        init_equity = cash
        trades: list[Trade] = []
        open_trades: list[Trade] = []
        pending: list[SignalIntent] = []
        rejected: list[dict[str, Any]] = []
        curve: list[EquityPoint] = []
        breaker = CircuitBreaker()
        cooldown_until: dict[tuple[str, str], int] = {}
        trade_seq = 0
        total_fees = 0.0
        total_funding = 0.0
        last_close_ms: int | None = None
        fund_idx: dict[str, int] = {sym: 0 for sym in symbols}
        global_cb_until_bar = -1
        month_key: tuple[int, int] | None = None
        month_peak_eq = init_equity
        baseline = self.risk.profile == "v51_baseline_12" or self.risk.funding_mode == "bar_close"

        def sizing_equity(price_lookup: Callable[[str], float | None]) -> float:
            if self.risk.equity_mode == "realized":
                return cash
            return mark_equity(price_lookup)

        def mark_equity(price_lookup: Callable[[str], float | None]) -> float:
            upnl = 0.0
            for tr in open_trades:
                px = price_lookup(tr.symbol)
                if px is None:
                    px = tr.entry_price
                upnl += _signed_pnl(tr.side, tr.qty, tr.entry_price, px)
            return cash + upnl

        def apply_funding_until(tr: Trade, until_ms: int, mark: float) -> None:
            nonlocal cash, total_funding
            events: Sequence[FundingEvent] = self.market.symbols[tr.symbol].funding
            for ev in events:
                if ev.funding_time <= tr.entry_time_ms:
                    continue
                if ev.funding_time <= tr.funded_through_ms:
                    continue
                if ev.funding_time > until_ms:
                    break
                cf = funding_cashflow(tr.side, tr.qty, mark, ev.funding_rate)
                cash += cf
                total_funding += cf
                tr.funding_u += cf
                tr.funded_through_ms = ev.funding_time
            if until_ms > tr.funded_through_ms:
                tr.funded_through_ms = until_ms

        def apply_bar_close_funding(tr: Trade, bar: Bar) -> None:
            """Baseline funding: ot < ft <= ct+1 and ft > entry_ot, marked at close."""
            nonlocal cash, total_funding
            events: Sequence[FundingEvent] = self.market.symbols[tr.symbol].funding
            idx = fund_idx.get(tr.symbol, 0)
            while idx < len(events) and events[idx].funding_time <= bar.open_time:
                idx += 1
            window_end = bar.close_time + 1
            while idx < len(events) and events[idx].funding_time <= window_end:
                ev = events[idx]
                if ev.funding_time > tr.entry_time_ms and ev.funding_time > tr.funded_through_ms:
                    cf = funding_cashflow(tr.side, tr.qty, bar.close, ev.funding_rate)
                    cash += cf
                    total_funding += cf
                    tr.funding_u += cf
                    tr.funded_through_ms = ev.funding_time
                idx += 1
            fund_idx[tr.symbol] = idx

        def close_qty(
            tr: Trade,
            qty: float,
            price: float,
            time_ms: int,
            reason: str,
            liquidity: str,
            bar_index: int | None = None,
        ) -> None:
            nonlocal cash, total_fees, global_cb_until_bar
            qty = min(qty, tr.qty)
            if qty <= 0:
                return
            pnl = _signed_pnl(tr.side, qty, tr.entry_price, price)
            fee = _fee(qty * price, liquidity)
            cash += pnl - fee
            total_fees += fee
            tr.qty -= qty
            tr.price_pnl_u += pnl
            tr.fees_u += fee
            tr.fills.append(
                Fill(time_ms=time_ms, qty=qty, price=price, fee=fee, reason=reason, liquidity=liquidity)
            )
            if tr.qty <= 1e-15:
                tr.qty = 0.0
                tr.exit_time_ms = time_ms
                tr.exit_price = price
                tr.exit_reason = reason
                tr.net_pnl_u = tr.price_pnl_u - tr.fees_u + tr.funding_u
                tr.net_r = tr.net_pnl_u / tr.risk_u if tr.risk_u else 0.0
                stop_out = reason in {"stop", "stop_gap"}
                full_loss = (not tr.tp1_hit) and tr.net_pnl_u < 0
                if self.risk.cb_mode != "bars":
                    breaker.on_closed_trade(time_ms, full_loss, self.risk)
                else:
                    if full_loss:
                        breaker.consecutive_full_losses += 1
                        if breaker.consecutive_full_losses >= self.risk.consecutive_full_losses:
                            if bar_index is not None:
                                nxt = bar_index + self.risk.cb_bars
                                if nxt > global_cb_until_bar:
                                    global_cb_until_bar = nxt
                            breaker.reasons.append(
                                f"consecutive_full_losses_{breaker.consecutive_full_losses}"
                            )
                            breaker.consecutive_full_losses = 0
                    else:
                        breaker.consecutive_full_losses = 0
                apply_cd = tr.cooldown_bars > 0 and bar_index is not None and (
                    (self.risk.cooldown_on_full_loss and full_loss) or (stop_out and not self.risk.cooldown_on_full_loss)
                )
                if apply_cd:
                    cooldown_until[(tr.strategy, tr.symbol)] = bar_index + tr.cooldown_bars
                    cooldown_until[("*", tr.symbol)] = bar_index + tr.cooldown_bars
                if tr in open_trades:
                    open_trades.remove(tr)

        def process_open_trade(tr: Trade, bar: Bar, bar_index: int) -> None:
            if self.risk.funding_mode == "bar_close":
                apply_bar_close_funding(tr, bar)
            else:
                apply_funding_until(tr, bar.open_time, bar.open)

            stop = tr.stop_price
            hit_stop = _bar_hits_stop(bar, tr.side, stop)
            tp1 = tr.tp1_price
            hit_tp1 = (not tr.tp1_hit) and tp1 is not None and _bar_hits_target(bar, tr.side, tp1)

            # Conservative same-bar tie-breaker: stop-loss always wins.
            if hit_stop:
                if tr.side == "short":
                    raw_px = max(bar.open, stop)
                    fill_px = raw_px * (1.0 + STOP_SLIP)
                else:
                    raw_px = min(bar.open, stop)
                    fill_px = raw_px * (1.0 - STOP_SLIP)
                reason = "stop_gap" if _gap_through_stop(bar, tr.side, stop) else (
                    "trail" if tr.moved_to_be and (tr.tp1_hit or tr.trail_mode == "atr") else (
                        "be_stop" if tr.moved_to_be else "stop"
                    )
                )
                exit_t = bar.open_time if reason == "stop_gap" and self.risk.funding_mode != "bar_close" else bar.close_time
                if self.risk.funding_mode != "bar_close":
                    apply_funding_until(tr, exit_t, fill_px)
                close_qty(tr, tr.qty, fill_px, exit_t, reason, "taker", bar_index=bar_index)
                return

            if hit_tp1 and tp1 is not None:
                frac = min(max(tr.tp1_frac, 0.0), 1.0)
                close_amt = tr.init_qty * frac if frac > 0 else 0.0
                if self.risk.funding_mode != "bar_close":
                    apply_funding_until(tr, bar.close_time, tp1)
                if close_amt > 0:
                    close_qty(tr, close_amt, tp1, bar.close_time, "tp1", "maker", bar_index=bar_index)
                if tr.qty <= 0:
                    return
                tr.tp1_hit = True
                if tr.side == "short":
                    be = tr.entry_price * (1.0 - tr.be_buffer_pct)
                    tr.stop_price = be if baseline else min(tr.stop_price, be)
                else:
                    be = tr.entry_price * (1.0 + tr.be_buffer_pct)
                    tr.stop_price = be if baseline else max(tr.stop_price, be)
                tr.moved_to_be = True
                if baseline:
                    tr.open_risk_u = 0.0
                # Same-bar reversal through the new BE stop after TP1.
                if _bar_hits_stop(bar, tr.side, tr.stop_price):
                    fill_px = apply_stop_slip(tr.stop_price, tr.side)
                    reason = "tp1_then_be_samebar" if baseline else "be_stop"
                    close_qty(tr, tr.qty, fill_px, bar.close_time, reason, "taker", bar_index=bar_index)
                    return

            if tr.qty <= 0:
                return

            bars = self.market.symbols[tr.symbol].bars
            if tr.trail_mode == "atr":
                atr_series = self._atr(tr.symbol)
                atr_i = atr_series[bar_index] if bar_index < len(atr_series) else None
                if atr_i is not None:
                    if tr.side == "long":
                        new_stop = bar.close - tr.atr_mult * float(atr_i)
                        tr.stop_price = max(tr.stop_price, new_stop)
                        if tr.stop_price >= tr.entry_price:
                            tr.moved_to_be = True
                    else:
                        new_stop = bar.close + tr.atr_mult * float(atr_i)
                        tr.stop_price = min(tr.stop_price, new_stop)
                        if tr.stop_price <= tr.entry_price:
                            tr.moved_to_be = True
            elif tr.trail_donchian_n and tr.tp1_hit:
                n = int(tr.trail_donchian_n)
                if baseline and bar_index < 9:
                    pass
                elif tr.side == "short":
                    trail = _donchian_high(bars, bar_index, n)
                    tr.stop_price = min(tr.stop_price, trail)
                else:
                    trail = _donchian_low(bars, bar_index, n)
                    tr.stop_price = max(tr.stop_price, trail)

            if self.risk.funding_mode != "bar_close":
                apply_funding_until(tr, bar.close_time, bar.close)

        signals_at: dict[tuple[str, int], list[SignalIntent]] = {}
        for mod, params in self.strategies:
            for sym, sd in self.market.symbols.items():
                closed_fn = make_closed_1d_fn(sd.daily)
                generated = mod.generate_signals(sym, sd.bars, closed_fn, self.btc_regime_fn, params)
                for sig in generated:
                    signals_at.setdefault((sym, sig.bar_index), []).append(sig)

        for open_time in open_times:
            current: dict[str, tuple[int, Bar]] = {}
            for sym in symbols:
                idx = index_maps[sym].get(open_time)
                if idx is None:
                    continue
                current[sym] = (idx, self.market.symbols[sym].bars[idx])
            if not current:
                continue

            still_pending: list[SignalIntent] = []
            for sig in pending:
                if sig.symbol not in current:
                    still_pending.append(sig)
                    continue
                bar_index, bar = current[sig.symbol]
                # Spec: signal on bar i close executes strictly at bar i+1 open.
                if bar_index < sig.bar_index + 1:
                    still_pending.append(sig)
                    continue
                if bar_index > sig.bar_index + 1:
                    rejected.append(
                        {
                            "reason": "missed_entry_bar",
                            "symbol": sig.symbol,
                            "strategy": sig.strategy,
                            "bar": bar_index,
                        }
                    )
                    continue
                key_cd = (sig.strategy, sig.symbol)
                if (
                    sig.bar_index <= cooldown_until.get(key_cd, -1)
                    or sig.bar_index <= cooldown_until.get(("*", sig.symbol), -1)
                ):
                    rejected.append(
                        {
                            "reason": "cooldown",
                            "symbol": sig.symbol,
                            "strategy": sig.strategy,
                            "bar": bar_index,
                        }
                    )
                    continue
                if self.risk.cb_mode == "bars" and bar_index < global_cb_until_bar:
                    rejected.append(
                        {
                            "reason": "circuit_breaker",
                            "symbol": sig.symbol,
                            "strategy": sig.strategy,
                            "bar": bar_index,
                        }
                    )
                    continue
                entry = apply_entry_slip(bar.open, sig.side)
                stop = float(sig.stop_price)
                if sig.side == "short" and stop <= entry:
                    rejected.append({"reason": "stop_wrong_side", "symbol": sig.symbol, "bar": bar_index})
                    if self.risk.skip_entry_sets_cooldown:
                        cooldown_until[("*", sig.symbol)] = bar_index + 12
                    continue
                if sig.side == "long" and stop >= entry:
                    rejected.append({"reason": "stop_wrong_side", "symbol": sig.symbol, "bar": bar_index})
                    continue
                equity_now = sizing_equity(lambda s: current[s][1].open if s in current else None)
                qty, notional, size_reason = size_position(
                    equity=equity_now, entry=entry, stop=stop, cfg=self.risk
                )
                if size_reason:
                    rejected.append({"reason": size_reason, "symbol": sig.symbol, "bar": bar_index})
                    continue
                views = [
                    OpenRiskView(
                        symbol=t.symbol,
                        strategy=t.strategy,
                        side=t.side,
                        unprotected=t.unprotected,
                        open_risk_u=(t.open_risk_u if t.open_risk_u else t.risk_u) if t.unprotected else 0.0,
                        notional=t.remaining_notional,
                    )
                    for t in open_trades
                ]
                proposed_risk = qty * abs(entry - stop)
                gate = gate_new_entry(
                    symbol=sig.symbol,
                    now_ms=bar.open_time,
                    open_positions=views,
                    cfg=self.risk,
                    breaker=breaker,
                    equity=equity_now,
                    proposed_risk_u=proposed_risk,
                )
                if gate:
                    rejected.append(
                        {
                            "reason": gate,
                            "symbol": sig.symbol,
                            "strategy": sig.strategy,
                            "bar": bar_index,
                        }
                    )
                    continue
                trade_seq += 1
                risk_u = qty * abs(entry - stop)
                r_dist = abs(entry - stop)
                tp1_price = None
                if sig.tp1_r is not None and sig.tp1_r > 0:
                    if sig.side == "short":
                        tp1_price = entry - float(sig.tp1_r) * r_dist
                    else:
                        tp1_price = entry + float(sig.tp1_r) * r_dist
                fee = _fee(notional, "taker")
                cash -= fee
                total_fees += fee
                trail_mode = str(
                    sig.meta.get("trail_mode") or ("donchian" if sig.trail_donchian_n else "none")
                )
                tr = Trade(
                    trade_id=trade_seq,
                    symbol=sig.symbol,
                    strategy=sig.strategy,
                    side=sig.side,
                    signal_bar_index=sig.bar_index,
                    signal_time_ms=sig.signal_time_ms,
                    entry_bar_index=bar_index,
                    entry_time_ms=bar.open_time,
                    entry_price=entry,
                    qty=qty,
                    init_qty=qty,
                    stop_price=stop,
                    init_stop=stop,
                    tp1_price=tp1_price,
                    tp1_r=sig.tp1_r,
                    tp1_frac=sig.tp1_frac,
                    be_buffer_pct=sig.be_buffer_pct,
                    trail_donchian_n=sig.trail_donchian_n,
                    cooldown_bars=sig.cooldown_bars,
                    risk_u=risk_u,
                    open_risk_u=risk_u,
                    notional=notional,
                    fees_u=fee,
                    fills=[
                        Fill(
                            time_ms=bar.open_time,
                            qty=qty,
                            price=entry,
                            fee=fee,
                            reason="entry",
                            liquidity="taker",
                        )
                    ],
                    meta=dict(sig.meta),
                    trail_mode=trail_mode,
                    atr_mult=float(sig.meta.get("atr_mult", 2.0)),
                    funded_through_ms=bar.open_time,
                )
                trades.append(tr)
                open_trades.append(tr)
            pending = still_pending

            for tr in list(open_trades):
                if tr.symbol not in current:
                    continue
                bar_index, bar = current[tr.symbol]
                process_open_trade(tr, bar, bar_index)

            close_ms = max(b.close_time for _, b in current.values())
            last_close_ms = close_ms

            def _close_px(sym: str) -> float | None:
                if sym in current:
                    return current[sym][1].close
                return None

            equity = mark_equity(_close_px)
            if self.risk.cb_mode == "bars":
                dt = datetime.fromtimestamp(close_ms / 1000.0, tz=BJ if self.risk.month_tz == "bj" else timezone.utc)
                key = (dt.year, dt.month)
                step = max((idx for idx, _ in current.values()), default=0)
                if month_key != key:
                    month_key = key
                    month_peak_eq = equity
                else:
                    if equity > month_peak_eq:
                        month_peak_eq = equity
                    if (
                        month_peak_eq > 0
                        and (month_peak_eq - equity) / month_peak_eq >= self.risk.monthly_dd_pause_pct / 100.0
                        and step >= global_cb_until_bar
                    ):
                        global_cb_until_bar = max(global_cb_until_bar, step + self.risk.cb_bars)
                        breaker.reasons.append(f"monthly_dd_bar_{step}")
            else:
                breaker.on_mark(close_ms, equity, self.risk)
            curve.append(EquityPoint(time_ms=close_ms, equity=equity, cash=cash, unrealized=equity - cash))

            for sym, (bar_index, bar) in current.items():
                del bar
                for sig in signals_at.get((sym, bar_index), []):
                    pending.append(sig)

        for tr in list(open_trades):
            bars = self.market.symbols[tr.symbol].bars
            last = bars[-1]
            if self.risk.funding_mode == "bar_close":
                apply_bar_close_funding(tr, last)
            else:
                apply_funding_until(tr, last.close_time, last.close)
            px = last.close * ((1.0 - ENTRY_SLIP) if tr.side == "long" else (1.0 + ENTRY_SLIP))
            close_qty(tr, tr.qty, px, last.close_time, "end_of_window" if baseline else "eod_flatten", "taker", bar_index=len(bars) - 1)

        final_equity = cash
        sum_net = sum(t.net_pnl_u for t in trades)
        recon = (final_equity - init_equity) - sum_net
        if abs(recon) < 1e-9:
            recon = 0.0
        return BacktestResult(
            trades=trades,
            equity_curve=curve,
            init_equity=init_equity,
            final_equity=final_equity,
            cash=cash,
            total_fees_u=total_fees,
            total_funding_u=total_funding,
            reconciliation_error_u=recon,
            internal_reconciliation_error_u=recon,
            rejected=rejected,
            breaker_reasons=list(breaker.reasons),
            symbols=symbols,
            strategies=[getattr(m, "NAME", getattr(m, "__name__", "strategy")) for m, _ in self.strategies],
            tf=self.market.tf,
            start_ms=open_times[0] if open_times else None,
            end_ms=last_close_ms,
        )


def run_backtest(
    market: MarketData,
    strategies: Sequence[tuple[Any, Mapping[str, Any]]],
    risk: RiskConfig | None = None,
) -> BacktestResult:
    return Engine(market, strategies, risk).run()


def trade_to_dict(tr: Trade) -> dict[str, Any]:
    return asdict(tr)
