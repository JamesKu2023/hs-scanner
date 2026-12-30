"""Multi-timeframe unified-account engine.

Single-timeframe ``Engine`` is left unchanged so the v5.1 baseline path stays
bit-identical. This module advances on the smallest requested timeframe, fires
a leg only when that leg's bar has fully closed, and fills on the next base
bar open.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Sequence

from research_lab.costs import ENTRY_SLIP, STOP_SLIP
from research_lab.data_loader import Bar, MarketData, TF_MS, base_timeframe, make_closed_1d_fn
from research_lab.engine import (
    BacktestResult,
    BtcRegimeLookup,
    EquityPoint,
    Fill,
    Trade,
    _bar_hits_stop,
    _bar_hits_target,
    _donchian_high,
    _donchian_low,
    _fee,
    _gap_through_stop,
    _signed_pnl,
    apply_entry_slip,
    apply_stop_slip,
    funding_cashflow,
)
from research_lab.indicators import atr_wilder
from research_lab.portfolio import CircuitBreaker, OpenRiskView, RiskConfig, gate_new_entry, size_position
from research_lab.strategies.base import SignalIntent


@dataclass
class PendingLegSignal:
    tf: str
    signal: SignalIntent
    queued_base_index: int


def _index_by_close(bars: Sequence[Bar]) -> dict[int, int]:
    return {b.close_time: i for i, b in enumerate(bars)}


def _index_by_open(bars: Sequence[Bar]) -> dict[int, int]:
    return {b.open_time: i for i, b in enumerate(bars)}


class MultiTfEngine:
    def __init__(
        self,
        markets: Mapping[str, MarketData],
        strategies: Sequence[tuple[Any, Mapping[str, Any]]],
        risk: RiskConfig | None = None,
        *,
        base_bars: Mapping[str, Sequence[Bar]] | None = None,
    ):
        if not markets:
            raise ValueError("markets is empty")
        self.markets = dict(markets)
        self.tfs = sorted(self.markets, key=lambda tf: TF_MS[tf])
        self.base_tf = base_timeframe(self.tfs)
        self.strategies = list(strategies)
        self.risk = risk or RiskConfig()
        first = self.markets[self.tfs[0]]
        self.symbols = list(first.symbols)
        self.btc_regime_fn = BtcRegimeLookup(first.btc_daily)
        if base_bars is not None:
            self.base_bars = {sym: list(bars) for sym, bars in base_bars.items()}
        elif self.base_tf in self.markets:
            self.base_bars = {sym: list(self.markets[self.base_tf].symbols[sym].bars) for sym in self.symbols}
        else:
            raise ValueError(f"base timeframe {self.base_tf} bars are required")
        self._atr_cache: dict[tuple[str, str], list[float | None]] = {}

    def _leg_bars(self, tf: str, symbol: str) -> list[Bar]:
        return self.markets[tf].symbols[symbol].bars

    def _atr(self, tf: str, symbol: str) -> list[float | None]:
        key = (tf, symbol)
        if key not in self._atr_cache:
            self._atr_cache[key] = atr_wilder(self._leg_bars(tf, symbol), 14)
        return self._atr_cache[key]

    def run(self) -> BacktestResult:
        cash = float(self.risk.init_equity)
        init_equity = cash
        trades: list[Trade] = []
        open_trades: list[Trade] = []
        pending: list[PendingLegSignal] = []
        rejected: list[dict[str, Any]] = []
        curve: list[EquityPoint] = []
        breaker = CircuitBreaker()
        cooldown_until: dict[str, int] = {}
        trade_seq = 0
        total_fees = 0.0
        total_funding = 0.0
        last_close_ms: int | None = None

        base_open_index = {sym: _index_by_open(self.base_bars[sym]) for sym in self.symbols}
        open_times = sorted({b.open_time for bars in self.base_bars.values() for b in bars})

        signals_at_close: dict[tuple[str, str, int], list[SignalIntent]] = {}
        for tf in self.tfs:
            market = self.markets[tf]
            for mod, params in self.strategies:
                for sym, sd in market.symbols.items():
                    closed_fn = make_closed_1d_fn(sd.daily)
                    generated = mod.generate_signals(sym, sd.bars, closed_fn, self.btc_regime_fn, params)
                    for sig in generated:
                        signals_at_close.setdefault((tf, sym, sig.signal_time_ms), []).append(sig)

        def mark_equity(price_lookup) -> float:
            upnl = 0.0
            for tr in open_trades:
                px = price_lookup(tr.symbol)
                if px is None:
                    px = tr.entry_price
                upnl += _signed_pnl(tr.side, tr.qty, tr.entry_price, px)
            return cash + upnl

        def sizing_equity(price_lookup) -> float:
            if self.risk.equity_mode == "realized":
                return cash
            return mark_equity(price_lookup)

        def apply_funding_until(tr: Trade, until_ms: int, mark: float) -> None:
            nonlocal cash, total_funding
            events = self.markets[self.tfs[0]].symbols[tr.symbol].funding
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

        def close_qty(tr: Trade, qty: float, price: float, time_ms: int, reason: str, liquidity: str, base_index: int) -> None:
            nonlocal cash, total_fees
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
            tr.fills.append(Fill(time_ms=time_ms, qty=qty, price=price, fee=fee, reason=reason, liquidity=liquidity))
            if tr.qty <= 1e-15:
                tr.qty = 0.0
                tr.exit_time_ms = time_ms
                tr.exit_price = price
                tr.exit_reason = reason
                tr.net_pnl_u = tr.price_pnl_u - tr.fees_u + tr.funding_u
                tr.net_r = tr.net_pnl_u / tr.risk_u if tr.risk_u else 0.0
                full_loss = (not tr.tp1_hit) and tr.net_pnl_u < 0
                stop_out = reason in {"stop", "stop_gap"}
                breaker.on_closed_trade(time_ms, full_loss, self.risk)
                cd = self.risk.cooldown_bars if self.risk.cooldown_bars is not None else tr.cooldown_bars
                if cd and (stop_out or (self.risk.cooldown_on_full_loss and full_loss)):
                    cooldown_until[tr.symbol] = base_index + int(cd)
                if tr in open_trades:
                    open_trades.remove(tr)

        def process_open_trade(tr: Trade, bar: Bar, base_index: int) -> None:
            apply_funding_until(tr, bar.open_time, bar.open)
            stop = tr.stop_price
            hit_stop = _bar_hits_stop(bar, tr.side, stop)
            tp1 = tr.tp1_price
            hit_tp1 = (not tr.tp1_hit) and tp1 is not None and _bar_hits_target(bar, tr.side, tp1)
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
                exit_t = bar.open_time if reason == "stop_gap" else bar.close_time
                apply_funding_until(tr, exit_t, fill_px)
                close_qty(tr, tr.qty, fill_px, exit_t, reason, "taker", base_index)
                return
            if hit_tp1 and tp1 is not None:
                frac = min(max(tr.tp1_frac, 0.0), 1.0)
                close_amt = tr.init_qty * frac if frac > 0 else 0.0
                apply_funding_until(tr, bar.close_time, tp1)
                if close_amt > 0:
                    close_qty(tr, close_amt, tp1, bar.close_time, "tp1", "maker", base_index)
                if tr.qty <= 0:
                    return
                tr.tp1_hit = True
                if tr.side == "short":
                    be = tr.entry_price * (1.0 - tr.be_buffer_pct)
                    tr.stop_price = min(tr.stop_price, be)
                else:
                    be = tr.entry_price * (1.0 + tr.be_buffer_pct)
                    tr.stop_price = max(tr.stop_price, be)
                tr.moved_to_be = True
                if _bar_hits_stop(bar, tr.side, tr.stop_price):
                    fill_px = apply_stop_slip(tr.stop_price, tr.side)
                    close_qty(tr, tr.qty, fill_px, bar.close_time, "be_stop", "taker", base_index)
                    return
            if tr.qty <= 0:
                return
            # Trail updates only when the trade's own timeframe bar has closed.
            leg_bars = self._leg_bars(tr.tf, tr.symbol)
            leg_idx = _index_by_close(leg_bars).get(bar.close_time)
            if leg_idx is not None:
                if tr.trail_mode == "atr":
                    atr_series = self._atr(tr.tf, tr.symbol)
                    atr_i = atr_series[leg_idx] if leg_idx < len(atr_series) else None
                    leg_bar = leg_bars[leg_idx]
                    if atr_i is not None:
                        if tr.side == "long":
                            tr.stop_price = max(tr.stop_price, leg_bar.close - tr.atr_mult * float(atr_i))
                            if tr.stop_price >= tr.entry_price:
                                tr.moved_to_be = True
                        else:
                            tr.stop_price = min(tr.stop_price, leg_bar.close + tr.atr_mult * float(atr_i))
                            if tr.stop_price <= tr.entry_price:
                                tr.moved_to_be = True
                elif tr.trail_donchian_n and tr.tp1_hit:
                    n = int(tr.trail_donchian_n)
                    if tr.side == "short":
                        tr.stop_price = min(tr.stop_price, _donchian_high(leg_bars, leg_idx, n))
                    else:
                        tr.stop_price = max(tr.stop_price, _donchian_low(leg_bars, leg_idx, n))
            apply_funding_until(tr, bar.close_time, bar.close)

        for base_step, open_time in enumerate(open_times):
            current: dict[str, tuple[int, Bar]] = {}
            for sym in self.symbols:
                idx = base_open_index[sym].get(open_time)
                if idx is None:
                    continue
                current[sym] = (idx, self.base_bars[sym][idx])
            if not current:
                continue

            still_pending: list[PendingLegSignal] = []
            for item in pending:
                sig = item.signal
                if sig.symbol not in current:
                    still_pending.append(item)
                    continue
                base_index, bar = current[sig.symbol]
                if base_index <= item.queued_base_index:
                    still_pending.append(item)
                    continue
                if base_index > item.queued_base_index + 1:
                    rejected.append({"reason": "missed_entry_bar", "symbol": sig.symbol, "tf": item.tf, "bar": base_index})
                    continue
                if base_index <= cooldown_until.get(sig.symbol, -1):
                    rejected.append({"reason": "cooldown", "symbol": sig.symbol, "tf": item.tf, "bar": base_index})
                    continue
                entry = apply_entry_slip(bar.open, sig.side)
                stop = float(sig.stop_price)
                if sig.side == "short" and stop <= entry:
                    rejected.append({"reason": "stop_wrong_side", "symbol": sig.symbol, "tf": item.tf, "bar": base_index})
                    continue
                if sig.side == "long" and stop >= entry:
                    rejected.append({"reason": "stop_wrong_side", "symbol": sig.symbol, "tf": item.tf, "bar": base_index})
                    continue
                equity_now = sizing_equity(lambda s: current[s][1].open if s in current else None)
                qty, notional, size_reason = size_position(equity=equity_now, entry=entry, stop=stop, cfg=self.risk)
                if size_reason:
                    rejected.append({"reason": size_reason, "symbol": sig.symbol, "tf": item.tf, "bar": base_index})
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
                    rejected.append({"reason": gate, "symbol": sig.symbol, "tf": item.tf, "strategy": sig.strategy, "bar": base_index})
                    continue
                trade_seq += 1
                risk_u = qty * abs(entry - stop)
                r_dist = abs(entry - stop)
                tp1_price = None
                if sig.tp1_r is not None and sig.tp1_r > 0:
                    tp1_price = entry - float(sig.tp1_r) * r_dist if sig.side == "short" else entry + float(sig.tp1_r) * r_dist
                fee = _fee(notional, "taker")
                cash -= fee
                total_fees += fee
                trail_mode = str(sig.meta.get("trail_mode") or ("donchian" if sig.trail_donchian_n else "none"))
                tr = Trade(
                    trade_id=trade_seq,
                    symbol=sig.symbol,
                    strategy=sig.strategy,
                    side=sig.side,
                    signal_bar_index=sig.bar_index,
                    signal_time_ms=sig.signal_time_ms,
                    entry_bar_index=base_index,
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
                    fills=[Fill(time_ms=bar.open_time, qty=qty, price=entry, fee=fee, reason="entry", liquidity="taker")],
                    meta=dict(sig.meta),
                    trail_mode=trail_mode,
                    atr_mult=float(sig.meta.get("atr_mult", 2.0)),
                    funded_through_ms=bar.open_time,
                    tf=item.tf,
                )
                trades.append(tr)
                open_trades.append(tr)
            pending = still_pending

            for tr in list(open_trades):
                if tr.symbol not in current:
                    continue
                base_index, bar = current[tr.symbol]
                process_open_trade(tr, bar, base_index)

            close_ms = max(b.close_time for _, b in current.values())
            last_close_ms = close_ms
            equity = mark_equity(lambda s: current[s][1].close if s in current else None)
            breaker.on_mark(close_ms, equity, self.risk)
            curve.append(EquityPoint(time_ms=close_ms, equity=equity, cash=cash, unrealized=equity - cash))

            for tf in self.tfs:
                for sym, (base_index, bar) in current.items():
                    # A higher-TF leg may close on this base close; never earlier.
                    for sig in signals_at_close.get((tf, sym, bar.close_time), []):
                        pending.append(PendingLegSignal(tf=tf, signal=sig, queued_base_index=base_index))

        for tr in list(open_trades):
            last = self.base_bars[tr.symbol][-1]
            apply_funding_until(tr, last.close_time, last.close)
            px = last.close * ((1.0 - ENTRY_SLIP) if tr.side == "long" else (1.0 + ENTRY_SLIP))
            close_qty(tr, tr.qty, px, last.close_time, "eod_flatten", "taker", len(self.base_bars[tr.symbol]) - 1)

        final_equity = cash
        sum_net = sum(t.net_pnl_u for t in trades)
        recon = (final_equity - init_equity) - sum_net
        if abs(recon) < 1e-9:
            recon = 0.0
        breakdown: dict[str, Any] = {}
        for tf in self.tfs:
            leg = [t for t in trades if t.tf == tf and t.exit_time_ms is not None]
            breakdown[tf] = {
                "trades": len(leg),
                "net_r": sum(t.net_r for t in leg),
                "net_pnl_u": sum(t.net_pnl_u for t in leg),
            }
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
            symbols=self.symbols,
            strategies=[getattr(m, "NAME", getattr(m, "__name__", "strategy")) for m, _ in self.strategies],
            tf="+".join(self.tfs),
            start_ms=open_times[0] if open_times else None,
            end_ms=last_close_ms,
            tf_breakdown=breakdown,
        )


def run_multitf_backtest(
    markets: Mapping[str, MarketData],
    strategies: Sequence[tuple[Any, Mapping[str, Any]]],
    risk: RiskConfig | None = None,
    *,
    base_bars: Mapping[str, Sequence[Bar]] | None = None,
) -> BacktestResult:
    return MultiTfEngine(markets, strategies, risk, base_bars=base_bars).run()
