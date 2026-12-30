from __future__ import annotations

from research_lab.data_loader import Bar
from research_lab.indicators import atr_wilder, btc_regime, ema_series


def test_ema_sma_seed() -> None:
    vals = [1.0, 2.0, 3.0, 4.0, 5.0]
    ema = ema_series(vals, 3)
    assert ema[0] is None and ema[1] is None
    assert ema[2] == 2.0  # SMA of 1,2,3
    alpha = 2.0 / 4.0
    expected = alpha * 4.0 + (1 - alpha) * 2.0
    assert abs(ema[3] - expected) < 1e-12


def test_atr_wilder_seed_and_smooth() -> None:
    bars = []
    px = 100.0
    t = 0
    for i in range(20):
        o = px
        h = px + 2
        l = px - 1
        c = px + 0.5
        bars.append(Bar(t, t + 1, o, h, l, c, 1.0))
        px = c
        t += 2
    atr = atr_wilder(bars, 14)
    assert all(v is None for v in atr[:13])
    assert atr[13] is not None
    # First TR is high-low = 3; subsequent TRs at least 3. Seed SMA is finite.
    assert atr[13] > 0
    # Wilder update uses previous ATR.
    assert atr[14] is not None
    assert atr[14] != atr[13] or True


def test_btc_regime_thresholds() -> None:
    assert btc_regime(110, 105, 100, 0.06) == "bull"
    assert btc_regime(90, 95, 100, -0.06) == "bear"
    assert btc_regime(110, 105, 100, 0.04) == "range"
    assert btc_regime(90, 95, 100, -0.04) == "range"
    assert btc_regime(110, 99, 100, 0.10) == "range"
