"""Public Binance basket loader and correlated synthetic basket generator."""

from __future__ import annotations

import numpy as np
import pandas as pd
import requests

BINANCE_KLINES_URL = "https://data-api.binance.vision/api/v3/klines"


def fetch_basket_closes(
    symbols: list[str],
    days: int = 180,
    timeout: int = 15,
) -> pd.DataFrame:
    """Fetch aligned daily close prices for a list of Binance spot symbols."""
    series_map = {}
    for sym in symbols:
        resp = requests.get(
            BINANCE_KLINES_URL,
            params={"symbol": sym.upper(), "interval": "1d", "limit": min(days, 1000)},
            timeout=timeout,
        )
        resp.raise_for_status()
        rows = resp.json()
        idx = [pd.to_datetime(int(r[0]), unit="ms", utc=True) for r in rows]
        vals = [float(r[4]) for r in rows]
        series_map[sym.upper()] = pd.Series(vals, index=idx)
    return pd.DataFrame(series_map).dropna()


def generate_synthetic_basket(
    symbols: list[str] | None = None,
    days: int = 200,
    seed: int = 53,
) -> pd.DataFrame:
    """Generate a correlated multi-asset crypto price DataFrame with realistic BTC factor structure."""
    symbols = symbols or ["BTCUSDT", "ETHUSDT", "SOLUSDT", "SUIUSDT", "AVAXUSDT", "DOGEUSDT"]
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2025-01-01", periods=days, freq="1D", tz="UTC")

    btc_factor = rng.normal(0.001, 0.028, size=days)
    alt_l1_factor = rng.normal(0.0, 0.022, size=days)
    meme_factor = rng.normal(0.0, 0.035, size=days)

    loadings = {
        "BTCUSDT": (1.00, 0.00, 0.00, 0.005, 92000.0),
        "ETHUSDT": (0.85, 0.25, 0.00, 0.014, 3300.0),
        "SOLUSDT": (0.95, 0.70, 0.10, 0.020, 185.0),
        "SUIUSDT": (0.90, 0.75, 0.15, 0.026, 4.10),
        "AVAXUSDT": (0.88, 0.65, 0.10, 0.022, 36.0),
        "DOGEUSDT": (0.75, 0.20, 0.85, 0.028, 0.30),
    }

    data = {}
    for i, sym in enumerate(symbols):
        b_btc, b_l1, b_meme, idio, p0 = loadings.get(sym, (0.8, 0.4, 0.1, 0.025, 10.0 * (i + 1)))
        rets = (
            b_btc * btc_factor
            + b_l1 * alt_l1_factor
            + b_meme * meme_factor
            + rng.normal(0.0, idio, size=days)
        )
        data[sym] = p0 * np.exp(np.cumsum(rets))
    return pd.DataFrame(data, index=idx)
