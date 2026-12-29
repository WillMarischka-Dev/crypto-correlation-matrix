"""Correlation matrix, rolling pair correlation, BTC beta, and clustering."""

from __future__ import annotations

import numpy as np
import pandas as pd


def compute_returns(closes: pd.DataFrame) -> pd.DataFrame:
    return np.log(closes / closes.shift(1)).dropna()


def compute_correlation_matrix(closes: pd.DataFrame, window: int | None = None) -> pd.DataFrame:
    """Compute Pearson correlation matrix over the last window days (or full sample)."""
    rets = compute_returns(closes)
    if window is not None and len(rets) > window:
        rets = rets.iloc[-window:]
    return rets.corr()


def rolling_pair_correlation(
    closes: pd.DataFrame,
    asset_a: str,
    asset_b: str,
    window: int = 30,
) -> pd.Series:
    rets = compute_returns(closes[[asset_a, asset_b]])
    return rets[asset_a].rolling(window, min_periods=window).corr(rets[asset_b])


def compute_betas(closes: pd.DataFrame, benchmark: str = "BTCUSDT", window: int = 60) -> pd.DataFrame:
    """Compute rolling-window beta, correlation, and annualized volatility vs benchmark."""
    rets = compute_returns(closes)
    if len(rets) > window:
        rets = rets.iloc[-window:]
    if benchmark not in rets.columns:
        raise ValueError(f"Benchmark '{benchmark}' not in columns {list(rets.columns)}")

    bench = rets[benchmark]
    bench_var = float(bench.var(ddof=1))
    rows = []
    for col in rets.columns:
        cov = float(rets[col].cov(bench))
        beta = cov / bench_var if bench_var > 0 else 0.0
        corr = float(rets[col].corr(bench))
        ann_vol = float(rets[col].std(ddof=1) * np.sqrt(365.0))
        rows.append(
            {
                "symbol": col,
                "beta_to_benchmark": beta,
                "corr_to_benchmark": corr,
                "ann_vol_pct": ann_vol * 100.0,
            }
        )
    return pd.DataFrame(rows).sort_values("beta_to_benchmark", ascending=False).reset_index(drop=True)


def cluster_order(corr: pd.DataFrame) -> list[str]:
    """Greedy average-linkage seriation of assets by correlation distance d = sqrt(0.5*(1-r))."""
    labels = list(corr.columns)
    if len(labels) <= 2:
        return labels
    dist = np.sqrt(np.clip(0.5 * (1.0 - corr.to_numpy(dtype=float)), 0.0, 1.0))
    clusters: list[list[int]] = [[i] for i in range(len(labels))]

    while len(clusters) > 1:
        best_d = float("inf")
        best_pair = (0, 1)
        for i in range(len(clusters)):
            for j in range(i + 1, len(clusters)):
                d_ij = float(np.mean([dist[a, b] for a in clusters[i] for b in clusters[j]]))
                if d_ij < best_d:
                    best_d = d_ij
                    best_pair = (i, j)
        i, j = best_pair
        merged = clusters[i] + clusters[j]
        clusters = [c for k, c in enumerate(clusters) if k not in (i, j)] + [merged]

    return [labels[idx] for idx in clusters[0]]
