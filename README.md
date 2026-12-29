# Crypto Correlation Matrix

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![License: MIT](https://img.shields.io/badge/License-MIT-10B981.svg)

Rolling correlation, beta to BTC, and clustering for crypto baskets from public candles, exported as CSV and PNG heatmaps.

## Features

- Computes log-return Pearson correlation matrices, rolling pairwise correlations, and rolling beta/volatility relative to BTC (or any benchmark).
- Orders assets via average-linkage correlation-distance clustering (`d = sqrt(0.5 * (1 - r))`) in pure NumPy.
- Exports clean CSV matrices and dark-themed PNG heatmaps with zero external plotting dependencies.
- Fetches public Binance daily candles for any basket with an offline correlated synthetic fallback.

## Install

```bash
git clone https://github.com/WillMarischka-Dev/crypto-correlation-matrix.git
cd crypto-correlation-matrix
pip install -r requirements.txt
```

## Quickstart

Run with live public market data (no API keys required):

```bash
python3 -m corr_matrix --symbols BTCUSDT ETHUSDT SOLUSDT SUIUSDT AVAXUSDT DOGEUSDT --window 60
```

Run offline with deterministic synthetic data:

```bash
python3 -m corr_matrix --offline --no-export --days 180 --window 60
```

Run the test suite:

```bash
python3 -m unittest discover -s tests -v
```

## Example Output

```text
=== Crypto Correlation & Beta Matrix (60d, synthetic) ===
Cluster order: DOGEUSDT -> SOLUSDT -> BTCUSDT -> ETHUSDT -> SUIUSDT -> AVAXUSDT

          DOGEUSDT  SOLUSDT  BTCUSDT  ETHUSDT  SUIUSDT  AVAXUSDT
DOGEUSDT      1.00     0.58     0.34     0.39     0.42      0.35
SOLUSDT       0.58     1.00     0.72     0.70     0.66      0.69
BTCUSDT       0.34     0.72     1.00     0.87     0.65      0.69
ETHUSDT       0.39     0.70     0.87     1.00     0.65      0.66
SUIUSDT       0.42     0.66     0.65     0.65     1.00      0.70
AVAXUSDT      0.35     0.69     0.69     0.66     0.70      1.00

Beta vs BTCUSDT:
  SOLUSDT    beta  1.01 | corr  0.72 | ann_vol  72.7%
  BTCUSDT    beta  1.00 | corr  1.00 | ann_vol  51.8%
  SUIUSDT    beta  0.89 | corr  0.65 | ann_vol  71.0%
  ETHUSDT    beta  0.88 | corr  0.87 | ann_vol  52.7%
  AVAXUSDT   beta  0.87 | corr  0.69 | ann_vol  65.2%
  DOGEUSDT   beta  0.53 | corr  0.34 | ann_vol  81.1%
```

## Project Structure

```text
crypto-correlation-matrix/
├── corr_matrix/
│   ├── __init__.py
│   ├── __main__.py
│   ├── analytics.py    # Correlation, rolling pair corr, beta & clustering
│   ├── cli.py          # CLI table + CSV/PNG exporter
│   ├── data.py         # Public Binance basket loader + synthetic factor model
│   └── heatmap.py      # CSV writer + dependency-free PNG heatmap renderer
├── tests/
│   └── test_corr_matrix.py
├── requirements.txt
└── LICENSE
```

## How It Works

Daily log returns are aligned across the basket to compute trailing correlation and benchmark beta (`Cov(r_i, r_bench) / Var(r_bench)`). Assets are then ordered by correlation distance so tightly co-moving clusters appear as contiguous blocks in both the terminal table and exported PNG heatmap.

## Disclaimer

Educational/research software. Not financial advice.
