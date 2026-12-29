"""CLI entrypoint for crypto-correlation-matrix."""

from __future__ import annotations

import argparse
import os
from .analytics import cluster_order, compute_betas, compute_correlation_matrix
from .data import fetch_basket_closes, generate_synthetic_basket
from .heatmap import save_correlation_csv, save_heatmap_png


def run_cli(argv: list[str] | None = None) -> str:
    parser = argparse.ArgumentParser(description="Crypto basket correlation, beta & heatmap CLI.")
    parser.add_argument(
        "--symbols",
        nargs="+",
        default=["BTCUSDT", "ETHUSDT", "SOLUSDT", "SUIUSDT", "AVAXUSDT", "DOGEUSDT"],
    )
    parser.add_argument("--days", type=int, default=180)
    parser.add_argument("--window", type=int, default=60)
    parser.add_argument("--out-dir", default="output", help="Directory for CSV & PNG exports")
    parser.add_argument("--no-export", action="store_true", help="Skip writing CSV/PNG files")
    parser.add_argument("--offline", action="store_true", help="Use deterministic synthetic basket")
    args = parser.parse_args(argv)

    if args.offline:
        closes = generate_synthetic_basket(args.symbols, days=args.days)
        src = "synthetic"
    else:
        try:
            closes = fetch_basket_closes(args.symbols, days=args.days)
            src = "binance-public"
        except Exception:
            closes = generate_synthetic_basket(args.symbols, days=args.days)
            src = "synthetic-fallback"

    corr = compute_correlation_matrix(closes, window=args.window)
    ordered = cluster_order(corr)
    corr_ord = corr.loc[ordered, ordered]
    betas = compute_betas(closes, benchmark=args.symbols[0], window=args.window)

    lines = [
        f"=== Crypto Correlation & Beta Matrix ({args.window}d, {src}) ===",
        f"Cluster order: {' -> '.join(ordered)}",
        "",
        corr_ord.round(2).to_string(),
        "",
        f"Beta vs {args.symbols[0]}:",
    ]
    for _, r in betas.iterrows():
        lines.append(
            f"  {r['symbol']:<10} beta {r['beta_to_benchmark']:>5.2f} | corr {r['corr_to_benchmark']:>5.2f} | ann_vol {r['ann_vol_pct']:>5.1f}%"
        )

    if not args.no_export:
        csv_path = save_correlation_csv(corr_ord, os.path.join(args.out_dir, "correlation.csv"))
        png_path = save_heatmap_png(corr_ord, os.path.join(args.out_dir, "correlation_heatmap.png"))
        lines.append(f"\nExported: {csv_path}, {png_path}")

    out = "\n".join(lines)
    print(out)
    return out
