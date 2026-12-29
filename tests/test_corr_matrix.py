import os
import tempfile
import unittest
import numpy as np
from corr_matrix import (
    cluster_order,
    compute_betas,
    compute_correlation_matrix,
    generate_synthetic_basket,
    rolling_pair_correlation,
    save_correlation_csv,
    save_heatmap_png,
)
from corr_matrix.cli import run_cli


class TestCorrelationMatrix(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.closes = generate_synthetic_basket(days=180, seed=53)

    def test_corr_symmetry_and_diagonal(self):
        corr = compute_correlation_matrix(self.closes, window=60)
        np.testing.assert_allclose(np.diag(corr.to_numpy()), 1.0, atol=1e-10)
        np.testing.assert_allclose(corr.to_numpy(), corr.to_numpy().T, atol=1e-10)
        rc = rolling_pair_correlation(self.closes, "BTCUSDT", "SOLUSDT", window=30).dropna()
        self.assertTrue((rc >= -1.0001).all() and (rc <= 1.0001).all())

    def test_betas_and_clustering(self):
        betas = compute_betas(self.closes, benchmark="BTCUSDT", window=60)
        btc_beta = float(betas[betas["symbol"] == "BTCUSDT"]["beta_to_benchmark"].iloc[0])
        self.assertAlmostEqual(btc_beta, 1.0, places=6)
        corr = compute_correlation_matrix(self.closes, window=60)
        order = cluster_order(corr)
        self.assertEqual(set(order), set(corr.columns))

    def test_csv_and_png_export(self):
        corr = compute_correlation_matrix(self.closes, window=60)
        with tempfile.TemporaryDirectory() as tmp:
            csv_p = save_correlation_csv(corr, os.path.join(tmp, "c.csv"))
            png_p = save_heatmap_png(corr, os.path.join(tmp, "c.png"))
            self.assertTrue(os.path.exists(csv_p))
            self.assertTrue(os.path.exists(png_p))
            with open(png_p, "rb") as f:
                self.assertEqual(f.read(8), b"\x89PNG\r\n\x1a\n")

    def test_cli_offline(self):
        out = run_cli(["--offline", "--no-export", "--days", "120", "--window", "45"])
        self.assertIn("Crypto Correlation & Beta Matrix", out)
        self.assertIn("Cluster order", out)


if __name__ == "__main__":
    unittest.main()
