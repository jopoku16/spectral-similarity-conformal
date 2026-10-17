"""Small regression tests for the conformal implementation."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from benchmark_rolling_origin import calibration_median_ess, safeguarded_bandwidth
from simulation_study import (
    SimulationConfig,
    aci_intervals,
    equal_interval_at_alpha,
    local_spectral_features,
    weighted_quantile,
)


class CoreMethodTests(unittest.TestCase):
    def test_spectral_features_do_not_use_future_values(self) -> None:
        first = np.sin(np.arange(80) / 4.0)
        second = first.copy()
        second[41:] = 1000.0
        z_first = local_spectral_features(first, period=12, window=24)
        z_second = local_spectral_features(second, period=12, window=24)
        np.testing.assert_allclose(z_first[:42], z_second[:42])

    def test_quantile_accepts_the_upper_boundary(self) -> None:
        values = np.asarray([1.0, 2.0, 3.0])
        weights = np.asarray([0.2, 0.3, 0.5])
        self.assertEqual(weighted_quantile(values, weights, 1.0), 3.0)

    def test_interval_conventions_are_explicit(self) -> None:
        scores = np.asarray([1.0, 2.0, 3.0])
        self.assertTrue(np.isposinf(equal_interval_at_alpha(scores, 0.0)))
        self.assertTrue(np.isneginf(equal_interval_at_alpha(scores, 1.0)))

    def test_unprojected_aci_obeys_the_pathwise_bound(self) -> None:
        calibration = np.linspace(0.2, 2.0, 30)
        test = np.asarray([0.1, 3.0, 2.5, 0.3, 4.0] * 20)
        cfg = SimulationConfig(alpha=0.10, aci_gamma=0.02)
        _, covered = aci_intervals(calibration, test, cfg)
        misses = 1.0 - covered
        bound = (1.0 + cfg.aci_gamma) / (cfg.aci_gamma * len(test))
        self.assertLessEqual(abs(float(np.mean(misses)) - cfg.alpha), bound + 1e-12)

    def test_safeguard_does_not_lower_bandwidth(self) -> None:
        rng = np.random.default_rng(18)
        features = rng.normal(size=(60, 3))
        grid = (0.04, 0.08, 0.16, 0.32)
        selected = 0.08
        safe = safeguarded_bandwidth(features, selected, grid, floor=20.0)
        self.assertGreaterEqual(safe, selected)
        self.assertGreaterEqual(calibration_median_ess(features, safe), 20.0)


if __name__ == "__main__":
    unittest.main()
