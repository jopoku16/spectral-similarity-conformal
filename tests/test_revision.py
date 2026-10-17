"""Tests for the methods added in the revision."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from benchmark_rolling_origin_v2 import (  # noqa: E402
    ALPHA,
    conformal_pid,
    effective_sample_size,
    fixed_spectral_aci,
    gated_bandwidth,
    gated_spectral_aci,
    kernel_weights,
    scaled_aci,
)
from benchmark_rolling_origin import projected_aci_bounds  # noqa: E402
from revision_phase_benchmark import phase_coords  # noqa: E402
from revision_simulation_new import oracle_aci  # noqa: E402
from simulation_study import SimulationConfig, spectral_aci_intervals  # noqa: E402


class RevisionMethodTests(unittest.TestCase):
    def test_kernel_weights_sum_to_one_and_inf_bandwidth_is_uniform(self) -> None:
        rng = np.random.default_rng(1)
        features = rng.normal(size=(40, 3))
        w = kernel_weights(features, features[0], 0.3)
        self.assertAlmostEqual(float(w.sum()), 1.0)
        uniform = kernel_weights(features, features[0], float("inf"))
        np.testing.assert_allclose(uniform, np.full(40, 1 / 40))

    def test_gate_reaches_the_floor_or_falls_back_to_uniform(self) -> None:
        rng = np.random.default_rng(2)
        features = rng.normal(size=(80, 4))
        grid = (0.04, 0.08, 0.16, 0.32)
        bandwidth, weights = gated_bandwidth(features, features[5] + 0.01, 0.04, grid)
        if np.isfinite(bandwidth):
            self.assertGreaterEqual(effective_sample_size(weights), 20.0)
            self.assertGreaterEqual(bandwidth, 0.04)
        else:
            np.testing.assert_allclose(weights, np.full(80, 1 / 80))

    def test_gated_method_equals_plain_spectral_when_the_floor_is_met_everywhere(self) -> None:
        rng = np.random.default_rng(3)
        features = rng.normal(scale=0.01, size=(120, 3))  # all points close, so ESS is large at the first bandwidth
        scores = np.abs(rng.normal(size=120))
        lower, upper, median_bw, share_uniform = gated_spectral_aci(
            scores[:80], features[:80], scores[80:], features[80:], 0.2, gamma=0.02, grid=(0.2, 0.4)
        )
        self.assertEqual(median_bw, 0.2)
        self.assertEqual(share_uniform, 0.0)
        np.testing.assert_allclose(lower, -upper)

    def test_scaled_aci_uses_only_past_scores(self) -> None:
        rng = np.random.default_rng(4)
        cal = np.abs(rng.normal(size=40))
        test = np.abs(rng.normal(size=30))
        _, r_first, _ = scaled_aci(cal, test, 0.01)
        changed = test.copy()
        changed[20:] = 1000.0
        _, r_second, _ = scaled_aci(cal, changed, 0.01)
        np.testing.assert_allclose(r_first[:21], r_second[:21])

    def test_pid_radius_is_finite_and_the_first_interval_is_the_split_interval(self) -> None:
        rng = np.random.default_rng(5)
        cal = np.abs(rng.normal(size=60))
        test = np.abs(rng.normal(size=50))
        lower, upper, info = conformal_pid(cal, test, period=1, scorecast=False)
        self.assertTrue(np.all(np.isfinite(upper)))
        self.assertTrue(np.all(upper >= 0.0))
        rank = int(np.ceil((len(cal) + 1) * (1 - ALPHA)))
        self.assertAlmostEqual(float(upper[0]), float(np.sort(cal)[rank - 1]))
        np.testing.assert_allclose(lower, -upper)
        self.assertLessEqual(info["cap_or_floor_share"], 1.0)

    def test_pid_tracker_responds_to_a_run_of_misses(self) -> None:
        cal = np.linspace(0.5, 1.5, 50)
        test = np.full(30, 5.0)  # every score far above the calibration range
        _, upper, _ = conformal_pid(cal, test, period=1, scorecast=False)
        self.assertGreater(upper[-1], upper[0])

    def test_fast_fixed_bandwidth_rule_matches_the_original_implementation(self) -> None:
        rng = np.random.default_rng(6)
        features = rng.normal(size=(150, 4))
        scores = np.abs(rng.normal(size=150)) * (1 + (np.arange(150) > 100))
        cfg = SimulationConfig(alpha=0.10, aci_gamma=0.02)
        old, _, _ = spectral_aci_intervals(
            scores[:100], features[:100], scores[100:], features[100:], cfg, 0.8, alpha_bounds=(0.005, 0.50)
        )
        new = fixed_spectral_aci(scores[:100], features[:100], scores[100:], features[100:], 0.8, 0.02)
        np.testing.assert_allclose(old, new)

    def test_rank_corrected_equal_weight_limit_is_projected_aci(self) -> None:
        rng = np.random.default_rng(7)
        cal = np.abs(rng.normal(size=25))
        test = np.abs(rng.normal(size=40)) * 1.3
        feat_c, feat_t = rng.normal(size=(25, 3)), rng.normal(size=(40, 3))
        corrected = fixed_spectral_aci(cal, feat_c, test, feat_t, float("inf"), 0.02, corrected=True)
        _, upper, _ = projected_aci_bounds(cal, test, 0.10, 0.02)
        np.testing.assert_allclose(corrected, upper)

    def test_phase_coordinates_are_periodic_and_match_equal_phases(self) -> None:
        index = np.arange(0, 120)
        coords = phase_coords(index, 12.0)
        np.testing.assert_allclose(coords[:12], coords[12:24], atol=1e-12)
        np.testing.assert_allclose(np.linalg.norm(coords, axis=1), 1.0)
        weights = kernel_weights(coords[:96], coords[100], 0.05)  # index 100 has the phase of index 4
        self.assertEqual(int(np.argmax(weights)) % 12, 4)

    def test_oracle_uses_only_same_regime_residuals(self) -> None:
        cal_scores = np.concatenate([np.full(30, 1.0), np.full(30, 10.0)])
        cal_regimes = np.concatenate([np.zeros(30, int), np.ones(30, int)])
        radii = oracle_aci(cal_scores, cal_regimes, np.array([1.0, 1.0]), np.array([0, 0]), 0.0)
        np.testing.assert_allclose(radii, [1.0, 1.0])


if __name__ == "__main__":
    unittest.main()
