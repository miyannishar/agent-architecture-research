"""Offline statistical tests for cross-run paired benchmark analysis."""
import json
import sys
import tempfile
import unittest
from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BACKEND_DIR))

from analyze_results import (  # noqa: E402
    analyze_rows,
    cluster_bootstrap_delta,
    exact_mcnemar_p,
    holm_adjust,
    load_rows,
    run_sign_flip_p,
    write_outputs,
)


def make_row(run_id, seed, config, qid, correct, fingerprint="sha-demo"):
    return {
        "run_id": run_id,
        "seed": seed,
        "dataset_sha256": fingerprint,
        "dataset": "gsm8k",
        "model": "test-model",
        "mode": "normal",
        "rounds": 1,
        "config": config,
        "qid": qid,
        "correct": correct,
        "calls": 1,
        "input_tokens": 10,
        "output_tokens": 5,
        "tokens": 15,
        "latency_s": 0.25,
        "cost": 0.0001,
    }


class CrossRunAnalysisTests(unittest.TestCase):
    def test_exact_mcnemar_uses_discordant_pairs(self):
        self.assertEqual(exact_mcnemar_p(0, 0), 1.0)
        self.assertAlmostEqual(exact_mcnemar_p(3, 0), 0.25)
        self.assertEqual(exact_mcnemar_p(2, 2), 1.0)

    def test_holm_adjustment_preserves_comparison_labels(self):
        self.assertEqual(holm_adjust({"a": 0.01, "b": 0.04, "c": 0.03}),
                         {"a": 0.03, "c": 0.06, "b": 0.06})

    def test_run_level_sign_flip_uses_runs_as_the_inference_unit(self):
        self.assertEqual(run_sign_flip_p({"seed1": 0.5, "seed2": 0.5}), 0.5)
        self.assertEqual(run_sign_flip_p({}), 1.0)

    def test_large_run_sign_flip_uses_reproducible_monte_carlo(self):
        deltas = {f"seed{index}": 0.1 for index in range(19)}
        first = run_sign_flip_p(deltas, seed=7, monte_carlo_draws=1000)
        self.assertEqual(first, run_sign_flip_p(deltas, seed=7, monte_carlo_draws=1000))
        self.assertGreater(first, 0.0)
        self.assertLessEqual(first, 1.0)

    def test_cluster_bootstrap_is_repeatable(self):
        runs = {"r1": [0, 1, 0], "r2": [1, 1, 0], "r3": [-1, 0, 0]}
        first = cluster_bootstrap_delta(runs, iterations=500, seed=19)
        self.assertEqual(first, cluster_bootstrap_delta(runs, iterations=500, seed=19))
        self.assertLessEqual(first[0], first[1])

    def test_analysis_pairs_only_shared_successes_across_runs(self):
        rows = [
            make_row("r1", 4, "single_agent:1", 1, True),
            make_row("r1", 4, "single_agent:1", 2, False),
            make_row("r1", 4, "single_agent:1", 3, None),
            make_row("r1", 4, "parallel_voting:2", 1, True),
            make_row("r1", 4, "parallel_voting:2", 2, True),
            make_row("r1", 4, "parallel_voting:2", 3, True),
            make_row("r2", 9, "single_agent:1", 1, False),
            make_row("r2", 9, "single_agent:1", 2, False),
            make_row("r2", 9, "single_agent:1", 3, True),
            make_row("r2", 9, "parallel_voting:2", 1, True),
            make_row("r2", 9, "parallel_voting:2", 2, False),
            make_row("r2", 9, "parallel_voting:2", 3, True),
        ]
        result = analyze_rows(rows, bootstrap_iterations=500, seed=3)
        comparison = result["comparisons"][0]
        self.assertEqual(result["analysis"]["seeds"], [4, 9])
        self.assertEqual(comparison["paired_n"], 5)
        self.assertEqual(comparison["gained"], 2)
        self.assertEqual(comparison["lost"], 0)
        self.assertAlmostEqual(comparison["paired_delta_accuracy"], 5 / 12)
        self.assertAlmostEqual(comparison["mcnemar_exact_p"], 0.5)
        self.assertLessEqual(comparison["mcnemar_exact_p"], comparison["mcnemar_holm_p"])

    def test_loader_falls_back_for_legacy_files_and_reports_missing_provenance(self):
        legacy = {"config": "single_agent:1", "qid": 0, "correct": True}
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "legacy.jsonl"
            path.write_text(json.dumps(legacy) + "\n")
            loaded = load_rows([path])
        self.assertTrue(loaded[0]["run_id"].startswith("legacy:"))
        self.assertIsNone(loaded[0]["seed"])
        with self.assertRaisesRegex(ValueError, "allow-incomplete-provenance"):
            analyze_rows(loaded)
        exploratory = analyze_rows(loaded, allow_incomplete_provenance=True)
        self.assertEqual(exploratory["analysis"]["rows_missing_provenance"], 1)

    def test_duplicate_results_are_rejected(self):
        row = make_row("r1", 1, "single_agent:1", 5, True)
        with self.assertRaisesRegex(ValueError, "Duplicate result"):
            analyze_rows([row, dict(row)])

    def test_mixed_dataset_fingerprints_are_rejected(self):
        rows = [
            make_row("r1", 1, "single_agent:1", 1, True, fingerprint="hash1"),
            make_row("r2", 2, "single_agent:1", 1, True, fingerprint="hash2"),
        ]
        with self.assertRaisesRegex(ValueError, "dataset identity"):
            analyze_rows(rows)

    def test_mixed_models_or_compute_modes_are_rejected(self):
        baseline = make_row("r1", 1, "single_agent:1", 1, True)
        variant = make_row("r2", 2, "single_agent:1", 2, True)
        variant["model"] = "other-model"
        with self.assertRaisesRegex(ValueError, "model"):
            analyze_rows([baseline, variant])

    def test_json_and_csv_outputs_include_comparisons(self):
        rows = [
            make_row("r1", 1, "single_agent:1", 1, True),
            make_row("r1", 1, "parallel_voting:2", 1, False),
        ]
        result = analyze_rows(rows, bootstrap_iterations=100, seed=2)
        with tempfile.TemporaryDirectory() as temp:
            json_path, csv_path = write_outputs(result, Path(temp) / "analysis")
            saved = json.loads(json_path.read_text())
            self.assertEqual(saved["comparisons"][0]["lost"], 1)
            self.assertIn("mcnemar_holm_p", csv_path.read_text())


if __name__ == "__main__":
    unittest.main()
