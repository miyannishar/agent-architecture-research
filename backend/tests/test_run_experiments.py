"""Fast, offline checks for batch-run validation and paired statistics."""
import sys
import tempfile
import types
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

BACKEND_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BACKEND_DIR))

# These tests exercise orchestration helpers without installing or calling a model provider.
dotenv_stub = types.ModuleType("dotenv")
dotenv_stub.load_dotenv = lambda: None
sys.modules.setdefault("dotenv", dotenv_stub)
litellm_stub = types.ModuleType("litellm")
litellm_stub.RateLimitError = type("RateLimitError", (Exception,), {})
litellm_stub.ServiceUnavailableError = type("ServiceUnavailableError", (Exception,), {})
litellm_stub.APIConnectionError = type("APIConnectionError", (Exception,), {})
litellm_stub.completion = lambda **_: None
sys.modules.setdefault("litellm", litellm_stub)

import run_experiments as experiments  # noqa: E402


def row(config, qid, correct, tokens=100, input_tokens=60, output_tokens=40):
    return {
        "config": config,
        "qid": qid,
        "correct": correct,
        "calls": 1,
        "tokens": tokens,
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "cost": 0.001,
        "latency_s": 0.5,
    }


class BatchExperimentTests(unittest.TestCase):
    def test_wilson_interval_handles_edges_and_empty_samples(self):
        low, high = experiments.wilson_interval(5, 10)
        self.assertAlmostEqual(low, 0.2366, places=3)
        self.assertAlmostEqual(high, 0.7634, places=3)
        self.assertEqual(experiments.wilson_interval(0, 0), (None, None))

    def test_configuration_validation_inserts_baseline_and_checks_budget(self):
        args = SimpleNamespace(n=4, seed=17, rounds=2, max_tokens=1024, token_budget=3000,
                               total_budget=0, configs=["debate:3"])
        self.assertEqual(experiments.validate_args(args), ["single_agent:1", "debate:3"])

        args.token_budget = 100
        with self.assertRaisesRegex(ValueError, "64 completion tokens per call"):
            experiments.validate_args(args)

        args.total_budget = 4000
        with self.assertRaisesRegex(ValueError, "not both"):
            experiments.validate_args(args)
        args.total_budget = 0

        args.token_budget = 3000
        args.configs = ["single_agent", "single_agent:1"]
        with self.assertRaisesRegex(ValueError, "only once"):
            experiments.validate_args(args)

    def test_summary_reports_paired_gains_losses_and_failures(self):
        rows = [
            row("single_agent:1", "a", True),
            row("single_agent:1", "b", False),
            {**row("single_agent:1", "c", None), "error": "provider error"},
            row("parallel_voting:2", "a", False, 200),
            row("parallel_voting:2", "b", True, 200),
            row("parallel_voting:2", "c", True, 200),
        ]
        summaries = experiments.summarize(rows, ["single_agent:1", "parallel_voting:2"])
        paired = summaries[1]
        self.assertEqual(paired["paired_n"], 2)
        self.assertEqual(paired["gained"], 1)
        self.assertEqual(paired["lost"], 1)
        self.assertEqual(paired["delta_acc"], 0)
        self.assertEqual(paired["mean_input_tokens"], 60)
        self.assertIsNotNone(paired["ci95_low"])

    def test_run_persists_provenance_without_provider_calls(self):
        args = SimpleNamespace(dataset="gsm8k", n=1, seed=9, configs=["single_agent:1"], rounds=1,
                               token_budget=0, total_budget=0, max_tokens=256)
        result = SimpleNamespace(
            final_answer="42", trace=["42"],
            usage=SimpleNamespace(calls=1, input_tokens=10, output_tokens=5, total_tokens=15, cost=0.0001),
        )
        with tempfile.TemporaryDirectory() as temp_dir:
            with (
                patch.object(experiments, "RESULTS_DIR", Path(temp_dir)),
                patch.dict(experiments.LOADERS, {"gsm8k": lambda n, seed: [
                    {"id": 7, "prompt": "What is 6 times 7?", "answer": "42"}
                ]}),
                patch.object(experiments, "fingerprint", return_value={
                    "name": "gsm8k_test", "sha256": "abc123", "rows": 1319
                }),
                patch.object(experiments, "run_agent_test", return_value=result) as model_call,
            ):
                rows = experiments.run(args)

            model_call.assert_called_once()
            self.assertEqual(rows[0]["qid"], 7)
            self.assertEqual(rows[0]["dataset_sha256"], "abc123")
            self.assertEqual(rows[0]["seed"], 9)
            self.assertTrue(next(Path(temp_dir).glob("*.jsonl")).exists())


if __name__ == "__main__":
    unittest.main()
