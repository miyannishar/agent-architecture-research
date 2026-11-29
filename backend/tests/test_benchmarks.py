"""Offline checks for dataset prompt/answer construction (no downloads, no model calls)."""
import sys
import types
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
dotenv_stub = types.ModuleType("dotenv")
dotenv_stub.load_dotenv = lambda: None
sys.modules.setdefault("dotenv", dotenv_stub)
litellm_stub = types.ModuleType("litellm")
for name in ("RateLimitError", "ServiceUnavailableError", "APIConnectionError"):
    setattr(litellm_stub, name, type(name, (Exception,), {}))
sys.modules.setdefault("litellm", litellm_stub)

from agents.architectures import extract_answer, normalize_answer  # noqa: E402
from benchmarks import bbh_format_hints, bbh_target, gsm8k_steps_bucket, mmlu_pro_question  # noqa: E402
from breakdown import breakdown  # noqa: E402
from compute_matched import compare  # noqa: E402


def graded(model_text: str, q: dict) -> bool:
    return normalize_answer(extract_answer(model_text)) == q["answer"]


class BenchmarkFormatTests(unittest.TestCase):
    def test_mmlu_pro_letters_up_to_j_grade_correctly(self):
        q = mmlu_pro_question({"question_id": 5, "question": "Pick one", "options": [str(i) for i in range(10)],
                               "answer": "J", "category": "math"})
        self.assertIn("(J) 9", q["prompt"])
        self.assertIn("Final answer: <answer>", q["prompt"])
        self.assertEqual((q["id"], q["answer"], q["group"]), (5, "J", "math"))
        self.assertTrue(graded("Reasoning...\nFinal answer: (J)", q))
        self.assertFalse(graded("Final answer: I", q))

    def test_bbh_hints_follow_each_tasks_target_type(self):
        rows = ([{"task": "mc", "target": t} for t in ("(A)", "(B)", "(F)")]
                + [{"task": "tf", "target": t} for t in ("True", "False")]
                + [{"task": "count", "target": str(t)} for t in range(-3, 6)]
                + [{"task": "sort", "target": t} for t in ("a b", "c d", "e f", "g h", "i j")])
        hints = bbh_format_hints(rows)
        self.assertIn("option letter", hints["mc"])
        self.assertNotIn("Answer with", hints["mc"])
        self.assertEqual(hints["tf"], "exactly one of: False, True")
        self.assertEqual(hints["count"], "a single integer")
        self.assertIn("separated by single spaces", hints["sort"])

    def test_bbh_answers_grade_case_and_format_insensitively(self):
        self.assertTrue(graded("Final answer: true", {"answer": normalize_answer("True")}))
        self.assertTrue(graded("Final answer: (C)", {"answer": normalize_answer("(C)")}))
        self.assertTrue(graded("Final answer: -12", {"answer": normalize_answer("-12")}))
        self.assertTrue(graded("Final answer: Apple, banana", {"answer": normalize_answer("apple banana")}))
        self.assertFalse(graded("Final answer: No", {"answer": normalize_answer("Yes")}))

    def test_bbh_text_targets_map_to_letters_and_broken_items_are_dropped(self):
        hint = "the option letter, e.g. (A)"
        ok = {"target": "Up (2009)", "input": "Pick:\nOptions:\n(A) Heat\n(B) Up (2009)\n(C) Jaws"}
        broken = {"target": "Monsters, Inc", "input": "Pick:\nOptions:\n(A) Monsters\n(B) Inc"}
        self.assertEqual(bbh_target(ok, hint), "B")
        self.assertEqual(bbh_target({"target": "(C)", "input": ""}, hint), "C")
        self.assertIsNone(bbh_target(broken, hint))
        self.assertEqual(bbh_target({"target": "] )", "input": ""}, "Give the answer..."), "] )")

    def test_gsm8k_step_buckets(self):
        self.assertEqual([gsm8k_steps_bucket("<<" * s) for s in (0, 2, 3, 4, 5)],
                         ["1-2 steps", "1-2 steps", "3-4 steps", "3-4 steps", "5+ steps"])

    def test_breakdown_groups_and_counts_review_flips(self):
        base = {"dataset": "bbh", "mode": "normal", "gold": "A", "group": "navigate"}
        rows = [
            {**base, "config": "sequential_review:2", "architecture": "sequential_review",
             "trace": ["A", "B"], "pred": "B", "correct": False},
            {**base, "config": "sequential_review:2", "architecture": "sequential_review",
             "trace": ["B", "A"], "pred": "A", "correct": True},
            {**base, "config": "single_agent:1", "architecture": "single_agent", "trace": [""], "pred": "",
             "correct": False},
            {**base, "config": "single_agent:1", "architecture": "single_agent", "correct": None},  # error row
        ]
        result = breakdown(rows)
        review = next(f for f in result["flips"] if f["config"] == "sequential_review:2")
        self.assertEqual((review["fixed"], review["broke"], review["n"]), (1, 1, 2))
        single = next(f for f in result["flips"] if f["config"] == "single_agent:1")
        self.assertEqual((single["empty_answers"], single["n"]), (1, 1))
        self.assertEqual(result["accuracy_by_group"][0]["group"], "navigate")

    def test_compute_matched_interpolates_self_consistency_at_equal_total_tokens(self):
        def row(config, qid, correct, tokens, trace=None):
            return {"dataset": "x", "mode": "normal", "config": config, "seed": 1, "qid": qid, "gold": "A",
                    "correct": correct, "tokens": tokens, "trace": trace or []}
        # Both questions: k=1 voter wrong, k>=3 right (k=2 ties to the first answer, wrong). 5 voters = 1,000 tokens.
        rows = [row("parallel_voting:5", q, True, 1000, ["B", "A", "A", "C", "A"]) for q in (1, 2)]
        rows += [row("debate:3", 1, True, 500), row("debate:3", 2, False, 500),  # 500 tokens = k 2.5
                 row("debate:5", 1, True, 3000), row("debate:5", 2, True, 3000)]  # beyond 5 voters
        res = {r["config"]: r for r in compare(rows, n_boot=50)}
        d3 = res["debate:3"]
        self.assertEqual(d3["matched_k"], "2-3")
        self.assertAlmostEqual(d3["matched_self_consistency_accuracy"], 0.5)  # halfway between k=2 (0) and k=3 (1)
        self.assertAlmostEqual(d3["delta_vs_matched"], 0.0)
        self.assertTrue(res["debate:5"]["baseline_has_less_compute"])
        self.assertAlmostEqual(res["debate:5"]["matched_self_consistency_accuracy"], 1.0)


if __name__ == "__main__":
    unittest.main()
