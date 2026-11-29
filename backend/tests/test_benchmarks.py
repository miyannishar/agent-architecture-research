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


if __name__ == "__main__":
    unittest.main()
