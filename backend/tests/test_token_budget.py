"""Offline checks for the hard total-token budget (no model calls: `chat`'s provider call is patched)."""
import sys
import types
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
dotenv_stub = types.ModuleType("dotenv")
dotenv_stub.load_dotenv = lambda: None
sys.modules.setdefault("dotenv", dotenv_stub)
litellm_stub = types.ModuleType("litellm")
for name in ("RateLimitError", "ServiceUnavailableError", "APIConnectionError"):
    setattr(litellm_stub, name, type(name, (Exception,), {}))
sys.modules.setdefault("litellm", litellm_stub)

from agents import architectures, llm  # noqa: E402
from agents.llm import TokenBudget  # noqa: E402


def fake_provider(answer_for):
    """Provider stub: input = len(user prompt) tokens, output = whatever max_tokens allows (uses it all)."""
    def completion(model, api_key, messages, temperature, max_tokens):
        user = messages[1]["content"]
        text = f"work\nFinal answer: {answer_for(user)}"
        return SimpleNamespace(usage=SimpleNamespace(prompt_tokens=len(user), completion_tokens=max_tokens),
                               choices=[SimpleNamespace(message=SimpleNamespace(content=text))])
    return completion


class TokenBudgetTests(unittest.TestCase):
    def test_parallel_calls_split_evenly_and_unused_tokens_roll_over(self):
        b = TokenBudget(1000, calls=4)
        self.assertEqual(b.reserve(50, 2048), (200, 250))  # 1000 // 4 = 250 share
        self.assertEqual(b.reserve(50, 2048), (200, 250))  # still 250: reservations are subtracted
        b.settle(250, 100)                                 # first call used only 100: 150 returns
        self.assertEqual(b.reserve(50, 2048), (275, 325))  # (1000 - 250 - 250 + 150) // 2
        self.assertEqual(b.reserve(400, 2048), (0, 0))     # input alone leaves < 64 output tokens: skip

    def test_output_cap_never_exceeds_the_per_call_max(self):
        self.assertEqual(TokenBudget(10_000, calls=1).reserve(100, 2048), (2048, 2148))

    def _run(self, runner, budget_total, **kw):
        with patch.object(llm, "estimate_input_tokens", side_effect=lambda system, user: len(user)), \
             patch.object(llm.litellm, "completion", fake_provider(lambda user: "A"), create=True):
            budget = TokenBudget(budget_total, kw.pop("calls"))
            return runner("x" * 100, max_tokens=2048, budget=budget, **kw), budget

    def test_every_architecture_stays_within_the_total_budget(self):
        cases = [(architectures.single_agent, {"calls": 1}),
                 (architectures.parallel_voting, {"calls": 5, "num_agents": 5}),
                 (architectures.sequential_review, {"calls": 3, "num_agents": 3}),
                 (architectures.debate, {"calls": 6, "num_agents": 3, "rounds": 1})]
        for runner, kw in cases:
            res, budget = self._run(runner, 2000, **kw)
            self.assertLessEqual(res.usage.total_tokens, 2000, runner.__name__)
            self.assertEqual(res.usage.total_tokens, budget.used, runner.__name__)
            self.assertEqual(res.final_answer, "A", runner.__name__)

    def test_skipped_debate_revision_keeps_the_previous_answer(self):
        # Solves get 1200 // 6 = 200 each and fit; revisions must read ~3 solutions (> remaining share), so they are skipped.
        # A skipped revision frees its share, so a later one may fit; at least one must be skipped.
        res, budget = self._run(architectures.debate, 1200, calls=6, num_agents=3, rounds=1)
        self.assertLess(res.usage.calls, 6)
        self.assertLessEqual(budget.used, 1200)
        self.assertEqual(res.trace, ["A", "A", "A"])
        self.assertEqual(res.final_answer, "A")

    def test_skipped_reviewer_keeps_the_solver_answer(self):
        res, _ = self._run(architectures.sequential_review, 400, calls=2, num_agents=2)
        self.assertEqual(res.usage.calls, 1)
        self.assertEqual(res.trace, ["A"])


if __name__ == "__main__":
    unittest.main()
