# Single-Agent vs. Multi-Agent LLM Systems: Evaluating Agentic Architectures for Reasoning Performance and Computational Efficiency

**Ahamad Mamun Nishar Miya**<br>
Fisk University<br>

**Advisor:** Dr. Ning Zhang<br>
**Course:** Senior Seminar II<br>
**Department:** Fisk University Department of Computer Science<br>

# Final Report

**Report date:** November 29, 2026<br>
**Repository:** [miyannishar/agent-architecture-research](https://github.com/miyannishar/agent-architecture-research)

## Abstract

This project asked whether multi-agent Large Language Model (LLM) systems reason better than a single agent once their extra computation is counted. Over the semester I built a controlled research platform with four architectures (single agent, parallel voting, sequential review, and debate). All four share one model, one prompt format, and one grading function. The platform has a FastAPI backend, a Next.js dashboard, a batch experiment runner, and a statistical analyzer.

I evaluated it on the three benchmarks named in the proposal (GSM8K, MMLU-Pro, and BIG-Bench Hard) with Claude Haiku 4.5. Each benchmark used 6 configurations × 50 questions × 5 random seeds with no compute limit. Equal compute was tested on **total** tokens (input + output) in two ways: a live run with a hard 4,000-token budget per question on MMLU-Pro, and a matched comparison of every system against self-consistency voting at the same total tokens on all three benchmarks (with up to 12 voters on BBH). GSM8K was also run under an output-only cap as a stress test. In total: 8,000 graded results, 27,693 real model calls, no API errors, and an estimated model cost of $58.50.

The main findings:

1. **With no compute limit, multi-agent systems helped only when the single agent had room to improve.** On GSM8K the single agent scored 98.4%, and no architecture improved on it (best: +0.4 percentage points, not significant). On BBH (single agent 88.0%), debate added +4.4 points (Holm-adjusted p = 0.037). On MMLU-Pro (single agent 74.8%), voting and debate added about +5 points (five voters 80.4% and debate 80.0%, both significant; three voters scored 82.0% in their own run but 77.6% when re-measured on the same questions).
2. **Under a hard equal budget, no multi-agent system beat the single agent.** With 4,000 total tokens per question on MMLU-Pro, the single agent scored 75.6%, three voters 73.2%, review 72–74%, debate 58.4%, and five voters 46.8%. Dividing the budget between agents left too little room to finish long solutions, while one agent never needed the whole budget.
3. **At equal average compute, collaboration did not beat independent voting.** Matched on total tokens, debate and sequential review never significantly outperformed self-consistency. On MMLU-Pro, debate used 2.4× the tokens of five voters and scored the same (80.0% vs. 80.4%). On BBH, it was +1.6 points above twelve voters using almost the same tokens (not significant). Two-agent review was 3.6 points below voting at equal tokens on MMLU-Pro.
4. **Returns diminished quickly.** On the same recorded samples, two extra voters (3 → 5) added +2.8 points on MMLU-Pro (p = 0.016) and nothing on GSM8K. On BBH, accuracy stopped improving after about three voters: three voters and twelve voters both scored 90.8%. A single reviewer broke about as many answers as it fixed.

The answer to the research question is therefore conditional. Extra agents raise accuracy only on tasks where a single model is clearly below the ceiling, and only because they spend more compute: at the same compute, independent voting was as good as or better than debate or review, and when the budget is fixed per question, a single agent was best. The benefit of extra voters flattens after about three to five.

### Response to the midterm review

| Midterm feedback | What changed in this final report |
|---|---|
| No actual benchmark experiments or quantitative comparison results. | 8,000 graded results on three benchmarks (6 configurations × 50 questions × 5 seeds each, plus the equal-compute runs), with accuracy, tokens, latency, and cost, paired significance tests, and bootstrap intervals (Sections 2.5–2.8). |
| Multi-agent architectures not systematically validated with real LLM responses. | All results come from 27,693 real Claude Haiku 4.5 calls with 0 API errors. Mock responses are blocked in benchmark mode. Every result row keeps the model ID, dataset hash, and each agent's answer (Section 2.2), and live dashboard runs are shown in Figures A–C. |
| MMLU-Pro and BIG-Bench Hard integration incomplete. | Both loaders are complete and tested, and both benchmarks were run in full: 1,500 results each (Section 2.7). |
| Limiting output tokens alone does not guarantee equal total compute. | Agreed. The output cap is now labelled a stress test, and its realized total tokens are reported (they differed 10×, Section 2.6). Equal compute is now tested on **total** tokens (input + output) in two ways: a live run with a hard 4,000-token budget per question that no call can exceed (MMLU-Pro), and a matched comparison against self-consistency voting on all three benchmarks, with a 12-voter run on BBH to cover debate's token level (Section 2.8). |

---

## 1. What I Initially Planned to Accomplish

The proposal (`docs/a1.pdf`, `docs/a2.pdf`) set this research question:

> Under comparable computational budgets, when do multi-agent architectures outperform a single-agent LLM, and when does adding additional agents produce diminishing or negative returns?

The original plan had six parts:

| Area | Original plan |
|---|---|
| **Framework** | Implement controlled agent architectures with **Google Agent Development Kit (ADK)**, using the same underlying LLM everywhere. |
| **Architectures** | A single-agent baseline; parallel independent agents with voting; sequential agents where one reviews or improves another's answer; debate, where agents critique each other before a final answer. A coordinator–worker design if time allowed. |
| **Agent counts** | 1, 2, 3, and 5 agents. |
| **Benchmarks** | GSM8K, MMLU-Pro, and BIG-Bench Hard (BBH), or similar reasoning datasets. |
| **Conditions** | A normal condition (each system uses what it needs) and an equal-compute condition (systems share a fixed budget). |
| **Metrics** | Reasoning accuracy, token consumption, latency, API cost, consistency, accuracy gained per added agent, and whether benefits change with task difficulty. Failure cases, such as a correct answer being changed into a wrong one, were also to be reviewed. |

The intended outcome was an **empirical comparison** showing which architectures give real reasoning improvements and whether those improvements justify their extra cost. The proposal stressed that the goal was research, not just building a multi-agent application.

---

## 2. What I Achieved During the Semester

### 2.1 Timeline

| Weeks | Focus | Outcome |
|---|---|---|
| 1–4 | Proposal and foundation | Research question and detailed plan written. Decoupled system built: FastAPI backend in Docker and a Next.js dashboard. Single-agent baseline working. Google ADK failed at runtime and was replaced with direct LiteLLM calls. |
| 5–6 | Deployment and benchmark selection | Frontend deployed on Vercel and backend on Railway, both with CI/CD from GitHub. GSM8K and MMLU-Pro selected. |
| 7 | Core research implementation | All four architectures implemented with shared prompts and grading. GSM8K loader, experiment runner, equal-budget mode, and gain/loss failure counts added. Provider switched from OpenAI to Anthropic Claude. |
| 8–9 | Paired benchmark lab | Interactive paired benchmark API and research dashboard added. Dataset fingerprinting (SHA-256) and seeded question sampling added. An earlier pilot was audited and excluded because it lacked provenance. |
| 10–12 | Statistical rigor | Batch runner validation and per-row provenance added. Cross-run analyzer added, with a hierarchical bootstrap, run-level sign-flip test, exact McNemar test, and Holm correction. Fifteen offline unit tests added. A 3-question live pilot verified the end-to-end path. |
| 13–14 | Final study and report | Pilot failure diagnosed (truncation). GSM8K study run under both conditions. MMLU-Pro and BBH loaders added, smoke-tested, and run. Group and failure breakdown added. In response to the midterm review, a hard total-token budget was implemented and run on MMLU-Pro, and a total-token matched comparison (with a 12-voter BBH run) was added. Findings, figures, and this report written. |

### 2.2 The research platform

The finished system has six parts, all sharing the same agent code:

- **`backend/agents/llm.py`** makes the single model call through LiteLLM and records input tokens, output tokens, and cost for every call. Transient errors are retried. Other errors are raised and never turned into answers. Its `TokenBudget` enforces a hard per-question limit on total tokens (input + output) shared by all of a system's calls (Section 2.8.1).
- **`backend/agents/architectures.py`** contains the four architectures. They share the system prompts, the `Final answer: <x>` format, answer extraction, and answer normalization (numbers, option letters, and text). Grading therefore depends only on the architecture, not on implementation details.
  - *Single agent:* one call at temperature 0.
  - *Parallel voting (N):* N independent calls at temperature 0.7, then a majority vote.
  - *Sequential review (N):* one solver, then N−1 reviewers, each checking and correcting the previous solution at temperature 0.
  - *Debate (N, 1 round):* N agents answer, then each revises after reading the others' solutions. The final answer is the majority of the revised answers (2N calls in total).
- **`backend/benchmarks.py`** loads GSM8K, MMLU-Pro, and BBH. Each is downloaded once, cached, and fingerprinted with SHA-256. Each question is returned as `{id, prompt, answer, group}`, where `group` is the label used for breakdowns: the GSM8K difficulty bucket, the MMLU-Pro subject category, or the BBH task.
- **`backend/run_experiments.py`** is the batch runner. Every configuration in a run receives the same seeded questions, so comparisons are paired. Each result row records the run ID, seed, model, dataset fingerprint, compute mode, token cap, group, tokens, cost, latency, and the per-agent trace. Failed calls are stored as errors and excluded from accuracy, so they are never graded as wrong answers.
- **`backend/analyze_results.py`** combines runs. It reports per-run accuracy, a hierarchical bootstrap interval (resampling seeds, then questions), a run-level sign-flip test, an exact McNemar test on paired items, and Holm-adjusted p-values. It refuses to mix runs with different datasets, models, or compute modes. **`backend/compute_matched.py`** compares each system with self-consistency voting at the same total tokens (Section 2.8). **`backend/breakdown.py`** reports accuracy by group and counts sequential-review "flips" (a correct first answer changed to a wrong final answer, and the reverse).
- **Dashboard and API** (`frontend/`, `backend/main.py`) let a user run a single architecture on any prompt, or run a small paired GSM8K benchmark from the browser, showing calls, tokens, latency, and cost. Demo videos from earlier stages are in `docs/videos/`.

The screenshots below were taken from the final version of the dashboard, running locally against the real model (Claude Haiku 4.5) on 29 Nov 2026.

**Figure A. Benchmark lab, experiment setup.** The user picks the number of questions, the seed, the architectures and their agent counts, and the compute condition (a fixed cap per call, or a shared output-token budget). The panel shows the number of model calls before anything runs, and a run cannot start until the user confirms that it uses the paid API.

![Benchmark lab setup](screenshots/final-dashboard-setup.png)

**Figure B. Benchmark lab, results of a paired run** (5 GSM8K questions, seed 11, 65 model calls). The scorecard shows accuracy with Wilson 95% intervals, calls, tokens, latency, cost, and the paired change against the single agent. Below it are the per-question failure analysis and the reproducibility record (run ID, dataset SHA-256, and compute condition). All four systems scored 5/5 here, which matches the main GSM8K result in Section 2.5: on easy problems the extra agents only add cost, from $0.001 for the single agent to $0.0095 for debate.

![Benchmark lab results](screenshots/final-dashboard-results.png)

**Figure C. Quick test, one debate run.** A custom task run through three-agent debate, showing the final answer, 6 calls, tokens, latency, cost, and the final agent's reasoning.

![Quick test with multi-agent debate](screenshots/final-quick-test-debate.png)

Earlier versions of the dashboard are shown in the progress reports (`docs/screenshots/benchmark-dashboard.png`, `docs/screenshots/progress-report-5-research-demo.png`).

The offline test suite now has 27 tests, covering statistics, run validation, provenance, dataset prompt and answer construction, the breakdown, the compute-matched comparison, and the token budget (including that every architecture stays within it). None of them call the model.

### 2.3 Problems found and fixed before the main runs

- **GSM8K pilot truncation.** In the Weeks 10–12 pilot, question 690 produced no answer for any architecture. The saved rows show each call used **exactly 256 output tokens**, the per-call limit for that run. The model was cut off before its `Final answer:` line. The final GSM8K study used 1,024 tokens per call, and no single-agent answer was empty.
- **Answer-format hint on the new benchmarks.** The first 20-question smoke test of BBH scored only 65%. Every miss was an empty answer, even on short responses. Re-asking those questions showed the cause: my per-question hint ("Answer with the option letter, e.g. (A).") led the model to end with "(B)" or "The answer is **(C)**" and drop the `Final answer:` line that grading requires. I reworded every hint to restate the required last line ("Finish with a last line of the form 'Final answer: <answer>', where <answer> is the option letter…"). The same smoke test then scored 20/20. The faulty smoke runs were discarded, not used in any result.
- **MMLU-Pro truncation.** At 1,024 tokens per call, 5 of 20 MMLU-Pro answers were cut off (long chemistry and physics calculations). At 2,048 tokens none were, and the main MMLU-Pro runs used 2,048.
- **Token counting for the hard budget.** A budget can only be enforced before a call if its input tokens are known in advance. LiteLLM's counter undercounted Claude's real input by 5–17% on six test calls, so the budget multiplies every estimate by 1.2 and adds 16 tokens. A 3-question live smoke test then stayed within the 4,000-token budget on all 18 question runs (largest: 3,896). The smoke run was discarded.
- **Broken BBH items.** Three BBH questions (two in `ruin_names`, one in `movie_recommendation`) have options that were split on commas in the source data, so the labeled answer is not one of the options. They are excluded, leaving 6,508 of 6,511 questions. A few other BBH multiple-choice items store the option text instead of the letter. These are mapped to their letter.

### 2.4 Final experiment design

| Setting | Value |
|---|---|
| Model | `anthropic/claude-haiku-4-5-20251001` (same model for every agent) |
| Benchmarks | GSM8K test (1,319 questions); MMLU-Pro test (12,032 questions, up to 10 options, 14 subjects); BIG-Bench Hard (27 tasks pooled, 6,508 gradable questions, zero-shot) |
| Sample | 50 questions per seed; seeds 11, 23, 37, 41, 53 (250 question slots per configuration per benchmark) |
| Configurations | `single_agent:1`, `parallel_voting:3`, `parallel_voting:5`, `sequential_review:2`, `sequential_review:3`, `debate:3` (1 round) |
| Normal condition | Each system uses what it needs, up to 1,024 output tokens per call (GSM8K, BBH) or 2,048 (MMLU-Pro) |
| Output-only cap (GSM8K only, stress test) | 1,200 output tokens per question, split evenly across a system's calls: single 1,200; review-2 600; voting-3 and review-3 400; voting-5 240; debate-3 200 per call. Input tokens are not capped. |
| Equal total compute, hard budget (MMLU-Pro) | 4,000 total tokens (input + output) per question, enforced during the run and shared by all of a system's calls; up to 2,048 output tokens per call (Section 2.8.1) |
| Equal total compute, matched (all three benchmarks) | Each system compared with self-consistency voting at the same mean total tokens, from the recorded normal-condition answers; an extra `parallel_voting:12` run on BBH extends the voting curve to debate's token level (Section 2.8.2) |
| Scale | 8,000 graded results, 27,693 model calls, **0 API errors**. Estimated cost at the configured Haiku 4.5 prices: GSM8K $13.64, MMLU-Pro $16.73 + $11.48 (hard budget), BBH $10.66 + $6.01 (12 voters, with a single-agent rerun) (total ≈ $58.50) |
| Run dates | November 28, 2026 (main runs); November 29, 2026 (hard budget and 12-voter runs) |

For GSM8K, the 1,200-token budget was chosen to be generous for one agent. The single agent averaged 208 output tokens per question and was never limited by it, so its two conditions are identical and serve as a fixed baseline.

### 2.5 GSM8K, normal condition

| Configuration | Accuracy (250 Qs) | 95% bootstrap CI | Gained / lost vs. single | Mean calls | Mean tokens | Mean latency | Mean cost per question | Cost vs. single |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Single agent** | **98.4%** | 95.2–100% | — | 1 | 328 | 1.94 s | $0.00116 | 1.0× |
| Sequential review, 2 | 98.4% | 95.2–100% | 0 / 0 | 2 | 936 | 4.23 s | $0.00281 | 2.4× |
| Parallel voting, 3 | 98.8% | 96.4–100% | 1 / 0 | 3 | 986 | 2.10 s | $0.00349 | 3.0× |
| Sequential review, 3 | 98.0% | 95.2–100% | 1 / 2 | 3 | 1,603 | 6.47 s | $0.00455 | 3.9× |
| Parallel voting, 5 | 98.4% | 95.2–100% | 0 / 0 | 5 | 1,636 | 2.10 s | $0.00577 | 5.0× |
| Debate, 3 | 98.8% | 96.4–100% | 1 / 0 | 6 | 4,444 | 6.06 s | $0.01144 | 9.9× |

No multi-agent configuration differed significantly from the single agent. The paired differences ranged from −0.4 to +0.4 points, every exact McNemar p-value was 1.0, and every paired 95% bootstrap interval included zero. The single agent missed only 4 of 250 question slots, and at least one of those has a disputed reference answer (Section 2.9). This benchmark is at the ceiling for this model.

### 2.6 GSM8K, output-only cap (stress test)

![Accuracy by architecture, with and without an output cap](figures/final_accuracy_by_condition.png)

*Figure 1. GSM8K accuracy of each configuration on the same 250 question slots. Blue circles: normal condition. Orange diamonds: 1,200-token output cap shared across a system's calls. Text at right: normal → budget accuracy, and mean tokens per question in the normal condition.*

| Configuration | Tokens per call | Accuracy | Change vs. single | Gained / lost | Empty answers | McNemar p (Holm) |
|---|---:|---:|---:|---:|---:|---:|
| Single agent | 1,200 | 98.4% | — | — | 0 | — |
| Sequential review, 2 | 600 | 98.4% | 0.0 pp | 0 / 0 | 1 | 1.0 |
| Parallel voting, 3 | 400 | 97.2% | −1.2 pp | 1 / 4 | 4 | 0.75 |
| Sequential review, 3 | 400 | 93.2% | −5.2 pp | 0 / 13 | 13 | **0.0007** |
| Parallel voting, 5 | 240 | 83.2% | −15.2 pp | 0 / 38 | 39 | **< 0.0001** |
| Debate, 3 | 200 | 4.8% | −93.6 pp | 0 / 234 | 237 | **< 0.0001** |

Under a shared budget, **accuracy fell as the number of calls grew**. Once the per-call allowance dropped near or below the length of a normal solution (about 210 tokens for one solve, and more for a debate critique), agents were cut off before writing a final answer. "Empty answers" counts these cut-off results, and they explain nearly all of the losses. For three-agent review, five voters, and debate, the losses were in the same direction in all 5 seeds (two-agent review tied the single agent in every seed, and three voters tied it in one). The run-level sign-flip test for those three gave p = 0.0625, the smallest value it can produce with 5 seeds (2/2⁵). The item-level McNemar tests are highly significant after Holm correction.

**This cap did not give equal total compute.** It limits only the tokens a system writes. The tokens it reads still grow with every call: reviewers read the previous solution, and debaters read all the other agents' solutions. The realized totals under the cap were:

| Configuration (output cap 1,200) | Input tokens | Output tokens | Total tokens | Total vs. single |
|---|---:|---:|---:|---:|
| Single agent | 120 | 208 | 328 | 1.0× |
| Sequential review, 2 | 467 | 468 | 935 | 2.9× |
| Parallel voting, 3 | 361 | 620 | 982 | 3.0× |
| Parallel voting, 5 | 602 | 950 | 1,552 | 4.7× |
| Sequential review, 3 | 862 | 728 | 1,589 | 4.8× |
| Debate, 3 | 2,423 | 1,129 | 3,551 | 10.8× |

So even while losing accuracy, debate used 10.8× the single agent's total tokens. The result above therefore shows only what happens when a fixed output allowance is split evenly between agents. It is not a test at equal compute. That test is in Section 2.8.

### 2.7 MMLU-Pro and BBH, normal condition

**MMLU-Pro** (single agent 74.8%):

| Configuration | Accuracy | Change vs. single (95% CI) | Gained / lost | McNemar p (Holm) | Mean tokens | Mean latency | Cost per question | Cost vs. single |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Single agent** | 74.8% | — | — | — | 866 | 5.2 s | $0.00306 | 1.0× |
| Sequential review, 2 | 74.4% | −0.4 (−4.0, +2.4) | 4 / 5 | 1.0 | 2,223 | 9.7 s | $0.00631 | 2.1× |
| **Parallel voting, 3** | **82.0%** | **+7.2 (+3.2, +11.2)** | 21 / 3 | **0.001** | 2,590 | 5.7 s | $0.00916 | 3.0× |
| Sequential review, 3 | 78.0% | +3.2 (−0.8, +6.8) | 12 / 4 | 0.15 | 3,499 | 13.8 s | $0.00947 | 3.1× |
| Parallel voting, 5 | 80.4% | +5.6 (+1.6, +9.6) | 16 / 2 | **0.005** | 4,337 | 5.9 s | $0.01537 | 5.0× |
| Debate, 3 | 80.0% | +5.2 (+0.8, +9.6) | 18 / 5 | **0.032** | 10,268 | 11.7 s | $0.02353 | 7.7× |

**BBH** (single agent 88.0%):

| Configuration | Accuracy | Change vs. single (95% CI) | Gained / lost | McNemar p (Holm) | Mean tokens | Mean latency | Cost per question | Cost vs. single |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Single agent** | 88.0% | — | — | — | 523 | 3.2 s | $0.00185 | 1.0× |
| Sequential review, 2 | 89.2% | +1.2 (−1.2, +4.0) | 6 / 3 | 1.0 | 1,411 | 6.3 s | $0.00413 | 2.2× |
| Parallel voting, 3 | 91.2% | +3.2 (−0.8, +8.8) | 12 / 4 | 0.31 | 1,565 | 3.5 s | $0.00554 | 3.0× |
| Sequential review, 3 | 89.6% | +1.6 (−1.6, +5.2) | 9 / 5 | 1.0 | 2,310 | 9.3 s | $0.00640 | 3.5× |
| Parallel voting, 5 | 89.2% | +1.2 (−4.8, +7.2) | 11 / 8 | 1.0 | 2,619 | 3.6 s | $0.00929 | 5.0× |
| **Debate, 3** | **92.4%** | **+4.4 (0.0, +9.6)** | 13 / 2 | **0.037** | 6,491 | 7.8 s | $0.01544 | 8.3× |

![Accuracy change vs. single agent by benchmark](figures/final_gain_by_benchmark.png)

*Figure 2. Paired accuracy change of each multi-agent configuration relative to the single agent, by benchmark, with 95% hierarchical bootstrap intervals (250 paired question slots each, normal condition). Lines that do not cross zero indicate a gain unlikely to be due to question sampling alone.*

On MMLU-Pro, voting-3, voting-5, and debate improved in all five seeds. Their run-level sign-flip p-value was 0.0625, again the smallest possible with five seeds. On BBH, the debate gain was significant at the item level but less consistent across seeds (sign-flip p = 0.25).

**Accuracy gained per 1,000 extra tokens** (MMLU-Pro): voting-3 +4.2 points; voting-5 +1.6; review-3 +1.2; debate +0.55. On BBH: voting-3 +3.1 points (not significant); debate +0.74. Per extra token, three-agent voting gained 4–8× as much accuracy as debate.

**Latency.** Voting runs its agents in parallel, so its wall-clock time stayed close to the single agent's on every benchmark (MMLU-Pro 5.7 s vs. 5.2 s) even though it cost 3–5× more. Sequential review and debate run in stages, which made them 2–3× slower.

### 2.8 Equal total compute

Capping output tokens does not equalize compute (Section 2.6), so I tested equal compute in two complementary ways. Both count **total tokens per question, input plus output**, which is what the model processes and what the API bills.

1. **A live hard budget** (Section 2.8.1). Every question gets the same total-token allowance. The budget is enforced while the system runs, so no call can be sent once the allowance is used up.
2. **A matched comparison against self-consistency** (Section 2.8.2). Each system is compared with independent voting that uses the same average total tokens. This tests whether the *way* agents collaborate adds anything beyond simply spending more compute.

#### 2.8.1 Live hard budget: 4,000 total tokens per question (MMLU-Pro)

**How the budget is enforced.** `agents/llm.py` now has a `TokenBudget` that is shared by all calls of one system on one question. Before each call, the input is counted, and the call reserves an equal share of whatever is still unreserved: the remaining tokens divided by the calls still to come. Parallel calls therefore split the budget evenly, and tokens a call does not use roll over to later calls. The call's output limit is its share minus its input. A call whose input alone would leave fewer than 64 output tokens is **skipped**, not sent. A skipped reviewer leaves the previous answer in place, a skipped debate revision keeps that agent's first-round answer, and a skipped voter casts no vote. LiteLLM's token counter undercounts Claude's input by 5–17% (measured on six real calls), so each estimate is multiplied by 1.2 and given 16 extra tokens. Five offline tests check the budget logic, including that every architecture stays within its allowance.

**Budget level.** 4,000 tokens is roughly what five voters use with no limit on MMLU-Pro (4,337 on average). It is generous for one agent (866 on average) and tight for debate (10,268). All six configurations ran on the same 250 question slots as the normal MMLU-Pro run (5 seeds × 50), with the per-call ceiling kept at 2,048 output tokens.

![MMLU-Pro accuracy without a limit and under a hard 4,000-token total budget](figures/final_mmlu_pro_total_budget.png)

*Figure 4. MMLU-Pro accuracy of each configuration on the same 250 question slots, normal condition (blue circles) and under a hard 4,000-token total budget per question (orange diamonds). Text at right: normal → budget accuracy and mean total tokens per question.*

| Configuration | Accuracy | Change vs. single (95% CI) | Gained / lost | McNemar p (Holm) | Mean total tokens | Max total tokens | Calls skipped | No final answer |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Single agent** | **75.6%** | — | — | — | 863 | 2,581 | 0 of 250 | 0 |
| Sequential review, 2 | 73.6% | −2.0 (−5.6, +1.2) | 4 / 9 | 0.53 | 2,170 | 4,039 | 2 of 500 | 8 |
| Parallel voting, 3 | 73.2% | −2.4 (−8.4, +2.8) | 12 / 18 | 0.53 | 2,518 | 4,171 | 1 of 750 | 22 |
| Sequential review, 3 | 72.4% | −3.2 (−8.4, +2.0) | 8 / 16 | 0.45 | 2,783 | 3,971 | 69 of 750 | 31 |
| Debate, 3 | 58.4% | **−17.2 (−23.2, −11.6)** | 7 / 50 | **< 0.0001** | 3,696 | 4,050 | 475 of 1,500 | 73 |
| Parallel voting, 5 | 46.8% | **−28.8 (−36.4, −21.6)** | 4 / 76 | **< 0.0001** | 3,427 | 4,285 | 10 of 1,250 | 114 |

**Findings under a hard total budget:**

- **No multi-agent system beat the single agent.** Voting-3 and both review configurations were 2–3 points below it (not significant). Debate and five-agent voting were far below it. The losses were in the same direction in all five seeds for debate and five voters (sign-flip p = 0.0625, the minimum possible with five seeds).
- **The cause is the same as with the output cap: answers that do not fit.** An even share of 4,000 tokens leaves each of five voters about 800 tokens, including roughly 300 tokens of question. MMLU-Pro chemistry and physics solutions are often longer than the remaining 500, so 653 of the 1,250 individual voter answers (52%) were cut off before a final answer, and 114 questions got no answer at all. Debate's first-round answers got one sixth of the budget each, and the revision calls, which must read all three solutions, often did not fit: 475 of debate's 1,500 planned calls were skipped.
- **One agent cannot use the spare budget.** The single agent used 863 tokens on average and never came near 4,000, so its result is the same as with no limit (74.8% vs. 75.6% on the same questions; the 0.8-point difference is run-to-run noise at temperature 0). A hard cap therefore helps a single agent relative to systems that must divide it.
- **Compliance.** 1,484 of 1,500 question runs (98.9%) stayed within 4,000 tokens. 16 runs exceeded it by up to 7.1% (maximum 4,285), because the input estimate was still too low for some questions. Excluding those 16 question slots changes no accuracy by more than 0.9 points and no conclusion.

#### 2.8.2 Matched comparison: each system vs. self-consistency at the same total tokens

**Method.** The baseline is self-consistency (Wang et al., 2023): k independent answers from the single-agent prompt, then a majority vote. It is the standard compute-matched baseline for multi-agent debate (Wang et al., 2024), because any extra budget can always be spent on more independent samples. The widest voting run stores every voter's answer, so the vote of its first k answers gives self-consistency for every k on exactly the same questions. By symmetry, k voters use k/K of that question's measured K-voter tokens. For GSM8K and MMLU-Pro, K = 5. For BBH, I ran **12 voters** on the same questions (250 more graded results, plus a 250-question rerun of the single agent), so that debate (6,491 tokens) can be compared with voting that uses almost the same tokens (6,268). A system that used T tokens on average is compared with the mix of the two neighbouring k values that uses the same T on average. Debate used more tokens than the widest voting run on every benchmark (five voters on GSM8K and MMLU-Pro; on BBH, 6,491 vs. 6,268 tokens for twelve voters), so it is compared with that run, which slightly favours debate. `backend/compute_matched.py` does this and reports a paired bootstrap interval over questions. These are averages per question, not hard per-question limits; Section 2.8.1 covers the hard limit.

![Accuracy vs. total tokens, with the self-consistency curve](figures/final_compute_matched.png)

*Figure 3. Accuracy against mean total tokens per question (input + output, log scale), normal condition, 250 paired question slots per point. Grey line: self-consistency with k voters (k = 1–5 on GSM8K and MMLU-Pro, 1–12 on BBH), built from the recorded answers of the widest voting run. A point above the line beats voting at the same compute; a point below it loses. Hollow squares: the separately run three- and five-voter configurations, which use the same method as the line.*

| Benchmark | Configuration | Accuracy | Mean total tokens | Voting at the same tokens | Difference (95% CI) |
|---|---|---:|---:|---:|---:|
| MMLU-Pro | Single agent (temperature 0) | 74.8% | 866 | 78.4% (k = 1) | −3.6 (−7.6, 0.0) |
| | Sequential review, 2 | 74.4% | 2,223 | 78.0% (k = 2–3) | **−3.6 (−7.1, −0.2)** |
| | Sequential review, 3 | 78.0% | 3,499 | 79.6% (k = 4–5) | −1.6 (−4.8, +1.5) |
| | Debate, 3 | 80.0% | 10,268 | 80.4% (k = 5, 2.4× fewer tokens) | −0.4 (−3.6, +2.4) |
| BBH | Single agent (temperature 0) | 88.0% | 523 | 88.8% (k = 1–2) | −0.8 (−4.0, +2.4) |
| | Sequential review, 2 | 89.2% | 1,411 | 90.4% (k = 2–3) | −1.2 (−4.2, +1.8) |
| | Sequential review, 3 | 89.6% | 2,310 | 91.1% (k = 4–5) | −1.5 (−4.8, +2.1) |
| | Debate, 3 | 92.4% | 6,491 | 90.8% (k = 12, 6,268 tokens) | +1.6 (−0.8, +4.0) |
| GSM8K | Single agent (temperature 0) | 98.4% | 328 | 97.6% (k = 1–2) | +0.8 (0.0, +2.0) |
| | Sequential review, 2 | 98.4% | 936 | 98.3% (k = 2–3) | +0.1 (0.0, +0.3) |
| | Sequential review, 3 | 98.0% | 1,603 | 98.4% (k = 4–5) | −0.4 (−1.6, +0.8) |
| | Debate, 3 | 98.8% | 4,444 | 98.4% (k = 5, 2.7× fewer tokens) | +0.4 (0.0, +1.2) |

**Findings at equal average total compute:**

- **Collaboration did not beat independent voting.** No review or debate configuration was clearly better than self-consistency at the same total tokens, on any benchmark. On MMLU-Pro, debate tied five voters while using 2.4× their tokens, and two-agent review was significantly worse than voting at equal tokens. On BBH, the best case for debate, it scored 1.6 points above twelve voters at almost the same tokens (7 questions gained, 3 lost, exact McNemar p = 0.34), which is not significant.
- **Diminishing returns, measured on the same samples.** On MMLU-Pro, going from 3 to 5 voters added +2.8 points (7 questions gained, 0 lost, p = 0.016). On BBH, the curve flattened after about three voters: k = 3 scored 90.8% and k = 12 also 90.8% (4 gained, 4 lost, p = 1.0), for four times the tokens. On GSM8K, nothing changed after three voters. This replaces an earlier between-run comparison, which suggested that five voters were worse than three. That comparison mixed two independent samples and did not hold up on paired data.
- **Run-to-run noise is a few points.** The same method measured twice gave different results: three voters scored 82.0% in their own run and 77.6% on the MMLU-Pro curve; the temperature-0 single agent scored 88.0% and 89.2% in two BBH runs, and 74.8% and 75.6% in two MMLU-Pro runs. Differences of up to about 4 points between separately sampled runs should be treated as unresolved, even when a single bootstrap interval excludes zero. The headline "+7.2 points for three voters" in Section 2.7 is probably on the lucky side. Pooling both measurements of three voters gives about 79.8% on MMLU-Pro, +5.0 over the single agent.
- **Part of the gain over the single agent is sampling, not collaboration.** The single agent runs at temperature 0. One temperature-0.7 sample scored 78.4% on MMLU-Pro vs. 74.8% (18 vs. 9 discordant questions, p = 0.12, not significant). On BBH and GSM8K the difference was small and went both ways. The comparisons against the single agent in Sections 2.5–2.7 should be read with this in mind.

### 2.9 Task difficulty and failure analysis

**Difficulty across benchmarks.** The clearest difficulty result compares benchmarks, because the benchmark itself was not chosen based on how the systems performed on it. The best multi-agent gain grew as the single agent's accuracy fell: about 0 points on GSM8K (98.4%), +4.4 on BBH (88.0%), and about +5 on MMLU-Pro (74.8%; +7.2 in the three-voter run, which Section 2.8.2 shows is probably on the lucky side) (Figure 2).

**Difficulty within benchmarks.** The same pattern appears inside each benchmark:

| Where the gains came from | Single agent | Voting, 3 | Debate, 3 |
|---|---:|---:|---:|
| MMLU-Pro chemistry (n = 26) | 54% | 77% | 77% |
| MMLU-Pro law (n = 29) | 45% | 59% | 52% |
| BBH logical deduction, 7 objects (n = 7) | 43% | 86% | 86% |
| BBH Dyck languages (n = 13) | 54% | 77% | 92% |
| BBH/MMLU-Pro groups where the single agent scored 100% (16 groups, n = 142) | 100% | 99.3% | 100% |

Grouping the 41 MMLU-Pro categories and BBH tasks by the single agent's own accuracy gives the same picture. Where it scored below 80% (14 groups, 189 questions), voting-3 raised accuracy from 63.0% to 75.1% and debate to 74.1%. Where it scored 80–99%, the gain was about 2 points. Where it scored 100%, nothing changed (voting-3 99.3%, debate 100%). This within-benchmark grouping is descriptive only. Groups selected for a low baseline tend to score better on any rerun (regression to the mean), so this grouping overstates the effect. The benchmark-level comparison above does not have that bias. On GSM8K, harder questions (5+ calculation steps) did not benefit more, because the single agent already solved 95% of them. Under the output cap, the hardest GSM8K questions suffered most (voting-5 fell to 62.8% on 5+ step questions), because their solutions are longest and were cut off first.

**What the single agent missed on GSM8K.** The single agent missed 4 of 250 question slots:

- **Q403 (no architecture recovered it).** Every architecture answered 135 (all 17 recorded agent answers). The question says Mel "reduces the time he uses the air conditioner by 5 hours a day," which literally means 5 saved hours × 900 W × 30 days = 135 kWh. The reference answer, 81, computes the saving as if he used the air conditioner for 5 hours. This is a disputed or ambiguous label, not a reasoning failure.
- **Q1035 (voting and debate fixed it).** Placing a bottle every 3 feet on a 24-foot driveway gives 8 bottles and 7 walks of 5 seconds, so 35 seconds. The single agent answered 40. All three voters reached 35, and debate reached 35 by a 2-to-1 majority.
- **Q675 (debate overruled a correct agent).** One debate agent reached the correct answer, 33, after revision, but the other two agreed on 25 and the majority vote discarded the correct minority. This is the "majority suppresses a correct minority" failure the proposal asked about.
- **Q1161 (a third reviewer fixed it).** The solver and first reviewer answered 140, and the third agent corrected it to 170. The same configuration broke two other questions, so its net effect was −1.

**Sequential review flips** (correct first answer changed to wrong / wrong first answer fixed):

| Benchmark | Review, 2: fixed / broke | Review, 3: fixed / broke |
|---|---:|---:|
| GSM8K (normal) | 0 / 0 | 1 / 2 |
| GSM8K (output cap) | 1 / 0 | 3 / 8 |
| MMLU-Pro | 4 / 5 | 12 / 4 |
| BBH | 6 / 3 | 9 / 5 |

A single reviewer broke about as many answers as it fixed on every benchmark. A second reviewer helped on the harder benchmarks, but still less than independent voting at the same number of calls. Reviewers that see the solver's reasoning tend to agree with it, so their errors are correlated with the solver's. Independent voters do not share that bias.

**Consistency across seeds.** Within each benchmark, all architectures followed the same seed-to-seed pattern. For example, on MMLU-Pro seed 53 was the hardest sample (single 70%, voting-3 78%) and seed 41 the easiest (82%, 86%); on BBH, seed 23 was the hardest for the single agent (78%) and seed 11 the easiest (96%). Most variation between seeds came from which questions were sampled, not from the architecture. This is why the analyzer treats seeds as the independent unit.

### 2.10 Conclusions for the research question

1. **When do multi-agent architectures outperform a single agent?** Only when the single agent is clearly below the ceiling, and only when they are allowed to spend more compute. With no limit, they gave no measurable gain on GSM8K (98.4%), a modest gain on BBH (+4.4 points for debate, 88.0%), and about +5 points on MMLU-Pro (74.8%). The gains were concentrated in the subjects and tasks where the single agent was weakest, such as chemistry, law, long logical deductions, and bracket matching.
2. **Under comparable computational budgets?** They did not outperform it. With a hard limit of 4,000 total tokens per question on MMLU-Pro, the benchmark with the most headroom, the single agent (75.6%) was best: three voters and the review systems were 2–3 points lower, and debate and five voters lost 17 and 29 points (Section 2.8.1). Matched on average total tokens, debate and review never beat independent voting (Section 2.8.2). The earlier gains therefore came from extra compute, not from the agents collaborating.
3. **When do extra agents give diminishing or negative returns?** Diminishing returns start early: on the same samples, voters beyond three added +2.8 points on MMLU-Pro (3 → 5) and nothing on BBH (3 → 12) or GSM8K. A single reviewer broke about as many answers as it fixed. Returns turn **negative** when agents must share a fixed budget: every extra agent shrinks each agent's share, until answers are cut off (GSM8K output cap, Section 2.6; MMLU-Pro hard budget, Section 2.8.1). Debate is hit hardest because its agents must also read each other's solutions.
4. **Is the extra cost justified?** On a task where the single model scores around 75% and compute is not fixed, three to five independent voters bought about +5 points for 3–5× the cost and almost no added latency. Debate bought a similar gain for 8× the cost. On tasks a single model already solves at 95% or more, or when the per-question budget is fixed, no architecture justified its cost.

**Practical guidance from these results:** first measure the single agent. If it is already above about 95% accuracy, or the per-question budget is fixed, use it alone. If it is clearly below the ceiling and extra compute is available, spend it on three (at most five) independent voters rather than on debate or review.

---

## 3. Planned vs. Delivered

| Proposal item | Status | Notes |
|---|---|---|
| Controlled architectures on the same LLM | **Done** | Shared prompts, answer format, and grading; one model for all agents. |
| Google ADK as the framework | **Changed** | ADK failed at runtime and needed heavy scaffolding unrelated to the research. Replaced with direct LiteLLM calls, which give exact per-call token and cost accounting. |
| Single agent, voting, sequential review, debate | **Done** | All four implemented and evaluated on all three benchmarks. |
| Coordinator–worker | Not done | Marked "if time permits" in the proposal. |
| Agent counts 1 / 2 / 3 / 5 | **Done for voting, partly for the others** | Voting was measured at every count from 1 to 5 on all benchmarks, and up to 12 on BBH. Review was tested at 2 and 3 agents, and debate at 3 agents with one round. |
| GSM8K, MMLU-Pro, BBH | **Done** | 1,500 graded results per benchmark in the normal condition, plus 1,500 under the GSM8K output cap, 1,500 under the MMLU-Pro hard budget, and 500 in the BBH 12-voter run. |
| Normal and equal-compute conditions | **Done** | Normal condition on all three benchmarks. Equal total compute (input + output tokens): a live hard per-question budget on MMLU-Pro, and a matched comparison against self-consistency on all three benchmarks. An output-only cap was also run on GSM8K as a stress test. |
| Accuracy, tokens, latency, cost, consistency, gain per agent | **Done** | Reported with paired tests, bootstrap intervals, and Holm correction. |
| Task-difficulty analysis | **Done** | Across benchmarks; within benchmarks by GSM8K solution steps, MMLU-Pro category, and BBH task. |
| Failure-case analysis | **Done** | Gained/lost counts, review flips, and a case-by-case review of the GSM8K misses. |
| Public deployment and dashboard | **Done (added)** | Not in the proposal; built in Weeks 1–9. The dashboard's benchmark mode supports GSM8K only. |
| Reproducibility and statistics tooling | **Done (added)** | Provenance on every result row, dataset fingerprints, 27 offline unit tests. |

### Limitations

- **One model.** All results are for Claude Haiku 4.5. The benchmark comparison suggests gains depend on how far the model is from the ceiling, but this was not tested by varying the model.
- **Sample size.** 250 question slots per configuration per benchmark can detect differences of about 4–5 points or more. Smaller real effects (for example, voting-3 on BBH, +3.2 points) are not significant. Five seeds cannot produce a run-level sign-flip p-value below 0.0625, so significance claims rest on the item-level McNemar tests, with the seed-level pattern reported alongside.
- **Equal compute was tested at one hard budget level, on one benchmark, with an even split.** The hard budget ran only at 4,000 tokens and only on MMLU-Pro. Its even split, with rollover, is the simplest fair rule. Smarter allocation (for example, giving the first-round solvers more and the revisions less) could reduce truncation and might change the ranking. 16 of 1,500 question runs exceeded the budget by up to 7.1%, because input tokens can only be estimated before a call; excluding them changes no conclusion.
- **The matched comparison is on averages and reuses recorded samples.** Section 2.8.2 matches mean total tokens per question, not every question. The voting curve is built from the widest voting run, with each voter's tokens estimated as an equal share of that run's total. Debate used more tokens than the widest voting run on every benchmark (by 3% on BBH, 2.4–2.7× on GSM8K and MMLU-Pro), so its baseline had less compute, which favours debate.
- **Run-to-run noise.** Repeating the same method gave results up to 4.4 points apart on MMLU-Pro and 1–2 points on BBH. Single runs of 250 question slots should not be over-read, and the report pools or flags repeated measurements where they exist.
- **Prompt sensitivity.** The smoke test showed that a small change in answer-format wording moved BBH accuracy by 35 points (through missing `Final answer:` lines). The final prompts were checked for format compliance (2 empty single-agent answers in 250 on BBH, 0 on MMLU-Pro), but all architectures depend on the same prompt and grader.
- **Zero-shot BBH.** BBH is usually evaluated with 3-shot chain-of-thought prompts. Zero-shot scores are not directly comparable with published numbers.
- **Only one debate round and one debate size** were tested.
- **Cost figures are estimates** based on the configured list prices ($1 input / $5 output per million tokens), not billed amounts.

---

## 4. Reproducing the Results

From `backend/` with `LLM_API_KEY` set. Datasets download on first use into `backend/data/`.

```bash
for s in 11 23 37 41 53; do
  python run_experiments.py --dataset gsm8k --n 50 --seed $s                      # GSM8K, normal
  python run_experiments.py --dataset gsm8k --n 50 --seed $s --token-budget 1200  # GSM8K, output-only cap
  python run_experiments.py --dataset mmlu_pro --n 50 --seed $s --max-tokens 2048 # MMLU-Pro, normal
  python run_experiments.py --dataset bbh --n 50 --seed $s                        # BBH, normal
done
# One analysis per benchmark and condition, e.g.:
python analyze_results.py results/mmlu_pro_<run ids>.jsonl --output-prefix results/analysis/final_mmlu_pro --bootstrap-iterations 2000 --seed 23
python breakdown.py results/<run files>.jsonl > results/analysis/final_breakdown.json
python compute_matched.py results/mmlu_pro_<run ids>.jsonl                       # matched equal compute (2.8.2)
# For BBH, pass the normal-condition files plus only the parallel_voting:12 rows of the 12-voter runs;
# their single-agent rerun rows would otherwise replace the original single-agent rows.
# Equal-compute runs (Section 2.8):
for s in 11 23 37 41 53; do
  python run_experiments.py --dataset mmlu_pro --n 50 --seed $s --max-tokens 2048 --total-budget 4000  # hard budget
  python run_experiments.py --dataset bbh --n 50 --seed $s --configs parallel_voting:12               # 12 voters
done
python -m unittest discover -s tests                                             # offline, no model calls
```

The twenty main runs took about 3 hours of wall time in parallel and cost ≈ $41. The ten equal-compute runs took about 1.5 hours in parallel and cost ≈ $17.50. The run IDs for this report are saved locally under `backend/results/` (which is gitignored):

| Seed | GSM8K normal | GSM8K output cap | MMLU-Pro | BBH |
|---:|---|---|---|---|
| 11 | `gsm8k_20261128T191235Z_9780ed81` | `gsm8k_20261128T191338Z_b1b25e7c` | `mmlu_pro_20261128T204122Z_85e67659` | `bbh_20261128T204121Z_eb2a2864` |
| 23 | `gsm8k_20261128T191235Z_e92915ff` | `gsm8k_20261128T191338Z_0d81fb78` | `mmlu_pro_20261128T204122Z_ad5add78` | `bbh_20261128T204121Z_6b923572` |
| 37 | `gsm8k_20261128T191235Z_53d11555` | `gsm8k_20261128T191338Z_e303e624` | `mmlu_pro_20261128T204122Z_744ea2f1` | `bbh_20261128T204121Z_2b2580ca` |
| 41 | `gsm8k_20261128T191235Z_de6a9dc5` | `gsm8k_20261128T191338Z_d5efb973` | `mmlu_pro_20261128T204122Z_6ef11c43` | `bbh_20261128T204121Z_d9b9f8f8` |
| 53 | `gsm8k_20261128T191235Z_20c18584` | `gsm8k_20261128T191338Z_035a97ac` | `mmlu_pro_20261128T204122Z_151dbdcd` | `bbh_20261128T204121Z_1484efd5` |

| Seed | MMLU-Pro, hard 4,000-token budget | BBH, 12 voters |
|---:|---|---|
| 11 | `mmlu_pro_20261129T182133Z_89d6b8ef` | `bbh_20261129T182133Z_3a24b5a0` |
| 23 | `mmlu_pro_20261129T182133Z_5aa8e50d` | `bbh_20261129T182133Z_8aa4b33b` |
| 37 | `mmlu_pro_20261129T182133Z_15a3bdcb` | `bbh_20261129T182133Z_62cf8a61` |
| 41 | `mmlu_pro_20261129T182133Z_fea89c17` | `bbh_20261129T182133Z_bf85dbab` |
| 53 | `mmlu_pro_20261129T182133Z_e6548331` | `bbh_20261129T182133Z_7597bb4b` |

Dataset fingerprints (SHA-256 prefixes): GSM8K `3730d312`, MMLU-Pro `09050017`, BBH `9a6d966c`.

---

## 5. Future Plans to Improve the Project

1. **Map accuracy against the budget.** Repeat the hard-budget run at several levels (for example 1,500, 4,000, 8,000, and 16,000 tokens) and on BBH, to find the budget at which voting starts to pay off and whether debate ever catches up when the budget is large.
2. **Vary the model's strength.** Repeat the study with a weaker or smaller model and with a stronger one. This would test the "gain grows with headroom" pattern directly, rather than only across benchmarks. Because `LLM_MODEL` and the price variables are configurable, this needs no code changes.
3. **Make budgeted collaboration smarter.** The hard-budget losses came from answers that did not fit. Try budget-aware prompts (a short final answer first, then reasoning), uneven allocation (for example, a long solver budget and short reviewer budgets), and debates that share short summaries instead of full solutions, to see whether any collaborative design can beat independent voting at equal total compute.
4. **Add harder math sets.** GSM8K-Hard and competition math (MATH) would give a math benchmark below the ceiling. MATH needs a grader for symbolic answers (fractions, expressions), which the current grader does not support.
5. **Complete the design grid.** Test every architecture at 2, 3, and 5 agents, run debate with 2–3 rounds, add the coordinator–worker architecture, and try heterogeneous teams (different models or personas), which may reduce correlated errors.
6. **Increase statistical power.** Use at least 10 seeds and more questions per seed so the run-level test can reach conventional significance and smaller effects (such as voting-3 on BBH) can be confirmed or ruled out.
7. **Clean the benchmarks.** Flag questions where every architecture agrees against the reference answer (such as GSM8K Q403) and check them against published corrections.
8. **Improve the platform.** Support MMLU-Pro and BBH in the dashboard's benchmark mode, run large experiments as background jobs with progress tracking, show the analyzer's tables and figures in the UI, and restrict CORS to the Vercel domain.

---

## 6. References

1. Cobbe, K., et al. (2021). "Training Verifiers to Solve Math Word Problems." *arXiv:2110.14168*. (GSM8K)
2. Wang, Y., et al. (2024). "MMLU-Pro: A More Robust and Challenging Multi-Task Language Understanding Benchmark." *arXiv:2406.01574*.
3. Suzgun, M., et al. (2022). "Challenging BIG-Bench Tasks and Whether Chain-of-Thought Can Solve Them." *arXiv:2210.09261*. (BIG-Bench Hard)
4. Du, Y., Li, S., Torralba, A., Tenenbaum, J. B., & Mordatch, I. (2023). "Improving Factuality and Reasoning in Language Models through Multiagent Debate." *arXiv:2305.14325*.
5. Wang, X., et al. (2023). "Self-Consistency Improves Chain of Thought Reasoning in Language Models." *ICLR 2023*. (Majority voting over sampled solutions)
6. Wang, Q., et al. (2024). "Rethinking the Bounds of LLM Reasoning: Are Multi-Agent Discussions the Key?" *ACL 2024*, arXiv:2402.18272. (Compares multi-agent discussion with strong single-agent baselines)
7. Wilson, E. B. (1927). "Probable Inference, the Law of Succession, and Statistical Inference." *Journal of the American Statistical Association*, 22(158), 209–212.
8. Efron, B. (1979). "Bootstrap Methods: Another Look at the Jackknife." *The Annals of Statistics*, 7(1), 1–26.
9. McNemar, Q. (1947). "Note on the Sampling Error of the Difference between Correlated Proportions or Percentages." *Psychometrika*, 12, 153–157.
10. Holm, S. (1979). "A Simple Sequentially Rejective Multiple Test Procedure." *Scandinavian Journal of Statistics*, 6(2), 65–70.
11. Ernst, M. D. (2004). "Permutation Methods: A Basis for Exact Inference." *Statistical Science*, 19(4), 676–685.

Earlier reports: [Midterm](midterm_report.md), [Progress Report 4](progress_report_4.md), [Progress Report 5](progress_report_5.md).
