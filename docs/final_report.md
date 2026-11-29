# Single-Agent vs. Multi-Agent LLM Systems: Evaluating Agentic Architectures for Reasoning Performance and Computational Efficiency

**Ahamad Mamun Nishar Miya**<br>
Fisk University<br>

**Advisor:** Dr. Ning Zhang<br>
**Course:** Senior Seminar II<br>
**Department:** Fisk University Department of Computer Science<br>

# Final Report

**Report date:** November 28, 2026<br>
**Repository:** [miyannishar/agent-architecture-research](https://github.com/miyannishar/agent-architecture-research)

## Abstract

This project asked whether multi-agent Large Language Model (LLM) systems reason better than a single agent once their extra computation is counted. Over the semester I built a controlled research platform with four architectures (single agent, parallel voting, sequential review, and debate). All four share one model, one prompt format, and one grading function. The platform has a FastAPI backend, a Next.js dashboard, a batch experiment runner, and a statistical analyzer.

I evaluated it on the three benchmarks named in the proposal (GSM8K, MMLU-Pro, and BIG-Bench Hard) with Claude Haiku 4.5. Each benchmark used 6 configurations × 50 questions × 5 random seeds. GSM8K was also run under an equal output-token budget. In total: 6,000 graded results, 20,000 model calls, no API errors, and an estimated model cost of $41.

The main findings:

1. **Multi-agent systems helped only when the single agent had room to improve.** On GSM8K the single agent scored 98.4%, and no architecture improved on it (best: +0.4 percentage points, not significant). On BBH (single agent 88.0%), debate added +4.4 points (Holm-adjusted p = 0.037). On MMLU-Pro (single agent 74.8%), three-agent voting added **+7.2 points** (82.0%, Holm p = 0.001), and five-agent voting and debate also improved significantly.
2. **Returns diminished quickly, and some extra agents made things worse.** Three voters beat five voters on both MMLU-Pro and BBH, even though five voters cost 67% more. Two-agent sequential review never helped. Debate matched or slightly exceeded voting, but it cost 2.5–2.8× more than three-agent voting.
3. **Under an equal output budget, every additional call hurt** (GSM8K). With 1,200 output tokens shared per question, accuracy fell to 93.2% for three-stage review, 83.2% for five voters, and 4.8% for debate, mostly because answers were cut off.

The most cost-effective multi-agent design was **three-agent parallel voting**. It cost about 3× a single agent, added almost no wall-clock latency, and gave the largest significant gain where a gain was possible. The answer to the research question is therefore conditional: extra agents are worth paying for on tasks where a single model is clearly below the ceiling, the benefit plateaus at about three agents, and splitting a fixed budget across agents is harmful.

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
| 13–14 | Final study and report | Pilot failure diagnosed (truncation). GSM8K study run under both conditions. MMLU-Pro and BBH loaders added, smoke-tested, and run. Group and failure breakdown added. Findings, figures, and this report written. |

### 2.2 The research platform

The finished system has six parts, all sharing the same agent code:

- **`backend/agents/llm.py`** makes the single model call through LiteLLM and records input tokens, output tokens, and cost for every call. Transient errors are retried. Other errors are raised and never turned into answers.
- **`backend/agents/architectures.py`** contains the four architectures. They share the system prompts, the `Final answer: <x>` format, answer extraction, and answer normalization (numbers, option letters, and text). Grading therefore depends only on the architecture, not on implementation details.
  - *Single agent:* one call at temperature 0.
  - *Parallel voting (N):* N independent calls at temperature 0.7, then a majority vote.
  - *Sequential review (N):* one solver, then N−1 reviewers, each checking and correcting the previous solution at temperature 0.
  - *Debate (N, 1 round):* N agents answer, then each revises after reading the others' solutions. The final answer is the majority of the revised answers (2N calls in total).
- **`backend/benchmarks.py`** loads GSM8K, MMLU-Pro, and BBH. Each is downloaded once, cached, and fingerprinted with SHA-256. Each question is returned as `{id, prompt, answer, group}`, where `group` is the label used for breakdowns: the GSM8K difficulty bucket, the MMLU-Pro subject category, or the BBH task.
- **`backend/run_experiments.py`** is the batch runner. Every configuration in a run receives the same seeded questions, so comparisons are paired. Each result row records the run ID, seed, model, dataset fingerprint, compute mode, token cap, group, tokens, cost, latency, and the per-agent trace. Failed calls are stored as errors and excluded from accuracy, so they are never graded as wrong answers.
- **`backend/analyze_results.py`** combines runs. It reports per-run accuracy, a hierarchical bootstrap interval (resampling seeds, then questions), a run-level sign-flip test, an exact McNemar test on paired items, and Holm-adjusted p-values. It refuses to mix runs with different datasets, models, or compute modes. **`backend/breakdown.py`** reports accuracy by group and counts sequential-review "flips" (a correct first answer changed to a wrong final answer, and the reverse).
- **Dashboard and API** (`frontend/`, `backend/main.py`) let a user run a single architecture on any prompt, or run a small paired GSM8K benchmark from the browser, showing calls, tokens, latency, and cost. Demo videos from earlier stages are in `docs/videos/`.

The screenshots below were taken from the final version of the dashboard, running locally against the real model (Claude Haiku 4.5) on 29 Nov 2026.

**Figure A. Benchmark lab, experiment setup.** The user picks the number of questions, the seed, the architectures and their agent counts, and the compute condition (a fixed cap per call, or a shared output-token budget). The panel shows the number of model calls before anything runs, and a run cannot start until the user confirms that it uses the paid API.

![Benchmark lab setup](screenshots/final-dashboard-setup.png)

**Figure B. Benchmark lab, results of a paired run** (5 GSM8K questions, seed 11, 65 model calls). The scorecard shows accuracy with Wilson 95% intervals, calls, tokens, latency, cost, and the paired change against the single agent. Below it are the per-question failure analysis and the reproducibility record (run ID, dataset SHA-256, and compute condition). All four systems scored 5/5 here, which matches the main GSM8K result in Section 2.5: on easy problems the extra agents only add cost, from $0.001 for the single agent to $0.0095 for debate.

![Benchmark lab results](screenshots/final-dashboard-results.png)

**Figure C. Quick test, one debate run.** A custom task run through three-agent debate, showing the final answer, 6 calls, tokens, latency, cost, and the final agent's reasoning.

![Quick test with multi-agent debate](screenshots/final-quick-test-debate.png)

Earlier versions of the dashboard are shown in the progress reports (`docs/screenshots/benchmark-dashboard.png`, `docs/screenshots/progress-report-5-research-demo.png`).

The offline test suite now has 21 tests, covering statistics, run validation, provenance, dataset prompt and answer construction, and the breakdown. None of them call the model.

### 2.3 Problems found and fixed before the main runs

- **GSM8K pilot truncation.** In the Weeks 10–12 pilot, question 690 produced no answer for any architecture. The saved rows show each call used **exactly 256 output tokens**, the per-call limit for that run. The model was cut off before its `Final answer:` line. The final GSM8K study used 1,024 tokens per call, and no single-agent answer was empty.
- **Answer-format hint on the new benchmarks.** The first 20-question smoke test of BBH scored only 65%. Every miss was an empty answer, even on short responses. Re-asking those questions showed the cause: my per-question hint ("Answer with the option letter, e.g. (A).") led the model to end with "(B)" or "The answer is **(C)**" and drop the `Final answer:` line that grading requires. I reworded every hint to restate the required last line ("Finish with a last line of the form 'Final answer: <answer>', where <answer> is the option letter…"). The same smoke test then scored 20/20. The faulty smoke runs were discarded, not used in any result.
- **MMLU-Pro truncation.** At 1,024 tokens per call, 5 of 20 MMLU-Pro answers were cut off (long chemistry and physics calculations). At 2,048 tokens none were, and the main MMLU-Pro runs used 2,048.
- **Broken BBH items.** Three BBH questions (two in `ruin_names`, one in `movie_recommendation`) have options that were split on commas in the source data, so the labeled answer is not one of the options. They are excluded, leaving 6,508 of 6,511 questions. A few other BBH multiple-choice items store the option text instead of the letter. These are mapped to their letter.

### 2.4 Final experiment design

| Setting | Value |
|---|---|
| Model | `anthropic/claude-haiku-4-5-20251001` (same model for every agent) |
| Benchmarks | GSM8K test (1,319 questions); MMLU-Pro test (12,032 questions, up to 10 options, 14 subjects); BIG-Bench Hard (27 tasks pooled, 6,508 gradable questions, zero-shot) |
| Sample | 50 questions per seed; seeds 11, 23, 37, 41, 53 (250 question slots per configuration per benchmark) |
| Configurations | `single_agent:1`, `parallel_voting:3`, `parallel_voting:5`, `sequential_review:2`, `sequential_review:3`, `debate:3` (1 round) |
| Normal condition | Each system uses what it needs, up to 1,024 output tokens per call (GSM8K, BBH) or 2,048 (MMLU-Pro) |
| Equal output budget (GSM8K only) | 1,200 output tokens per question, split evenly across a system's calls: single 1,200; review-2 600; voting-3 and review-3 400; voting-5 240; debate-3 200 per call |
| Scale | 6,000 graded results, 20,000 model calls, **0 API errors**. Estimated cost at the configured Haiku 4.5 prices: GSM8K $13.64, MMLU-Pro $16.73, BBH $10.66 (total ≈ $41) |
| Run date | November 28, 2026 |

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

No multi-agent configuration differed significantly from the single agent. The paired differences ranged from −0.4 to +0.4 points, every exact McNemar p-value was 1.0, and every paired 95% bootstrap interval included zero. The single agent missed only 4 of 250 question slots, and at least one of those has a disputed reference answer (Section 2.8). This benchmark is at the ceiling for this model.

### 2.6 GSM8K, equal output budget

![Accuracy by architecture, with and without an equal output budget](figures/final_accuracy_by_condition.png)

*Figure 1. GSM8K accuracy of each configuration on the same 250 question slots. Blue circles: normal condition. Orange diamonds: 1,200-token output budget shared across a system's calls. Text at right: normal → budget accuracy, and mean tokens per question in the normal condition.*

| Configuration | Tokens per call | Accuracy | Change vs. single | Gained / lost | Empty answers | McNemar p (Holm) |
|---|---:|---:|---:|---:|---:|---:|
| Single agent | 1,200 | 98.4% | — | — | 0 | — |
| Sequential review, 2 | 600 | 98.4% | 0.0 pp | 0 / 0 | 1 | 1.0 |
| Parallel voting, 3 | 400 | 97.2% | −1.2 pp | 1 / 4 | 4 | 0.75 |
| Sequential review, 3 | 400 | 93.2% | −5.2 pp | 0 / 13 | 13 | **0.0007** |
| Parallel voting, 5 | 240 | 83.2% | −15.2 pp | 0 / 38 | 39 | **< 0.0001** |
| Debate, 3 | 200 | 4.8% | −93.6 pp | 0 / 234 | 237 | **< 0.0001** |

Under a shared budget, **accuracy fell as the number of calls grew**. Once the per-call allowance dropped near or below the length of a normal solution (about 210 tokens for one solve, and more for a debate critique), agents were cut off before writing a final answer. "Empty answers" counts these cut-off results, and they explain nearly all of the losses. The losses were in the same direction in all 5 seeds. The run-level sign-flip test gave p = 0.0625, the smallest value it can produce with 5 seeds (2/2⁵). The item-level McNemar tests are highly significant after Holm correction.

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

### 2.8 Task difficulty and failure analysis

**Difficulty across benchmarks.** The clearest difficulty result compares benchmarks, because the benchmark itself was not chosen based on how the systems performed on it. The best multi-agent gain grew as the single agent's accuracy fell: about 0 points on GSM8K (98.4%), +4.4 on BBH (88.0%), and +7.2 on MMLU-Pro (74.8%) (Figure 2).

**Difficulty within benchmarks.** The same pattern appears inside each benchmark:

| Where the gains came from | Single agent | Voting, 3 | Debate, 3 |
|---|---:|---:|---:|
| MMLU-Pro chemistry (n = 26) | 54% | 77% | 77% |
| MMLU-Pro law (n = 29) | 45% | 59% | 52% |
| BBH logical deduction, 7 objects (n = 7) | 43% | 86% | 86% |
| BBH Dyck languages (n = 13) | 54% | 77% | 92% |
| BBH/MMLU-Pro groups where the single agent scored 100% (16 groups, n = 142) | 100% | 99.3% | 100% |

Grouping the 41 MMLU-Pro categories and BBH tasks by the single agent's own accuracy gives the same picture. Where it scored below 80% (14 groups, 189 questions), voting-3 raised accuracy from 63.0% to 75.1% and debate to 74.1%. Where it scored 80–99%, the gain was about 2 points. Where it scored 100%, nothing changed (voting-3 99.3%, debate 100%). This within-benchmark grouping is descriptive only. Groups selected for a low baseline tend to score better on any rerun (regression to the mean), so this grouping overstates the effect. The benchmark-level comparison above does not have that bias. On GSM8K, harder questions (5+ calculation steps) did not benefit more, because the single agent already solved 95% of them. Under the equal budget, the hardest GSM8K questions suffered most (voting-5 fell to 62.8% on 5+ step questions), because their solutions are longest and were cut off first.

**What the single agent missed on GSM8K.** The single agent missed 4 of 250 question slots:

- **Q403 (no architecture recovered it).** Every architecture answered 135 (all 17 recorded agent answers). The question says Mel "reduces the time he uses the air conditioner by 5 hours a day," which literally means 5 saved hours × 900 W × 30 days = 135 kWh. The reference answer, 81, computes the saving as if he used the air conditioner for 5 hours. This is a disputed or ambiguous label, not a reasoning failure.
- **Q1035 (voting and debate fixed it).** Placing a bottle every 3 feet on a 24-foot driveway gives 8 bottles and 7 walks of 5 seconds, so 35 seconds. The single agent answered 40. All three voters reached 35, and debate reached 35 by a 2-to-1 majority.
- **Q675 (debate overruled a correct agent).** One debate agent reached the correct answer, 33, after revision, but the other two agreed on 25 and the majority vote discarded the correct minority. This is the "majority suppresses a correct minority" failure the proposal asked about.
- **Q1161 (a third reviewer fixed it).** The solver and first reviewer answered 140, and the third agent corrected it to 170. The same configuration broke two other questions, so its net effect was −1.

**Sequential review flips** (correct first answer changed to wrong / wrong first answer fixed):

| Benchmark | Review, 2: fixed / broke | Review, 3: fixed / broke |
|---|---:|---:|
| GSM8K (normal) | 0 / 0 | 1 / 2 |
| GSM8K (equal budget) | 1 / 0 | 3 / 8 |
| MMLU-Pro | 4 / 5 | 12 / 4 |
| BBH | 6 / 3 | 9 / 5 |

A single reviewer broke about as many answers as it fixed on every benchmark. A second reviewer helped on the harder benchmarks, but still less than independent voting at the same number of calls. Reviewers that see the solver's reasoning tend to agree with it, so their errors are correlated with the solver's. Independent voters do not share that bias.

**Consistency across seeds.** Within each benchmark, all architectures followed the same seed-to-seed pattern. For example, on MMLU-Pro seed 53 was the hardest sample (single 70%, voting-3 78%) and seed 41 the easiest (82%, 86%); on BBH, seed 23 was the hardest for the single agent (78%) and seed 11 the easiest (96%). Most variation between seeds came from which questions were sampled, not from the architecture. This is why the analyzer treats seeds as the independent unit.

### 2.9 Conclusions for the research question

1. **When do multi-agent architectures outperform a single agent?** When the single agent is clearly below the ceiling. With no compute limit, they gave no measurable gain on GSM8K (98.4%), a modest gain on BBH (+4.4 points for debate, 88.0%), and a clear gain on MMLU-Pro (+7.2 points for three-agent voting, 74.8%). The gains were concentrated in the subjects and tasks where the single agent was weakest, such as chemistry, law, long logical deductions, and bracket matching.
2. **When do extra agents give diminishing or negative returns?** Very early. Going from three to five voters lowered accuracy on both MMLU-Pro (82.0% → 80.4%) and BBH (91.2% → 89.2%) while costing 67% more. Debate gave voting-sized gains at 2.5–2.8× voting's cost. A single reviewer was net-neutral everywhere. Under an equal output budget (GSM8K), returns were strongly negative and grew worse with every added call, because splitting the budget leaves each agent too little room to finish.
3. **Is the extra cost justified?** For three-agent voting on a task where the single model scores around 75%, yes: about 3× the cost and no added latency bought +7.2 points (21 questions gained, 3 lost). On tasks a single model already solves at 95% or more, no architecture justified its cost.

**Practical guidance from these results:** first measure the single agent. If it is already above about 95% accuracy, use it alone. If it is clearly below the ceiling, use three-way parallel voting. Do not go beyond about three agents, and do not split a fixed token budget across agents.

---

## 3. Planned vs. Delivered

| Proposal item | Status | Notes |
|---|---|---|
| Controlled architectures on the same LLM | **Done** | Shared prompts, answer format, and grading; one model for all agents. |
| Google ADK as the framework | **Changed** | ADK failed at runtime and needed heavy scaffolding unrelated to the research. Replaced with direct LiteLLM calls, which give exact per-call token and cost accounting. |
| Single agent, voting, sequential review, debate | **Done** | All four implemented and evaluated on all three benchmarks. |
| Coordinator–worker | Not done | Marked "if time permits" in the proposal. |
| Agent counts 1 / 2 / 3 / 5 | **Partly done** | 1, 2, 3, and 5 agents were tested across the architectures (review 2 and 3, voting 3 and 5, debate 3). Not every architecture was tested at every count. |
| GSM8K, MMLU-Pro, BBH | **Done** | 2,000 graded results per benchmark (GSM8K: 3,000 including the budget condition). |
| Normal and equal-compute conditions | **Partly done** | Normal on all three benchmarks. Equal output budget on GSM8K only. Input tokens are not equalized. |
| Accuracy, tokens, latency, cost, consistency, gain per agent | **Done** | Reported with paired tests, bootstrap intervals, and Holm correction. |
| Task-difficulty analysis | **Done** | Across benchmarks; within benchmarks by GSM8K solution steps, MMLU-Pro category, and BBH task. |
| Failure-case analysis | **Done** | Gained/lost counts, review flips, and a case-by-case review of the GSM8K misses. |
| Public deployment and dashboard | **Done (added)** | Not in the proposal; built in Weeks 1–9. The dashboard's benchmark mode supports GSM8K only. |
| Reproducibility and statistics tooling | **Done (added)** | Provenance on every result row, dataset fingerprints, 21 offline unit tests. |

### Limitations

- **One model.** All results are for Claude Haiku 4.5. The benchmark comparison suggests gains depend on how far the model is from the ceiling, but this was not tested by varying the model.
- **Sample size.** 250 question slots per configuration per benchmark can detect differences of about 4–5 points or more. Smaller real effects (for example, voting-3 on BBH, +3.2 points) are not significant. Five seeds cannot produce a run-level sign-flip p-value below 0.0625, so significance claims rest on the item-level McNemar tests, with the seed-level pattern reported alongside.
- **The equal budget limits output only, and was tested only on GSM8K.** It does not equalize input tokens, which grow in debate because agents read each other's solutions. It also splits the budget evenly. Smarter allocation could reduce the truncation penalty, so this result means "naive budget splitting is very costly," not "collaboration cannot work within a budget."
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
  python run_experiments.py --dataset gsm8k --n 50 --seed $s --token-budget 1200  # GSM8K, equal output budget
  python run_experiments.py --dataset mmlu_pro --n 50 --seed $s --max-tokens 2048 # MMLU-Pro, normal
  python run_experiments.py --dataset bbh --n 50 --seed $s                        # BBH, normal
done
# One analysis per benchmark and condition, e.g.:
python analyze_results.py results/mmlu_pro_<run ids>.jsonl --output-prefix results/analysis/final_mmlu_pro --bootstrap-iterations 2000 --seed 23
python breakdown.py results/<run files>.jsonl > results/analysis/final_breakdown.json
python -m unittest discover -s tests                                             # offline, no model calls
```

Running all twenty runs in parallel took about 3 hours of wall time in total and cost ≈ $41. The run IDs for this report are saved locally under `backend/results/` (which is gitignored):

| Seed | GSM8K normal | GSM8K equal budget | MMLU-Pro | BBH |
|---:|---|---|---|---|
| 11 | `gsm8k_20261128T191235Z_9780ed81` | `gsm8k_20261128T191338Z_b1b25e7c` | `mmlu_pro_20261128T204122Z_85e67659` | `bbh_20261128T204121Z_eb2a2864` |
| 23 | `gsm8k_20261128T191235Z_e92915ff` | `gsm8k_20261128T191338Z_0d81fb78` | `mmlu_pro_20261128T204122Z_ad5add78` | `bbh_20261128T204121Z_6b923572` |
| 37 | `gsm8k_20261128T191235Z_53d11555` | `gsm8k_20261128T191338Z_e303e624` | `mmlu_pro_20261128T204122Z_744ea2f1` | `bbh_20261128T204121Z_2b2580ca` |
| 41 | `gsm8k_20261128T191235Z_de6a9dc5` | `gsm8k_20261128T191338Z_d5efb973` | `mmlu_pro_20261128T204122Z_6ef11c43` | `bbh_20261128T204121Z_d9b9f8f8` |
| 53 | `gsm8k_20261128T191235Z_20c18584` | `gsm8k_20261128T191338Z_035a97ac` | `mmlu_pro_20261128T204122Z_151dbdcd` | `bbh_20261128T204121Z_1484efd5` |

Dataset fingerprints (SHA-256 prefixes): GSM8K `3730d312`, MMLU-Pro `09050017`, BBH `9a6d966c`.

---

## 5. Future Plans to Improve the Project

1. **Run the equal-budget condition on MMLU-Pro and BBH.** This is the clearest open question. On GSM8K the budget only showed losses because there was no gain to protect. On MMLU-Pro, where voting gains 7 points without a limit, the important question is whether any of that gain survives when compute is held equal.
2. **Vary the model's strength.** Repeat the study with a weaker or smaller model and with a stronger one. This would test the "gain grows with headroom" pattern directly, rather than only across benchmarks. Because `LLM_MODEL` and the price variables are configurable, this needs no code changes.
3. **Make equal-budget comparisons fairer.** Equalize total tokens (input and output), not only output. Try budget-aware prompts (a short final answer first, then reasoning) and uneven allocation (for example, a long solver budget and short reviewer budgets).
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
6. Wilson, E. B. (1927). "Probable Inference, the Law of Succession, and Statistical Inference." *Journal of the American Statistical Association*, 22(158), 209–212.
7. Efron, B. (1979). "Bootstrap Methods: Another Look at the Jackknife." *The Annals of Statistics*, 7(1), 1–26.
8. McNemar, Q. (1947). "Note on the Sampling Error of the Difference between Correlated Proportions or Percentages." *Psychometrika*, 12, 153–157.
9. Holm, S. (1979). "A Simple Sequentially Rejective Multiple Test Procedure." *Scandinavian Journal of Statistics*, 6(2), 65–70.
10. Ernst, M. D. (2004). "Permutation Methods: A Basis for Exact Inference." *Statistical Science*, 19(4), 676–685.

Earlier reports: [Midterm](midterm_report.md), [Progress Report 4](progress_report_4.md), [Progress Report 5](progress_report_5.md).
