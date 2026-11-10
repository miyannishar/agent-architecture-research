# Single-Agent vs. Multi-Agent LLM Systems: Evaluating Agentic Architectures for Reasoning Performance and Computational Efficiency

**Ahamad Mamun Nishar Miya**<br>
Fisk University<br>

**Advisor:** Dr. Ning Zhang<br>
**Course:** Senior Seminar II<br>
**Department:** Fisk University Department of Computer Science<br>

# Progress Report 5: Weeks 10, 11, and 12

**Reporting period:** Weeks 10–12<br>
**Report date:** November 10, 2026<br>
**Repository:** [miyannishar/agent-architecture-research](https://github.com/miyannishar/agent-architecture-research)

## 1. Project Overview

This project studies whether multi-agent Large Language Model (LLM) architectures improve reasoning enough to justify the additional calls, tokens, latency, and financial cost. The experiment compares a single-agent baseline with parallel voting, sequential review, and debate on shared reasoning questions.

During Weeks 10–12, work focused on making the batch experiment path more consistent with the dashboard workflow. The batch runner now validates requested configurations and compute budgets, records dataset and run provenance in every result row, and reports Wilson confidence intervals and paired gains and losses. An offline test suite was added, and a small live GSM8K pilot was run to verify the end-to-end model-call and artifact path. The pilot is an initial observation, not a conclusive architecture comparison.

The earlier local pilot remains unverifiable. The new pilot described below has complete provenance, but only one seed and three questions; the project still needs larger, repeated runs before drawing research conclusions.

## 2. Architectural Design and Decisions

The research application separates experiment configuration, execution, and analysis. The Next.js dashboard lets a researcher choose a seeded GSM8K sample, architecture settings, and a compute condition. The FastAPI endpoint supports an interactive benchmark run, while `backend/run_experiments.py` is intended for repeatable batch sweeps. Both paths use the shared agent implementations and dataset loader. A separate command-line analyzer combines saved run files after execution, allowing statistical code to be developed and checked offline.

The batch runner now records the run identifier, timestamp, dataset name and fingerprint, seed, model, compute mode, architecture configuration, question ID, and token limit alongside each question-level result. Its summary reports Wilson intervals, paired accuracy changes, gained/lost questions, calls, latency, token use, and estimated cost. JSONL is the question-level source of truth; the summary CSV is intended for quick inspection. Keeping core measures aligned makes dashboard pilots and later batch evaluations easier to compare, while the cross-run analyzer adds seed-level inference.

```mermaid
flowchart LR
    CLI[Batch CLI configuration] --> VALIDATE[Validate sample, configs, and token budget]
    VALIDATE --> DATA[Seeded GSM8K sample]
    DATA --> META[Record run ID, seed, model, dataset SHA-256]
    META --> BASE[Single-agent baseline]
    META --> ARCH[Selected agent architectures]
    BASE --> CALLS[Shared LLM agent runner]
    ARCH --> CALLS
    CALLS --> ROWS[Per-question JSONL records]
    ROWS --> STATS[Wilson interval and paired gains/losses]
    STATS --> OUT[JSON and CSV summary]
```

## 3. Work Completed

### Batch-run validation

The command-line runner now validates the question count, non-negative seed, debate-round count, per-call token cap, and architecture/agent-count combinations before starting a run. It canonicalizes configuration names and rejects duplicates, including equivalent forms such as `single_agent` and `single_agent:1`. When omitted, the single-agent baseline is inserted automatically.

For the shared output-token budget, validation checks that each selected configuration can receive at least 64 completion tokens per call. This prevents the runner from silently exceeding a requested budget simply to meet a minimum per-call limit.

The default sweep covers the single-agent baseline, two parallel-voting team sizes, two sequential-review team sizes, and a three-agent debate. Researchers can select a smaller subset with `--configs`. The baseline is added if omitted so every run has a consistent comparison point. Configurations within a run receive the same sampled question IDs, enabling paired analysis instead of comparing unrelated samples.

### Provenance-aware output

Every JSONL result row now includes the run ID and timestamp, dataset name and SHA-256 fingerprint, dataset row count, seed, model, compute mode, architecture, agent count, debate rounds, question ID, and per-call output cap. Successful rows record separate input and output token usage as well as total tokens, cost, latency, answer, and agent trace. Failed items remain recorded as errors and are excluded from accuracy summaries.

The summary JSON now includes run-level metadata and planned model-call count. The CSV remains a compact table of architecture-level summary metrics.

Errors remain visible in the artifact rather than silently disappearing, but they are not counted as wrong answers. This lets a reviewer distinguish attempted, answered, and failed items. The analyzer also rejects files that combine different datasets, models, compute modes, or debate-round settings.

### Statistical and paired analysis

The batch runner now computes Wilson 95% confidence intervals, matching the interactive benchmark API. It also restricts gain/loss comparisons to question IDs answered successfully by both a system and the baseline, and reports the paired sample size, accuracy delta, questions gained, and questions lost. Input and output token averages are retained separately in the summary data to make compute differences easier to interpret.

The cross-run tool in `backend/analyze_results.py` expands this into a multi-seed workflow. It requires the `single_agent:1` baseline and rejects duplicate run/configuration/question records. It reports an equal-weight mean of per-run accuracy alongside pooled accuracy as a descriptive statistic. For paired comparisons, it joins system and baseline by run ID and question ID, then calculates each run’s accuracy difference so overlapping questions across seeds are not treated as independent experiment runs.

Representative confidence-interval implementation:

```python
import math

def wilson_interval(successes, trials, z=1.96):
    if trials == 0:
        return None, None
    p = successes / trials
    denominator = 1 + z * z / trials
    center = (p + z * z / (2 * trials)) / denominator
    margin = z * math.sqrt(
        p * (1 - p) / trials + z * z / (4 * trials * trials)
    ) / denominator
    return max(0.0, center - margin), min(1.0, center + margin)
```

### Offline verification

A standard-library `unittest` suite was added under `backend/tests/`. The tests cover Wilson interval edge cases, baseline insertion and token-budget validation, paired gain/loss accounting when some baseline items fail, JSONL provenance, exact McNemar probabilities, Holm correction, hierarchical bootstrap reproducibility, dataset identity checks, and analyzer output. The runner check stubs the model executor and uses a temporary output directory, so it verifies the run artifact structure without making provider calls or leaving benchmark results in the repository. Analyzer tests also cover duplicate detection, provenance requirements, incompatible experiment metadata, exact sign enumeration, and the Monte Carlo branch. They establish behavior on controlled inputs, not model performance.

### Weekend-focused cross-run research extension

To support the planned multi-seed evaluation, `backend/analyze_results.py` now combines saved JSONL runs and produces JSON/CSV comparisons against the single-agent baseline. Its hierarchical percentile bootstrap resamples runs and then outcomes within each sampled run, giving each run equal weight. The primary test is a two-sided run-level sign-flip test: sign assignments are enumerated through 18 runs; beyond that, a seeded 100,000-draw Monte Carlo estimate is used. Exact two-sided McNemar tests on paired item outcomes provide a secondary diagnostic. Holm adjusted values are reported separately for both test families. The analyzer also tracks paired gains/losses and incremental tokens and cost.

These methods need enough independent runs to be informative. With only a few seeds, p-values are coarse and intervals may be wide; a small pilot is a workflow check and effect-size estimate, not a definitive architecture ranking. Holm correction cannot compensate for too few runs or an unrepresentative sample. Inputs with mixed datasets, fingerprints, models, compute modes, or debate rounds are rejected; missing run IDs, seeds, or fingerprints block analysis by default unless the user explicitly requests exploratory legacy analysis.

The analyzer was applied in exploratory mode to the older 30-row pilot. It flagged all 30 rows as missing a run ID, seed, or dataset fingerprint and reported that only one run was present, so run-level uncertainty and significance could not be established. The artifact remains excluded from empirical claims; this was a provenance audit, not evidence that one architecture performs better.

Reproduce the audit with the explicit legacy-data override:

```bash
python backend/analyze_results.py backend/results/gsm8k_20261006_123148.jsonl --output-prefix /tmp/legacy-pilot-audit --bootstrap-iterations 500 --seed 23 --allow-incomplete-provenance
```

For the weekend study, use only the new fingerprinted JSONL files and omit the override.

Example command for the planned multi-run analysis (replace filenames with completed run artifacts):

```bash
cd backend
python analyze_results.py results/run_seed_11.jsonl results/run_seed_23.jsonl results/run_seed_37.jsonl \\
  --output-prefix results/analysis/gsm8k-pilot --bootstrap-iterations 2000 --seed 23
```

The analyzer writes JSON and CSV reports at the selected prefix. The listed seed files are an example, not completed benchmark results.

### Initial live GSM8K benchmark

After validating the runner and analyzer offline, an initial live run was completed with the configured Anthropic Claude Haiku 4.5 model. The run used three questions selected from the 1,319-row GSM8K test set with seed 11. It compared `single_agent:1` with `parallel_voting:3`, one debate round, normal mode, and a 256-token maximum per model call. Both configurations used the same question IDs. The batch runner planned and completed 12 calls: three baseline calls and nine parallel-voting calls. All six configuration/question records completed without API errors.

| Configuration | Correct | Accuracy (Wilson 95% CI) | Mean calls per item | Mean tokens per item | Mean latency per item | Estimated cost per item |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Single-agent baseline | 2/3 | 66.7% (20.8%–93.9%) | 1 | 278 | 1.68 s | $0.000978 |
| Parallel voting, 3 agents | 2/3 | 66.7% (20.8%–93.9%) | 3 | 835.7 | 1.75 s | $0.002942 |

The paired accuracy difference was 0 percentage points: parallel voting gained zero items and lost zero items relative to the baseline. It used an average of 557.7 additional tokens and an estimated $0.001964 additional cost per item. Average latency was similar in this three-item run, but this sample is far too small to support a speed comparison. Both systems answered question IDs 222 and 1058 correctly and produced no extractable numeric answer for question ID 690. That item reached the 256-token output cap in both configurations; truncation is a possibility to investigate, not a confirmed cause.

The output-cap setting is a per-call limit in normal mode, not an equal-total-compute constraint. The estimate uses the repository’s configured token price assumptions and may differ from provider billing. With only one seed and three questions, the Wilson interval is wide, the analyzer warns that between-seed uncertainty is unavailable, and the run-level significance calculation is not informative. These measurements verify that live requests, usage accounting, paired outcomes, and artifact generation work; they do not show that either architecture is generally more accurate or efficient.

Reproduction command from the repository root:

```bash
cd backend
python run_experiments.py --dataset gsm8k --n 3 --seed 11 \\
  --configs single_agent:1 parallel_voting:3 --rounds 1 --max-tokens 256
```

The run ID is `gsm8k_20261110T191621Z_1e3a53c6`. Its raw question-level JSONL, run summary JSON/CSV, and cross-run analysis JSON/CSV are saved locally under `backend/results/` (the generated-results directory is gitignored). The data fingerprint recorded for this run is `3730d312f6e3440559ace48831e51066acaca737f6eabec99bccb9e4b3c39d14`.

### Dashboard video demo

A short browser recording demonstrates selecting a paired GSM8K sample, setting a seed, choosing the shared output-token-cap condition, and reviewing the planned call count. Additional chapter cards explain the weekend-focused cross-run analysis and the legacy pilot’s provenance warning. The demo intentionally leaves the benchmark unsubmitted so it does not make model requests or incur provider charges.

## 4. Methods and Approaches

- **Controlled sample:** Each configuration within a run receives the same seeded question sample. The question count is capped at the available 1,319 GSM8K test items; the seed and dataset fingerprint are retained in the artifact.
- **Offline tests:** Model calls were replaced with deterministic stubs. Temporary files verify that output retains the requested question ID, seed, and dataset fingerprint. Tests make no provider calls.
- **Accuracy intervals:** The runner uses Wilson intervals for single-run accuracy (Wilson, 1927). The analyzer uses a hierarchical percentile bootstrap for across-run accuracy and paired differences, resampling runs and then items within runs (Efron, 1979).
- **Paired outcomes:** A system and baseline are compared only on question IDs both answered successfully in the same run. The analyzer reports paired sample size and gained/lost counts. Failed calls remain errors, not incorrect answers.
- **Inference:** Run-level paired accuracy difference is the primary unit for sign-flip testing, a permutation method (Ernst, 2004). Exact sign enumeration is used for at most 18 runs; larger collections use seeded Monte Carlo sampling. McNemar’s exact test on discordant item outcomes is secondary (McNemar, 1947). Holm correction is applied across architectures (Holm, 1979).
- **Compute accounting:** The runner records input/output tokens separately, total tokens, calls, latency, and estimated cost. `--token-budget` divides a shared completion-token ceiling across architecture calls. It constrains generated output but does not equalize prompt tokens, wall-clock resources, or total compute.
- **Initial live run:** One three-question GSM8K comparison was executed with seed 11, Claude Haiku 4.5, the baseline, and three-agent parallel voting. The completed run produced provenance-bearing JSONL and summary artifacts; analysis ran offline against that saved output. This is a pilot only, not a multi-seed evaluation.
- **Video recording:** The local browser walkthrough demonstrates dashboard configuration and planned call count, then explains the analysis design and provenance warning. No benchmark request was submitted during recording.

### Key Terms in Plain Language

These are analysis tools for interpreting the architecture comparison; they are not separate research topics.

- **Paired comparison:** Each architecture is tested on the same questions. A question counts in the system-versus-baseline comparison only when both produced a usable result for it.
- **Dataset fingerprint:** A SHA-256 hash recorded with the run to identify the exact dataset file used. If the file changes, its fingerprint changes too.
- **Wilson 95% confidence interval:** A range estimating the uncertainty around an observed accuracy rate. For this pilot, the interval is wide because only three questions were tested. It does not mean there is a 95% probability that a particular fixed interval contains the true accuracy (Wilson, 1927).
- **P-value:** Assuming the no-difference explanation and the test’s assumptions are true, the probability of seeing a result at least as extreme as the observed one. It is not the probability that the no-difference explanation is true.
- **Bootstrap interval:** A range estimated by repeatedly resampling the observed data. This analyzer resamples runs first and questions within runs second, so runs—not repeated questions—are the main independent units (Efron, 1979). With one run, it cannot estimate variation between seeds.
- **Run-level sign-flip test:** For each seed, the analyzer calculates the paired accuracy difference between an architecture and the baseline, then checks whether reversing the signs of those run differences could produce a result as large as the observed one. This requires an appropriate sign-exchangeability assumption under the null; a small number of runs gives limited evidence (Ernst, 2004).
- **Monte Carlo sampling:** A reproducible approximation that randomly samples possible sign assignments when checking every assignment would take too long. The analyzer uses it only when there are more than 18 runs; with fewer runs, it checks all assignments.
- **McNemar’s test:** A test for paired yes/no outcomes. Here it focuses on questions where the architecture and baseline disagree: items the architecture gets right that the baseline misses, and vice versa (McNemar, 1947).
- **Holm correction:** An adjustment for testing several architectures at once. It reduces the chance of declaring a result significant just because many comparisons were tried; it cannot make an underpowered study conclusive (Holm, 1979).
- **Token cap:** A maximum on generated tokens per model call. It is a practical limit, not proof that architectures used equal total computation; prompt tokens, actual output, number of calls, latency, and cost can still differ.

These methods describe how the software summarizes evidence. They do not strengthen the three-question pilot into a conclusive result; the larger multi-seed study remains necessary.

## 5. Results and Outcomes

- Fifteen offline backend tests pass, covering interval bounds, run validation, paired statistics, provenance persistence, bootstrap repeatability, exact and Monte Carlo significance calculations, Holm correction, and experiment-identity safeguards.
- The initial live run returned all six records without API execution errors. Both architectures were correct on the same two of three items; question 690 had an empty extracted answer in each configuration. Neither gained or lost an item against the other.
- In this sample, parallel voting averaged 835.7 tokens and an estimated $0.002942 per item, compared with 278 tokens and $0.000978 for the baseline. Mean latency was 1.75 s versus 1.68 s. The small sample does not support general performance claims.
- The CLI runner and cross-run analyzer now provide a multi-seed analysis path with reproducible run-level inference and paired compute tradeoffs. Applying the analyzer to this single run produced the expected warning that between-seed uncertainty and run-level significance are not informative.
- The legacy pilot audit found 30 records without run IDs, seeds, and dataset fingerprints. The analyzer labels this artifact exploratory and blocks its use as a validated comparison by default. This is a data-quality finding, not a performance result.
- Frontend ESLint and the Next.js production build passed during the reporting period. Python compilation and `git diff --check` also passed for the backend changes.
- The video demo is saved at [docs/videos/progress-report-5-research-demo.webm](videos/progress-report-5-research-demo.webm), with a representative screen at [docs/screenshots/progress-report-5-research-demo.png](screenshots/progress-report-5-research-demo.png).
- The UI demo and stubbed tests are implementation evidence. The three-question live run is empirical pilot data, but too small to answer the research question.

## 6. Challenges Encountered

1. **Reproducibility metadata differed between run paths.** The interactive endpoint already recorded provenance, while the batch runner did not. The batch output now carries the dataset fingerprint, seed, model, and run identifier with each question record and in its summary.
2. **Repeated questions can break independence assumptions.** Different random seeds can select overlapping GSM8K questions. The cross-run analyzer therefore uses runs as the primary inference unit and gives each run equal weight in its hierarchical bootstrap.
3. **Legacy pilot data remain incomplete.** The analyzer can inspect older files only with an explicit exploratory override; it flagged all 30 pilot rows as missing run ID, seed, or fingerprint metadata. No accuracy claim is made from those rows.
4. **Real evaluation can incur provider costs.** The initial live run was deliberately limited to 12 calls and estimated approximately $0.012 total under the repository’s price assumptions. Future runs require a call and cost estimate before scaling; the demo and offline tests avoid model requests.

## 7. Plans for the Next Stage

1. Repeat the baseline-versus-parallel-voting comparison over at least five independent seeds and a larger GSM8K sample, with the model, dataset fingerprint, rounds, prompt, and compute mode fixed. The first three-item run is only a smoke-sized pilot.
2. Investigate the empty extracted answer on question 690 by reviewing the saved trace and testing answer extraction and larger output limits; record any prompt or parser change as a new experiment condition.
3. Preserve each raw JSONL output and verify run IDs, seeds, fingerprints, model, planned/completed calls, and error rates before analysis.
4. Analyze only compatible fingerprinted runs with `backend/analyze_results.py`. Report per-run outcomes, run-level intervals and sign-flip tests, paired gains/losses, and Holm corrections; avoid strong claims if the number of independent runs remains small.
5. If the repeated pilot is valid and within budget, expand across agent counts and both normal and shared output-token-cap conditions. Compare accuracy, tokens, calls, latency, and estimated cost together.
6. Add MMLU-Pro after the GSM8K pipeline has been independently checked, then report results by dataset and task category.
7. If larger runs exceed interactive request limits, move them to a background-job workflow with progress tracking and durable run status.

## 8. Evidence and References

- **Repository:** [GitHub](https://github.com/miyannishar/agent-architecture-research)
- **Video demo:** [Watch the Weeks 10–12 research walkthrough](videos/progress-report-5-research-demo.webm)
- **Video screenshot:** [View the exact configuration shown in the demo](screenshots/progress-report-5-research-demo.png)
- **Benchmark artifact:** Run `gsm8k_20261110T191621Z_1e3a53c6` is stored under `backend/results/` locally; it includes the question-level output and machine-readable summaries described above.

![Dashboard state shown in the video demo](screenshots/progress-report-5-research-demo.png)

`backend/run_experiments.py` — batch runner; `backend/analyze_results.py` — cross-run statistical analysis; `backend/research_stats.py` — shared Wilson interval; `backend/tests/` — offline test suite; `backend/main.py` — interactive API; `backend/benchmarks.py` — dataset loader and fingerprint. [Progress Report 4](progress_report_4.md) documents the Weeks 8–9 dashboard and interactive benchmark work that this report builds on.

## 9. Current Conclusion

Weeks 10–12 strengthened the batch evaluation path and produced an initial live GSM8K comparison. In this three-question, one-seed pilot, the baseline and three-agent parallel voting each answered two questions correctly; parallel voting used about three times as many tokens and estimated cost without an observed accuracy gain. The sample is too small to support a general conclusion, and one item yielded no extractable answer for either architecture. The next stage is to investigate that failure and run a larger, multi-seed GSM8K study before expanding to more architectures and datasets.

## 10. References

1. Wilson, E. B. (1927). “Probable Inference, the Law of Succession, and Statistical Inference.” *Journal of the American Statistical Association*, 22(158), 209–212. [https://doi.org/10.1080/01621459.1927.10502953](https://doi.org/10.1080/01621459.1927.10502953)
2. Efron, B. (1979). “Bootstrap Methods: Another Look at the Jackknife.” *The Annals of Statistics*, 7(1), 1–26. [https://doi.org/10.1214/aos/1176344552](https://doi.org/10.1214/aos/1176344552)
3. Ernst, M. D. (2004). “Permutation Methods: A Basis for Exact Inference.” *Statistical Science*, 19(4), 676–685. [https://doi.org/10.1214/088342304000000396](https://doi.org/10.1214/088342304000000396)
4. McNemar, Q. (1947). “Note on the Sampling Error of the Difference between Correlated Proportions or Percentages.” *Psychometrika*, 12, 153–157. [https://doi.org/10.1007/BF02295996](https://doi.org/10.1007/BF02295996)
5. Holm, S. (1979). “A Simple Sequentially Rejective Multiple Test Procedure.” *Scandinavian Journal of Statistics*, 6(2), 65–70. [https://doi.org/10.2307/4615733](https://doi.org/10.2307/4615733)
