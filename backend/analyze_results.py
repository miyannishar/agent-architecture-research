"""Analyze one or more JSONL benchmark runs with paired inference across seeds.

Example (from backend/, using only fingerprinted runs from the same dataset version):
  python analyze_results.py results/run_a.jsonl results/run_b.jsonl --output-prefix results/analysis/gsm8k

The output uses per-run accuracy and run-cluster bootstrap intervals for accuracy
and paired deltas. Run-level sign-flip tests are primary; exact McNemar tests provide
a secondary item-pair diagnostic. Holm adjustment controls family-wise error.
"""
import argparse
import csv
import json
import math
import random
from collections import defaultdict
from pathlib import Path
from typing import Optional

from research_stats import wilson_interval

BASELINE = "single_agent:1"


def load_rows(paths: list[Path]) -> list[dict]:
    """Load JSONL records, assigning an isolated run key to legacy rows without run IDs."""
    rows = []
    for path in paths:
        with path.open() as source:
            for line_number, line in enumerate(source, 1):
                if not line.strip():
                    continue
                try:
                    row = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise ValueError(f"{path}:{line_number}: invalid JSONL record") from exc
                if not isinstance(row, dict) or "config" not in row or "qid" not in row:
                    raise ValueError(f"{path}:{line_number}: record must include config and qid")
                if not row.get("run_id"):
                    row["_legacy_run_id"] = True
                    row["run_id"] = f"legacy:{path.resolve()}"
                row.setdefault("seed", None)
                row.setdefault("dataset_sha256", None)
                row["_source_file"] = str(path)
                rows.append(row)
    if not rows:
        raise ValueError("No benchmark records were found in the supplied files.")
    return rows


def exact_mcnemar_p(gained: int, lost: int) -> float:
    """Two-sided exact binomial test for paired discordant outcomes."""
    discordant = gained + lost
    if discordant == 0:
        return 1.0
    tail = min(gained, lost)
    log_two = math.log(2)
    probability = sum(
        math.exp(math.lgamma(discordant + 1) - math.lgamma(k + 1)
                 - math.lgamma(discordant - k + 1) - discordant * log_two)
        for k in range(tail + 1)
    )
    return min(1.0, 2 * probability)


def holm_adjust(p_values: dict[str, float]) -> dict[str, float]:
    """Holm-Bonferroni adjusted p-values, mapped back to comparison names."""
    ordered = sorted(p_values.items(), key=lambda item: item[1])
    adjusted = {}
    running_max = 0.0
    count = len(ordered)
    for index, (name, p_value) in enumerate(ordered):
        running_max = max(running_max, (count - index) * p_value)
        adjusted[name] = min(1.0, running_max)
    return adjusted


def cluster_bootstrap_delta(
    differences_by_run: dict[str, list[int]], iterations: int = 2000, seed: int = 0,
) -> tuple[Optional[float], Optional[float]]:
    """Hierarchical percentile interval, giving each run equal weight and resampling its items."""
    runs = [values for values in differences_by_run.values() if values]
    if not runs or iterations < 1:
        return None, None
    rng = random.Random(seed)
    estimates = []
    for _ in range(iterations):
        sampled_runs = [rng.choice(runs) for _ in runs]
        run_means = [sum(rng.choice(values) for _ in values) / len(values) for values in sampled_runs]
        estimates.append(sum(run_means) / len(run_means))
    estimates.sort()
    low_index = max(0, int(0.025 * (iterations - 1)))
    high_index = min(iterations - 1, int(0.975 * (iterations - 1)))
    return estimates[low_index], estimates[high_index]


def run_sign_flip_p(run_deltas: dict[str, float], seed: int = 0, monte_carlo_draws: int = 100_000) -> float:
    """Two-sided run-level sign-flip test for the mean paired delta across independent seeds."""
    values = list(run_deltas.values())
    count = len(values)
    if count == 0:
        return 1.0
    observed = abs(sum(values) / count)
    tolerance = 1e-12
    if count <= 18:
        extreme = 0
        total = 1 << count
        for mask in range(total):
            signed_mean = sum(value if mask & (1 << index) else -value
                              for index, value in enumerate(values)) / count
            extreme += abs(signed_mean) + tolerance >= observed
        return extreme / total
    rng = random.Random(seed)
    extreme = 0
    for _ in range(monte_carlo_draws):
        signed_mean = sum(value if rng.getrandbits(1) else -value for value in values) / count
        extreme += abs(signed_mean) + tolerance >= observed
    return (extreme + 1) / (monte_carlo_draws + 1)


def _mean(rows: list[dict], key: str) -> Optional[float]:
    values = [row[key] for row in rows if isinstance(row.get(key), (int, float))]
    return sum(values) / len(values) if values else None


def analyze_rows(
    rows: list[dict], bootstrap_iterations: int = 2000, seed: int = 0,
    allow_incomplete_provenance: bool = False,
) -> dict:
    if bootstrap_iterations < 1:
        raise ValueError("bootstrap_iterations must be at least one")

    seen = set()
    by_config = defaultdict(list)
    by_run_config_qid = {}
    for row in rows:
        if row.get("correct") not in (True, False, None):
            raise ValueError(f"Invalid correctness value in {row.get('_source_file', '<rows>')}")
        key = (row["run_id"], row["config"], str(row["qid"]))
        if key in seen:
            raise ValueError(f"Duplicate result for run/config/question: {key}")
        seen.add(key)
        by_config[row["config"]].append(row)
        by_run_config_qid[key] = row

    dataset_hashes = sorted({row.get("dataset_sha256") for row in rows if row.get("dataset_sha256")})
    dataset_names = sorted({row.get("dataset") for row in rows if row.get("dataset")})
    experiment_fields = ("model", "mode", "rounds")
    mixed_fields = [field for field in experiment_fields
                    if len({row.get(field) for row in rows if row.get(field) is not None}) > 1]
    if len(dataset_hashes) > 1 or len(dataset_names) > 1 or mixed_fields:
        fields = ["dataset identity"] if len(dataset_hashes) > 1 or len(dataset_names) > 1 else []
        fields.extend(mixed_fields)
        raise ValueError("Input files contain mixed " + ", ".join(fields) + "; analyze conditions separately.")

    if BASELINE not in by_config:
        raise ValueError(f"Required baseline {BASELINE!r} is missing.")

    summaries = []
    for config, config_rows in sorted(by_config.items()):
        answered_by_run = defaultdict(list)
        for row in config_rows:
            if isinstance(row.get("correct"), bool):
                answered_by_run[row["run_id"]].append(row)
        answered = [row for run_rows in answered_by_run.values() for row in run_rows]
        successes = sum(row["correct"] for row in answered)
        run_accuracy = {
            run_id: sum(row["correct"] for row in run_rows) / len(run_rows)
            for run_id, run_rows in answered_by_run.items()
        }
        accuracy_ci = cluster_bootstrap_delta(
            {run_id: [int(row["correct"]) for row in run_rows]
             for run_id, run_rows in answered_by_run.items()},
            bootstrap_iterations,
            seed,
        )
        summaries.append({
            "config": config,
            "n_runs": len({row["run_id"] for row in config_rows}),
            "n_answered": len(answered),
            "n_errors": len(config_rows) - len(answered),
            "accuracy": sum(run_accuracy.values()) / len(run_accuracy) if run_accuracy else None,
            "accuracy_pooled_descriptive": successes / len(answered) if answered else None,
            "bootstrap_ci95_low": accuracy_ci[0],
            "bootstrap_ci95_high": accuracy_ci[1],
            "per_run_accuracy": [
                {"run_id": run_id, "n_answered": len(answered_by_run[run_id]), "accuracy": value,
                 "wilson_ci95": wilson_interval(sum(row["correct"] for row in answered_by_run[run_id]),
                                                 len(answered_by_run[run_id]))}
                for run_id, value in sorted(run_accuracy.items())
            ],
            "mean_calls": _mean(answered, "calls"),
            "mean_input_tokens": _mean(answered, "input_tokens"),
            "mean_output_tokens": _mean(answered, "output_tokens"),
            "mean_tokens": _mean(answered, "tokens"),
            "mean_latency_s": _mean(answered, "latency_s"),
            "mean_cost": _mean(answered, "cost"),
        })

    comparison_names = [config for config in by_config if config != BASELINE]
    comparisons = []
    raw_p_values = {}
    for config in sorted(comparison_names):
        differences_by_run = defaultdict(list)
        gained = lost = paired_n = 0
        baseline_costs, system_costs = [], []
        baseline_tokens, system_tokens = [], []
        for (run_id, row_config, qid), result in by_run_config_qid.items():
            if row_config != config or not isinstance(result.get("correct"), bool):
                continue
            baseline = by_run_config_qid.get((run_id, BASELINE, qid))
            if baseline is None or not isinstance(baseline.get("correct"), bool):
                continue
            paired_n += 1
            difference = int(result["correct"]) - int(baseline["correct"])
            differences_by_run[run_id].append(difference)
            gained += difference > 0
            lost += difference < 0
            if isinstance(baseline.get("cost"), (int, float)) and isinstance(result.get("cost"), (int, float)):
                baseline_costs.append(baseline["cost"])
                system_costs.append(result["cost"])
            if isinstance(baseline.get("tokens"), (int, float)) and isinstance(result.get("tokens"), (int, float)):
                baseline_tokens.append(baseline["tokens"])
                system_tokens.append(result["tokens"])

        run_deltas = {
            run_id: sum(values) / len(values)
            for run_id, values in differences_by_run.items() if values
        }
        delta = sum(run_deltas.values()) / len(run_deltas) if run_deltas else None
        ci_low, ci_high = cluster_bootstrap_delta(differences_by_run, bootstrap_iterations, seed)
        p_value = exact_mcnemar_p(gained, lost)
        raw_p_values[config] = p_value
        run_p_value = run_sign_flip_p(run_deltas, seed)
        comparisons.append({
            "config": config,
            "baseline": BASELINE,
            "paired_n": paired_n,
            "gained": gained,
            "lost": lost,
            "paired_delta_accuracy": delta,
            "bootstrap_ci95_low": ci_low,
            "bootstrap_ci95_high": ci_high,
            "mcnemar_exact_p": p_value,
            "run_sign_flip_p": run_p_value,
            "mean_incremental_cost": (
                sum(system_costs[i] - baseline_costs[i] for i in range(len(system_costs))) / len(system_costs)
                if system_costs else None
            ),
            "mean_incremental_tokens": (
                sum(system_tokens[i] - baseline_tokens[i] for i in range(len(system_tokens))) / len(system_tokens)
                if system_tokens else None
            ),
        })

    adjusted = holm_adjust(raw_p_values)
    adjusted_run_p = holm_adjust({c["config"]: c["run_sign_flip_p"] for c in comparisons})
    for comparison in comparisons:
        comparison["mcnemar_holm_p"] = adjusted[comparison["config"]]
        comparison["run_sign_flip_holm_p"] = adjusted_run_p[comparison["config"]]

    run_ids = sorted({row["run_id"] for row in rows})
    seeds = sorted({row.get("seed") for row in rows if row.get("seed") is not None})
    missing_provenance = sum(bool(
        not row.get("dataset_sha256") or row.get("seed") is None or row.get("_legacy_run_id")
    ) for row in rows)
    if missing_provenance and not allow_incomplete_provenance:
        raise ValueError(
            f"{missing_provenance} rows lack a run ID, seed, or dataset fingerprint. "
            "Use --allow-incomplete-provenance only for exploratory diagnostics."
        )
    warnings = []
    if missing_provenance:
        warnings.append(f"{missing_provenance} rows lack a run ID, seed, or dataset fingerprint.")
    if len(run_ids) < 2:
        warnings.append("Only one run is present; between-seed uncertainty and run-level significance are not informative.")
    return {
        "analysis": {
            "runs": run_ids,
            "seeds": seeds,
            "dataset_sha256_values": dataset_hashes,
            "rows_missing_provenance": missing_provenance,
            "warnings": warnings,
            "bootstrap_iterations": bootstrap_iterations,
            "bootstrap_seed": seed,
            "primary_significance_method": (
                "two-sided run-level sign-flip, exact through 18 runs and Monte Carlo thereafter, Holm-adjusted"
            ),
            "secondary_significance_method": "two-sided exact McNemar on item pairs with Holm correction",
            "paired_ci_method": "hierarchical bootstrap resampling runs, then questions within each run",
        },
        "summaries": summaries,
        "comparisons": comparisons,
    }


def write_outputs(result: dict, output_prefix: Path) -> tuple[Path, Path]:
    output_prefix.parent.mkdir(parents=True, exist_ok=True)
    json_path = output_prefix.with_suffix(".json")
    csv_path = output_prefix.with_suffix(".csv")
    json_path.write_text(json.dumps(result, indent=2))
    comparison_rows = result["comparisons"]
    keys = list(comparison_rows[0]) if comparison_rows else ["config"]
    with csv_path.open("w", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=keys)
        writer.writeheader()
        writer.writerows(comparison_rows)
    return json_path, csv_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", nargs="+", type=Path, help="One or more benchmark JSONL files")
    parser.add_argument("--output-prefix", type=Path, default=Path("results/analysis/gsm8k_analysis"))
    parser.add_argument("--bootstrap-iterations", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=0, help="Seed for reproducible bootstrap resampling")
    parser.add_argument("--allow-incomplete-provenance", action="store_true",
                        help="Allow exploratory analysis of rows missing a seed or dataset fingerprint")
    args = parser.parse_args()
    rows = load_rows(args.inputs)
    result = analyze_rows(rows, args.bootstrap_iterations, args.seed, args.allow_incomplete_provenance)
    json_path, csv_path = write_outputs(result, args.output_prefix)
    print(f"Analyzed {len(rows)} rows across {len(result['analysis']['runs'])} run(s).")
    for warning in result["analysis"]["warnings"]:
        print(f"WARNING: {warning}")
    print(f"JSON: {json_path}\nCSV:  {csv_path}")
    print("No model calls were made; this command analyzes saved JSONL artifacts only.")


if __name__ == "__main__":
    main()
