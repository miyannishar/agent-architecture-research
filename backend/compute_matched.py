"""Equal-total-compute comparison: each multi-agent system vs. self-consistency given the same TOTAL tokens
(input + output), not only the same output tokens.

The baseline is self-consistency (majority vote of k independent single-agent samples), the standard
compute-matched baseline. Its accuracy curve for k = 1..K comes from the K recorded answers of each row of the
widest `parallel_voting:K` run present (first k answers, same tie rule as the architecture), so no extra model
calls are needed. The tokens of k voters on a question are k/K of that question's measured K-voter total
(voters are i.i.d.).
A system using T tokens is compared with the mix of the two neighbouring k that uses exactly T on average
(per question: w * correct(k_lo) + (1 - w) * correct(k_hi)). Systems using more than K voters' tokens are
compared with k = K, which favours them (the baseline gets less compute), and are flagged.

  python compute_matched.py results/mmlu_pro_*.jsonl
"""
from __future__ import annotations

import json
import random
import sys
from collections import defaultdict

from agents.architectures import _majority

def widest_voting(rows: list[dict]) -> int:
    return max((int(r["config"].split(":")[1]) for r in rows if r["config"].startswith("parallel_voting:")), default=0)


def sc_curve(rows: list[dict], k_max: int | None = None) -> dict:
    """{(seed, qid): {"tokens": [t1..tK], "correct": [c1..cK]}} from the parallel_voting:K traces."""
    k_max = k_max or widest_voting(rows)
    out = {}
    for r in rows:
        if r["config"] == f"parallel_voting:{k_max}" and r.get("correct") is not None:
            per_voter = r["tokens"] / k_max
            out[(r["seed"], r["qid"])] = {
                "tokens": [per_voter * k for k in range(1, k_max + 1)],
                "correct": [float(_majority(r["trace"][:k]) == r["gold"]) for k in range(1, k_max + 1)],
            }
    return out


def matched_score(curve: dict, target_tokens: float) -> tuple[float, float, bool]:
    """Expected accuracy and tokens of the k-mix using `target_tokens` on average over the questions."""
    k_max = len(next(iter(curve.values()))["tokens"])
    mean_tok = [sum(c["tokens"][k] for c in curve.values()) / len(curve) for k in range(k_max)]
    if target_tokens >= mean_tok[-1]:
        return k_max - 1, 0.0, True  # index of k = K, weight on k_lo irrelevant, flagged
    if target_tokens <= mean_tok[0]:
        return 0, 0.0, False
    hi = next(k for k in range(k_max) if mean_tok[k] >= target_tokens)
    lo = hi - 1
    w = (mean_tok[hi] - target_tokens) / (mean_tok[hi] - mean_tok[lo])  # weight on k_lo
    return hi, w, False


def compare(rows: list[dict], n_boot: int = 2000, seed: int = 0) -> list[dict]:
    rows = [r for r in rows if r["mode"] == "normal" and r.get("correct") is not None]
    k_max = widest_voting(rows)
    curve = sc_curve(rows, k_max)
    if k_max < 2 or not curve:
        raise ValueError("No parallel_voting rows: the self-consistency baseline needs them.")
    by_config = defaultdict(dict)
    for r in rows:
        by_config[r["config"]][(r["seed"], r["qid"])] = r
    results = []
    for config, items in sorted(by_config.items()):
        if config == f"parallel_voting:{k_max}":
            continue  # the baseline itself
        keys = [k for k in items if k in curve]
        tokens = sum(items[k]["tokens"] for k in keys) / len(keys)
        hi, w, beyond = matched_score({k: curve[k] for k in keys}, tokens)
        # Per-question difference: system correct minus matched baseline's expected correctness.
        diffs = []
        for k in keys:
            c = curve[k]["correct"]
            base = c[hi] if beyond or hi == 0 else w * c[hi - 1] + (1 - w) * c[hi]
            diffs.append(float(items[k]["correct"]) - base)
        rng = random.Random(seed)
        boots = sorted(sum(rng.choice(diffs) for _ in diffs) / len(diffs) for _ in range(n_boot))
        acc = sum(items[k]["correct"] for k in keys) / len(keys)
        delta = sum(diffs) / len(diffs)
        results.append({
            "dataset": rows[0]["dataset"], "config": config, "n": len(keys), "accuracy": acc,
            "mean_total_tokens": tokens, "matched_self_consistency_accuracy": acc - delta,
            "matched_k": f"{k_max} (capped)" if beyond else (f"{hi}-{hi + 1}" if 0 < hi and w > 0 else str(hi + 1)),
            "delta_vs_matched": delta,
            "ci95": (boots[int(0.025 * n_boot)], boots[int(0.975 * n_boot) - 1]),
            "baseline_has_less_compute": beyond,
        })
    return results


if __name__ == "__main__":
    all_rows = [json.loads(line) for path in sys.argv[1:] for line in open(path) if line.strip()]
    for dataset in sorted({r["dataset"] for r in all_rows}):
        res = compare([r for r in all_rows if r["dataset"] == dataset])
        print(json.dumps(res, indent=2))
