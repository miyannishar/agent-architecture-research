"""Per-group and failure breakdown for benchmark JSONL runs (complements analyze_results.py).

Group = the row's `group` label: GSM8K difficulty (calculator steps in the reference solution), MMLU-Pro
category, or BBH task. GSM8K rows written before `group` existed get their step bucket from the dataset.
Flips = sequential-review traces where the solver's answer was correct but the final answer was not
(review broke it), or the reverse (review fixed it). Debate traces keep only final-round answers, so no flips.

  python breakdown.py results/run_a.jsonl results/run_b.jsonl
"""
import json
import sys
from collections import defaultdict

from benchmarks import DATA_DIR, gsm8k_steps_bucket


def legacy_gsm8k_groups() -> dict[int, str]:
    lines = [line for line in (DATA_DIR / "gsm8k_test.jsonl").read_text().splitlines() if line.strip()]
    return {i: gsm8k_steps_bucket(json.loads(line)["answer"]) for i, line in enumerate(lines)}


def breakdown(rows: list[dict], legacy_groups=None) -> dict:
    acc = defaultdict(lambda: [0, 0])
    flips = defaultdict(lambda: {"fixed": 0, "broke": 0, "empty_answers": 0, "n": 0})
    for r in rows:
        if r.get("correct") is None:
            continue
        key = (r["dataset"], r["mode"], r["config"])
        group = r.get("group") or legacy_groups[r["qid"]]
        cell = acc[key + (group,)]
        cell[0] += r["correct"]
        cell[1] += 1
        f = flips[key]
        f["n"] += 1
        f["empty_answers"] += r["pred"] == ""
        if r["architecture"] == "sequential_review":
            first = r["trace"][0]  # already normalized by the architecture
            f["fixed"] += first != r["gold"] and r["correct"]
            f["broke"] += first == r["gold"] and not r["correct"]
    return {
        "accuracy_by_group": [
            {"dataset": d, "mode": m, "config": c, "group": g, "correct": k, "n": n, "accuracy": k / n}
            for (d, m, c, g), (k, n) in sorted(acc.items())
        ],
        "flips": [{"dataset": d, "mode": m, "config": c, **v} for (d, m, c), v in sorted(flips.items())],
    }


if __name__ == "__main__":
    all_rows = [json.loads(line) for path in sys.argv[1:] for line in open(path) if line.strip()]
    needs_legacy = any(r["dataset"] == "gsm8k" and not r.get("group") for r in all_rows)
    print(json.dumps(breakdown(all_rows, legacy_gsm8k_groups() if needs_legacy else None), indent=2))
