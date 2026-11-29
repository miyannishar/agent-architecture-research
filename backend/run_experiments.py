"""Benchmark every architecture config on the same questions and report the accuracy/cost trade-off.

Examples (from backend/, with LLM_API_KEY set):
  python run_experiments.py --n 50
  python run_experiments.py --n 50 --configs single_agent:1 parallel_voting:3 parallel_voting:5 debate:3
  python run_experiments.py --n 50 --token-budget 3000     # output-only cap (stress test)
  python run_experiments.py --n 50 --total-budget 4000     # equal total compute (input + output)

--token-budget caps the *per-task* completion tokens: each call gets budget // calls_per_task, so a
5-agent system gets 1/5 of the room a single agent has. Input tokens are not capped, so this is not equal compute.
--total-budget caps each task's input + output tokens across all its calls (agents.llm.TokenBudget); calls that
would not fit are skipped. Without either flag, systems use as much as they need (up to --max-tokens per call).
"""
import argparse
import csv
import json
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

from agents.architectures import ARCHITECTURES, calls_per_task  # noqa: E402
from agents.evaluator import run_agent_test  # noqa: E402
from agents.llm import llm_configured, model_name  # noqa: E402
from benchmarks import LOADERS, fingerprint  # noqa: E402
from research_stats import wilson_interval  # noqa: E402

DEFAULT_CONFIGS = [
    "single_agent:1",
    "parallel_voting:3", "parallel_voting:5",
    "sequential_review:2", "sequential_review:3",
    "debate:3",
]
BASELINE = "single_agent:1"
RESULTS_DIR = Path(__file__).parent / "results"


def parse_config(cfg: str) -> tuple[str, int]:
    architecture, separator, count = cfg.partition(":")
    try:
        num_agents = int(count) if separator else 1
    except ValueError as exc:
        raise ValueError(f"Invalid configuration {cfg!r}; use architecture:agent_count.") from exc
    if architecture not in ARCHITECTURES:
        raise ValueError(f"Unknown architecture {architecture!r}; choose from {', '.join(ARCHITECTURES)}.")
    if architecture == "single_agent" and num_agents != 1:
        raise ValueError("single_agent must use exactly one agent.")
    max_agents = 12 if architecture == "parallel_voting" else 5  # wide voting extends the self-consistency curve
    if architecture != "single_agent" and not 2 <= num_agents <= max_agents:
        raise ValueError(f"{architecture} must use between 2 and {max_agents} agents.")
    return architecture, num_agents


def validate_args(args) -> list[str]:
    if args.n < 1:
        raise ValueError("--n must be at least 1 (samples are capped at the dataset size).")
    if args.seed < 0:
        raise ValueError("--seed must be non-negative.")
    if not 1 <= args.rounds <= 3:
        raise ValueError("--rounds must be between 1 and 3.")
    if not 64 <= args.max_tokens <= 4096:
        raise ValueError("--max-tokens must be between 64 and 4096.")
    if args.token_budget < 0:
        raise ValueError("--token-budget must be non-negative.")
    if args.total_budget and not 256 <= args.total_budget <= 100_000:
        raise ValueError("--total-budget must be between 256 and 100000 tokens.")
    if args.total_budget and args.token_budget:
        raise ValueError("Use either --token-budget or --total-budget, not both.")
    parsed = [parse_config(config) for config in args.configs]
    configs = [f"{architecture}:{count}" for architecture, count in parsed]
    if len(configs) != len(set(configs)):
        raise ValueError("Each architecture and agent count can appear only once.")
    if BASELINE not in configs:
        configs.insert(0, BASELINE)
        parsed.insert(0, ("single_agent", 1))
    if args.token_budget:
        too_many_calls = [
            name for name, (architecture, count) in zip(configs, parsed)
            if args.token_budget < calls_per_task(architecture, count, args.rounds) * 64
        ]
        if too_many_calls:
            raise ValueError(
                "--token-budget must allow at least 64 completion tokens per call for: "
                + ", ".join(too_many_calls)
            )
    return configs


def run(args) -> list[dict]:
    questions = LOADERS[args.dataset](args.n, args.seed)
    dataset = fingerprint(args.dataset)
    run_id = f"{args.dataset}_{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}_{uuid.uuid4().hex[:8]}"
    created_at = datetime.now(timezone.utc).isoformat()
    rows = []
    out_path = RESULTS_DIR / f"{run_id}.jsonl"
    RESULTS_DIR.mkdir(exist_ok=True)
    print(
        f"Model: {model_name()} | dataset: {args.dataset} | questions: {len(questions)} "
        f"| run: {run_id} | out: {out_path}"
    )

    with out_path.open("w") as f:
        for cfg in args.configs:
            arch, n_agents = parse_config(cfg)
            calls = calls_per_task(arch, n_agents, args.rounds)
            max_tokens = max(64, args.token_budget // calls) if args.token_budget else args.max_tokens
            for q in questions:
                row = {
                       "run_id": run_id, "created_at": created_at, "dataset": args.dataset,
                       "dataset_sha256": dataset["sha256"], "dataset_rows": dataset["rows"],
                       "seed": args.seed, "model": model_name(),
                       "mode": "output_cap" if args.token_budget else "total_budget" if args.total_budget else "normal",
                       "total_budget": args.total_budget or None,
                       "config": cfg, "architecture": arch, "num_agents": n_agents, "rounds": args.rounds,
                       "qid": q["id"], "group": q.get("group"), "gold": q["answer"], "max_tokens_per_call": max_tokens,
                }
                start = time.time()
                try:
                    res = run_agent_test(arch, q["prompt"], num_agents=n_agents, rounds=args.rounds,
                                         max_tokens=max_tokens, total_budget=args.total_budget)
                    row.update(pred=res.final_answer, correct=res.final_answer == q["answer"], trace=res.trace,
                               calls=res.usage.calls, input_tokens=res.usage.input_tokens,
                               output_tokens=res.usage.output_tokens, tokens=res.usage.total_tokens,
                               cost=res.usage.cost)
                except Exception as e:  # recorded and excluded from accuracy, never counted as a model answer
                    row.update(error=f"{type(e).__name__}: {e}", correct=None)
                row["latency_s"] = time.time() - start
                f.write(json.dumps(row) + "\n")
                f.flush()
                rows.append(row)
            done = [r for r in rows if r["config"] == cfg and r["correct"] is not None]
            acc = sum(r["correct"] for r in done) / max(len(done), 1)
            print(f"  {cfg:<22} acc={acc:.1%}  ({len(done)}/{len(questions)} ok)")
    return rows


def summarize(rows: list[dict], configs: list[str]) -> list[dict]:
    by_cfg = {c: {r["qid"]: r for r in rows if r["config"] == c} for c in configs}
    base = by_cfg.get(BASELINE, {})
    summary = []
    for cfg in configs:
        ok = [r for r in by_cfg[cfg].values() if r["correct"] is not None]
        if not ok:
            continue
        n = len(ok)
        acc = sum(r["correct"] for r in ok) / n
        mean = lambda k: sum(r[k] for r in ok) / n  # noqa: E731
        ci95_low, ci95_high = wilson_interval(sum(r["correct"] for r in ok), n)
        s = {
            "config": cfg, "n": n, "errors": len(by_cfg[cfg]) - n,
            "accuracy": acc, "ci95_low": ci95_low, "ci95_high": ci95_high,
            "mean_calls": mean("calls"), "mean_tokens": mean("tokens"),
            "mean_input_tokens": mean("input_tokens"), "mean_output_tokens": mean("output_tokens"),
            "mean_latency_s": mean("latency_s"), "mean_cost": mean("cost"),
        }
        # Paired comparison against the single-agent baseline on questions both answered.
        paired = [(base[q], r) for q, r in by_cfg[cfg].items()
                  if q in base and base[q]["correct"] is not None and r["correct"] is not None]
        if cfg != BASELINE:
            b_acc = sum(b["correct"] for b, _ in paired) / len(paired) if paired else None
            m_acc = sum(r["correct"] for _, r in paired) / len(paired) if paired else None
            extra_agents = parse_config(cfg)[1] - 1
            extra_tokens = (sum(r["tokens"] - b["tokens"] for b, r in paired) / len(paired)
                            if paired else 0)
            s.update(
                paired_n=len(paired), delta_acc=m_acc - b_acc if paired else None,
                delta_acc_per_extra_agent=(m_acc - b_acc) / extra_agents if paired and extra_agents else None,
                delta_acc_per_extra_1k_tokens=(m_acc - b_acc) / (extra_tokens / 1000) if extra_tokens > 0 else None,
                # Failure analysis: where collaboration hurt vs. helped relative to the single agent.
                lost=sum(b["correct"] and not r["correct"] for b, r in paired),
                gained=sum(r["correct"] and not b["correct"] for b, r in paired),
            )
        summary.append(s)
    return summary


def print_summary(summary: list[dict]) -> None:
    fmt = lambda v, p="{:.3f}": "-" if v is None else p.format(v)  # noqa: E731
    print(f"\n{'config':<22}{'acc':>7}{'95% CI':>19}{'calls':>7}{'tokens':>9}{'lat(s)':>8}{'cost($)':>10}"
          f"{'Δacc':>8}{'Δ/agent':>9}{'Δ/1k tok':>10}{'lost':>6}{'gained':>8}")
    for s in summary:
        ci = f"{s['ci95_low']:.1%}–{s['ci95_high']:.1%}" if s["ci95_low"] is not None else "-"
        print(f"{s['config']:<22}{s['accuracy']:>7.1%}{ci:>19}{s['mean_calls']:>7.1f}"
              f"{s['mean_tokens']:>9.0f}{s['mean_latency_s']:>8.1f}{s['mean_cost']:>10.5f}"
              f"{fmt(s.get('delta_acc'), '{:+.1%}'):>8}{fmt(s.get('delta_acc_per_extra_agent'), '{:+.2%}'):>9}"
              f"{fmt(s.get('delta_acc_per_extra_1k_tokens'), '{:+.2%}'):>10}"
              f"{fmt(s.get('lost'), '{}'):>6}{fmt(s.get('gained'), '{}'):>8}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dataset", choices=list(LOADERS), default="gsm8k")
    p.add_argument("--n", type=int, default=50, help="questions per config (same questions for all)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--configs", nargs="+", default=DEFAULT_CONFIGS, help="architecture:num_agents")
    p.add_argument("--rounds", type=int, default=1, help="debate rounds")
    p.add_argument("--max-tokens", type=int, default=1024, help="per-call completion cap (normal condition)")
    p.add_argument("--token-budget", type=int, default=0, help="per-task completion budget (output-only cap)")
    p.add_argument("--total-budget", type=int, default=0, help="per-task input+output token cap (equal total compute)")
    args = p.parse_args()

    if not llm_configured():
        raise SystemExit("LLM_API_KEY is not set; refusing to run experiments against the mock agent.")
    try:
        args.configs = validate_args(args)
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc

    rows = run(args)
    summary = summarize(rows, args.configs)
    print_summary(summary)

    run_id = rows[0]["run_id"]
    metadata = {key: rows[0][key] for key in (
        "run_id", "created_at", "dataset", "dataset_sha256", "dataset_rows", "seed", "model", "mode"
    )}
    metadata.update({
        "questions": args.n, "planned_model_calls": args.n * sum(
            calls_per_task(*parse_config(cfg), args.rounds) for cfg in args.configs
        ),
        "configs": args.configs, "rounds": args.rounds,
        "max_tokens": args.max_tokens if not args.token_budget else None,
        "output_budget": args.token_budget or None,
        "total_budget": args.total_budget or None,
    })
    summary_path = RESULTS_DIR / f"{run_id}_summary.json"
    summary_path.write_text(json.dumps({**metadata, "summaries": summary}, indent=2))
    with (RESULTS_DIR / f"{run_id}_summary.csv").open("w", newline="") as f:
        keys = sorted({k for s in summary for k in s}, key=lambda k: (k != "config", k))
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(summary)


if __name__ == "__main__":
    main()
