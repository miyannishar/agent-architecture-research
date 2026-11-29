"""Benchmark loaders. Each returns a seeded list of {"id", "prompt", "answer", "group"} with `answer` already
normalized; `group` is the breakdown label (GSM8K step bucket, MMLU-Pro category, BBH task).

Datasets are downloaded once into data/ and fingerprinted (SHA-256) for provenance.
"""
from __future__ import annotations

import hashlib
import json
import random
import re
import time
import urllib.error
import urllib.request
from pathlib import Path

from agents.architectures import normalize_answer

DATA_DIR = Path(__file__).parent / "data"
GSM8K_URL = "https://raw.githubusercontent.com/openai/grade-school-math/master/grade_school_math/data/test.jsonl"
MMLU_PRO_URL = ("https://datasets-server.huggingface.co/rows?dataset=TIGER-Lab/MMLU-Pro&config=default"
                "&split=test&offset={offset}&length=100")
BBH_URL = "https://raw.githubusercontent.com/suzgunmirac/BIG-Bench-Hard/main/bbh/{task}.json"
BBH_TASKS = (
    "boolean_expressions", "causal_judgement", "date_understanding", "disambiguation_qa", "dyck_languages",
    "formal_fallacies", "geometric_shapes", "hyperbaton", "logical_deduction_five_objects",
    "logical_deduction_seven_objects", "logical_deduction_three_objects", "movie_recommendation",
    "multistep_arithmetic_two", "navigate", "object_counting", "penguins_in_a_table",
    "reasoning_about_colored_objects", "ruin_names", "salient_translation_error_detection", "snarks",
    "sports_understanding", "temporal_sequences", "tracking_shuffled_objects_five_objects",
    "tracking_shuffled_objects_seven_objects", "tracking_shuffled_objects_three_objects", "web_of_lies",
    "word_sorting",
)
FILES = {"gsm8k": "gsm8k_test.jsonl", "mmlu_pro": "mmlu_pro_test.jsonl", "bbh": "bbh.jsonl"}


def _fetch_json(url: str, attempts: int = 8):
    req = urllib.request.Request(url, headers={"User-Agent": "agent-architecture-research"})
    for attempt in range(attempts):
        try:
            with urllib.request.urlopen(req, timeout=60) as resp:
                return json.load(resp)
        except urllib.error.HTTPError as e:
            # The Hugging Face rows API rate-limits the ~120 paged requests MMLU-Pro needs.
            if e.code not in (429, 500, 502, 503) or attempt == attempts - 1:
                raise
            time.sleep(min(2 ** attempt, 60))


def _download(dataset: str, path: Path) -> None:
    if dataset == "gsm8k":
        urllib.request.urlretrieve(GSM8K_URL, path)
        return
    if dataset == "mmlu_pro":
        rows, offset = [], 0
        while True:
            page = _fetch_json(MMLU_PRO_URL.format(offset=offset))
            rows += [r["row"] for r in page["rows"]]
            offset += 100
            if offset >= page["num_rows_total"]:
                break
        rows = [{k: r[k] for k in ("question_id", "question", "options", "answer", "category")} for r in rows]
    else:
        rows = [{"task": task, "input": ex["input"], "target": ex["target"]}
                for task in BBH_TASKS for ex in _fetch_json(BBH_URL.format(task=task))["examples"]]
    # Write only after a complete download so a partial file is never fingerprinted.
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))


def _rows(dataset: str) -> list[dict]:
    path = DATA_DIR / FILES[dataset]
    if not path.exists():
        DATA_DIR.mkdir(exist_ok=True)
        _download(dataset, path)
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def _sample(rows: list[dict], n: int, seed: int) -> list[tuple[int, dict]]:
    indexed = list(enumerate(rows))
    random.Random(seed).shuffle(indexed)
    return indexed[:n]


def gsm8k_steps_bucket(solution: str) -> str:
    """Difficulty proxy: calculator steps (`<<...>>`) in the reference solution."""
    steps = solution.count("<<")
    return "1-2 steps" if steps <= 2 else "3-4 steps" if steps <= 4 else "5+ steps"


def load_gsm8k(n: int, seed: int = 0) -> list[dict]:
    """Seeded random subset of the GSM8K test set, so every architecture sees the same questions."""
    return [
        {
            # Keep the source row index so results can be checked against this exact file.
            "id": source_id,
            "prompt": r["question"],
            "answer": normalize_answer(r["answer"].split("####")[-1].strip()),
            "group": gsm8k_steps_bucket(r["answer"]),
        }
        for source_id, r in _sample(_rows("gsm8k"), n, seed)
    ]


def answer_line(what: str) -> str:
    # Restate the shared 'Final answer:' format: a bare format hint makes the model drop the marker grading needs.
    return f"\n\nFinish with a last line of the form 'Final answer: <answer>', where <answer> is {what}."


def mmlu_pro_question(r: dict) -> dict:
    options = "\n".join(f"({chr(65 + i)}) {opt}" for i, opt in enumerate(r["options"]))
    return {
        "id": r["question_id"],
        "prompt": f"{r['question']}\n\nOptions:\n{options}{answer_line('the letter of the correct option, e.g. (A)')}",
        "answer": normalize_answer(r["answer"]),
        "group": r["category"],
    }


def load_mmlu_pro(n: int, seed: int = 0) -> list[dict]:
    """Seeded subset of MMLU-Pro (TIGER-Lab, test split): up to 10 options, graded by option letter."""
    return [mmlu_pro_question(r) for _, r in _sample(_rows("mmlu_pro"), n, seed)]


_LETTER = re.compile(r"\([A-Z]\)")


def bbh_format_hints(rows: list[dict]) -> dict[str, str]:
    """BBH answers differ per task (option letters, True/False, numbers, sequences): tell the model which."""
    targets: dict[str, set] = {}
    for r in rows:
        targets.setdefault(r["task"], set()).add(r["target"])
    hints = {}
    for task, ts in targets.items():
        letters = [r["target"] for r in rows if r["task"] == task]
        if sum(bool(_LETTER.fullmatch(t)) for t in letters) >= 0.9 * len(letters):
            hints[task] = "the option letter, e.g. (A)"
        elif len(ts) <= 4:
            hints[task] = f"exactly one of: {', '.join(sorted(ts))}"
        elif all(re.fullmatch(r"-?\d+", t) for t in ts):
            hints[task] = "a single integer"
        else:
            hints[task] = "the answer in exactly the requested form, with items separated by single spaces"
    return hints


def bbh_target(r: dict, hint: str) -> str | None:
    """Normalized answer. A few BBH multiple-choice targets are option text ('Monsters, Inc'); map them to
    their letter. Returns None for the 3 source items whose options were split on commas, so the labeled
    answer is not an option; those are excluded."""
    if "letter" not in hint or _LETTER.fullmatch(r["target"]):
        return normalize_answer(r["target"])
    m = re.search(r"\(([A-Z])\) " + re.escape(r["target"]) + r"\s*$", r["input"], re.MULTILINE | re.IGNORECASE)
    return m.group(1) if m else None


def load_bbh(n: int, seed: int = 0) -> list[dict]:
    """Seeded subset of BIG-Bench Hard (all 27 tasks pooled), zero-shot with a per-task answer-format hint.
    IDs keep the source row index ('task/row')."""
    rows = _rows("bbh")
    hints = bbh_format_hints(rows)
    gradable = [(i, r, a) for i, r in enumerate(rows) if (a := bbh_target(r, hints[r["task"]])) is not None]
    random.Random(seed).shuffle(gradable)
    return [
        {"id": f"{r['task']}/{i}", "prompt": f"{r['input']}{answer_line(hints[r['task']])}", "answer": a, "group": r["task"]}
        for i, r, a in gradable[:n]
    ]


def fingerprint(dataset: str) -> dict:
    """Return the local dataset identity for experiment provenance."""
    rows = _rows(dataset)  # downloads on first use, so the hash is of the exact bytes the loaders read
    digest = hashlib.sha256((DATA_DIR / FILES[dataset]).read_bytes()).hexdigest()
    name = "gsm8k_test" if dataset == "gsm8k" else f"{dataset}_test"
    return {"name": name, "sha256": digest, "rows": len(rows)}


def gsm8k_fingerprint() -> dict:
    return fingerprint("gsm8k")


LOADERS = {"gsm8k": load_gsm8k, "mmlu_pro": load_mmlu_pro, "bbh": load_bbh}
