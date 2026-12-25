"""Re-score the saved answers in eval/results.csv with the current scoring rules. No model calls.

Run:  python -m src.rescore
"""
import csv
import json
from pathlib import Path

from src.scoring import is_correct

EVAL = Path(__file__).resolve().parent.parent / "eval"


def run():
    tests = {t["id"]: t for t in json.loads((EVAL / "test_set.json").read_text(encoding="utf-8"))}
    with open(EVAL / "results.csv", newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        r["correct"] = is_correct(tests[r["id"]], r["answer"], r["escalated"] == "True")
    answerable = [r for r in rows if tests[r["id"]]["answerable"]]

    metrics = json.loads((EVAL / "metrics.json").read_text(encoding="utf-8"))
    metrics["answer_accuracy"] = sum(r["correct"] for r in answerable) / len(answerable)
    metrics["task_completion"] = sum(r["correct"] for r in rows) / len(rows)

    with open(EVAL / "results.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    (EVAL / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    print(f"answer accuracy {metrics['answer_accuracy']:.1%}, task completion {metrics['task_completion']:.1%}")
    return metrics


if __name__ == "__main__":
    run()
