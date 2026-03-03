from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from reliefflow_ai.models import MessageRequest
from reliefflow_ai.service import ReliefFlowService


def main() -> None:
    parser = argparse.ArgumentParser(description="Run scenario evaluation for ReliefFlow AI.")
    parser.add_argument("--cases", type=Path, default=Path("data/eval_cases.json"))
    parser.add_argument("--artifacts", type=str, default="artifacts")
    args = parser.parse_args()

    service = ReliefFlowService(artifact_dir=args.artifacts)
    cases = json.loads(args.cases.read_text(encoding="utf-8"))

    urgency_correct = 0
    category_correct = 0
    for case in cases:
        result = service.triage_message(MessageRequest(text=case["text"], source="eval"))
        urgency_correct += int(result.urgency_band == case["expected_urgency"])
        category_correct += int(result.category == case["expected_category"])

    total = len(cases)
    report = {
        "cases": total,
        "urgency_accuracy": round(urgency_correct / total, 4) if total else 0.0,
        "category_accuracy": round(category_correct / total, 4) if total else 0.0,
    }
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
