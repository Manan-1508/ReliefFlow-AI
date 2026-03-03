# ReliefFlow AI

AI-powered disaster-response assistant that converts raw emergency messages into a prioritized action queue.

This project is designed for practical use by student volunteer teams, NGOs, and campus emergency cells that receive many reports and need to decide what to respond to first.

## 30-Second Project Summary

When a disaster happens, people send messages like "building collapsed, two people trapped."  
ReliefFlow AI reads each message and predicts:

- **Category**: `medical`, `rescue`, `food_water`, `shelter`, `infrastructure`, `other`
- **Urgency**: `high`, `medium`, `low`
- **Action suggestion**: what responders should do next

For batch inputs, it also groups near-duplicate reports to reduce redundant dispatches.

## Why This Matters

- Reduces triage time when incoming messages are high volume.
- Makes prioritization consistent instead of fully manual.
- Gives a transparent reason (`rationale`) with every prediction.
- Keeps human-in-the-loop control while speeding up first response decisions.

## How It Works

1. `TfidfVectorizer + LogisticRegression` models predict category and urgency.
2. If model artifacts are missing, heuristic fallback rules still produce useful outputs.
3. Urgency score is converted into `high / medium / low`.
4. Similar messages are clustered with cosine similarity to identify duplicates.
5. Final queue is sorted by urgency score and confidence.

## Real Example

Input:

```text
Building collapsed, two people trapped and one is bleeding
```

Output:

```json
{
  "category": "rescue",
  "urgency_band": "high",
  "urgency_score": 84.57,
  "suggested_action": "Dispatch search-and-rescue team with extraction equipment now."
}
```

## Current Results (From This Repo)

Training split metrics (`artifacts/metrics.json`):

- Urgency accuracy: `72.73%`
- Category accuracy: `36.36%`

Scenario evaluation (`data/eval_cases.json`, 18 cases):

- Urgency accuracy: `72.22%`
- Category accuracy: `83.33%`

These numbers are from a small starter dataset and are intended as a baseline for iteration.

## Project Layout

```text
src/reliefflow_ai/
  classifier.py    # urgency/category model + heuristic fallback
  dedup.py         # duplicate report clustering via text similarity
  models.py        # API/CLI schemas
  service.py       # triage orchestration and action queue
  api.py           # FastAPI app
  cli.py           # command-line interface
scripts/
  train_model.py   # trains urgency and category classifiers
  run_eval.py      # runs scenario-based evaluation
data/
  train_messages.csv
  eval_cases.json
examples/
  messages.json
tests/
  test_classifier.py
  test_service.py
```

## Quick Start

```bash
python -m venv .venv
. .venv/Scripts/activate  # PowerShell: .venv\Scripts\Activate.ps1
python -m pip install -e .
```

## Run It

Train models:

```bash
python scripts/train_model.py --data data/train_messages.csv --out artifacts
```

Single message triage:

```bash
reliefflow triage --text "Building collapsed, two people trapped under debris"
```

Batch triage:

```bash
reliefflow triage-file --json-path examples/messages.json
```

API:

```bash
reliefflow-api
```

API docs: `http://127.0.0.1:8000/docs`  
Health check: `http://127.0.0.1:8000/health`

## Evaluate

```bash
python scripts/run_eval.py --cases data/eval_cases.json
```

## Tests

```bash
python -m pytest -q
```
