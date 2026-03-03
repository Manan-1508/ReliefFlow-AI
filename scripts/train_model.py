from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline


def load_rows(path: Path) -> tuple[list[str], list[str], list[str]]:
    texts: list[str] = []
    urgencies: list[str] = []
    categories: list[str] = []
    with path.open("r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            texts.append(row["text"])
            urgencies.append(row["urgency"])
            categories.append(row["category"])
    return texts, urgencies, categories


def make_pipeline() -> Pipeline:
    return Pipeline(
        steps=[
            ("tfidf", TfidfVectorizer(stop_words="english", ngram_range=(1, 2), min_df=1)),
            ("clf", LogisticRegression(max_iter=1000, class_weight="balanced")),
        ]
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Train ReliefFlow AI models.")
    parser.add_argument("--data", type=Path, default=Path("data/train_messages.csv"))
    parser.add_argument("--out", type=Path, default=Path("artifacts"))
    parser.add_argument("--test-size", type=float, default=0.25)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    texts, urgencies, categories = load_rows(args.data)
    x_train, x_test, y_u_train, y_u_test, y_c_train, y_c_test = train_test_split(
        texts, urgencies, categories, test_size=args.test_size, random_state=args.seed
    )

    urgency_model = make_pipeline()
    category_model = make_pipeline()

    urgency_model.fit(x_train, y_u_train)
    category_model.fit(x_train, y_c_train)

    urgency_pred = urgency_model.predict(x_test)
    category_pred = category_model.predict(x_test)

    urgency_acc = float(accuracy_score(y_u_test, urgency_pred))
    category_acc = float(accuracy_score(y_c_test, category_pred))

    args.out.mkdir(parents=True, exist_ok=True)
    joblib.dump(urgency_model, args.out / "urgency_model.joblib")
    joblib.dump(category_model, args.out / "category_model.joblib")

    metrics = {
        "urgency_accuracy": round(urgency_acc, 4),
        "category_accuracy": round(category_acc, 4),
        "train_size": len(x_train),
        "test_size": len(x_test),
    }
    (args.out / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
