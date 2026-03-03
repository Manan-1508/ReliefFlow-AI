import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))

from reliefflow_ai.classifier import TriageClassifier


def test_heuristic_high_urgency_detection() -> None:
    clf = TriageClassifier(artifact_dir="no_artifacts")
    pred = clf.predict("Help now, two people are trapped and one is bleeding heavily!")
    assert pred.urgency_band == "high"
    assert pred.urgency_score >= 70


def test_heuristic_category_detection() -> None:
    clf = TriageClassifier(artifact_dir="no_artifacts")
    pred = clf.predict("Need food and drinking water at camp zone")
    assert pred.category == "food_water"
