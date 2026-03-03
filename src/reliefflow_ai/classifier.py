from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import re

import joblib


HIGH_URGENCY_KEYWORDS = {
    "trapped",
    "bleeding",
    "unconscious",
    "not breathing",
    "collapsed",
    "fire",
    "critical",
    "severe",
    "urgent",
    "help now",
    "earthquake now",
}

MEDIUM_URGENCY_KEYWORDS = {
    "injured",
    "flooded",
    "no water",
    "no food",
    "stranded",
    "evacuate",
    "power outage",
    "blocked road",
}

LOW_URGENCY_KEYWORDS = {
    "request",
    "supplies needed tomorrow",
    "information",
    "update",
}

CATEGORY_KEYWORDS = {
    "medical": ["bleeding", "injured", "unconscious", "ambulance", "burn", "medicine", "doctor"],
    "rescue": ["trapped", "stuck", "rescue", "collapsed", "debris", "evacuate", "boat"],
    "food_water": ["hungry", "food", "water", "ration", "thirst", "drinking water"],
    "shelter": ["shelter", "homeless", "tent", "roof", "camp", "accommodation"],
    "infrastructure": ["bridge", "road", "power", "network", "electricity", "tower", "pipeline"],
}


@dataclass
class Prediction:
    category: str
    urgency_band: str
    urgency_score: float
    confidence: float
    rationale: str


class TriageClassifier:
    def __init__(self, artifact_dir: str | Path = "artifacts") -> None:
        artifact_path = Path(artifact_dir)
        self.category_model = None
        self.urgency_model = None

        category_path = artifact_path / "category_model.joblib"
        urgency_path = artifact_path / "urgency_model.joblib"
        if category_path.exists() and urgency_path.exists():
            self.category_model = joblib.load(category_path)
            self.urgency_model = joblib.load(urgency_path)

    @staticmethod
    def _normalize(text: str) -> str:
        return re.sub(r"\s+", " ", text.lower()).strip()

    def _heuristic_category(self, text: str) -> str:
        low = self._normalize(text)
        best_category = "other"
        best_hits = 0
        for category, keywords in CATEGORY_KEYWORDS.items():
            hits = sum(1 for k in keywords if k in low)
            if hits > best_hits:
                best_hits = hits
                best_category = category
        return best_category

    def _heuristic_urgency(self, text: str) -> tuple[float, str, float, str]:
        low = self._normalize(text)
        score = 20.0
        high_hits = [k for k in HIGH_URGENCY_KEYWORDS if k in low]
        medium_hits = [k for k in MEDIUM_URGENCY_KEYWORDS if k in low]
        low_hits = [k for k in LOW_URGENCY_KEYWORDS if k in low]

        score += min(55.0, 18.0 * len(high_hits))
        score += min(20.0, 8.0 * len(medium_hits))
        score -= min(15.0, 6.0 * len(low_hits))
        score += min(10.0, text.count("!") * 2.5)

        score = max(0.0, min(100.0, round(score, 2)))
        if score >= 70:
            band = "high"
        elif score >= 40:
            band = "medium"
        else:
            band = "low"

        keyword_hits = len(high_hits) + len(medium_hits)
        confidence = min(0.9, 0.55 + 0.06 * keyword_hits)
        rationale = (
            f"Matched urgency cues: {', '.join((high_hits + medium_hits)[:3]) or 'none detected'}; "
            f"exclamation_count={text.count('!')}."
        )
        return score, band, confidence, rationale

    def predict(self, text: str) -> Prediction:
        if self.category_model is not None and self.urgency_model is not None:
            category = str(self.category_model.predict([text])[0])
            category_proba = float(self.category_model.predict_proba([text])[0].max())
            urgency_band = str(self.urgency_model.predict([text])[0])
            urgency_proba = float(self.urgency_model.predict_proba([text])[0].max())

            baseline = {"low": 25.0, "medium": 55.0, "high": 85.0}
            urgency_score = baseline.get(urgency_band, 50.0) + (urgency_proba - 0.5) * 20.0
            urgency_score = max(0.0, min(100.0, round(urgency_score, 2)))
            confidence = round((category_proba + urgency_proba) / 2.0, 3)
            rationale = (
                f"Model inference with category_confidence={category_proba:.2f}, "
                f"urgency_confidence={urgency_proba:.2f}."
            )
            return Prediction(
                category=category,
                urgency_band=urgency_band,
                urgency_score=urgency_score,
                confidence=confidence,
                rationale=rationale,
            )

        category = self._heuristic_category(text)
        urgency_score, urgency_band, confidence, rationale = self._heuristic_urgency(text)
        return Prediction(
            category=category,
            urgency_band=urgency_band,
            urgency_score=urgency_score,
            confidence=round(confidence, 3),
            rationale=rationale,
        )
