from __future__ import annotations

from .classifier import TriageClassifier
from .dedup import cluster_similar_messages
from .models import BatchResponse, ClusterSummary, MessageRequest, TriageResult


ACTION_MAP = {
    ("medical", "high"): "Dispatch ambulance and nearest medical volunteer immediately.",
    ("medical", "medium"): "Route to mobile clinic queue within 30 minutes.",
    ("rescue", "high"): "Dispatch search-and-rescue team with extraction equipment now.",
    ("rescue", "medium"): "Add to rescue queue and verify location with follow-up call.",
    ("food_water", "high"): "Prioritize emergency hydration and ration delivery in next dispatch.",
    ("food_water", "medium"): "Include in scheduled relief supply route.",
    ("shelter", "high"): "Assign temporary shelter placement urgently.",
    ("shelter", "medium"): "Queue for next shelter allocation window.",
    ("infrastructure", "high"): "Escalate to municipal emergency engineering response.",
    ("infrastructure", "medium"): "Log for rapid assessment team follow-up.",
}


class ReliefFlowService:
    def __init__(self, artifact_dir: str = "artifacts") -> None:
        self.classifier = TriageClassifier(artifact_dir=artifact_dir)

    @staticmethod
    def _suggested_action(category: str, urgency_band: str) -> str:
        return ACTION_MAP.get((category, urgency_band), "Queue for human review and manual dispatch decision.")

    def triage_message(self, message: MessageRequest) -> TriageResult:
        pred = self.classifier.predict(message.text)
        return TriageResult(
            text=message.text,
            source=message.source,
            category=pred.category,  # type: ignore[arg-type]
            urgency_score=pred.urgency_score,
            urgency_band=pred.urgency_band,  # type: ignore[arg-type]
            confidence=pred.confidence,
            suggested_action=self._suggested_action(pred.category, pred.urgency_band),
            rationale=pred.rationale,
            cluster_id=-1,
        )

    def triage_batch(self, messages: list[MessageRequest]) -> BatchResponse:
        results = [self.triage_message(m) for m in messages]
        texts = [r.text for r in results]
        cluster_ids, cluster_info = cluster_similar_messages(texts)

        for result, cid in zip(results, cluster_ids):
            result.cluster_id = cid

        results = sorted(results, key=lambda x: (x.urgency_score, x.confidence), reverse=True)
        clusters = [
            ClusterSummary(
                cluster_id=c.cluster_id,
                count=len(c.member_indices),
                representative_text=texts[c.representative_index],
            )
            for c in cluster_info
        ]
        return BatchResponse(queue=results, clusters=clusters)
