import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))

from reliefflow_ai.models import MessageRequest
from reliefflow_ai.service import ReliefFlowService


def test_batch_queue_prioritization_and_clustering() -> None:
    service = ReliefFlowService(artifact_dir="no_artifacts")
    messages = [
        MessageRequest(text="Need ambulance now patient unconscious and bleeding", source="a"),
        MessageRequest(text="Family trapped on rooftop flood water rising", source="b"),
        MessageRequest(text="Family trapped on rooftop due to rising flood water", source="c"),
        MessageRequest(text="Request update on relief timings", source="d"),
    ]

    response = service.triage_batch(messages)
    assert len(response.queue) == 4
    assert response.queue[0].urgency_score >= response.queue[-1].urgency_score
    assert any(cluster.count > 1 for cluster in response.clusters)
