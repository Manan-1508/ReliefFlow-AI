from __future__ import annotations

from fastapi import FastAPI
import uvicorn

from .models import BatchRequest, BatchResponse, MessageRequest, TriageResult
from .service import ReliefFlowService


app = FastAPI(title="ReliefFlow AI", version="0.1.0")
service = ReliefFlowService()


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/triage", response_model=TriageResult)
def triage(request: MessageRequest) -> TriageResult:
    return service.triage_message(request)


@app.post("/triage-batch", response_model=BatchResponse)
def triage_batch(request: BatchRequest) -> BatchResponse:
    return service.triage_batch(request.messages)


def run() -> None:
    uvicorn.run("reliefflow_ai.api:app", host="127.0.0.1", port=8000, reload=False)


if __name__ == "__main__":
    run()
