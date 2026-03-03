from __future__ import annotations

import json
from pathlib import Path

import typer

from .models import MessageRequest
from .service import ReliefFlowService


app = typer.Typer(add_completion=False, help="ReliefFlow AI CLI")


def _build_service(artifact_dir: str) -> ReliefFlowService:
    return ReliefFlowService(artifact_dir=artifact_dir)


@app.command("triage")
def triage_command(
    text: str = typer.Option(..., help="Emergency message text"),
    source: str = typer.Option("cli", help="Message source"),
    artifact_dir: str = typer.Option("artifacts", help="Path to trained model artifacts"),
) -> None:
    service = _build_service(artifact_dir)
    result = service.triage_message(MessageRequest(text=text, source=source))
    typer.echo(json.dumps(result.model_dump(), indent=2))


@app.command("triage-file")
def triage_file_command(
    json_path: Path = typer.Option(..., exists=True, dir_okay=False, help="JSON file with list of messages"),
    artifact_dir: str = typer.Option("artifacts", help="Path to trained model artifacts"),
) -> None:
    service = _build_service(artifact_dir)
    payload = json.loads(json_path.read_text(encoding="utf-8"))
    if not isinstance(payload, list):
        raise typer.BadParameter("JSON root must be a list of message objects")
    requests = [MessageRequest(**item) for item in payload]
    result = service.triage_batch(requests)
    typer.echo(json.dumps(result.model_dump(), indent=2))


def main() -> None:
    app()


if __name__ == "__main__":
    main()
