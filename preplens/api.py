"""FastAPI service.

Run locally:  uvicorn preplens.api:app --reload
Docs UI:      http://localhost:8000/docs
"""

from __future__ import annotations

from fastapi import Depends, FastAPI, HTTPException

from preplens import __version__
from preplens.factory import build_pipeline
from preplens.pipeline import GenerationError, PrepLensPipeline
from preplens.schemas import BriefRequest, BriefResponse, Mode

app = FastAPI(
    title="PrepLens API",
    version=__version__,
    description="Source-cited UPSC/UPPCS topic briefs with exam tricks and traps.",
)

_pipeline: PrepLensPipeline | None = None


def get_pipeline() -> PrepLensPipeline:
    """Build the pipeline on first use, so /health works even before the API key is set."""
    global _pipeline
    if _pipeline is None:
        try:
            _pipeline = build_pipeline()
        except Exception as exc:  # missing API key, bad prompt version, unreadable store
            raise HTTPException(status_code=503, detail=f"PrepLens is not configured: {exc}") from exc
    return _pipeline


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok", "version": __version__}


@app.get("/modes")
def modes() -> list[str]:
    return [mode.value for mode in Mode]


@app.post("/brief", response_model=BriefResponse)
def create_brief(request: BriefRequest, pipeline: PrepLensPipeline = Depends(get_pipeline)):
    try:
        return pipeline.generate(request)
    except GenerationError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc
