"""FastAPI app: POST /ask answers from the documents, GET / is a small chat page."""

from __future__ import annotations

import os
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from rag_demo.answer import answer_question
from rag_demo.chunking import load_documents
from rag_demo.retriever import Retriever, build_retriever

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MIN_SCORE = {"tfidf": 0.12, "embedding": 0.30}


class AskRequest(BaseModel):
    question: str = Field(min_length=3, max_length=500)


class SourceOut(BaseModel):
    file: str
    heading: str
    text: str
    score: float


class AskResponse(BaseModel):
    answer: str
    answered: bool
    mode: str
    retriever: str
    sources: list[SourceOut]


def create_app(
    docs_dir: str | Path | None = None,
    retriever: Retriever | None = None,
    min_score: float | None = None,
) -> FastAPI:
    """Build the app. Tests pass their own `retriever`; otherwise it is built at startup."""

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        if retriever is not None:
            app.state.retriever = retriever
            app.state.num_chunks = len(getattr(retriever, "chunks", []))
        else:
            folder = docs_dir or os.environ.get("RAG_DOCS_DIR") or ROOT / "docs"
            chunks = load_documents(folder)
            app.state.retriever = build_retriever(
                chunks, os.environ.get("RAG_RETRIEVER", "auto")
            )
            app.state.num_chunks = len(chunks)
        env_score = os.environ.get("RAG_MIN_SCORE")
        if min_score is not None:
            app.state.min_score = min_score
        elif env_score:
            app.state.min_score = float(env_score)
        else:
            app.state.min_score = DEFAULT_MIN_SCORE.get(app.state.retriever.name, 0.2)
        yield

    app = FastAPI(title="Document Q&A demo", lifespan=lifespan)

    @app.get("/health")
    def health() -> dict:
        return {
            "status": "ok",
            "retriever": app.state.retriever.name,
            "passages": app.state.num_chunks,
        }

    @app.post("/ask", response_model=AskResponse)
    def ask(body: AskRequest) -> AskResponse:
        result = answer_question(
            body.question.strip(), app.state.retriever, min_score=app.state.min_score
        )
        return AskResponse(
            answer=result.text,
            answered=result.answered,
            mode=result.mode,
            retriever=app.state.retriever.name,
            sources=[
                SourceOut(
                    file=h.chunk.source,
                    heading=h.chunk.heading,
                    text=h.chunk.body,
                    score=round(h.score, 3),
                )
                for h in result.sources
            ],
        )

    @app.get("/")
    def index() -> FileResponse:
        return FileResponse(ROOT / "static" / "index.html")

    return app
