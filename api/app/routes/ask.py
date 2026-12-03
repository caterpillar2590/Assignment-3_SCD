"""POST /api/ask. The Ingress sends /api/* here unchanged, so the prefix stays."""

from __future__ import annotations

from fastapi import APIRouter, Request

from ..schemas import AskRequest, AskResponse, RetrieveResponse, RetrievedRef
from ..services.answer import answer_question
from ..services.guardrail import check_query
from ..services.reranker import rerank

router = APIRouter(prefix="/api")


@router.post("/ask", response_model=AskResponse)
def ask(body: AskRequest, request: Request) -> AskResponse:
    state = request.app.state
    return answer_question(
        body.question,
        state.retriever,
        state.provider,
        state.settings,
        cache=getattr(state, "cache", None),
    )


@router.post("/retrieve", response_model=RetrieveResponse)
def retrieve_only(body: AskRequest, request: Request) -> RetrieveResponse:
    """Retrieval + reranking without LLM generation (for component-level noise tests)."""
    state = request.app.state
    settings = state.settings
    cleaned, _, blocked = check_query(body.question, settings.guardrail_enabled)
    if blocked:
        return RetrieveResponse(retrieved=[], reranked_order=[])
    k_fetch = max(settings.top_k, settings.rerank_pool) if settings.reranker != "none" else settings.top_k
    raw = state.retriever.retrieve(cleaned, k=k_fetch)
    passages, order = rerank(cleaned, raw, settings.reranker, settings.top_k)
    return RetrieveResponse(
        retrieved=[
            RetrievedRef(
                chunk_id=p.chunk_id,
                source=p.source,
                section=p.section,
                page=p.page,
                doc_version=p.doc_version,
                score=p.score,
            )
            for p in passages
        ],
        reranked_order=order,
    )
