"""Full RAG query pipeline with cache, reranking, guardrails, validation, metrics, and D1 traces."""

from __future__ import annotations

import logging
import time
import uuid
from typing import Any

from ..config import Settings
from ..logjson import request_id_var
from ..providers.llm.base import LLMProvider
from ..retrieval.base import Retriever
from ..routes import metrics
from ..schemas import Answer, AskResponse, Citation, Passage, RetrievedRef
from .cache import SemanticCache
from .guardrail import check_query, sanitize_passages, verify_citations
from .prompts import build_messages
from .reranker import rerank
from .tracer import emit_trace, utc_timestamp

log = logging.getLogger("rahbar.answer")


def _ms(elapsed_s: float) -> float:
    return round(elapsed_s * 1000.0, 2)


def _record_stage(stage: str, elapsed_s: float) -> float:
    metrics.STAGE_LATENCY.labels(stage=stage).observe(elapsed_s)
    return _ms(elapsed_s)


def answer_question(
    question: str,
    retriever: Retriever,
    provider: LLMProvider,
    settings: Settings,
    cache: SemanticCache | None = None,
) -> AskResponse:
    t_total_start = time.perf_counter()
    trace_id = request_id_var.get()
    if not trace_id or trace_id == "-":
        trace_id = uuid.uuid4().hex

    latency_ms: dict[str, float] = {
        "cache_lookup": 0.0,
        "embed": 0.0,
        "retrieve": 0.0,
        "rerank": 0.0,
        "guardrail": 0.0,
        "generate": 0.0,
        "validate": 0.0,
        "total": 0.0,
    }
    guardrail_actions: list[dict[str, Any]] = []
    rewritten_query = question
    collection_version = "stub"

    if hasattr(retriever, "collection_info"):
        try:
            collection_version = str(retriever.collection_info().get("index_version", "unknown"))
        except Exception:
            collection_version = "unknown"

    # 1. Query-level injection guardrail
    t0 = time.perf_counter()
    cleaned_question, q_actions, blocked_query = check_query(question, settings.guardrail_enabled)
    guardrail_actions.extend(q_actions)
    for act in q_actions:
        metrics.INJECTION_FLAGGED.labels(target="query").inc()
    latency_ms["guardrail"] += _record_stage("guardrail", time.perf_counter() - t0)

    if blocked_query:
        ans = Answer(
            reasoning="Query blocked by prompt-injection guardrail.",
            answer="I cannot process requests that attempt to override system instructions.",
            citations=[],
            answered_from_context=False,
            confidence="low",
        )
        metrics.ABSTENTIONS.labels(reason="query_injection").inc()
        latency_ms["total"] = _record_stage("total", time.perf_counter() - t_total_start)
        emit_trace(
            {
                "record_type": "rag_trace",
                "trace_id": trace_id,
                "timestamp": utc_timestamp(),
                "user_query": question,
                "rewritten_query": rewritten_query,
                "embedding_model": settings.embed_model,
                "embedding_version": settings.embed_version,
                "collection_name": settings.collection,
                "collection_version": collection_version,
                "pipeline_version": settings.pipeline_version,
                "retrieved_chunks": [],
                "filters_applied": {"superseded": False},
                "reranked_order": [],
                "prompt_hash": "",
                "prompt": "",
                "context": "",
                "model": settings.llm_model,
                "parameters": {
                    "llm_provider": settings.llm_provider,
                    "retriever": retriever.name,
                    "temperature": settings.temperature,
                    "top_k": settings.top_k,
                    "reranker": settings.reranker,
                    "relevance_floor": settings.relevance_floor,
                    "prompt_template": settings.prompt_template,
                    "seed": settings.llm_seed,
                },
                "response": {
                    "answer": ans.answer,
                    "answered_from_context": ans.answered_from_context,
                    "confidence": ans.confidence,
                },
                "citations": [],
                "guardrail_actions": guardrail_actions,
                "latency_ms": latency_ms,
                "cache_hit": False,
            },
            settings.trace_log_path,
        )
        return AskResponse(
            request_id=trace_id,
            answer=ans.answer,
            citations=[],
            answered_from_context=False,
            confidence="low",
            retrieved=[],
            provider=provider.name,
        )

    # 2. Embed query (when ChromaRetriever is active)
    query_vec: list[float] | None = None
    if hasattr(retriever, "embed_query"):
        t0 = time.perf_counter()
        query_vec, rewritten_query = retriever.embed_query(cleaned_question)
        latency_ms["embed"] = _record_stage("embed", time.perf_counter() - t0)
    elif hasattr(retriever, "rewrite_query"):
        rewritten_query = retriever.rewrite_query(cleaned_question)

    # 3. Semantic cache lookup
    cache_hit = False
    if cache is not None and settings.cache_enabled and retriever.name != "stub":
        t0 = time.perf_counter()
        cached = cache.lookup(cleaned_question, query_vec, collection_version)
        latency_ms["cache_lookup"] = _record_stage("cache_lookup", time.perf_counter() - t0)
        if cached is not None:
            cache_hit = True
            metrics.CACHE_LOOKUPS.labels(result="hit").inc()
            cached_retrieved = [RetrievedRef(**r) for r in cached["retrieved"]]
            if cached_retrieved:
                metrics.TOP1_SIMILARITY.observe(cached_retrieved[0].score)
            if not cached["answered_from_context"]:
                metrics.ABSTENTIONS.labels(reason="cached").inc()
            latency_ms["total"] = _record_stage("total", time.perf_counter() - t_total_start)
            emit_trace(
                {
                    "record_type": "rag_trace",
                    "trace_id": trace_id,
                    "timestamp": utc_timestamp(),
                    "user_query": question,
                    "rewritten_query": rewritten_query,
                    "embedding_model": settings.embed_model,
                    "embedding_version": settings.embed_version,
                    "collection_name": settings.collection,
                    "collection_version": collection_version,
                    "pipeline_version": settings.pipeline_version,
                    "retrieved_chunks": [
                        {
                            "chunk_id": r.chunk_id,
                            "doc_id": r.source,
                            "doc_version": r.doc_version,
                            "section": r.section,
                            "page": r.page,
                            "score": r.score,
                        }
                        for r in cached_retrieved
                    ],
                    "filters_applied": {"superseded": False},
                    "reranked_order": [r.chunk_id for r in cached_retrieved],
                    "prompt_hash": cached.get("prompt_hash", ""),
                    "prompt": cached.get("prompt", ""),
                    "context": cached.get("context", ""),
                    "model": settings.llm_model,
                    "parameters": {
                        "llm_provider": settings.llm_provider,
                        "retriever": retriever.name,
                        "temperature": settings.temperature,
                        "top_k": settings.top_k,
                        "reranker": settings.reranker,
                        "relevance_floor": settings.relevance_floor,
                        "prompt_template": settings.prompt_template,
                        "seed": settings.llm_seed,
                    },
                    "response": {
                        "answer": cached["answer"],
                        "answered_from_context": cached["answered_from_context"],
                        "confidence": cached["confidence"],
                    },
                    "citations": cached["citations"],
                    "guardrail_actions": guardrail_actions,
                    "latency_ms": latency_ms,
                    "cache_hit": True,
                },
                settings.trace_log_path,
            )
            return AskResponse(
                request_id=trace_id,
                answer=cached["answer"],
                citations=[Citation(**c) for c in cached["citations"]],
                answered_from_context=bool(cached["answered_from_context"]),
                confidence=cached["confidence"],
                retrieved=cached_retrieved,
                provider=provider.name,
            )
        metrics.CACHE_LOOKUPS.labels(result="miss").inc()
    else:
        metrics.CACHE_LOOKUPS.labels(result="bypass").inc()

    # 4. Retrieve
    k_fetch = max(settings.top_k, settings.rerank_pool) if settings.reranker != "none" else settings.top_k
    t0 = time.perf_counter()
    if query_vec is not None and hasattr(retriever, "retrieve_by_vector"):
        raw_passages: list[Passage] = retriever.retrieve_by_vector(query_vec, k=k_fetch)
    else:
        raw_passages = retriever.retrieve(cleaned_question, k=k_fetch)
    latency_ms["retrieve"] = _record_stage("retrieve", time.perf_counter() - t0)

    # 5. Rerank
    t0 = time.perf_counter()
    passages, reranked_order = rerank(cleaned_question, raw_passages, settings.reranker, settings.top_k)
    latency_ms["rerank"] = _record_stage("rerank", time.perf_counter() - t0)

    if passages:
        metrics.TOP1_SIMILARITY.observe(max(p.score for p in passages))

    # 6. Passage guardrail + relevance floor
    t0 = time.perf_counter()
    sanitized_passages, p_actions = sanitize_passages(passages, settings.guardrail_enabled)
    guardrail_actions.extend(p_actions)
    for _ in p_actions:
        metrics.INJECTION_FLAGGED.labels(target="passage").inc()

    top_score = max((p.score for p in sanitized_passages), default=0.0)
    below_floor = (retriever.name != "stub") and (not sanitized_passages or top_score < settings.relevance_floor)
    if below_floor:
        guardrail_actions.append(
            {
                "rail": "relevance_floor",
                "target": "retrieval",
                "action": "abstained_below_floor",
                "top_score": round(top_score, 4),
                "floor": settings.relevance_floor,
            }
        )
    latency_ms["guardrail"] = round(
        latency_ms["guardrail"] + _record_stage("guardrail", time.perf_counter() - t0), 2
    )

    # 7. Generate (or abstain on relevance floor)
    context_text = ""
    full_prompt = ""
    prompt_hash = ""
    if below_floor:
        _, context_text, full_prompt, prompt_hash = build_messages(
            cleaned_question, sanitized_passages, settings.prompt_template
        )
        ans = Answer(
            reasoning=f"Top retrieval score {top_score:.4f} is below relevance floor {settings.relevance_floor}.",
            answer="I do not have enough relevant information in the indexed documents to answer that question.",
            citations=[],
            answered_from_context=False,
            confidence="low",
        )
        metrics.ABSTENTIONS.labels(reason="relevance_floor").inc()
    else:
        t0 = time.perf_counter()
        if hasattr(provider, "generate_with_trace"):
            ans, context_text, full_prompt, prompt_hash, gen_notes = provider.generate_with_trace(
                cleaned_question, sanitized_passages
            )
            guardrail_actions.extend(gen_notes)
        else:
            _, context_text, full_prompt, prompt_hash = build_messages(
                cleaned_question, sanitized_passages, settings.prompt_template
            )
            ans = provider.generate(cleaned_question, sanitized_passages)
        latency_ms["generate"] = _record_stage("generate", time.perf_counter() - t0)

    # 8. Post-generation citation & abstention validation
    t0 = time.perf_counter()
    valid_citations, cit_actions = verify_citations(ans.citations, sanitized_passages)
    guardrail_actions.extend(cit_actions)
    if cit_actions:
        metrics.CITATION_DROPPED.inc(len(ans.citations) - len(valid_citations))

    answered_from_context = ans.answered_from_context
    final_answer = ans.answer
    if answered_from_context and not valid_citations and sanitized_passages:
        # If the model forgot citations while answering, ground only if stub/valid; otherwise abstain if all citations were fabricated
        if cit_actions:
            answered_from_context = False
            final_answer = "I could not verify grounded citations in the retrieved context for this question."
            guardrail_actions.append(
                {
                    "rail": "citation_grounding",
                    "target": "response",
                    "action": "abstained_no_valid_citations",
                }
            )
    if not answered_from_context:
        valid_citations = []
        if not below_floor:
            metrics.ABSTENTIONS.labels(reason="model_abstained").inc()
    latency_ms["validate"] = _record_stage("validate", time.perf_counter() - t0)

    retrieved_refs = [
        RetrievedRef(
            chunk_id=p.chunk_id,
            source=p.source,
            section=p.section,
            page=p.page,
            doc_version=p.doc_version,
            score=p.score,
        )
        for p in passages
    ]

    # Store in semantic cache (skip caching if query had an injection attempt)
    if cache is not None and settings.cache_enabled and retriever.name != "stub" and not q_actions:
        cache.store(
            cleaned_question,
            query_vec,
            collection_version,
            {
                "answer": final_answer,
                "citations": [c.model_dump() for c in valid_citations],
                "answered_from_context": answered_from_context,
                "confidence": ans.confidence,
                "retrieved": [r.model_dump() for r in retrieved_refs],
                "prompt": full_prompt,
                "prompt_hash": prompt_hash,
                "context": context_text,
            },
        )

    latency_ms["total"] = _record_stage("total", time.perf_counter() - t_total_start)

    emit_trace(
        {
            "record_type": "rag_trace",
            "trace_id": trace_id,
            "timestamp": utc_timestamp(),
            "user_query": question,
            "rewritten_query": rewritten_query,
            "embedding_model": settings.embed_model,
            "embedding_version": settings.embed_version,
            "collection_name": settings.collection,
            "collection_version": collection_version,
            "pipeline_version": settings.pipeline_version,
            "retrieved_chunks": [
                {
                    "chunk_id": p.chunk_id,
                    "doc_id": p.source,
                    "doc_version": p.doc_version,
                    "section": p.section,
                    "page": p.page,
                    "score": p.score,
                }
                for p in passages
            ],
            "filters_applied": {"superseded": False},
            "reranked_order": reranked_order,
            "prompt_hash": prompt_hash,
            "prompt": full_prompt,
            "context": context_text,
            "model": settings.llm_model,
            "parameters": {
                "llm_provider": settings.llm_provider,
                "retriever": retriever.name,
                "temperature": settings.temperature,
                "top_k": settings.top_k,
                "reranker": settings.reranker,
                "relevance_floor": settings.relevance_floor,
                "prompt_template": settings.prompt_template,
                "seed": settings.llm_seed,
            },
            "response": {
                "answer": final_answer,
                "answered_from_context": answered_from_context,
                "confidence": ans.confidence,
            },
            "citations": [c.model_dump() for c in valid_citations],
            "guardrail_actions": guardrail_actions,
            "latency_ms": latency_ms,
            "cache_hit": cache_hit,
        },
        settings.trace_log_path,
    )

    log.info(
        "answered",
        extra={
            "retriever": retriever.name,
            "provider": provider.name,
            "top_k": settings.top_k,
            "chunk_ids": [p.chunk_id for p in passages],
            "scores": [round(p.score, 4) for p in passages],
            "answered_from_context": answered_from_context,
            "cache_hit": cache_hit,
        },
    )

    return AskResponse(
        request_id=trace_id,
        answer=final_answer,
        citations=valid_citations,
        answered_from_context=answered_from_context,
        confidence=ans.confidence,
        retrieved=retrieved_refs,
        provider=provider.name,
    )
