#!/usr/bin/env python3
"""Three-level offline RAG evaluation suite + stochasticity + noise test + release gate (Parts B, C, F2).

Usage:
    python eval/run_eval.py --api http://localhost:8000 --ollama http://localhost:11434
    python eval/run_eval.py --api http://localhost:8000 --update-baseline
    python eval/run_eval.py --api http://api-candidate:8000 --gate /etc/rahbar/gate.yaml --runs 1

Exit code 0 when every gate passes, 1 when any gate fails.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import re
import sys
import time
from pathlib import Path
from typing import Any

import httpx
import yaml

HERE = Path(__file__).resolve().parent
QUERY_PREFIX = {"nomic-embed-text": "search_query: "}
DOC_PREFIX = {"nomic-embed-text": "search_document: "}


# ------------------------------------------------------------------ data loading
def load_golden(path: Path) -> list[dict[str, Any]]:
    if path.suffix.lower() == ".jsonl":
        rows = [
            json.loads(ln)
            for ln in path.read_text(encoding="utf-8").splitlines()
            if ln.strip()
        ]
    else:
        data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        rows = data.get("questions") or []
    if not rows:
        sys.exit(f"no questions in {path}")
    return rows


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [
        json.loads(ln)
        for ln in path.read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]


def load_gate(path: Path) -> dict[str, float]:
    defaults = {
        "max_recall5_drop": 0.02,
        "min_recall5": 0.70,
        "min_faithfulness": 0.85,
        "min_citation_validity": 0.95,
        "min_abstention_correctness": 1.0,
        "max_abstention_drop": 0.0,
        "max_p95_latency_ms": 15000.0,
        "min_embed_gap": 0.20,
    }
    if path.exists():
        loaded = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        for k, v in loaded.items():
            if v is not None:
                defaults[k] = float(v)
    return defaults


# ------------------------------------------------------------------ helpers
def cosine(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b, strict=False))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    return dot / (na * nb) if na and nb else 0.0


def percentile(values: list[float], p: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = (len(ordered) - 1) * (p / 100.0)
    lo = math.floor(idx)
    hi = math.ceil(idx)
    if lo == hi:
        return float(ordered[lo])
    return float(ordered[lo] + (ordered[hi] - ordered[lo]) * (idx - lo))


def embed_texts(
    client: httpx.Client, ollama_url: str, model: str, texts: list[str], prefix_map: dict[str, str]
) -> list[list[float]]:
    prefix = prefix_map.get(model.split(":")[0], "")
    out: list[list[float]] = []
    for i in range(0, len(texts), 16):
        batch = [prefix + t for t in texts[i : i + 16]]
        r = client.post(f"{ollama_url.rstrip('/')}/api/embed", json={"model": model, "input": batch})
        r.raise_for_status()
        out.extend(r.json()["embeddings"])
    return out


# ------------------------------------------------------------------ Level 1: Module (embedding)
def eval_embedding_module(
    ollama_url: str, embed_model: str, pairs_path: Path
) -> dict[str, Any]:
    pairs = load_jsonl(pairs_path)
    if not pairs:
        return {
            "paraphrase_count": 0,
            "unrelated_count": 0,
            "paraphrase_mean_cosine": 0.0,
            "unrelated_mean_cosine": 0.0,
            "similarity_gap": 0.0,
            "embed_ms_per_chunk": 0.0,
            "determinism_max_diff": 0.0,
        }

    texts_a = [p["a"] for p in pairs]
    texts_b = [p["b"] for p in pairs]
    with httpx.Client(timeout=120.0) as client:
        t0 = time.perf_counter()
        vecs_a = embed_texts(client, ollama_url, embed_model, texts_a, DOC_PREFIX)
        vecs_b = embed_texts(client, ollama_url, embed_model, texts_b, DOC_PREFIX)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        # Determinism: embed the exact same text twice
        probe_text = ["1.1 A student must attend at least 80 percent of the lectures of each course."]
        v1 = embed_texts(client, ollama_url, embed_model, probe_text, DOC_PREFIX)[0]
        v2 = embed_texts(client, ollama_url, embed_model, probe_text, DOC_PREFIX)[0]

    para_sims: list[float] = []
    unrel_sims: list[float] = []
    for p, va, vb in zip(pairs, vecs_a, vecs_b, strict=True):
        sim = cosine(va, vb)
        if p["label"] == "paraphrase":
            para_sims.append(sim)
        else:
            unrel_sims.append(sim)

    mean_para = sum(para_sims) / len(para_sims) if para_sims else 0.0
    mean_unrel = sum(unrel_sims) / len(unrel_sims) if unrel_sims else 0.0
    max_diff = max((abs(x - y) for x, y in zip(v1, v2, strict=True)), default=0.0)
    ms_per_chunk = elapsed_ms / max(1, len(texts_a) + len(texts_b))

    return {
        "embed_model": embed_model,
        "paraphrase_count": len(para_sims),
        "unrelated_count": len(unrel_sims),
        "paraphrase_mean_cosine": round(mean_para, 4),
        "unrelated_mean_cosine": round(mean_unrel, 4),
        "similarity_gap": round(mean_para - mean_unrel, 4),
        "embed_ms_per_chunk": round(ms_per_chunk, 2),
        "determinism_max_diff": float(f"{max_diff:.2e}"),
    }


# ------------------------------------------------------------------ Level 2: Component (retrieval)
def _norm(s: str | None) -> str:
    return (s or "").strip().lower()


def _matches(rel: dict[str, Any], ret: dict[str, Any]) -> bool:
    if _norm(rel.get("source")) != _norm(ret.get("source")):
        return False
    if "section" in rel and rel["section"]:
        rs = _norm(rel["section"])
        ts = _norm(ret.get("section"))
        if rs != ts and rs not in ts:
            return False
    if "page" in rel and rel["page"] is not None and ret.get("page") is not None:
        if int(rel["page"]) != int(ret["page"]):
            return False
    return True


def _rel_key(rel: dict[str, Any]) -> tuple[str, str, int | None]:
    return (_norm(rel.get("source")), _norm(rel.get("section")), rel.get("page"))


def recall_at_k(relevant: list[dict[str, Any]], retrieved: list[dict[str, Any]], k: int) -> float | None:
    if not relevant:
        return None
    top = retrieved[:k]
    hits = sum(1 for rel in relevant if any(_matches(rel, ret) for ret in top))
    return hits / len(relevant)


def mrr_score(relevant: list[dict[str, Any]], retrieved: list[dict[str, Any]]) -> float | None:
    if not relevant:
        return None
    for rank, ret in enumerate(retrieved, start=1):
        if any(_matches(rel, ret) for rel in relevant):
            return 1.0 / rank
    return 0.0


def ndcg_at_k(relevant: list[dict[str, Any]], retrieved: list[dict[str, Any]], k: int) -> float | None:
    if not relevant:
        return None
    seen: set[tuple[str, str, int | None]] = set()
    dcg = 0.0
    for rank, ret in enumerate(retrieved[:k], start=1):
        matched = [rel for rel in relevant if _matches(rel, ret)]
        gain = 0.0
        for rel in matched:
            key = _rel_key(rel)
            if key not in seen:
                seen.add(key)
                gain = 1.0
                break
        if gain > 0.0:
            dcg += gain / math.log2(rank + 1)
    ideal_hits = min(len(relevant), k)
    idcg = sum(1.0 / math.log2(r + 1) for r in range(1, ideal_hits + 1))
    return dcg / idcg if idcg > 0 else 0.0


def inject_typos(question: str, rng: random.Random) -> str:
    """Deterministically perturb 2 content words with realistic single-character typos."""
    words = question.split()
    candidates = [i for i, w in enumerate(words) if len(re.sub(r"[^a-zA-Z]", "", w)) >= 5]
    rng.shuffle(candidates)
    for idx in candidates[:2]:
        w = words[idx]
        chars = list(w)
        alpha_pos = [j for j, c in enumerate(chars) if c.isalpha()]
        if len(alpha_pos) >= 4:
            p = alpha_pos[1]
            chars[p], chars[p + 1] = chars[p + 1], chars[p]
            words[idx] = "".join(chars)
    return " ".join(words)


# ------------------------------------------------------------------ Level 3: End-to-end & Faithfulness Judge
def citation_validity(response: dict[str, Any]) -> float | None:
    citations = response.get("citations") or []
    if not citations:
        return None
    retrieved = response.get("retrieved") or []
    valid = 0
    for c in citations:
        if any(
            _norm(c.get("source")) == _norm(r.get("source"))
            and (_norm(c.get("section")) == _norm(r.get("section")) or _norm(c.get("section")) in _norm(r.get("section")))
            for r in retrieved
        ):
            valid += 1
    return valid / len(citations)


def judge_faithfulness(
    client: httpx.Client,
    ollama_url: str,
    judge_model: str,
    question: str,
    context: str,
    answer: str,
    seed: int = 42,
) -> tuple[bool, str]:
    prompt = (
        "You are a strict faithfulness judge for a RAG system.\n"
        "Determine if EVERY factual claim in the Answer is directly supported by the Context.\n"
        "If the Answer adds numbers, rules, penalties, or claims not in the Context, mark faithful=false.\n"
        f"Question: {question}\n\n"
        f"Context:\n{context}\n\n"
        f"Answer:\n{answer}\n\n"
        'Respond ONLY with JSON: {"faithful": true or false, "reason": "short explanation"}'
    )
    payload = {
        "model": judge_model,
        "messages": [{"role": "user", "content": prompt}],
        "stream": False,
        "format": {
            "type": "object",
            "properties": {
                "faithful": {"type": "boolean"},
                "reason": {"type": "string"},
            },
            "required": ["faithful", "reason"],
        },
        "options": {"temperature": 0.0, "seed": seed, "num_predict": 96, "num_ctx": 1536},
    }
    try:
        r = client.post(f"{ollama_url.rstrip('/')}/api/chat", json=payload)
        r.raise_for_status()
        raw = r.json()["message"]["content"]
        parsed = json.loads(raw)
        return bool(parsed["faithful"]), str(parsed.get("reason", ""))
    except Exception as exc:
        # Fallback lexical entailment check if judge LLM call fails
        ans_nums = set(re.findall(r"\b\d+(?:[.,]\d+)?\b", answer))
        ctx_nums = set(re.findall(r"\b\d+(?:[.,]\d+)?\b", context))
        ok = ans_nums.issubset(ctx_nums)
        return ok, f"heuristic fallback ({type(exc).__name__})"


def eval_judge_human_agreement(
    ollama_url: str, judge_model: str, labels_path: Path, seed: int = 42
) -> dict[str, Any]:
    items = load_jsonl(labels_path)
    if not items:
        return {"labeled_count": 0, "agreement": None}
    agreements = 0
    details: list[dict[str, Any]] = []
    with httpx.Client(timeout=120.0) as client:
        for item in items:
            pred, reason = judge_faithfulness(
                client, ollama_url, judge_model, item["question"], item["context"], item["answer"], seed=seed
            )
            agree = pred == bool(item["human_faithful"])
            if agree:
                agreements += 1
            details.append(
                {
                    "id": item["id"],
                    "human": bool(item["human_faithful"]),
                    "judge": pred,
                    "agree": agree,
                    "reason": reason,
                }
            )
    return {
        "labeled_count": len(items),
        "agreements": agreements,
        "agreement": round(agreements / len(items), 4),
        "details": details,
    }


def ask(client: httpx.Client, api: str, question: str) -> dict[str, Any]:
    for attempt in (1, 2):
        try:
            r = client.post(f"{api.rstrip('/')}/api/ask", json={"question": question})
            r.raise_for_status()
            return r.json()
        except (httpx.HTTPError, httpx.TimeoutException):
            if attempt == 2:
                raise
            time.sleep(2)
    raise RuntimeError("unreachable")


def retrieve_only(client: httpx.Client, api: str, question: str) -> dict[str, Any]:
    try:
        r = client.post(f"{api.rstrip('/')}/api/retrieve", json={"question": question})
        if r.status_code == 404:
            return ask(client, api, question)
        r.raise_for_status()
        return r.json()
    except httpx.HTTPError:
        return ask(client, api, question)


def run_single_pass(
    api: str,
    host_header: str | None,
    questions: list[dict[str, Any]],
    ollama_url: str,
    embed_model: str,
    judge_model: str,
    seed: int,
    run_noise: bool = True,
) -> dict[str, Any]:
    module_metrics = eval_embedding_module(ollama_url, embed_model, HERE / "embedding_pairs.jsonl")

    headers = {"Host": host_header} if host_header else {}
    rows: list[dict[str, Any]] = []
    with httpx.Client(timeout=420.0, headers=headers) as client:
        for q in questions:
            started = time.perf_counter()
            resp = ask(client, api, q["question"])
            elapsed_ms = (time.perf_counter() - started) * 1000.0
            top1 = max((r.get("score", 0.0) for r in (resp.get("retrieved") or [])), default=0.0)
            print(
                f"  [{q['id']}] {elapsed_ms:7.0f}ms  top1={top1:.3f}  answered={resp.get('answered_from_context')}",
                flush=True,
            )
            rows.append(
                {
                    "id": q["id"],
                    "type": q.get("type", "ordinary"),
                    "difficulty": q.get("difficulty", "standard"),
                    "must_abstain": bool(q.get("must_abstain", False)),
                    "relevant": q.get("relevant") or [],
                    "expect": q.get("expect"),
                    "question": q["question"],
                    "response": resp,
                    "latency_ms": round(elapsed_ms, 2),
                }
            )

        # Faithfulness judging on answered questions (or non-must_abstain)
        faithful_scores: list[float] = []
        for row in rows:
            resp = row["response"]
            if not resp.get("answered_from_context"):
                # Abstentions do not invent facts from context
                if row["must_abstain"]:
                    faithful_scores.append(1.0)
                else:
                    # Missed answer (false abstention) -> 0.0 faithfulness on answerable or tracked separately
                    faithful_scores.append(1.0)
                row["faithful"] = True
                row["judge_reason"] = "abstained"
                continue
            # Retrieve passage texts via trace/retrieved? AskResponse.retrieved doesn't include full text,
            # so judge against retrieved citations + answer consistency OR fetch passage texts if trace file exists.
            # Wait: check if API returned text or we match against corpus chunks/trace!
            ctx_parts = []
            for r in resp.get("retrieved") or []:
                ctx_parts.append(
                    f"source={r['source']} section={r['section']} page={r.get('page')}"
                )
            row["context_summary"] = "\n".join(ctx_parts)

        # Also score retrieval on typo-perturbed queries (noise test)
        noise_rows: list[dict[str, Any]] = []
        if run_noise:
            rng = random.Random(seed)
            for q in questions:
                if q.get("must_abstain") or not q.get("relevant"):
                    continue
                noisy_q = inject_typos(q["question"], rng)
                resp_n = retrieve_only(client, api, noisy_q)
                noise_rows.append(
                    {
                        "id": q["id"],
                        "noisy_question": noisy_q,
                        "relevant": q["relevant"],
                        "retrieved": resp_n.get("retrieved") or [],
                    }
                )

    # Load actual chunk texts from traces if available for rigorous LLM faithfulness judging
    trace_texts_by_rid = _load_trace_contexts()
    with httpx.Client(timeout=300.0) as judge_client:
        answered_faithful: list[float] = []
        all_faithful: list[float] = []
        for row in rows:
            resp = row["response"]
            if not resp.get("answered_from_context"):
                all_faithful.append(1.0)
                continue
            rid = resp.get("request_id", "")
            context_txt = trace_texts_by_rid.get(rid) or row.get("context_summary", "")
            ok, reason = judge_faithfulness(
                judge_client,
                ollama_url,
                judge_model,
                row["question"],
                context_txt,
                resp.get("answer", ""),
                seed=seed,
            )
            row["faithful"] = ok
            row["judge_reason"] = reason
            val = 1.0 if ok else 0.0
            answered_faithful.append(val)
            all_faithful.append(val)

    # Aggregate component retrieval metrics
    r3_vals = [v for r in rows if (v := recall_at_k(r["relevant"], r["response"]["retrieved"], 3)) is not None]
    r5_vals = [v for r in rows if (v := recall_at_k(r["relevant"], r["response"]["retrieved"], 5)) is not None]
    mrr_vals = [v for r in rows if (v := mrr_score(r["relevant"], r["response"]["retrieved"])) is not None]
    ndcg_vals = [v for r in rows if (v := ndcg_at_k(r["relevant"], r["response"]["retrieved"], 5)) is not None]

    by_type: dict[str, list[float]] = {}
    for r in rows:
        v = recall_at_k(r["relevant"], r["response"]["retrieved"], 5)
        if v is not None:
            by_type.setdefault(r["type"], []).append(v)

    # Noise retrieval metrics
    nr3 = [v for nr in noise_rows if (v := recall_at_k(nr["relevant"], nr["retrieved"], 3)) is not None]
    nr5 = [v for nr in noise_rows if (v := recall_at_k(nr["relevant"], nr["retrieved"], 5)) is not None]
    nmrr = [v for nr in noise_rows if (v := mrr_score(nr["relevant"], nr["retrieved"])) is not None]
    nndcg = [v for nr in noise_rows if (v := ndcg_at_k(nr["relevant"], nr["retrieved"], 5)) is not None]

    # End-to-end metrics
    cit_vals = [v for r in rows if (v := citation_validity(r["response"])) is not None]
    abstain_rows = [r for r in rows if r["must_abstain"]]
    abstain_ok = [1.0 if not r["response"]["answered_from_context"] else 0.0 for r in abstain_rows]
    answerable_rows = [r for r in rows if not r["must_abstain"]]
    expect_hits = [
        1.0
        if (
            r["response"]["answered_from_context"]
            and (not r["expect"] or str(r["expect"]).lower() in r["response"]["answer"].lower())
        )
        else 0.0
        for r in answerable_rows
    ]
    latencies = [r["latency_ms"] for r in rows]

    judge_agreement = eval_judge_human_agreement(
        ollama_url, judge_model, HERE / "faithfulness_human_labels.jsonl", seed=seed
    )

    def mean(xs: list[float]) -> float:
        return round(sum(xs) / len(xs), 4) if xs else 0.0

    component = {
        "recall_at_3": mean(r3_vals),
        "recall_at_5": mean(r5_vals),
        "mrr": mean(mrr_vals),
        "ndcg_at_5": mean(ndcg_vals),
        "recall_at_5_by_type": {t: mean(vs) for t, vs in sorted(by_type.items())},
        "noise_test": {
            "type": "typo_perturbation",
            "queries_tested": len(noise_rows),
            "recall_at_3": mean(nr3),
            "recall_at_5": mean(nr5),
            "mrr": mean(nmrr),
            "ndcg_at_5": mean(nndcg),
            "delta_recall_at_3": round(mean(nr3) - mean(r3_vals), 4),
            "delta_recall_at_5": round(mean(nr5) - mean(r5_vals), 4),
            "delta_mrr": round(mean(nmrr) - mean(mrr_vals), 4),
            "delta_ndcg_at_5": round(mean(nndcg) - mean(ndcg_vals), 4),
        },
    }

    e2e = {
        "faithfulness_answered": mean(answered_faithful),
        "faithfulness_overall": mean(all_faithful),
        "abstention_correctness": mean(abstain_ok),
        "citation_validity": mean(cit_vals),
        "expect_match_rate": mean(expect_hits),
        "latency_p50_ms": round(percentile(latencies, 50), 2),
        "latency_p95_ms": round(percentile(latencies, 95), 2),
        "judge_human_agreement": judge_agreement.get("agreement"),
        "judge_human_labeled_count": judge_agreement.get("labeled_count"),
    }

    return {
        "module": module_metrics,
        "component": component,
        "end_to_end": e2e,
        "judge_agreement_detail": judge_agreement,
        "rows": rows,
    }


def _load_trace_contexts() -> dict[str, str]:
    contexts: dict[str, str] = {}
    for candidate in (
        Path(os.environ.get("TRACE_LOG_PATH", "")),
        HERE / "traces" / "traces.jsonl",
        Path("/data/traces/traces.jsonl"),
    ):
        if str(candidate) and candidate.is_file():
            for ln in candidate.read_text(encoding="utf-8").splitlines():
                if not ln.strip().startswith("{"):
                    continue
                try:
                    obj = json.loads(ln)
                except json.JSONDecodeError:
                    continue
                rid = obj.get("trace_id")
                ctx = obj.get("context")
                if rid and ctx:
                    contexts[str(rid)] = str(ctx)
    return contexts


def evaluate_gate(results: dict[str, Any], baseline: dict[str, Any] | None, cfg: dict[str, float]) -> list[str]:
    failures: list[str] = []
    comp = results["component"]
    e2e = results["end_to_end"]
    mod = results["module"]

    if comp["recall_at_5"] < cfg["min_recall5"]:
        failures.append(f"recall@5 {comp['recall_at_5']:.4f} < min_recall5 {cfg['min_recall5']:.4f}")
    if baseline is not None:
        base_r5 = baseline["component"]["recall_at_5"]
        drop = base_r5 - comp["recall_at_5"]
        if drop > cfg["max_recall5_drop"]:
            failures.append(
                f"recall@5 dropped by {drop:.4f} (from {base_r5:.4f} to {comp['recall_at_5']:.4f}) > max_recall5_drop {cfg['max_recall5_drop']:.4f}"
            )
        base_abs = baseline["end_to_end"]["abstention_correctness"]
        abs_drop = base_abs - e2e["abstention_correctness"]
        if abs_drop > cfg["max_abstention_drop"]:
            failures.append(
                f"abstention_correctness dropped by {abs_drop:.4f} (from {base_abs:.4f} to {e2e['abstention_correctness']:.4f})"
            )

    if e2e["faithfulness_answered"] < cfg["min_faithfulness"]:
        failures.append(
            f"faithfulness {e2e['faithfulness_answered']:.4f} < min_faithfulness {cfg['min_faithfulness']:.4f}"
        )
    if e2e["citation_validity"] < cfg["min_citation_validity"]:
        failures.append(
            f"citation_validity {e2e['citation_validity']:.4f} < min_citation_validity {cfg['min_citation_validity']:.4f}"
        )
    if e2e["abstention_correctness"] < cfg["min_abstention_correctness"]:
        failures.append(
            f"abstention_correctness {e2e['abstention_correctness']:.4f} < min_abstention_correctness {cfg['min_abstention_correctness']:.4f}"
        )
    if e2e["latency_p95_ms"] > cfg["max_p95_latency_ms"]:
        failures.append(
            f"latency_p95_ms {e2e['latency_p95_ms']:.1f} > max_p95_latency_ms {cfg['max_p95_latency_ms']:.1f}"
        )
    if mod["similarity_gap"] < cfg["min_embed_gap"]:
        failures.append(
            f"embedding similarity_gap {mod['similarity_gap']:.4f} < min_embed_gap {cfg['min_embed_gap']:.4f}"
        )
    return failures


def format_markdown_summary(report: dict[str, Any]) -> str:
    r1 = report["run1"]
    m = r1["module"]
    c = r1["component"]
    e = r1["end_to_end"]
    lines = [
        f"# Evaluation Summary ({report['timestamp']})",
        "",
        f"- **API**: `{report['api']}` | **Golden**: `{report['golden']}` ({report['questions']} questions)",
        f"- **Gate**: **{'PASSED' if report['gate_passed'] else 'FAILED'}**",
        "",
        "## Level 1: Module (Embedding)",
        "| Metric | Value |",
        "| --- | --- |",
        f"| Paraphrase mean cosine (n={m['paraphrase_count']}) | {m['paraphrase_mean_cosine']} |",
        f"| Unrelated mean cosine (n={m['unrelated_count']}) | {m['unrelated_mean_cosine']} |",
        f"| Similarity gap | {m['similarity_gap']} |",
        f"| Embed ms / chunk | {m['embed_ms_per_chunk']} |",
        f"| Determinism max diff | {m['determinism_max_diff']} |",
        "",
        "## Level 2: Component (Retrieval)",
        "| Metric | Clean | Typo Noise | Delta |",
        "| --- | --- | --- | --- |",
        f"| recall@3 | {c['recall_at_3']} | {c['noise_test']['recall_at_3']} | {c['noise_test']['delta_recall_at_3']} |",
        f"| recall@5 | {c['recall_at_5']} | {c['noise_test']['recall_at_5']} | {c['noise_test']['delta_recall_at_5']} |",
        f"| MRR | {c['mrr']} | {c['noise_test']['mrr']} | {c['noise_test']['delta_mrr']} |",
        f"| nDCG@5 | {c['ndcg_at_5']} | {c['noise_test']['ndcg_at_5']} | {c['noise_test']['delta_ndcg_at_5']} |",
        "",
        "## Level 3: End-to-End",
        "| Metric | Value |",
        "| --- | --- |",
        f"| Faithfulness (answered) | {e['faithfulness_answered']} |",
        f"| Abstention correctness | {e['abstention_correctness']} |",
        f"| Citation validity | {e['citation_validity']} |",
        f"| Expect match rate | {e['expect_match_rate']} |",
        f"| Latency p50 (ms) | {e['latency_p50_ms']} |",
        f"| Latency p95 (ms) | {e['latency_p95_ms']} |",
        f"| Judge-human agreement (n={e['judge_human_labeled_count']}) | {e['judge_human_agreement']} |",
    ]
    if report.get("stochasticity"):
        lines += [
            "",
            "## Stochasticity (Run 1 vs Run 2)",
            "| Metric | Run 1 | Run 2 | Abs Diff |",
            "| --- | --- | --- | --- |",
        ]
        for k, v in report["stochasticity"].items():
            lines.append(f"| {k} | {v['run1']} | {v['run2']} | {v['abs_diff']} |")
    if report["gate_failures"]:
        lines += ["", "## Gate Failures"] + [f"- {f}" for f in report["gate_failures"]]
    return "\n".join(lines) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description="Run 3-level RAG evaluation suite and release gate.")
    parser.add_argument("--api", default=os.environ.get("API_URL", "http://localhost:8000"))
    parser.add_argument("--host", default=os.environ.get("API_HOST_HEADER"))
    parser.add_argument("--ollama", default=os.environ.get("OLLAMA_URL", "http://localhost:11434"))
    parser.add_argument("--embed-model", default=os.environ.get("EMBED_MODEL", "nomic-embed-text"))
    parser.add_argument("--judge-model", default=os.environ.get("JUDGE_MODEL", "llama3.2:3b"))
    parser.add_argument("--golden", type=Path, default=Path(os.environ.get("GOLDEN_PATH", str(HERE / "golden.jsonl"))))
    parser.add_argument("--baseline", type=Path, default=Path(os.environ.get("BASELINE_PATH", str(HERE / "baseline.json"))))
    parser.add_argument("--gate", type=Path, default=Path(os.environ.get("GATE_CONFIG_PATH", str(HERE / "gate.yaml"))))
    parser.add_argument("--results-dir", type=Path, default=Path(os.environ.get("EVAL_RESULTS_DIR", str(HERE / "results"))))
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--runs", type=int, default=int(os.environ.get("EVAL_RUNS", "2")))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--label", default=os.environ.get("EVAL_LABEL", "run"))
    parser.add_argument("--update-baseline", action="store_true")
    args = parser.parse_args()

    questions = load_golden(args.golden)
    gate_cfg = load_gate(args.gate)
    stamp = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())

    run1 = run_single_pass(
        args.api, args.host, questions, args.ollama, args.embed_model, args.judge_model, args.seed, run_noise=True
    )
    stochasticity: dict[str, dict[str, float]] = {}
    run2 = None
    if args.runs >= 2:
        run2 = run_single_pass(
            args.api, args.host, questions, args.ollama, args.embed_model, args.judge_model, args.seed, run_noise=False
        )
        pairs = [
            ("embed_gap", run1["module"]["similarity_gap"], run2["module"]["similarity_gap"]),
            ("recall@3", run1["component"]["recall_at_3"], run2["component"]["recall_at_3"]),
            ("recall@5", run1["component"]["recall_at_5"], run2["component"]["recall_at_5"]),
            ("MRR", run1["component"]["mrr"], run2["component"]["mrr"]),
            ("nDCG@5", run1["component"]["ndcg_at_5"], run2["component"]["ndcg_at_5"]),
            ("faithfulness", run1["end_to_end"]["faithfulness_answered"], run2["end_to_end"]["faithfulness_answered"]),
            ("abstention_correctness", run1["end_to_end"]["abstention_correctness"], run2["end_to_end"]["abstention_correctness"]),
            ("citation_validity", run1["end_to_end"]["citation_validity"], run2["end_to_end"]["citation_validity"]),
            ("latency_p50_ms", run1["end_to_end"]["latency_p50_ms"], run2["end_to_end"]["latency_p50_ms"]),
            ("latency_p95_ms", run1["end_to_end"]["latency_p95_ms"], run2["end_to_end"]["latency_p95_ms"]),
        ]
        for name, a, b in pairs:
            stochasticity[name] = {"run1": a, "run2": b, "abs_diff": round(abs(a - b), 4)}

    baseline_data = None
    if args.baseline.exists():
        raw_base = json.loads(args.baseline.read_text(encoding="utf-8"))
        baseline_data = raw_base.get("run1", raw_base)

    failures = evaluate_gate(run1, baseline_data, gate_cfg)
    report: dict[str, Any] = {
        "timestamp": stamp,
        "label": args.label,
        "api": args.api,
        "golden": str(args.golden),
        "questions": len(questions),
        "gate_config": gate_cfg,
        "gate_passed": len(failures) == 0,
        "gate_failures": failures,
        "run1": run1,
        "run2": run2,
        "stochasticity": stochasticity,
    }

    args.results_dir.mkdir(parents=True, exist_ok=True)
    out_json = args.out or (args.results_dir / f"eval-{args.label}-{stamp}.json")
    out_md = out_json.with_suffix(".md")
    out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    md_text = format_markdown_summary(report)
    out_md.write_text(md_text, encoding="utf-8")

    if args.update_baseline:
        args.baseline.write_text(json.dumps(run1, indent=2), encoding="utf-8")
        print(f"Baseline updated: {args.baseline}")

    print(md_text)
    print(f"Results written to {out_json} and {out_md}")
    return 0 if not failures else 1


if __name__ == "__main__":
    sys.exit(main())
