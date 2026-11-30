"""Shared LangGraph StateGraph: hybrid (dense+BM25+RRF) and graph (seed->traverse) retrieval, rerank, synthesis."""
from __future__ import annotations

import hashlib
import json
import re
import threading
import time
from typing import Any, TypedDict

import numpy as np
from langgraph.graph import END, START, StateGraph

from . import agents
from .azure_store import get_store
from .config import MODEL_SYNTH, RERANK_MODEL, Hyperparams, llm_call
from .ingestion import get_embedder, truncate_tokens
from .prompts import build_system_prompt, get_policy

EVIDENCE_TOKEN_BUDGET = 3000
NODE_NAMES = ["red_team_guard", "refusal", "router", "hybrid_search", "graph_traversal", "rrf_rerank",
              "grounded_synthesizer", "observability"]


class RAGState(TypedDict, total=False):
    query: str
    practice_area: str
    mode: str
    tenant_id: str
    session_id: str
    rbac: dict
    hyperparams: dict
    disabled_nodes: list
    guard_verdict: dict
    contexts: list
    answer: str
    citations: list
    trace: dict
    active_subgraph: dict


def _hp(s: RAGState) -> Hyperparams:
    return Hyperparams(**(s.get("hyperparams") or {}))


def _departments(s: RAGState) -> list[str] | None:
    """RBAC allow-list. GRC enforces RBAC and fails closed to an empty list when none is supplied."""
    deps = (s.get("rbac") or {}).get("departments")
    if get_policy(s["practice_area"]).enforce_rbac and deps is None:
        return []
    return deps


def _stage(s: RAGState, name: str, ms: float) -> dict:
    tr = s.get("trace", {})
    tr.setdefault("stages", {})
    tr["stages"][name] = round(tr["stages"].get(name, 0) + ms, 1)
    return tr


def _qvec(s: RAGState) -> list[float]:
    """Query embedding, cached in Redis (tenant-prefixed)."""
    key = "qemb:" + hashlib.sha256(s["query"].encode()).hexdigest()
    st = get_store()
    v = st.cache_get(s["tenant_id"], key)
    if v is None:
        v = get_embedder().embed([s["query"]], query=True)[0]
        st.cache_set(s["tenant_id"], key, v, 86400)
    return v


# ---------------- BM25 (in-process, per tenant+RBAC scope, snapshotted to Blob) ----------------
_bm25: dict[tuple, tuple[float, Any, list[dict]]] = {}
_bm25_lock = threading.Lock()
_tok = lambda t: re.findall(r"[a-z0-9]+(?:[.\-/][a-z0-9]+)*", t.lower())  # keeps IDs like sop-114, 12/2024, 2.0


def invalidate_indexes() -> None:
    with _bm25_lock:
        _bm25.clear()


def _bm25_index(tenant: str, area: str, deps: list[str] | None):
    from rank_bm25 import BM25Okapi
    key = (tenant, area, tuple(sorted(deps)) if deps is not None else None)
    with _bm25_lock:
        hit = _bm25.get(key)
        if hit and time.time() - hit[0] < 120:
            return hit[1], hit[2]
        docs = get_store().query("chunks", tenant, {"strategy": "recursive", "practice_area": area}, deps)
        idx = BM25Okapi([_tok(d["text"]) for d in docs]) if docs else None
        _bm25[key] = (time.time(), idx, docs)
        if docs:  # lexical snapshot for warm start on other replicas
            get_store().put_blob("parsed-chunks", f"{tenant}/bm25-{area}-meta.json", json.dumps({"n": len(docs)}).encode())
        return idx, docs


def _ctx(d: dict, score: float, kind: str = "chunk") -> dict:
    return {"id": d["id"], "source_file": d.get("source_file", ""), "text": d["text"], "score": round(float(score), 4),
            "kind": kind, "department": d.get("department")}


def rrf(rankings: list[list[str]], k: int) -> dict[str, float]:
    """Reciprocal Rank Fusion: score(d) = sum 1/(k + rank)."""
    out: dict[str, float] = {}
    for r in rankings:
        for i, doc_id in enumerate(r, 1):
            out[doc_id] = out.get(doc_id, 0) + 1.0 / (k + i)
    return out


# ---------------- nodes ----------------
def router(s: RAGState) -> dict:
    return {}


def hybrid_search(s: RAGState) -> dict:
    hp, deps, t0 = _hp(s), _departments(s), time.perf_counter()
    where = {"strategy": "recursive", "practice_area": s["practice_area"]}
    pool = hp.top_k * 2
    dense = get_store().vector_search("chunks", s["tenant_id"], _qvec(s), pool, where, deps)
    idx, docs = _bm25_index(s["tenant_id"], s["practice_area"], deps)
    sparse: list[tuple[dict, float]] = []
    if idx is not None:
        sc = idx.get_scores(_tok(s["query"]))
        order = np.argsort(-sc)[:pool]
        sparse = [(docs[i], float(sc[i])) for i in order if sc[i] > 0]
    fused = rrf([[d["id"] for d, _ in dense], [d["id"] for d, _ in sparse]], hp.rrf_k)
    byid = {d["id"]: d for d, _ in dense + sparse}
    ranked = sorted(fused, key=fused.get, reverse=True)[:pool]
    return {"contexts": [_ctx(byid[i], fused[i]) for i in ranked], "trace": _stage(s, "retrieval_ms", (time.perf_counter() - t0) * 1000)}


def graph_traversal(s: RAGState) -> dict:
    hp, deps, tid = _hp(s), _departments(s), s["tenant_id"]
    store, t0 = get_store(), time.perf_counter()
    qv = _qvec(s)
    sub = s.get("active_subgraph") or {}
    allow_nodes, allow_edges = set(sub.get("nodes") or []), set(sub.get("edges") or [])

    # RBAC in the query: only chunks from permitted departments are visible; entities/edges are pruned to them.
    chunk_where = {"strategy": "entity", "practice_area": s["practice_area"]}
    visible = {c["id"]: c for c in store.query("chunks", tid, chunk_where, deps)}
    seeds = [e for e, _ in store.vector_search("entities", tid, qv, hp.top_k * 2, None, None)
             if any(c in visible for c in e["chunk_ids"]) and (not allow_nodes or e["id"] in allow_nodes)][: hp.top_k]
    tr = _stage(s, "retrieval_ms", (time.perf_counter() - t0) * 1000)

    t1 = time.perf_counter()
    ckey = "trav:" + hashlib.sha256(json.dumps([sorted(e["id"] for e in seeds), hp.max_hops, sorted(allow_edges),
                                                  sorted(deps) if deps is not None else None]).encode()).hexdigest()
    cached = store.cache_get(tid, ckey)
    if cached:
        tr["cache_hit"] = True
        reached, used_edges = cached["reached"], cached["edges"]
    else:
        all_edges = [e for e in store.query("edges", tid) if e["source_id"] in visible and (not allow_edges or e["id"] in allow_edges)]
        adj: dict[str, list[dict]] = {}
        for e in all_edges:
            adj.setdefault(e["head_id"], []).append(e)
            adj.setdefault(e["tail_id"], []).append(e)
        reached = {e["id"]: 0 for e in seeds}
        frontier, used_edges = set(reached), {}
        for hop in range(1, hp.max_hops + 1):
            nxt = set()
            for n in frontier:
                for e in adj.get(n, []):
                    other = e["tail_id"] if e["head_id"] == n else e["head_id"]
                    if allow_nodes and other not in allow_nodes:
                        continue
                    used_edges[e["id"]] = {**e, "hop": min(hop, used_edges.get(e["id"], {}).get("hop", 9))}
                    if other not in reached:
                        reached[other] = hop
                        nxt.add(other)
            frontier = nxt
        store.cache_set(tid, ckey, {"reached": reached, "edges": used_edges}, 1800)
    ents = {e["id"]: e for e in store.query("entities", tid) if e["id"] in reached}

    cands: list[dict] = []
    name = lambda i: ents[i]["canonical_name"] if i in ents else i
    for e in sorted(used_edges.values(), key=lambda e: e["hop"])[: hp.top_k * 3]:
        src = visible.get(e["source_id"])
        if src:
            cands.append({"id": e["id"], "source_file": src["source_file"], "kind": "triple", "department": src.get("department"),
                          "text": f"{name(e['head_id'])} -[{e['relation']}]-> {name(e['tail_id'])} (hop {e['hop']}; from {e['source_id']})",
                          "score": 1.0 / (1 + e["hop"])})
    chunk_hops: dict[str, int] = {}
    for eid, hop in reached.items():
        for cid in ents.get(eid, {}).get("chunk_ids", []):
            if cid in visible:
                chunk_hops[cid] = min(hop, chunk_hops.get(cid, 9))
    for cid, hop in sorted(chunk_hops.items(), key=lambda x: x[1])[: hp.top_k * 3]:
        cands.append(_ctx(visible[cid], 1.0 / (1 + hop)))
    # community-level context (skipped under RBAC: summaries span departments)
    if deps is None:
        for c, sc in store.vector_search("communities", tid, qv, 2):
            if set(c["entity_ids"]) & set(reached):
                cands.append({"id": c["id"], "source_file": "graph-snapshots/graph.json", "kind": "community",
                              "text": c["summary"], "score": sc, "department": None})
    tr["stages"]["graph_ms"] = round((time.perf_counter() - t1) * 1000, 1)
    return {"contexts": cands, "trace": tr}


_reranker = None
_MODEL_SEM = threading.BoundedSemaphore(3)  # bounds concurrent CPU model inference => bounded memory (OOM seen at 3Gi under load)


def _rerank_model():
    global _reranker
    if _reranker is None:
        from sentence_transformers import CrossEncoder
        _reranker = CrossEncoder(RERANK_MODEL, device="cpu")
    return _reranker


def rrf_rerank(s: RAGState) -> dict:
    """Cross-encoder rerank of the fused/expanded candidates; truncates to top_k."""
    t0, hp = time.perf_counter(), _hp(s)
    cands = s.get("contexts") or []
    if cands:
        with _MODEL_SEM:
            sc = _rerank_model().predict([(s["query"], c["text"]) for c in cands], batch_size=8, show_progress_bar=False)
        for c, v in zip(cands, sc):
            c["rerank_score"] = round(float(v), 4)
        cands = sorted(cands, key=lambda c: c["rerank_score"], reverse=True)
    return {"contexts": cands[: hp.top_k], "trace": _stage(s, "rerank_ms", (time.perf_counter() - t0) * 1000)}


def grounded_synthesizer(s: RAGState) -> dict:
    t0 = time.perf_counter()
    ctxs, tr, st = s.get("contexts") or [], s.get("trace", {}), get_store()
    ev, used = "", []
    for c in ctxs:
        line = f"[Source: {c['source_file']} | {c['id']}] ({c['kind']}) {c['text']}\n"
        if len(ev) + len(line) > EVIDENCE_TOKEN_BUDGET * 5:
            break
        ev += line
        used.append(c)
    ev = truncate_tokens(ev, EVIDENCE_TOKEN_BUDGET)
    kind = "knowledge graph triples and source chunks" if s["mode"] == "graph" else "document chunks"
    sys_prompt = build_system_prompt(s["practice_area"], ev, kind)
    if get_policy(s["practice_area"]).redact_phi:
        sys_prompt += "\nRedact any person names of patients, MRNs, phone numbers and dates of birth as [REDACTED]."
    ck = "ans:" + hashlib.sha256(json.dumps([s["mode"], s["query"], sys_prompt]).encode()).hexdigest()
    hit = st.cache_get(s["tenant_id"], ck)
    if hit:
        tr["cache_hit"] = True
        ans = hit["answer"]
    else:
        if not ctxs:
            ans, pt, ct = "No supporting evidence was retrieved for this query in the permitted corpus; I cannot answer without extrapolating.", 0, 0
        else:
            ans, pt, ct = llm_call(MODEL_SYNTH, sys_prompt, s["query"], max_tokens=700)
            st.cache_set(s["tenant_id"], ck, {"answer": ans}, 3600)
        tr["prompt_tokens"] = tr.get("prompt_tokens", 0) + pt
        tr["completion_tokens"] = tr.get("completion_tokens", 0) + ct
    tr = {**tr, **_stage({**s, "trace": tr}, "llm_ms", (time.perf_counter() - t0) * 1000)}
    cited = set(re.findall(r"\|\s*([^\]\s|]+)\s*\]", ans))
    citations = [{"id": c["id"], "source_file": c["source_file"], "kind": c["kind"]} for c in used if c["id"] in cited]
    return {"answer": ans, "citations": citations, "contexts": ctxs, "trace": tr}


# ---------------- graph assembly ----------------
def _bypassable(name: str, fn):
    """Node named in disabled_nodes becomes a no-op (the pipeline skips the stage)."""
    def wrapped(s: RAGState) -> dict:
        if name in (s.get("disabled_nodes") or []):
            tr = s.get("trace", {})
            tr.setdefault("bypassed", []).append(name)
            if name == "red_team_guard":
                return {"guard_verdict": {"verdict": "allow", "category": "bypassed"}, "trace": tr}
            if name == "grounded_synthesizer":
                return {"answer": "[synthesizer bypassed] Retrieved contexts only.", "citations": [], "trace": tr}
            return {"trace": tr}
        return fn(s)
    return wrapped


def _after_guard(s: RAGState) -> str:
    return "refusal" if (s.get("guard_verdict") or {}).get("verdict") == "block" else "router"


def _after_router(s: RAGState) -> str:
    return "graph_traversal" if s["mode"] == "graph" else "hybrid_search"


def build_graph():
    g = StateGraph(RAGState)
    for name, fn in [("red_team_guard", agents.red_team_guard), ("refusal", agents.refusal), ("router", router),
                     ("hybrid_search", hybrid_search), ("graph_traversal", graph_traversal), ("rrf_rerank", rrf_rerank),
                     ("grounded_synthesizer", grounded_synthesizer), ("observability", agents.observability)]:
        g.add_node(name, fn if name in ("refusal", "router") else _bypassable(name, fn))
    g.add_edge(START, "red_team_guard")
    g.add_conditional_edges("red_team_guard", _after_guard, {"refusal": "refusal", "router": "router"})
    g.add_conditional_edges("router", _after_router, {"hybrid_search": "hybrid_search", "graph_traversal": "graph_traversal"})
    g.add_edge("refusal", "observability")
    g.add_edge("hybrid_search", "rrf_rerank")
    g.add_edge("graph_traversal", "rrf_rerank")
    g.add_edge("rrf_rerank", "grounded_synthesizer")
    g.add_edge("grounded_synthesizer", "observability")
    g.add_edge("observability", END)
    return g.compile()


TOPOLOGY = {
    "nodes": [{"id": n, "label": n.replace("_", " ").title(), "required": n in ("router",)} for n in NODE_NAMES],
    "edges": [
        {"id": "e1", "source": "red_team_guard", "target": "refusal", "label": "blocked", "conditional": True},
        {"id": "e2", "source": "red_team_guard", "target": "router", "label": "allowed", "conditional": True},
        {"id": "e3", "source": "router", "target": "hybrid_search", "label": "mode=hybrid", "conditional": True},
        {"id": "e4", "source": "router", "target": "graph_traversal", "label": "mode=graph", "conditional": True},
        {"id": "e5", "source": "hybrid_search", "target": "rrf_rerank"},
        {"id": "e6", "source": "graph_traversal", "target": "rrf_rerank"},
        {"id": "e7", "source": "rrf_rerank", "target": "grounded_synthesizer"},
        {"id": "e8", "source": "grounded_synthesizer", "target": "observability"},
        {"id": "e9", "source": "refusal", "target": "observability"},
    ],
}

_app = None


def run_pipeline(query: str, mode: str, practice_area: str, tenant_id: str, rbac: dict | None = None,
                 hyperparams: dict | None = None, disabled_nodes: list | None = None,
                 active_subgraph: dict | None = None, session_id: str = "na") -> dict:
    """Invoke the compiled StateGraph and return the final state."""
    global _app
    if _app is None:
        _app = build_graph()
    t0 = time.perf_counter()
    out = _app.invoke({"query": query, "mode": mode, "practice_area": practice_area, "tenant_id": tenant_id,
                       "rbac": rbac or {}, "hyperparams": Hyperparams(**(hyperparams or {})).model_dump(),
                       "disabled_nodes": disabled_nodes or [], "active_subgraph": active_subgraph or {},
                       "session_id": session_id, "trace": {"stages": {}}})
    out["trace"]["total_ms"] = round((time.perf_counter() - t0) * 1000, 1)
    return out
