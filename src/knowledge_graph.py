"""LLM triple extraction, alias merge, communities and 3-level embeddings (entity / community / chunk)."""
from __future__ import annotations

import json
import re
from concurrent.futures import ThreadPoolExecutor
from difflib import SequenceMatcher

import networkx as nx

from .azure_store import Store
from .config import MODEL_EXTRACT, llm_call
from .ingestion import get_embedder

EXTRACT_SYSTEM = (
    "You extract a knowledge graph from SYNTHETIC enterprise text. Return ONLY JSON: "
    '{"triples":[{"head":str,"head_type":str,"relation":str,"tail":str,"tail_type":str}]}. '
    "Use short canonical entity names exactly as written (include IDs like SOP-114, AC-310). "
    "Relation is an UPPER_SNAKE_CASE typed edge (e.g. INTERACTS_WITH, CHAIRED_BY, REPORTS_TO, OWNED_BY, TESTED_BY, "
    "LISTED_IN, REQUIRES, HAS_SEVERITY, SUPERSEDES, FILED_VIA). Types: Drug, Protocol, Policy, Person, Committee, "
    "Control, Vendor, Law, Form, Org, Concept. Max 12 triples; no commentary."
)


def _parse(txt: str) -> list[dict]:
    m = re.search(r"\{.*\}", txt, re.S)
    try:
        return json.loads(m.group(0)).get("triples", []) if m else []
    except json.JSONDecodeError:
        return []


def extract_triples(chunk: dict) -> tuple[list[dict], int, int]:
    txt, pt, ct = llm_call(MODEL_EXTRACT, EXTRACT_SYSTEM, chunk["text"], max_tokens=900)
    out = []
    for t in _parse(txt):
        if all(isinstance(t.get(k), str) and t[k].strip() for k in ("head", "relation", "tail")):
            out.append({**t, "source_id": chunk["id"]})
    return out, pt, ct


# ---------- alias resolution ----------
def _norm(s: str) -> str:
    return re.sub(r"[^a-z0-9 ]", "", s.lower()).strip()


def _acronym(s: str) -> str:
    return "".join(w[0] for w in re.findall(r"[A-Za-z]+", s) if w[0].isupper() or len(s.split()) > 1).lower()


def _same(a: str, b: str) -> bool:
    na, nb = _norm(a), _norm(b)
    if na == nb:
        return True
    if (" " not in na and na == _acronym(b)) or (" " not in nb and nb == _acronym(a)):
        return len(na) >= 2 and len(nb) >= 2
    return len(na) > 5 and SequenceMatcher(None, na, nb).ratio() >= 0.9


def slug(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", s.lower()).strip("-")


def merge_aliases(names: list[str]) -> dict[str, str]:
    """Map every surface form to a canonical name (longest, most frequent form wins)."""
    from collections import Counter
    freq = Counter(names)
    canon: list[str] = []
    mapping: dict[str, str] = {}
    for n in sorted(freq, key=lambda x: (-len(x), -freq[x])):
        for c in canon:
            if _same(n, c):
                mapping[n] = c
                break
        else:
            canon.append(n)
            mapping[n] = n
    return mapping


# ---------- build ----------
def build_graph(store: Store, tenant_id: str, practice_area: str, workers: int = 8) -> dict:
    """Extract -> merge -> link chunks -> communities -> embeddings -> persist (Cosmos + Blob snapshot)."""
    chunks = [c for c in store.query("chunks", tenant_id, {"strategy": "entity"})]
    emb = get_embedder()
    pt = ct = 0
    with ThreadPoolExecutor(workers) as ex:
        results = list(ex.map(extract_triples, chunks))
    triples = []
    for tr, p, c in results:
        triples += tr
        pt, ct = pt + p, ct + c

    surface = [t[k] for t in triples for k in ("head", "tail")]
    mapping = merge_aliases(surface)
    ents: dict[str, dict] = {}

    def ent(surface_name: str, typ: str) -> dict:
        cn = mapping[surface_name]
        e = ents.setdefault(slug(cn), {"id": f"ent-{slug(cn)}", "tenant_id": tenant_id, "canonical_name": cn,
                                       "aliases": [], "type": typ or "Concept", "description": "", "chunk_ids": []})
        if surface_name != cn and surface_name not in e["aliases"]:
            e["aliases"].append(surface_name)
        return e

    edges, seen = [], set()
    for t in triples:
        h, ta = ent(t["head"], t.get("head_type", "")), ent(t["tail"], t.get("tail_type", ""))
        if h["id"] == ta["id"]:
            continue
        rel = re.sub(r"\W+", "_", t["relation"].strip()).upper()
        key = (h["id"], rel, ta["id"], t["source_id"])
        if key in seen:
            continue
        seen.add(key)
        edges.append({"id": f"edge-{len(edges)}", "tenant_id": tenant_id, "head_id": h["id"], "relation": rel,
                      "tail_id": ta["id"], "source_id": t["source_id"]})
        for e in (h, ta):
            if t["source_id"] not in e["chunk_ids"]:
                e["chunk_ids"].append(t["source_id"])

    # entity-aware linking: any chunk that mentions a canonical name/alias is pointed at that entity (both directions)
    by_chunk: dict[str, list[str]] = {c["id"]: [] for c in chunks}
    for e in ents.values():
        forms = [e["canonical_name"], *e["aliases"]]
        for c in chunks:
            if any(re.search(rf"(?<!\w){re.escape(f)}(?!\w)", c["text"], re.I) for f in forms):
                if c["id"] not in e["chunk_ids"]:
                    e["chunk_ids"].append(c["id"])
                by_chunk[c["id"]].append(e["id"])
    for e in ents.values():
        for cid in e["chunk_ids"]:
            if e["id"] not in by_chunk.setdefault(cid, []):
                by_chunk[cid].append(e["id"])
    for c in chunks:
        c["entity_ids"] = by_chunk[c["id"]]
        store.upsert("chunks", c)

    # entity descriptions: first mention sentence from linked chunk (cheap, grounded), then embed (level 1)
    cmap = {c["id"]: c for c in chunks}
    for e in ents.values():
        desc = ""
        for cid in e["chunk_ids"]:
            m = re.search(rf"[^.]*{re.escape(e['canonical_name'])}[^.]*\.", cmap.get(cid, {}).get("text", ""), re.I)
            if m:
                desc = m.group(0).strip()
                break
        e["description"] = desc
    el = list(ents.values())
    for e, v in zip(el, emb.embed([f"{e['canonical_name']} ({e['type']}): {e['description']}" for e in el])):
        e["embedding"] = v
        store.upsert("entities", e)
    for ed in edges:
        store.upsert("edges", ed)

    # communities (level 2)
    g = nx.Graph()
    g.add_nodes_from(ents)
    for ed in edges:
        g.add_edge(ed["head_id"].removeprefix("ent-"), ed["tail_id"].removeprefix("ent-"))
    comms = [c for c in nx.community.greedy_modularity_communities(g) if len(c) >= 2] if g.number_of_edges() else []
    cdocs = []
    for i, members in enumerate(comms):
        names = [ents[m]["canonical_name"] for m in members]
        facts = [f"{ents[e['head_id'][4:]]['canonical_name']} {e['relation']} {ents[e['tail_id'][4:]]['canonical_name']}"
                 for e in edges if e["head_id"][4:] in members and e["tail_id"][4:] in members][:15]
        summ, p, c = llm_call(MODEL_EXTRACT, "Summarise this entity cluster in 2 sentences, only from the facts given.",
                              "Entities: " + ", ".join(names) + "\nFacts:\n" + "\n".join(facts), max_tokens=200)
        pt, ct = pt + p, ct + c
        cdocs.append({"id": f"comm-{i}", "tenant_id": tenant_id, "entity_ids": [f"ent-{m}" for m in members],
                      "summary": summ.strip(), "department": None})
    for d, v in zip(cdocs, emb.embed([d["summary"] for d in cdocs])):
        d["embedding"] = v
        d.pop("department")
        store.upsert("communities", d)

    snap = {"entities": [{k: v for k, v in e.items() if k != "embedding"} for e in el], "edges": edges,
            "communities": [{k: v for k, v in d.items() if k != "embedding"} for d in cdocs]}
    store.put_blob("graph-snapshots", f"{tenant_id}/graph.json", json.dumps(snap).encode())
    return {"entities": len(el), "edges": len(edges), "communities": len(cdocs),
            "extract_prompt_tokens": pt, "extract_completion_tokens": ct}
