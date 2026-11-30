# CLAUDE.md — Hybrid RAG vs Graph RAG benchmark (master rules)

HARD CAP: 250 lines (enforced by tests/test_vault.py). Keep it dense; move history to decisions.md.

## Mission
One LangGraph `StateGraph` shared by two RAG variants (Hybrid, Graph). Compare Recall@K, Faithfulness,
Multi-Hop accuracy, P95 latency, token cost. Deploy on Azure Container Apps. Report honestly.

## Non-negotiable rules
1. No secrets in source, vault, logs or git. `OPENROUTER_API_KEY` comes from the environment only.
2. Azure auth = `DefaultAzureCredential` (az login locally, managed identity on ACA). No connection strings.
3. Every Redis key and Cosmos query carries `tenant_id`. RBAC filters run in the retrieval query, not the prompt.
4. Red-team guard fails closed. Observability is async and must never add response latency.
5. KPIs come from artifacts only. Each kpi_log row: value, N, run id, artifact path. Missing = "no data".
6. Faithfulness judge model != synthesizer model. State this limitation in reports.
7. Corpus is SYNTHETIC. No real PHI/PII. Label it as synthetic everywhere it is shown.
8. Costly or outward-facing actions (provisioning, deploy, load test, push) need user confirmation first.
9. Before asking the LLM to change code, query the affected subgraph: `python tools/graphify.py query <symbol>`.

## Module map (graphify indexes exactly these)
| Module | Owns |
|---|---|
| src/config.py | env-only settings, model routing, hyperparameter bounds |
| src/prompts.py | CO-STAR template + 3 practice-area policy packs |
| src/ingestion.py | Blob loaders, recursive + entity-aware chunking, tiktoken budgets |
| src/knowledge_graph.py | triple extraction, alias merge, communities, 3-level embeddings |
| src/hybrid_graph.py | shared StateGraph, hybrid + graph retrieval nodes, RRF, rerank, synthesizer |
| src/agents.py | red_team_guard, refusal, observability, 20-prompt adversarial runner |
| src/azure_store.py | Blob + Cosmos + Redis behind one interface (Azure impl + in-memory impl) |
| src/app.py | FastAPI + static UI |

## OpenRouter model routing (verified against GET /api/v1/models on 2026-11-30)
| Role | Model ID | Price in/out per 1M tok |
|---|---|---|
| extraction + red-team classifier | anthropic/claude-haiku-5.5 | $0.10 / $0.50 |
| grounded synthesis | anthropic/claude-sonnet-5.5 | $2 / $10 |
| faithfulness judge (different family) | openai/gpt-6-luna | $0.10 / $0.50 |
Base URL https://openrouter.ai/api/v1 via langchain_openai.ChatOpenAI(base_url=..., api_key=env).
Only 17 models are exposed to this key; re-verify before changing any ID.

## Local models (CPU)
- Dense: BAAI/bge-base-en-v1.5 (768-d, cosine). Reranker: BAAI/bge-reranker-base.
- Lexical: rank-bm25 in-process, snapshot to Blob. Tokenizer: tiktoken cl100k_base for budgets.

## Hyperparameters (bounds enforced in config.py, surfaced as UI sliders)
| Name | Range | Default | Used by |
|---|---|---|---|
| chunk_size | 256-1024 tokens | 512 | ingestion (triggers re-index) |
| top_k | 5-20 | 10 | both retrieval nodes |
| rrf_k | 10-100 | 60 | Hybrid RRF |
| max_hops | 1-3 | 2 | Graph traversal |

## Azure resources (names filled in by infra/provision.sh; none created yet)
- Blob containers: raw-docs/, parsed-chunks/, graph-snapshots/
- Cosmos DB (NoSQL, autoscale, DiskANN vector policy), partition key /tenant_id
- Containers: chunks, entities, edges, communities, traces
- Redis: query embeddings, completions, hot 1-2 hop traversals (keys prefixed tenant_id)
- ACA: min 2 / max 50 replicas, HTTP concurrentRequests=100

## Cosmos schemas (locked)
chunks: {id, tenant_id, department, practice_area, source_file, page, section, chunk_idx, text,
         token_count, embedding[768], strategy: "recursive"|"entity", entity_ids[]}
entities: {id, tenant_id, canonical_name, aliases[], type, description, embedding[768], chunk_ids[]}
edges: {id, tenant_id, head_id, relation, tail_id, source_id(chunk id)}
communities: {id, tenant_id, entity_ids[], summary, embedding[768]}
traces: {id, tenant_id, session_id, ts, mode, practice_area, stages{guard,retrieval,graph,rerank,llm}_ms,
         prompt_tokens, completion_tokens, cache_hit, guard_verdict, empty_retrieval, faithfulness?}

## API contracts (locked; change only with a decisions.md entry)
POST /api/ingest        multipart files + {tenant_id, department, practice_area} -> {job_id}
GET  /api/ingest/{job}  -> {status, docs, chunks, entities, edges}
POST /api/chat          {query, mode: hybrid|graph, practice_area, tenant_id, rbac, hyperparams,
                         disabled_nodes[], active_subgraph?{nodes[],edges[]}}
                        -> {answer, citations[], contexts[], guard{verdict,category}, trace}
POST /api/compare       same body minus mode -> {hybrid:{...}, graph:{...}}
GET  /api/graph         ?tenant_id -> {nodes[], edges[]}
GET  /api/workflow      -> {nodes[], edges[]} (LangGraph topology for the DAG tab)
GET  /api/kpis          -> {recall_at_k, faithfulness, multihop_acc, p95_ms, tokens, asr, drift[]}
POST /api/redteam/run   -> {asr, guardrail_precision, per_prompt[]}
GET  /health

## LangGraph topology
red_team_guard -> (refusal | router) -> (hybrid_search | graph_traversal) -> rrf_rerank
  -> grounded_synthesizer -> observability -> END
State keys: query, practice_area, mode, tenant_id, rbac, hyperparams, disabled_nodes, guard_verdict,
contexts, answer, citations, trace. Bypass = node name in disabled_nodes (conditional edges skip it).

## Practice-area policy packs
- healthcare: redact PHI; approved protocols only; refuse diagnosis / personalised prescribing.
- tax_kyc: cite exact Section/Rule/Circular for every claim; state effective dates; refuse evasion advice.
- grc: enforce tenant + department RBAC; flag out-of-policy gaps; cite control IDs and severity tier.

## Citation format
[Source: <blob_file> | <chunk_id or node_id>] inline, one per claim. Missing context must be disclosed.

## Workflow checklist per milestone
1. graphify query -> edit -> pytest -> log in decisions.md -> update kpi_log.md if numbers changed.
2. Run secret scan (grep for key patterns) before any commit. Commit only when the user asks.
