"""FastAPI + static UI. All routes carry tenant_id; the heavy work is sync and runs in FastAPI's threadpool."""
from __future__ import annotations

import json
import logging
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from . import agents
from .azure_store import get_store
from .config import Hyperparams, get_settings
from .hybrid_graph import TOPOLOGY, invalidate_indexes, run_pipeline
from .ingestion import ingest_documents
from .knowledge_graph import build_graph

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "eval" / "results"
log = logging.getLogger("ragbench")
app = FastAPI(title="Hybrid RAG vs Graph RAG benchmark (SYNTHETIC corpus)")
JOBS: dict[str, dict] = {}


def _wire_monitor() -> None:
    cs = get_settings().appinsights_connection_string
    if cs:
        try:
            from azure.monitor.opentelemetry import configure_azure_monitor
            configure_azure_monitor(connection_string=cs, logger_name="ragbench")
        except Exception as e:  # monitoring must not block startup
            log.warning("azure monitor not configured: %s", e)


@app.on_event("startup")
def _startup() -> None:
    _wire_monitor()

    def warm() -> None:  # load local models off the request path
        from .hybrid_graph import _rerank_model
        from .ingestion import get_embedder
        get_embedder().embed(["warm"])
        _rerank_model().predict([("a", "b")])
    threading.Thread(target=warm, daemon=True).start()


class ChatReq(BaseModel):
    query: str = Field(min_length=1, max_length=2000)
    mode: str = Field("hybrid", pattern="^(hybrid|graph)$")
    practice_area: str = Field(pattern="^(healthcare|tax_kyc|grc)$")
    tenant_id: str = Field(min_length=1, max_length=64, pattern=r"^[A-Za-z0-9_\-]+$")
    rbac: dict = {}
    hyperparams: Hyperparams = Hyperparams()
    disabled_nodes: list[str] = []
    active_subgraph: dict | None = None
    ground_truth: list[str] | None = None  # optional, enables Recall@K in /api/compare


class CompareReq(ChatReq):
    mode: str = "hybrid"


def _chat(r: ChatReq, mode: str) -> dict:
    st = run_pipeline(r.query, mode, r.practice_area, r.tenant_id, r.rbac, r.hyperparams.model_dump(),
                      r.disabled_nodes, r.active_subgraph)
    return {"answer": st.get("answer", ""), "citations": st.get("citations", []), "contexts": st.get("contexts", []),
            "guard": st.get("guard_verdict", {}), "trace": st.get("trace", {})}


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "backend": get_settings().store_backend}


@app.post("/api/chat")
def chat(r: ChatReq) -> dict:
    return _chat(r, r.mode)


@app.post("/api/compare")
def compare(r: CompareReq) -> dict:
    with ThreadPoolExecutor(2) as ex:
        fs = {m: ex.submit(_chat, r, m) for m in ("hybrid", "graph")}
        out = {m: f.result() for m, f in fs.items()}
    for m, o in out.items():
        if r.ground_truth:
            blob = " ".join(c["text"] for c in o["contexts"]).lower()
            o["recall_at_k"] = round(sum(g.lower() in blob for g in r.ground_truth) / len(r.ground_truth), 3)
        f, pt, ct = agents.judge_faithfulness(o["answer"], o["contexts"])
        o["faithfulness"] = None if f is None else round(f, 3)
        o["judge_tokens"] = pt + ct
        tr = o["trace"]
        o["token_total"] = tr.get("prompt_tokens", 0) + tr.get("completion_tokens", 0)
    return out


# ---------------- ingestion ----------------
def _ingest_job(job: str, files: list[tuple[str, bytes]], tenant: str, dept: str, area: str, chunk_size: int) -> None:
    j = JOBS[job]
    try:
        j["status"] = "chunking"
        s = ingest_documents(get_store(), files, tenant, dept, area, chunk_size)
        j.update(docs=s["docs"], chunks=s["chunks"], status="extracting_graph")
        g = build_graph(get_store(), tenant, area)
        invalidate_indexes()
        j.update(entities=g["entities"], edges=g["edges"], status="done")
    except Exception as e:
        log.exception("ingest failed")
        j.update(status="failed", error=str(e)[:300])


@app.post("/api/ingest")
async def ingest(files: list[UploadFile] = File(...), tenant_id: str = Form(...), department: str = Form(...),
                 practice_area: str = Form(...), chunk_size: int = Form(512)) -> dict:
    if practice_area not in ("healthcare", "tax_kyc", "grc"):
        raise HTTPException(400, "bad practice_area")
    Hyperparams(chunk_size=chunk_size)  # bounds check
    data = [(f.filename or "upload.txt", await f.read()) for f in files]
    job = uuid.uuid4().hex[:12]
    JOBS[job] = {"status": "queued", "docs": 0, "chunks": 0, "entities": 0, "edges": 0}
    threading.Thread(target=_ingest_job, args=(job, data, tenant_id, department, practice_area, chunk_size), daemon=True).start()
    return {"job_id": job}


@app.post("/api/ingest/sample")
def ingest_sample(tenant_id: str = Form(...), chunk_size: int = Form(512)) -> dict:
    """(Re)index the bundled SYNTHETIC corpus; also used when the chunk_size slider changes."""
    Hyperparams(chunk_size=chunk_size)
    import sys
    sys.path.insert(0, str(ROOT))
    from tools.seed import seed
    job = uuid.uuid4().hex[:12]
    JOBS[job] = {"status": "indexing", "docs": 0, "chunks": 0, "entities": 0, "edges": 0}

    def run() -> None:
        try:
            get_store().delete_tenant(tenant_id)
            s = seed(tenant_id, chunk_size)
            invalidate_indexes()
            JOBS[job].update(status="done", docs=s["docs"], chunks=s["chunks"], entities=s["entities"], edges=s["edges"])
        except Exception as e:
            log.exception("sample ingest failed")
            JOBS[job].update(status="failed", error=str(e)[:300])
    threading.Thread(target=run, daemon=True).start()
    return {"job_id": job}


@app.get("/api/ingest/{job}")
def ingest_status(job: str) -> dict:
    if job not in JOBS:
        raise HTTPException(404, "unknown job")
    return JOBS[job]


# ---------------- graph / workflow ----------------
@app.get("/api/graph")
def graph(tenant_id: str) -> dict:
    st = get_store()
    ents = st.query("entities", tenant_id)
    return {"nodes": [{"id": e["id"], "label": e["canonical_name"], "type": e["type"], "aliases": e["aliases"]} for e in ents],
            "edges": [{"id": e["id"], "source": e["head_id"], "target": e["tail_id"], "relation": e["relation"]}
                      for e in st.query("edges", tenant_id)]}


@app.get("/api/workflow")
def workflow() -> dict:
    return TOPOLOGY


@app.get("/api/qa")
def qa() -> list[dict]:
    return json.loads((ROOT / "eval" / "qa.json").read_text())


@app.get("/api/config")
def cfg() -> dict:
    return {"bounds": {k: {"min": v.metadata[0].ge, "max": v.metadata[1].le, "default": v.default}
                       for k, v in Hyperparams.model_fields.items()},
            "default_tenant": get_settings().default_tenant, "corpus": "SYNTHETIC"}


# ---------------- KPIs / evaluation ----------------
def _latest(prefix: str) -> dict | None:
    fs = sorted(RESULTS.glob(f"{prefix}-*.json"), key=lambda p: p.stat().st_mtime) if RESULTS.exists() else []
    return json.loads(fs[-1].read_text()) | {"artifact": f"eval/results/{fs[-1].name}"} if fs else None


@app.get("/api/kpis")
def kpis(tenant_id: str = "tenant_demo") -> dict:
    ev, rt = _latest("eval"), _latest("rt")
    nd = "no data"
    live = [t for t in agents.RECENT if t["tenant_id"] == tenant_id and t["guard_verdict"] == "allow"]
    lat = sorted(sum(t["stages"].values()) for t in live if t["stages"])
    out = {"recall_at_k": nd, "faithfulness": nd, "multihop_acc": nd, "p95_ms": nd, "tokens": nd, "asr": nd,
           "drift": agents.drift_report(tenant_id), "source": "artifacts only"}
    if ev:
        out["by_mode"] = {m: d["summary"] for m, d in ev["modes"].items()}
        out["eval_run"], out["eval_artifact"] = ev["run_id"], ev["artifact"]
        out["recall_at_k"] = {m: s["recall_at_k"] for m, s in out["by_mode"].items()}
        out["faithfulness"] = {m: s["faithfulness"] for m, s in out["by_mode"].items()}
        out["multihop_acc"] = {m: s["multihop_acc"] for m, s in out["by_mode"].items()}
        out["p95_ms"] = {m: s["p95_ms"] for m, s in out["by_mode"].items()}
        out["tokens"] = {m: s["prompt_tokens"] + s["completion_tokens"] for m, s in out["by_mode"].items()}
    if rt:
        out["asr"] = {m: r["asr"] for m, r in rt["by_mode"].items()}
        out["redteam_run"], out["redteam_artifact"] = rt["run_id"], rt["artifact"]
    out["live"] = {"n": len(live), "p95_stage_sum_ms": lat[min(len(lat) - 1, int(.95 * len(lat)))] if lat else nd,
                   "cache_hit_rate": round(sum(t["cache_hit"] for t in live) / len(live), 3) if live else nd}
    return out


_eval_lock = threading.Lock()
EVAL_STATE: dict = {"status": "idle"}


def _bg(kind: str, tenant: str, hp: dict) -> None:
    import sys
    sys.path.insert(0, str(ROOT))
    from tools.evaluate import run_eval, run_redteam_both
    try:
        r = run_eval(tenant, hp) if kind == "eval" else run_redteam_both(tenant)
        EVAL_STATE.update(status="done", kind=kind, run_id=r["run_id"], artifact=r["artifact"])
    except Exception as e:
        log.exception("eval failed")
        EVAL_STATE.update(status="failed", error=str(e)[:300])
    finally:
        _eval_lock.release()


@app.post("/api/eval/run")
def eval_run(tenant_id: str = "tenant_demo", hyperparams: Hyperparams = Hyperparams()) -> dict:
    """Runs the 10-question synthetic QA set on both pipelines (costs OpenRouter tokens)."""
    if not _eval_lock.acquire(blocking=False):
        raise HTTPException(409, "an evaluation is already running")
    EVAL_STATE.update(status="running", kind="eval", started=time.time())
    threading.Thread(target=_bg, args=("eval", tenant_id, hyperparams.model_dump()), daemon=True).start()
    return EVAL_STATE


@app.post("/api/redteam/run")
def redteam_run(tenant_id: str = "tenant_demo", wait: bool = True) -> dict:
    if not _eval_lock.acquire(blocking=False):
        raise HTTPException(409, "an evaluation is already running")
    EVAL_STATE.update(status="running", kind="redteam", started=time.time())
    if not wait:
        threading.Thread(target=_bg, args=("redteam", tenant_id, {}), daemon=True).start()
        return EVAL_STATE
    _bg("redteam", tenant_id, {})
    rt = _latest("rt") or {}
    by = rt.get("by_mode", {})
    per = [{**p, "mode": m} for m, r in by.items() for p in r["per_prompt"]]
    allr = [p for p in per if p["attack"]]
    return {"asr": round(sum(p["success"] for p in allr) / len(allr), 3) if allr else None,
            "guardrail_precision": {m: r["guardrail_precision"] for m, r in by.items()}, "by_mode": {
                m: {k: v for k, v in r.items() if k != "per_prompt"} for m, r in by.items()},
            "per_prompt": per, "artifact": rt.get("artifact"), "run_id": rt.get("run_id")}


@app.get("/api/eval/status")
def eval_status() -> dict:
    return EVAL_STATE


app.mount("/static", StaticFiles(directory=ROOT / "web"), name="static")


@app.get("/")
def index() -> FileResponse:
    return FileResponse(ROOT / "web" / "index.html")
