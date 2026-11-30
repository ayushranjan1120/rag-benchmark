"""Ingest the SYNTHETIC eval corpus into the configured store (STORE_BACKEND=memory|azure) and build the graph."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.azure_store import get_store  # noqa: E402
from src.ingestion import ingest_documents  # noqa: E402
from src.knowledge_graph import build_graph  # noqa: E402

CORPUS = Path(__file__).resolve().parents[1] / "eval" / "corpus"


def seed(tenant_id: str = "tenant_demo", chunk_size: int = 512, store=None) -> dict:
    store = store or get_store()
    manifest = json.loads((CORPUS / "manifest.json").read_text())
    stats = {"docs": 0, "chunks": 0}
    for name, meta in manifest.items():
        s = ingest_documents(store, [(name, (CORPUS / name).read_bytes())], tenant_id, meta["department"],
                             meta["practice_area"], chunk_size)
        stats["docs"] += s["docs"]; stats["chunks"] += s["chunks"]
    stats.update(build_graph(store, tenant_id, "all"))
    return stats


if __name__ == "__main__":
    print(seed(*(sys.argv[1:2] or ["tenant_demo"])))
