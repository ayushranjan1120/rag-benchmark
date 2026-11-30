"""Blob loaders, recursive + entity-aware chunking, tiktoken budgets, local dense embeddings."""
from __future__ import annotations

import io
import re
import threading
from dataclasses import dataclass
from functools import lru_cache
from pathlib import PurePosixPath

import tiktoken
from langchain_text_splitters import RecursiveCharacterTextSplitter

from .azure_store import Store
from .config import DENSE_MODEL, TOKENIZER


@dataclass
class Page:
    text: str
    page: int = 1


@lru_cache
def _enc():
    return tiktoken.get_encoding(TOKENIZER)


def count_tokens(text: str) -> int:
    return len(_enc().encode(text))


def truncate_tokens(text: str, budget: int) -> str:
    """Hard token-level truncation used before synthesis."""
    ids = _enc().encode(text)
    return text if len(ids) <= budget else _enc().decode(ids[:budget])


# ---------- loaders ----------
def load_document(name: str, data: bytes) -> list[Page]:
    """Parse PDF / DOCX / Markdown / text into pages (page numbers preserved for PDF)."""
    ext = PurePosixPath(name).suffix.lower()
    if ext == ".pdf":
        from pypdf import PdfReader
        return [Page(p.extract_text() or "", i + 1) for i, p in enumerate(PdfReader(io.BytesIO(data)).pages)]
    if ext == ".docx":
        from docx import Document
        parts = []
        for p in Document(io.BytesIO(data)).paragraphs:
            if not p.text.strip():
                continue
            lvl = p.style.name.replace("Heading ", "") if p.style.name.startswith("Heading") else None
            parts.append(("#" * int(lvl) + " " if lvl and lvl.isdigit() else "") + p.text)
        return [Page("\n\n".join(parts), 1)]
    if ext in (".md", ".txt", ""):
        return [Page(data.decode("utf-8", errors="replace"), 1)]
    raise ValueError(f"unsupported file type {ext!r}")


# ---------- chunking ----------
_HEAD = re.compile(r"^(#{1,6})\s+(.*)$", re.M)


def _sections(text: str) -> list[tuple[str, str]]:
    """Split on markdown headings -> [(section_path, body)] preserving the header hierarchy."""
    out, stack, last = [], [], 0
    matches = list(_HEAD.finditer(text))
    if not matches:
        return [("", text)]
    if matches[0].start() > 0 and text[: matches[0].start()].strip():
        out.append(("", text[: matches[0].start()]))
    for i, m in enumerate(matches):
        lvl = len(m.group(1))
        stack = [s for s in stack if s[0] < lvl] + [(lvl, m.group(2).strip())]
        end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
        body = text[m.end():end].strip()
        if body:
            out.append((" > ".join(s[1] for s in stack), body))
    return out


def chunk_recursive(pages: list[Page], chunk_size: int) -> list[dict]:
    """Recursive token-based chunking with 10% overlap; section headers are prefixed to every chunk."""
    splitter = RecursiveCharacterTextSplitter.from_tiktoken_encoder(
        encoding_name=TOKENIZER, chunk_size=chunk_size, chunk_overlap=max(1, chunk_size // 10))
    out = []
    for pg in pages:
        for section, body in _sections(pg.text):
            for piece in splitter.split_text(body):
                text = f"[{section}] {piece}" if section else piece
                out.append({"page": pg.page, "section": section, "text": text})
    return out


def chunk_entity_aware(pages: list[Page], chunk_size: int) -> list[dict]:
    """Sentence-boundary chunking: never splits a sentence (so an entity mention is never cut in half).

    entity_ids are attached later by knowledge_graph (bi-directional chunk<->entity pointers).
    """
    out = []
    for pg in pages:
        for section, body in _sections(pg.text):
            sents = re.split(r"(?<=[.!?])\s+|\n{2,}", body)
            cur, n = [], 0
            for s in sents:
                t = count_tokens(s)
                if cur and n + t > chunk_size:
                    out.append({"page": pg.page, "section": section, "text": _wrap(section, cur)})
                    cur, n = [], 0
                cur.append(s)
                n += t
            if cur:
                out.append({"page": pg.page, "section": section, "text": _wrap(section, cur)})
    return out


def _wrap(section: str, sents: list[str]) -> str:
    body = " ".join(s.strip() for s in sents if s.strip())
    return f"[{section}] {body}" if section else body


# ---------- embeddings ----------
_EMB_SEM = threading.BoundedSemaphore(3)


class Embedder:
    """Lazy bge-base-en-v1.5 (768-d, normalised => cosine)."""

    def __init__(self) -> None:
        self._m = None

    def _model(self):
        if self._m is None:
            from sentence_transformers import SentenceTransformer
            self._m = SentenceTransformer(DENSE_MODEL, device="cpu")
        return self._m

    def embed(self, texts: list[str], query: bool = False) -> list[list[float]]:
        if not texts:
            return []
        pre = "Represent this sentence for searching relevant passages: " if query else ""
        with _EMB_SEM:
            v = self._model().encode([pre + t for t in texts], normalize_embeddings=True, batch_size=16, show_progress_bar=False)
        return v.tolist()


_embedder = Embedder()


def get_embedder() -> Embedder:
    return _embedder


# ---------- pipeline ----------
def ingest_documents(store: Store, files: list[tuple[str, bytes]], tenant_id: str, department: str,
                     practice_area: str, chunk_size: int = 512) -> dict:
    """Store raw files in Blob, chunk with BOTH strategies, embed, and upsert chunk docs. Returns stats + chunk list."""
    emb = get_embedder()
    docs, chunks = 0, []
    for name, data in files:
        store.put_blob("raw-docs", f"{tenant_id}/{name}", data)
        pages = load_document(name, data)
        docs += 1
        stem = PurePosixPath(name).stem
        for strategy, fn, tag in (("recursive", chunk_recursive, "r"), ("entity", chunk_entity_aware, "e")):
            for i, c in enumerate(fn(pages, chunk_size)):
                chunks.append({
                    "id": f"{stem}-{tag}{i}", "tenant_id": tenant_id, "department": department,
                    "practice_area": practice_area, "source_file": name, "page": c["page"], "section": c["section"],
                    "chunk_idx": i, "text": c["text"], "token_count": count_tokens(c["text"]),
                    "strategy": strategy, "entity_ids": []})
    vecs = emb.embed([c["text"] for c in chunks])
    for c, v in zip(chunks, vecs):
        c["embedding"] = v
        store.upsert("chunks", c)
    for container in ("parsed-chunks",):
        import json
        store.put_blob(container, f"{tenant_id}/chunks.json",
                       json.dumps([{k: v for k, v in c.items() if k != "embedding"} for c in chunks]).encode())
    return {"docs": docs, "chunks": len(chunks)}
