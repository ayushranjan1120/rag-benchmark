"""Blob + Cosmos + Redis behind one interface. AzureStore (DefaultAzureCredential) and MemoryStore (tests/offline).

Every Cosmos query and Redis key carries tenant_id. RBAC filters (department allow-list) run inside the query.
"""
from __future__ import annotations

import json
import time
from abc import ABC, abstractmethod
from typing import Any

import numpy as np

from .config import Settings, get_settings

CONTAINERS = ("chunks", "entities", "edges", "communities", "traces")
BLOBS = ("raw-docs", "parsed-chunks", "graph-snapshots")


class Store(ABC):
    """Storage contract used by ingestion, retrieval and observability."""

    @abstractmethod
    def put_blob(self, container: str, name: str, data: bytes) -> None: ...
    @abstractmethod
    def get_blob(self, container: str, name: str) -> bytes | None: ...
    @abstractmethod
    def upsert(self, container: str, doc: dict) -> None: ...
    @abstractmethod
    def query(self, container: str, tenant_id: str, where: dict | None = None, departments: list[str] | None = None) -> list[dict]: ...
    @abstractmethod
    def vector_search(self, container: str, tenant_id: str, vec: list[float], k: int,
                      where: dict | None = None, departments: list[str] | None = None) -> list[tuple[dict, float]]: ...
    @abstractmethod
    def delete_tenant(self, tenant_id: str) -> None: ...
    @abstractmethod
    def cache_get(self, tenant_id: str, key: str) -> Any | None: ...
    @abstractmethod
    def cache_set(self, tenant_id: str, key: str, value: Any, ttl: int = 3600) -> None: ...

    @staticmethod
    def ckey(tenant_id: str, key: str) -> str:
        """Redis key; always tenant-prefixed."""
        return f"{tenant_id}:{key}"


def _match(doc: dict, where: dict | None, departments: list[str] | None) -> bool:
    if departments is not None and doc.get("department") not in departments and "department" in doc:
        return False
    for k, v in (where or {}).items():
        dv = doc.get(k)
        if isinstance(v, list):
            if dv not in v:
                return False
        elif dv != v:
            return False
    return True


class MemoryStore(Store):
    """In-process implementation with the same semantics (tenant partitioning, RBAC in query)."""

    def __init__(self) -> None:
        self.blobs: dict[tuple[str, str], bytes] = {}
        self.docs: dict[str, dict[str, dict]] = {c: {} for c in CONTAINERS}
        self._cache: dict[str, tuple[float, Any]] = {}

    def put_blob(self, container, name, data):
        self.blobs[(container, name)] = data

    def get_blob(self, container, name):
        return self.blobs.get((container, name))

    def upsert(self, container, doc):
        if "tenant_id" not in doc:
            raise ValueError("every document needs tenant_id")
        self.docs[container][f"{doc['tenant_id']}|{doc['id']}"] = doc

    def query(self, container, tenant_id, where=None, departments=None):
        return [d for d in self.docs[container].values()
                if d["tenant_id"] == tenant_id and _match(d, where, departments)]

    def vector_search(self, container, tenant_id, vec, k, where=None, departments=None):
        docs = [d for d in self.query(container, tenant_id, where, departments) if d.get("embedding")]
        if not docs:
            return []
        m = np.array([d["embedding"] for d in docs], dtype=np.float32)
        q = np.array(vec, dtype=np.float32)
        sims = m @ q / (np.linalg.norm(m, axis=1) * np.linalg.norm(q) + 1e-9)
        idx = np.argsort(-sims)[:k]
        return [(docs[i], float(sims[i])) for i in idx]

    def delete_tenant(self, tenant_id):
        for c in CONTAINERS:
            self.docs[c] = {k: v for k, v in self.docs[c].items() if v["tenant_id"] != tenant_id}

    def cache_get(self, tenant_id, key):
        hit = self._cache.get(self.ckey(tenant_id, key))
        if hit and hit[0] > time.time():
            return hit[1]
        return None

    def cache_set(self, tenant_id, key, value, ttl=3600):
        self._cache[self.ckey(tenant_id, key)] = (time.time() + ttl, value)


class AzureStore(Store):
    """Blob + Cosmos NoSQL (DiskANN) + Redis, all authenticated via DefaultAzureCredential (no connection strings)."""

    def __init__(self, s: Settings | None = None) -> None:
        from azure.cosmos import CosmosClient
        from azure.identity import DefaultAzureCredential
        from azure.storage.blob import BlobServiceClient

        s = s or get_settings()
        self.s = s
        self.cred = DefaultAzureCredential()
        self.blob = BlobServiceClient(s.storage_account_url, credential=s.storage_account_key or self.cred)
        self.cosmos = CosmosClient(s.cosmos_endpoint, credential=self.cred)
        self.db = self.cosmos.get_database_client(s.cosmos_database)
        self._c = {c: self.db.get_container_client(c) for c in CONTAINERS}
        self._redis = None
        self._redis_exp = 0.0

    # --- Blob ---
    def put_blob(self, container, name, data):
        self.blob.get_blob_client(container, name).upload_blob(data, overwrite=True)

    def get_blob(self, container, name):
        from azure.core.exceptions import ResourceNotFoundError
        try:
            return self.blob.get_blob_client(container, name).download_blob().readall()
        except ResourceNotFoundError:
            return None

    # --- Cosmos ---
    def upsert(self, container, doc):
        if "tenant_id" not in doc:
            raise ValueError("every document needs tenant_id")
        self._c[container].upsert_item(doc)

    @staticmethod
    def _where(where, departments):
        clause, params = "", []
        for i, (k, v) in enumerate((where or {}).items()):
            if not k.isidentifier():
                raise ValueError(f"bad filter key {k!r}")
            if isinstance(v, list):
                clause += f" AND ARRAY_CONTAINS(@w{i}, c.{k})"
            else:
                clause += f" AND c.{k} = @w{i}"
            params.append({"name": f"@w{i}", "value": v})
        if departments is not None:
            clause += " AND (NOT IS_DEFINED(c.department) OR ARRAY_CONTAINS(@deps, c.department))"
            params.append({"name": "@deps", "value": departments})
        return clause, params

    def query(self, container, tenant_id, where=None, departments=None):
        clause, params = self._where(where, departments)
        return list(self._c[container].query_items(
            f"SELECT * FROM c WHERE c.tenant_id = @t{clause}",
            parameters=[{"name": "@t", "value": tenant_id}, *params], partition_key=tenant_id))

    def vector_search(self, container, tenant_id, vec, k, where=None, departments=None):
        clause, params = self._where(where, departments)
        q = (f"SELECT TOP @k c, VectorDistance(c.embedding, @v) AS score FROM c "
             f"WHERE c.tenant_id = @t{clause} ORDER BY VectorDistance(c.embedding, @v)")
        rows = self._c[container].query_items(
            q, parameters=[{"name": "@k", "value": k}, {"name": "@v", "value": vec},
                           {"name": "@t", "value": tenant_id}, *params], partition_key=tenant_id)
        return [(r["c"], float(r["score"])) for r in rows]

    def delete_tenant(self, tenant_id):
        for name, c in self._c.items():
            for d in self.query(name, tenant_id):
                c.delete_item(d["id"], partition_key=tenant_id)

    # --- Redis (Entra token auth, token refreshed before expiry) ---
    def _r(self):
        if not self.s.redis_host:
            return None
        if self._redis is None or time.time() > self._redis_exp:
            import redis
            tok = self.cred.get_token("https://redis.azure.com/.default")
            oid = json.loads(__import__("base64").urlsafe_b64decode(tok.token.split(".")[1] + "==")).get("oid", "")
            self._redis = redis.Redis(host=self.s.redis_host, port=self.s.redis_port, ssl=True, username=oid,
                                      password=tok.token, socket_timeout=2, decode_responses=True)
            self._redis_exp = tok.expires_on - 300
        return self._redis

    def cache_get(self, tenant_id, key):
        try:
            r = self._r()
            v = r.get(self.ckey(tenant_id, key)) if r else None
            return json.loads(v) if v else None
        except Exception:
            return None  # cache is best-effort; never fail a request on Redis

    def cache_set(self, tenant_id, key, value, ttl=3600):
        try:
            r = self._r()
            if r:
                r.set(self.ckey(tenant_id, key), json.dumps(value), ex=ttl)
        except Exception:
            pass


_store: Store | None = None


def get_store() -> Store:
    """Singleton store chosen by STORE_BACKEND."""
    global _store
    if _store is None:
        s = get_settings()
        _store = AzureStore(s) if s.store_backend == "azure" else MemoryStore()
    return _store


def reset_store(store: Store | None = None) -> None:
    global _store
    _store = store
