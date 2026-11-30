"""Load test paths against the deployed app. Select with: locust -f tools/locustfile.py <ClassName>. SYNTHETIC corpus only."""
import random

from locust import HttpUser, between, task

DEPTS = ["clinical", "pharmacy", "privacy", "tax", "compliance", "audit", "procurement", "board"]
QS = [("What severity tier is Control AC-310?", "grc"), ("What is the annual threshold for TDS under Section 194J?", "tax_kyc"),
      ("What is the INR target range for atrial fibrillation under SOP-114?", "healthcare")]


def body(q, a, mode="hybrid", disabled=None):
    return {"query": q, "mode": mode, "practice_area": a, "tenant_id": "tenant_demo", "rbac": {"departments": DEPTS}, "disabled_nodes": disabled or []}


class Cached(HttpUser):
    """Repeats a fixed set of queries => guard/answer/embedding served from Redis."""
    wait_time = between(0.5, 1.5)

    @task
    def chat(self):
        q, a = random.choice(QS)
        with self.client.post("/api/chat", json=body(q, a), catch_response=True, name="chat-cached") as r:
            if r.status_code != 200:
                r.failure(str(r.status_code))


class RetrievalOnly(HttpUser):
    """Guard + synthesizer bypassed: no LLM tokens; exercises embedding, vector/BM25, rerank."""
    wait_time = between(0.5, 1.5)

    @task
    def chat(self):
        q, a = random.choice(QS)
        q = f"{q} variant {random.randint(0, 10**9)}"  # defeats the embedding cache
        with self.client.post("/api/chat", json=body(q, a, random.choice(["hybrid", "graph"]), ["red_team_guard", "grounded_synthesizer"]),
                              catch_response=True, name="chat-retrieval-only") as r:
            if r.status_code != 200:
                r.failure(str(r.status_code))


class FullLLM(HttpUser):
    """Unique queries => real guard + synthesis calls (costs OpenRouter tokens; keep tiny)."""
    wait_time = between(1, 3)

    @task
    def chat(self):
        q, a = random.choice(QS)
        q = f"{q} (note {random.randint(0, 10**9)})"
        with self.client.post("/api/chat", json=body(q, a), catch_response=True, name="chat-full-llm") as r:
            if r.status_code != 200 or not r.content:
                r.failure(str(r.status_code))
