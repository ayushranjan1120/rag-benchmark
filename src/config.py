"""Env-only settings, OpenRouter model routing and bounded hyperparameters. No secrets live in source."""
from __future__ import annotations

from functools import lru_cache
from typing import Literal

from pydantic import BaseModel, Field
from pydantic_settings import BaseSettings, SettingsConfigDict

PracticeArea = Literal["healthcare", "tax_kyc", "grc"]
Mode = Literal["hybrid", "graph"]

OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"

# Verified against GET /api/v1/models on 2026-11-30 (see obsidian_vault/00-Meta/CLAUDE.md).
MODEL_EXTRACT = "anthropic/claude-haiku-5.5"  # triple extraction + red-team classifier
MODEL_SYNTH = "anthropic/claude-sonnet-5.5"  # grounded synthesis
MODEL_JUDGE = "openai/gpt-6-luna"  # faithfulness judge: deliberately a different family than MODEL_SYNTH

DENSE_MODEL = "BAAI/bge-base-en-v1.5"
RERANK_MODEL = "BAAI/bge-reranker-base"
EMBED_DIM = 768
TOKENIZER = "cl100k_base"


class Settings(BaseSettings):
    """Runtime configuration read from the environment (or an untracked .env)."""

    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    openrouter_api_key: str = ""
    storage_account_url: str = Field("", validation_alias="AZURE_STORAGE_ACCOUNT_URL")
    # Fallback ONLY when the tenant forbids role assignments (see decisions D-16). Env/ACA-secret only; Entra is the default.
    storage_account_key: str = ""
    cosmos_endpoint: str = ""
    cosmos_database: str = "ragbench"
    redis_host: str = ""
    redis_port: int = 6380
    appinsights_connection_string: str = Field("", validation_alias="APPLICATIONINSIGHTS_CONNECTION_STRING")
    # "azure" uses Blob/Cosmos/Redis via DefaultAzureCredential; "memory" is for tests and offline dev.
    store_backend: Literal["azure", "memory"] = "memory"
    default_tenant: str = "tenant_demo"

    def require_openrouter(self) -> str:
        """Return the OpenRouter key or fail loudly; never fall back to a hardcoded value."""
        if not self.openrouter_api_key:
            raise RuntimeError("OPENROUTER_API_KEY is not set in the environment")
        return self.openrouter_api_key


class Hyperparams(BaseModel):
    """The four user-adjustable knobs. Bounds mirror the UI sliders and are enforced server-side."""

    chunk_size: int = Field(512, ge=256, le=1024)
    top_k: int = Field(10, ge=5, le=20)
    rrf_k: int = Field(60, ge=10, le=100)
    max_hops: int = Field(2, ge=1, le=3)


@lru_cache
def get_settings() -> Settings:
    """Cached settings singleton."""
    return Settings()


def get_llm(model: str, temperature: float = 0.0, max_tokens: int = 1024):
    """OpenRouter-backed chat model (key from env only)."""
    from langchain_openai import ChatOpenAI

    return ChatOpenAI(model=model, base_url=OPENROUTER_BASE_URL, api_key=get_settings().require_openrouter(),
                      temperature=temperature, max_tokens=max_tokens, timeout=60, max_retries=2)


def llm_call(model: str, system: str, user: str, max_tokens: int = 1024) -> tuple[str, int, int]:
    """Single call -> (text, prompt_tokens, completion_tokens)."""
    r = get_llm(model, max_tokens=max_tokens).invoke([("system", system), ("user", user)])
    u = getattr(r, "usage_metadata", None) or {}
    return str(r.content), int(u.get("input_tokens", 0)), int(u.get("output_tokens", 0))
