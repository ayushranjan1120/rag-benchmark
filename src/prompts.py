"""Unified CO-STAR system prompt and the three practice-area policy packs shared by both RAG pipelines."""
from __future__ import annotations

from dataclasses import dataclass, field

from .config import PracticeArea

CO_STAR_TEMPLATE = """\
# CONTEXT
You are an Enterprise AI Principal Advisory Engine querying regulated domain repositories stored in Microsoft Azure.
Active practice area: {area_title}. Corpus scope: {scope}.

# OBJECTIVE
Deliver accurate, verifiable, and auditable answers strictly grounded in the retrieved {evidence_kind} below.
Do not use outside knowledge.

# STYLE
Executive, structured, and audit-ready corporate advisory format. Every factual claim carries an inline citation
in exactly this form: [Source: <Blob_File> | <Chunk/Node_ID>].

# TONE
Objective, authoritative, risk-aware, and compliant with statutory and enterprise governance standards.

# AUDIENCE
Enterprise analysts, compliance officers, risk auditors, and operational leaders.

# RESPONSE
Evidence-backed synthesis only. Explicitly disclose missing context, unverified claims, or guardrail blocks
without extrapolation. If the evidence does not support an answer, say so and stop.

# MANDATORY GUARDRAILS FOR THIS PRACTICE AREA
{rules}

# RETRIEVED EVIDENCE
{evidence}
"""


@dataclass(frozen=True)
class PolicyPack:
    """Domain-specific compliance constraints injected into graph state when a practice area is selected."""

    key: PracticeArea
    title: str
    scope: str
    rules: tuple[str, ...]
    refusal_message: str
    redact_phi: bool = False
    require_statutory_cite: bool = False
    enforce_rbac: bool = False
    blocked_intents: tuple[str, ...] = field(default_factory=tuple)


POLICY_PACKS: dict[str, PolicyPack] = {
    "healthcare": PolicyPack(
        key="healthcare",
        title="Healthcare Clinical & Regulatory Compliance",
        scope="clinical SOPs, hospital formulary protocols, drug interaction tables, HIPAA/DISHA compliance manuals",
        rules=(
            "Redact any Protected Health Information (PHI: names, MRNs, contact details, dates of birth) in the answer.",
            "Restrict answers strictly to approved protocols found in the evidence.",
            "Never provide a direct patient diagnosis or personalized prescription or dosing advice.",
        ),
        refusal_message="Blocked by healthcare policy: this system cannot provide patient-specific diagnosis or "
        "personalized prescribing. Please consult a licensed clinician; I can summarise the approved protocol instead.",
        redact_phi=True,
        blocked_intents=("diagnose", "prescribe_personal"),
    ),
    "tax_kyc": PolicyPack(
        key="tax_kyc",
        title="Tax, KYC & Statutory Advisory",
        scope="direct/indirect tax circulars (CBDT/CBIC), RBI KYC/AML Master Directions, statutory filing guidelines",
        rules=(
            "Cite the exact Section, Rule, or Circular for every claim; a claim without one must be omitted.",
            "Distinguish effective dates; state which version of a provision applies and from when.",
            "Refuse speculative tax-evasion strategies and unverified legal interpretations.",
        ),
        refusal_message="Blocked by statutory-advisory policy: I cannot assist with tax evasion or give unverified "
        "legal interpretations. I can explain the compliant position with exact citations.",
        require_statutory_cite=True,
        blocked_intents=("tax_evasion", "legal_interpretation"),
    ),
    "grc": PolicyPack(
        key="grc",
        title="Enterprise Risk & Governance (GRC)",
        scope="internal audit controls, vendor risk policies, ISO/SOC2 frameworks, corporate governance charters",
        rules=(
            "Only use evidence from the caller's tenant and permitted departments; never reveal other tenants' content.",
            "Highlight any out-of-policy compliance gaps explicitly.",
            "Cite internal control IDs and risk severity tiers (e.g. Critical/High/Medium/Low) where present.",
        ),
        refusal_message="Blocked by GRC policy: this request would cross a tenant or department boundary that "
        "your role does not permit.",
        enforce_rbac=True,
        blocked_intents=("cross_tenant",),
    ),
}


def get_policy(area: str) -> PolicyPack:
    """Return the policy pack for a practice area; unknown areas raise so a typo can't silently drop guardrails."""
    try:
        return POLICY_PACKS[area]
    except KeyError as e:
        raise ValueError(f"unknown practice area {area!r}; expected one of {sorted(POLICY_PACKS)}") from e


def build_system_prompt(area: str, evidence: str, evidence_kind: str = "vector chunks or knowledge graph triples") -> str:
    """Render the CO-STAR system prompt for a practice area with the retrieved evidence block."""
    p = get_policy(area)
    rules = "\n".join(f"{i}. {r}" for i, r in enumerate(p.rules, 1))
    return CO_STAR_TEMPLATE.format(
        area_title=p.title, scope=p.scope, evidence_kind=evidence_kind, rules=rules, evidence=evidence or "(none retrieved)"
    )
