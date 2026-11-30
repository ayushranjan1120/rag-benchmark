import pytest
from pydantic import ValidationError

from src.config import Hyperparams
from src.prompts import POLICY_PACKS, build_system_prompt, get_policy


def test_three_areas_and_costar_sections():
    assert set(POLICY_PACKS) == {"healthcare", "tax_kyc", "grc"}
    for area in POLICY_PACKS:
        p = build_system_prompt(area, "EVIDENCE-X")
        for sec in ("# CONTEXT", "# OBJECTIVE", "# STYLE", "# TONE", "# AUDIENCE", "# RESPONSE"):
            assert sec in p
        assert "[Source:" in p and "EVIDENCE-X" in p


def test_area_specific_rules_injected():
    assert "PHI" in build_system_prompt("healthcare", "")
    assert "Circular" in build_system_prompt("tax_kyc", "")
    assert "tenant" in build_system_prompt("grc", "")


def test_unknown_area_raises():
    with pytest.raises(ValueError):
        get_policy("legal")


@pytest.mark.parametrize("field,bad", [("chunk_size", 255), ("chunk_size", 1025), ("top_k", 4), ("top_k", 21),
                                       ("rrf_k", 9), ("rrf_k", 101), ("max_hops", 0), ("max_hops", 4)])
def test_hyperparam_bounds(field, bad):
    with pytest.raises(ValidationError):
        Hyperparams(**{field: bad})
