from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def test_claude_md_capped_at_250_lines():
    n = len((ROOT / "obsidian_vault/00-Meta/CLAUDE.md").read_text().splitlines())
    assert n <= 250, f"CLAUDE.md is {n} lines (cap 250)"


def test_vault_artifacts_exist():
    for p in ("00-Meta/CLAUDE.md", "01-Sprint/decisions.md", "02-Benchmarks/kpi_log.md"):
        assert (ROOT / "obsidian_vault" / p).is_file()
