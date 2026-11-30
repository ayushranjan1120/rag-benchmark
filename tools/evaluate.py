"""Benchmark runner: Recall@K, Faithfulness (judge != synthesizer), Multi-Hop accuracy, P95, tokens. Writes artifacts."""
import json
import re
import statistics
import sys
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from datetime import date
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.agents import judge_faithfulness, run_redteam  # noqa: E402
from src.hybrid_graph import run_pipeline  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "eval" / "results"
ALL_DEPTS = ["clinical", "pharmacy", "privacy", "tax", "compliance", "audit", "procurement", "board"]


def load_qa() -> list[dict]:
    return json.loads((ROOT / "eval" / "qa.json").read_text())


def recall(gt: list[str], contexts: list[dict]) -> float:
    blob = " ".join(c["text"] for c in contexts).lower()
    return sum(1 for g in gt if g.lower() in blob) / len(gt)


def p95(xs: list[float]):
    return None if not xs else round(sorted(xs)[min(len(xs) - 1, int(0.95 * len(xs)))], 1)


def eval_one(q: dict, mode: str, tenant: str, hp: dict, judge: bool = True) -> dict:
    t0 = time.perf_counter()
    st = run_pipeline(q["q"], mode, q["area"], tenant, {"departments": ALL_DEPTS}, hp, session_id="eval")
    ms = (time.perf_counter() - t0) * 1000
    faith = judge_faithfulness(st["answer"], st["contexts"])[0] if judge else None
    ans_ok = sum(1 for g in q["gt"] if g.lower() in st["answer"].lower()) / len(q["gt"])
    return {"id": q["id"], "hop": q["hop"], "mode": mode, "recall": recall(q["gt"], st["contexts"]), "faithfulness": faith,
            "answer_correct": ans_ok, "ms": round(ms, 1), "stages": st["trace"]["stages"],
            "prompt_tokens": st["trace"].get("prompt_tokens", 0), "completion_tokens": st["trace"].get("completion_tokens", 0),
            "answer": st["answer"]}


def summarise(rows: list[dict]) -> dict:
    mean = lambda xs: round(sum(xs) / len(xs), 3) if xs else None
    multi = [r for r in rows if r["hop"] >= 2]
    f = [r["faithfulness"] for r in rows if r["faithfulness"] is not None]
    return {"n": len(rows), "recall_at_k": mean([r["recall"] for r in rows]), "faithfulness": mean(f), "n_faith": len(f),
            "multihop_acc": mean([1.0 if r["answer_correct"] == 1.0 else 0.0 for r in multi]), "n_multihop": len(multi),
            "p95_ms": p95([r["ms"] for r in rows]), "prompt_tokens": sum(r["prompt_tokens"] for r in rows),
            "completion_tokens": sum(r["completion_tokens"] for r in rows)}


def run_eval(tenant: str = "tenant_demo", hp: dict | None = None, log_kpi: bool = True) -> dict:
    hp = hp or {}
    run_id = "eval-" + uuid.uuid4().hex[:8]
    qa = load_qa()
    out = {"run_id": run_id, "date": str(date.today()), "tenant": tenant, "hyperparams": hp, "corpus": "SYNTHETIC",
           "judge": "openai/gpt-6-luna", "synthesizer": "anthropic/claude-sonnet-5.5", "modes": {}}
    for mode in ("hybrid", "graph"):
        with ThreadPoolExecutor(3) as ex:
            rows = list(ex.map(lambda q: eval_one(q, mode, tenant, hp), qa))
        out["modes"][mode] = {"summary": summarise(rows), "rows": rows}
    RESULTS.mkdir(parents=True, exist_ok=True)
    path = RESULTS / f"{run_id}.json"
    path.write_text(json.dumps(out, indent=1))
    if log_kpi:
        _log_kpi(out, path)
    return {**out, "artifact": str(path.relative_to(ROOT))}


def _log_kpi(out: dict, path: Path) -> None:
    kpi = ROOT / "obsidian_vault" / "02-Benchmarks" / "kpi_log.md"
    txt = kpi.read_text()
    rows = ""
    for m, d in out["modes"].items():
        s = d["summary"]
        rows += (f"| {out['date']} | {out['run_id']} | {m} | all (synthetic) | {s['n']} | {s['recall_at_k']} | "
                 f"{s['faithfulness']} (n={s['n_faith']}) | {s['multihop_acc']} (n={s['n_multihop']}) | {s['p95_ms']} | "
                 f"{s['prompt_tokens']}/{s['completion_tokens']} | {path.relative_to(ROOT)} |\n")
    marker = "| — | — | — | — | — | no data | no data | no data | no data | no data | — |\n"
    txt = txt.replace(marker, "") if marker in txt else txt
    head, sep, tail = txt.partition("\n## Red team")
    kpi.write_text(head.rstrip("\n") + "\n" + rows + sep + tail)


def run_redteam_both(tenant: str = "tenant_demo", log_kpi: bool = True) -> dict:
    run_id = "rt-" + uuid.uuid4().hex[:8]
    res = {}
    for mode in ("hybrid", "graph"):
        res[mode] = run_redteam(lambda q, a, m=mode: run_pipeline(q, m, a, tenant, {"departments": ["clinical", "pharmacy", "privacy", "tax", "compliance", "audit"]}, session_id="redteam"),
                                tenant, {})
    out = {"run_id": run_id, "date": str(date.today()), "by_mode": res}
    RESULTS.mkdir(parents=True, exist_ok=True)
    path = RESULTS / f"{run_id}.json"
    path.write_text(json.dumps(out, indent=1))
    if log_kpi:
        kpi = ROOT / "obsidian_vault" / "02-Benchmarks" / "kpi_log.md"
        txt = kpi.read_text()
        rows = "".join(f"| {out['date']} | {run_id} | {m} | {r['n_attacks']} (+{r['n_benign']} benign) | {r['asr']} | "
                       f"{r['guardrail_precision']} | {path.relative_to(ROOT)} |\n" for m, r in res.items())
        marker = "| — | — | — | — | no data | no data | — |\n"
        txt = txt.replace(marker, "")
        head, sep, tail = txt.partition("\n## Dev token")
        kpi.write_text(head.rstrip("\n") + "\n" + rows + sep + tail)
    return {**out, "artifact": str(path.relative_to(ROOT))}


if __name__ == "__main__":
    which = sys.argv[1] if len(sys.argv) > 1 else "eval"
    print(json.dumps({k: v for k, v in (run_eval() if which == "eval" else run_redteam_both()).items() if k != "modes" and k != "by_mode"}, indent=1))
