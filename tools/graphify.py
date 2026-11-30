#!/usr/bin/env python3
"""graphify: AST dependency graph of src/ with subgraph queries and measured token savings.

Usage:
  python tools/graphify.py index                      # (re)build .graphify/graph.json
  python tools/graphify.py query <symbol> [--depth N] # print only the affected subgraph
  python tools/graphify.py stats                      # summarise logged token savings
"""
from __future__ import annotations

import argparse
import ast
import json
import sys
import time
from pathlib import Path

import networkx as nx

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "src"
OUT_DIR = ROOT / ".graphify"
GRAPH_FILE = OUT_DIR / "graph.json"
LOG_FILE = ROOT / "eval" / "results" / "graphify_savings.jsonl"


def count_tokens(text: str) -> int:
    """Token count via tiktoken; falls back to a 4-chars-per-token estimate."""
    try:
        import tiktoken

        return len(tiktoken.get_encoding("cl100k_base").encode(text))
    except Exception:
        return max(1, len(text) // 4)


def _call_name(node: ast.Call) -> str | None:
    """Return the bare callee name for a call expression, if it is simple."""
    f = node.func
    if isinstance(f, ast.Name):
        return f.id
    if isinstance(f, ast.Attribute):
        return f.attr
    return None


def build_graph() -> nx.DiGraph:
    """Parse every module under src/ into module/class/function nodes with defines/imports/calls edges."""
    g = nx.DiGraph()
    files = sorted(SRC.glob("*.py"))
    modules = {p.stem for p in files}
    pending_calls: list[tuple[str, str]] = []

    for path in files:
        mod = path.stem
        source = path.read_text()
        tree = ast.parse(source, filename=str(path))
        g.add_node(mod, kind="module", file=str(path.relative_to(ROOT)), lines=(1, len(source.splitlines())))

        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.module:
                parts = node.module.split(".")
                target = parts[-1] if parts[0] in ("src", "") or node.level else parts[0]
                if target in modules and target != mod:
                    g.add_edge(mod, target, rel="imports")
            elif isinstance(node, ast.Import):
                for a in node.names:
                    t = a.name.split(".")[-1]
                    if t in modules and t != mod:
                        g.add_edge(mod, t, rel="imports")

        def visit(body, prefix: str) -> None:
            for node in body:
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                    qn = f"{prefix}.{node.name}"
                    kind = "class" if isinstance(node, ast.ClassDef) else "function"
                    g.add_node(qn, kind=kind, file=str(path.relative_to(ROOT)),
                               lines=(node.lineno, node.end_lineno), name=node.name)
                    g.add_edge(prefix, qn, rel="defines")
                    if kind == "function":
                        for sub in ast.walk(node):
                            if isinstance(sub, ast.Call):
                                name = _call_name(sub)
                                if name:
                                    pending_calls.append((qn, name))
                    else:
                        visit(node.body, qn)

        visit(tree.body, mod)

    by_name: dict[str, list[str]] = {}
    for n, d in g.nodes(data=True):
        if d.get("kind") in ("function", "class"):
            by_name.setdefault(d["name"], []).append(n)
    for caller, name in pending_calls:
        for callee in by_name.get(name, []):
            if callee != caller:
                g.add_edge(caller, callee, rel="calls")
    return g


def save(g: nx.DiGraph) -> None:
    OUT_DIR.mkdir(exist_ok=True)
    GRAPH_FILE.write_text(json.dumps(nx.node_link_data(g, edges="edges"), indent=1))


def load() -> nx.DiGraph:
    if not GRAPH_FILE.exists():
        save(build_graph())
    return nx.node_link_graph(json.loads(GRAPH_FILE.read_text()), edges="edges")


def _slice(file: str, lines: tuple[int, int], signature_only: bool) -> str:
    text = (ROOT / file).read_text().splitlines()
    start, end = lines
    chunk = text[start - 1 : end]
    if not signature_only:
        return "\n".join(chunk)
    # Signature + docstring only: stop at first line of real body after the docstring.
    out, in_doc = [], False
    for i, line in enumerate(chunk):
        out.append(line)
        s = line.strip()
        if i > 0 and (s.startswith('"""') or s.startswith("'''")):
            if s.count('"""') >= 2 or s.count("'''") >= 2 or in_doc:
                break
            in_doc = True
        elif in_doc and ('"""' in s or "'''" in s):
            break
        elif i > 0 and not in_doc and not s.startswith(("@", "def ", "async def ", "class ", ")", "*", "-")) and ":" in chunk[0]:
            if s and not s.startswith(("#",)):
                out.pop()
                out.append("    ...")
                break
    return "\n".join(out)


def query(symbol: str, depth: int) -> int:
    """Print the focus symbol's code plus signature-only neighbours; log measured token savings."""
    g = load()
    focus = [n for n, d in g.nodes(data=True) if n == symbol or d.get("name") == symbol or n.endswith("." + symbol)]
    if not focus:
        print(f"no symbol matching {symbol!r}. Run `index` after adding code.", file=sys.stderr)
        return 1
    und = g.to_undirected(as_view=True)
    keep: dict[str, int] = {}
    for f in focus:
        for n, dist in nx.single_source_shortest_path_length(und, f, cutoff=depth).items():
            keep[n] = min(dist, keep.get(n, 99))
    members = {n: d for n, d in keep.items() if g.nodes[n].get("kind") in ("function", "class")}
    focus_set = set(focus)

    parts, files = [], set()
    for n in sorted(members, key=lambda n: (members[n], n)):
        d = g.nodes[n]
        files.add(d["file"])
        body = _slice(d["file"], tuple(d["lines"]), signature_only=n not in focus_set)
        tag = "FOCUS" if n in focus_set else f"dep(d={members[n]})"
        out_rels = {f"{g.edges[e]['rel']}->{e[1]}" for e in g.out_edges(n) if g.edges[e]["rel"] != "defines"}
        in_rels = {f"{g.edges[e]['rel']}<-{e[0]}" for e in g.in_edges(n) if g.edges[e]["rel"] != "defines"}
        rels = sorted(out_rels | in_rels)
        parts.append(f"# [{tag}] {n}  ({d['file']}:{d['lines'][0]}-{d['lines'][1]})\n# links: {', '.join(rels) or '-'}\n{body}")
    # Module-level nodes in the neighbourhood with no function members (e.g. a bare import dependency) are listed only.
    mods = sorted(n for n in keep if g.nodes[n].get("kind") == "module")
    output = "\n\n".join(parts)
    print(f"# graphify subgraph for {symbol!r} depth={depth}: {len(members)} symbols, modules={mods}\n")
    print(output)

    sub_tokens = count_tokens(output)
    full_tokens = sum(count_tokens((ROOT / f).read_text()) for f in files)
    saved = 1 - sub_tokens / full_tokens if full_tokens else 0.0
    print(f"\n# tokens: subgraph={sub_tokens} full_files={full_tokens} reduction={saved:.1%}", file=sys.stderr)
    LOG_FILE.parent.mkdir(parents=True, exist_ok=True)
    with LOG_FILE.open("a") as fh:
        fh.write(json.dumps({"ts": time.strftime("%Y-%m-%dT%H:%M:%S"), "symbol": symbol, "depth": depth,
                             "files": sorted(files), "subgraph_tokens": sub_tokens,
                             "full_file_tokens": full_tokens, "reduction": round(saved, 4)}) + "\n")
    return 0


def stats() -> int:
    if not LOG_FILE.exists():
        print("no data: no queries logged yet")
        return 0
    rows = [json.loads(l) for l in LOG_FILE.read_text().splitlines() if l.strip()]
    tot_sub = sum(r["subgraph_tokens"] for r in rows)
    tot_full = sum(r["full_file_tokens"] for r in rows)
    print(f"queries={len(rows)} subgraph_tokens={tot_sub} full_file_tokens={tot_full} "
          f"aggregate_reduction={1 - tot_sub / tot_full:.1%}" if tot_full else "no data")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("index")
    q = sub.add_parser("query")
    q.add_argument("symbol")
    q.add_argument("--depth", type=int, default=1)
    sub.add_parser("stats")
    a = ap.parse_args()
    if a.cmd == "index":
        g = build_graph()
        save(g)
        kinds = {}
        for _, d in g.nodes(data=True):
            kinds[d["kind"]] = kinds.get(d["kind"], 0) + 1
        print(f"indexed {kinds} edges={g.number_of_edges()} -> {GRAPH_FILE.relative_to(ROOT)}")
        return 0
    if a.cmd == "query":
        return query(a.symbol, a.depth)
    return stats()


if __name__ == "__main__":
    raise SystemExit(main())
