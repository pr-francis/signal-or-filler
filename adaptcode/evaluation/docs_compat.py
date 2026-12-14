"""Library classification and compatibility of listed documentation pages."""

from __future__ import annotations

import hashlib
import json
import sqlite3
from pathlib import Path
from typing import Any

import numpy as np


from adaptcode.l1.features import detect_library
from adaptcode.prompt import per_snippet_budget, truncate_snippets, truncate_tokens

DOC_LIB = {
    "numpy": "numpy",
    "pandas": "pandas",
    "matplotlib": "matplotlib",
    "sklearn": "sklearn",
    "torch": "pytorch",
    "tensorflow": "tensorflow",
    "scipy": "scipy",
}


def snippet_library(source: str, snippet: dict[str, Any]) -> str:
    """Docs carry their library in the doc id; StackOverflow and GitHub go through the L1 rules."""
    if source == "docs":
        return DOC_LIB.get(snippet["doc_id"].split(".")[0], "other")
    return detect_library(snippet["text"]).library


def _page(dcon: sqlite3.Connection, doc_id: str) -> dict[str, Any]:
    r = dcon.execute("SELECT doc_id, text, source_url FROM docs WHERE doc_id = ?", (doc_id,)).fetchone()
    return {"doc_id": r[0], "text": r[1], "source_url": r[2]}


def correct_docs(dcon, tok, titles: list[str], tr) -> tuple[list[dict[str, Any]], bool]:
    """The listed pages as a k-page look-up shows them, and whether truncation cut any of them."""
    pages = [_page(dcon, t) for t in dict.fromkeys(titles)]
    budget = per_snippet_budget(len(pages), tr["snippet"], tr["context"])
    cut = any(truncate_tokens(p["text"], 10**9, tok)[1] > budget for p in pages)
    return truncate_snippets(pages, tok, tr["snippet"], tr["context"])[0], cut


def matched_pages(
    dcon, tok, real: list[dict[str, Any]], pool: list[str], seed: int, key: str, exclude: set[str] = frozenset()
) -> list[dict[str, Any]]:
    """For each real page, a pool page long enough to cut to exactly the same number of tokens."""
    rng = np.random.default_rng([seed, int(hashlib.sha256(key.encode()).hexdigest()[:12], 16)])
    order, used, out = iter(rng.permutation(len(pool))), set(exclude), []
    for s in real:
        for j in order:
            if pool[j] in used:
                continue
            page = _page(dcon, pool[j])
            text, n = truncate_tokens(page["text"], s["n_tokens"], tok)
            if n == s["n_tokens"]:
                used.add(pool[j])
                out.append({**page, "text": text, "n_tokens": n})
                break
        else:
            raise RuntimeError(f"no page long enough for {key}")
    return out


def checked_crb(docs_path: Path, check_path: Path) -> dict[str, list[str]]:
    """problem_id -> CodeRAG-Bench page titles, for problems whose listed pages all exist in the sandbox's
    library versions (`analysis/crb_check.py`)."""
    check = json.load(open(check_path))
    out = {}
    for r in json.load(open(docs_path)):
        titles = [d["title"] for d in r["docs"]]
        if titles and all(check.get(t) for t in titles):
            out[f"ds1000/{r['library']}/q{r['library_problem_id']}"] = titles
    return out
