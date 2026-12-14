"""Duplicate-closed task groups and grouped folds for whole-document routing.

Tasks are joined transitively when they share an origin root, an identical question, an identical
question after collapsing whitespace, or any stored model prompt. Folds deal whole groups round-robin
after shuffling them within each library (Gate Protocol §2.1). Nothing here reads an outcome.
"""
from __future__ import annotations

import hashlib
from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:
    import sqlite3


class UnionFind:
    def __init__(self, items):
        self.parent = {x: x for x in items}

    def find(self, x):
        root = x
        while self.parent[root] != root:
            root = self.parent[root]
        while self.parent[x] != root:                     # path compression
            self.parent[x], x = root, self.parent[x]
        return root

    def union(self, a, b) -> bool:
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return False
        lo, hi = sorted((ra, rb))
        self.parent[hi] = lo
        return True


def _key(problem_id: str) -> tuple[str, int]:
    return problem_id.split("/")[1], int(problem_id.rsplit("q", 1)[1])


def label_key(label: str) -> tuple[str, int]:
    """Sort key of a 'Library/qN' group label: library, then the number (q2 before q10)."""
    lib, n = label.split("/")
    return lib, int(n[1:])


def origin_roots(rows: list[dict[str, Any]]) -> dict[str, str]:
    """problem_id -> 'Library/qN' of its origin root, following perturbation_origin_id chains."""
    origin_of = {}
    for r in rows:
        lib, n = _key(r["problem_id"])
        origin_of[(lib, n)] = (lib, int(r["perturbation_origin_id"]))

    def root(k):
        seen = set()
        while origin_of.get(k, k) != k:
            if k in seen:
                raise ValueError(f"origin cycle at {k}")
            seen.add(k)
            k = origin_of[k]
        return k

    out = {}
    for r in rows:
        lib, n = root(_key(r["problem_id"]))
        out[r["problem_id"]] = f"{lib}/q{n}"
    return out


def closure_groups(rows: list[dict[str, Any]], prompt_hashes: dict[str, set[str]]) -> dict[str, Any]:
    """rows: problem_id, library, prompt (question), perturbation_origin_id.
    prompt_hashes: problem_id -> the prompt hashes its actions were answered from.
    Returns the closure label per task (smallest origin root of the joined set) and which rules joined."""
    pids = [r["problem_id"] for r in rows]
    roots = origin_roots(rows)
    uf = UnionFind(pids)
    joined_by: dict[str, set[str]] = {p: set() for p in pids}

    def join_all(buckets: dict[Any, list[str]], rule: str):
        for members in buckets.values():
            for other in members[1:]:
                if uf.union(members[0], other) or rule != "origin":
                    for p in (members[0], other):
                        joined_by[p].add(rule)

    by_root: dict[str, list[str]] = {}
    for p in pids:
        by_root.setdefault(roots[p], []).append(p)
    join_all(by_root, "origin")
    by_q: dict[str, list[str]] = {}
    by_ws: dict[str, list[str]] = {}
    for r in rows:
        by_q.setdefault(hashlib.sha256(r["prompt"].encode("utf-8")).hexdigest(), []).append(r["problem_id"])
        by_ws.setdefault(" ".join(r["prompt"].split()), []).append(r["problem_id"])
    join_all({k: v for k, v in by_q.items() if len(v) > 1}, "identical_question")
    join_all({k: v for k, v in by_ws.items() if len(v) > 1}, "identical_question_whitespace")
    by_h: dict[str, list[str]] = {}
    for p in pids:
        for h in sorted(prompt_hashes.get(p, ())):
            by_h.setdefault(h, []).append(p)
    join_all({k: v for k, v in by_h.items() if len(v) > 1}, "shared_prompt")

    comp: dict[str, list[str]] = {}
    for p in pids:
        comp.setdefault(uf.find(p), []).append(p)
    label = {}
    for members in comp.values():
        name = min((roots[p] for p in members), key=label_key)
        for p in members:
            label[p] = name
    lib = {r["problem_id"]: r["library"] for r in rows}
    for members in comp.values():
        if len({lib[p] for p in members}) != 1:
            raise ValueError(f"closure group spans libraries: {sorted(members)}")
    for p in pids:                                         # every origin group sits inside one closure group
        assert label[p] == label[by_root[roots[p]][0]]
    return {"label": label, "root": roots, "joined_by": {p: sorted(v) for p, v in joined_by.items()},
            "n_roots": len(by_root), "n_groups": len(comp)}


def load_closure(con: sqlite3.Connection) -> dict[str, Any]:
    """Closure groups of the full-run database under its frozen model and decode hash (actions 0 to 6)."""
    import sqlite3

    con.row_factory = sqlite3.Row
    rows = [dict(r) for r in con.execute(
        "SELECT problem_id, library, prompt, perturbation_origin_id FROM problems ORDER BY problem_id")]
    cfg = dict(con.execute("SELECT key, value FROM config WHERE key IN ('frozen_model_id', 'frozen_decode_hash')"))
    hashes: dict[str, set[str]] = {}
    for r in con.execute("SELECT problem_id, prompt_hash FROM conditions WHERE model_id = ? AND decode_hash = ? "
                         "AND sample_idx = 0 AND arm_id BETWEEN 0 AND 6",
                         (cfg["frozen_model_id"], cfg["frozen_decode_hash"])):
        hashes.setdefault(r["problem_id"], set()).add(r["prompt_hash"])
    out = closure_groups(rows, hashes)
    out["library"] = {r["problem_id"]: r["library"] for r in rows}
    return out


def deal_folds(group_labels: list[str], group_library: dict[str, str], k: int, rng: np.random.Generator) -> dict[str, int]:
    """Whole groups shuffled within each library (sorted library order) and dealt round-robin with a
    running offset, as Gate Protocol §2.1 and the historical routing analysis A1."""
    fold, offset = {}, 0
    for L in sorted(set(group_library[g] for g in group_labels)):
        gs = sorted((g for g in group_labels if group_library[g] == L), key=label_key)
        for j, idx in enumerate(rng.permutation(len(gs))):
            fold[gs[idx]] = (offset + j) % k
        offset += len(gs)
    return fold


def make_folds(label: dict[str, str], library: dict[str, str], pids: list[str], seed: int = 20261103,
               k_outer: int = 5, k_inner: int = 3) -> tuple[np.ndarray, np.ndarray]:
    """Outer fold per task, and inner fold per task within each outer training set (-1 on the held-out
    fold). Inner folds of outer fold f use default_rng([seed, 1, f])."""
    groups = sorted(set(label[p] for p in pids), key=label_key)
    glib = {label[p]: library[p] for p in pids}
    outer_g = deal_folds(groups, glib, k_outer, np.random.default_rng(seed))
    outer = np.array([outer_g[label[p]] for p in pids])
    inner = np.full((k_outer, len(pids)), -1)
    for f in range(k_outer):
        train_groups = [g for g in groups if outer_g[g] != f]
        ig = deal_folds(train_groups, glib, k_inner, np.random.default_rng([seed, 1, f]))
        for i, p in enumerate(pids):
            if outer[i] != f:
                inner[f, i] = ig[label[p]]
    return outer, inner
