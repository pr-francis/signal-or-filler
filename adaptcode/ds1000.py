"""DS-1000 loading, deterministic demo subset, and the official test-program construction."""
from __future__ import annotations

import json
import sqlite3
from typing import Any

import numpy as np

from adaptcode.l1.features import normalize_label


def download(cfg: dict[str, Any]) -> list[dict[str, Any]]:
    from huggingface_hub import hf_hub_download

    path = hf_hub_download(cfg["benchmark"]["hf_repo"], "test.jsonl", repo_type="dataset")
    with open(path, encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def select_subset(rows: list[dict[str, Any]], libraries: list[str], per_library: int,
                  prefer: str = "Origin", seed: int = 0) -> list[dict[str, Any]]:
    """Seeded selection: per library, a shuffled list of `prefer` problems first, then the rest."""
    rng = np.random.default_rng(seed)
    out: list[dict[str, Any]] = []
    for lib in libraries:
        pool = sorted((r for r in rows if r["metadata"]["library"] == lib),
                      key=lambda r: r["metadata"]["problem_id"])
        first = [r for r in pool if r["metadata"]["perturbation_type"] == prefer]
        rest = [r for r in pool if r["metadata"]["perturbation_type"] != prefer]
        first = [first[i] for i in rng.permutation(len(first))]
        rest = [rest[i] for i in rng.permutation(len(rest))]
        chosen = (first + rest)[:per_library]
        out.extend(sorted(chosen, key=lambda r: r["metadata"]["problem_id"]))
    return out


def problem_id(row: dict[str, Any]) -> str:
    md = row["metadata"]
    return f"ds1000/{md['library']}/q{md['library_problem_id']}"


def build_test_program(code_context: str, solution: str) -> str:
    """Exactly the program assembled by DS-1000's test_ds1000.py (eval_ds1000)."""
    return (
        code_context + "\n"
        + f"code = {solution!r}\n"
        + "test_execution(code)\n"
        + ("test_string(code)\n" if "test_string(" in code_context else "\n")
    )


def load_into_db(con: sqlite3.Connection, rows: list[dict[str, Any]]) -> int:
    for r in rows:
        md = r["metadata"]
        con.execute(
            "INSERT OR IGNORE INTO problems(problem_id, ds1000_id, library, prompt, test_code, reference_code,"
            " perturbation_origin_id, perturbation_type, meta_json) VALUES (?,?,?,?,?,?,?,?,?)",
            (problem_id(r), int(md["problem_id"]), normalize_label(md["library"]), r["prompt"],
             r["code_context"], r["reference_code"], str(md["perturbation_origin_id"]),
             md["perturbation_type"].lower().replace("-", "_"), json.dumps(md)),
        )
    con.commit()
    return len(rows)
