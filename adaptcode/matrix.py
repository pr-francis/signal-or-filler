"""Read whole-document outcomes and query features in benchmark order."""
from __future__ import annotations

import sqlite3
from typing import Any

import numpy as np

from adaptcode.config import N_ARMS
from adaptcode.l1.features import detect_library, features


def load_matrix(con: sqlite3.Connection, complete_only: bool = True) -> dict[str, Any]:
    mismatch = con.execute(
        "SELECT 1 FROM executions e JOIN conditions c USING(problem_id, arm_id, model_id, decode_hash, sample_idx) "
        "WHERE e.model_id=(SELECT value FROM config WHERE key='frozen_model_id') "
        "AND e.decode_hash=(SELECT value FROM config WHERE key='frozen_decode_hash') "
        "AND e.sample_idx=0 AND e.arm_id BETWEEN 0 AND 6 AND e.prompt_hash != c.prompt_hash LIMIT 1"
    ).fetchone()
    if mismatch:
        raise ValueError("execution and condition have different prompt hashes")
    rows = con.execute("SELECT m.problem_id, m.arm_id, m.reward, q.library, q.prompt, q.perturbation_origin_id "
                       "FROM reward_matrix m JOIN problems q USING(problem_id) ORDER BY q.library, q.ds1000_id").fetchall()
    cells: dict[str, dict[int, int]] = {}
    meta: dict[str, tuple[str, str, str]] = {}
    for r in rows:
        cells.setdefault(r["problem_id"], {})[r["arm_id"]] = r["reward"]
        meta[r["problem_id"]] = (r["library"], r["prompt"], r["perturbation_origin_id"])
    pids = [p for p, c in cells.items() if not complete_only or len(c) == N_ARMS]
    R = np.full((len(pids), N_ARMS), np.nan)
    for i, p in enumerate(pids):
        for a, v in cells[p].items():
            R[i, a] = v
    lib = np.array([meta[p][0] for p in pids], dtype=object)
    X = np.stack([features(meta[p][1]) for p in pids]) if pids else np.zeros((0, 14))
    detected = np.array([detect_library(meta[p][1]).library for p in pids], dtype=object)
    origin = np.array([f"{meta[p][0]}:{meta[p][2]}" for p in pids], dtype=object)
    return {"problem_ids": pids, "R": R, "lib": lib, "X": X, "detected": detected, "origin": origin,
            "n_cells": len(rows), "n_incomplete": len(cells) - len(pids) if complete_only else 0}
