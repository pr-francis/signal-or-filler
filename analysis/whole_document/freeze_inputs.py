"""Freeze SQLite inputs and load an equivalent compact whole-document experiment.

Rebuilding the original freeze requires the database and the earlier folds
and policies via --historical-dir. Compact query rows follow per_task.csv unless
--task-index specifies another order. Tables are joined by problem_id.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import time
from collections import Counter
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from adaptcode import paths
from adaptcode.evaluation.hashing import file_sha
from adaptcode.routing.groups import load_closure, make_folds

DB_SHA = "621758059ee0c52f4e06e9fcb9fd7c8eb1bdc4c8f10927b16afc53e454a2c385"
FOLD_SEED = 20261103
CODE = [
    "adaptcode/l1/features.py",
    "adaptcode/l1/library_rules.yaml",
    "adaptcode/matrix.py",
    "adaptcode/routing/groups.py",
    "bandits/base.py",
    "bandits/linucb.py",
    "bandits/ts.py",
    "bandits/__init__.py",
    "bandits/lints.py",
    "adaptcode/routing/learners.py",
    "adaptcode/routing/logistic.py",
    "analysis/whole_document/run_g.py",
    "analysis/whole_document/run_extension.py",
]


def matrix_digests(m) -> dict:
    ids = "\n".join(m["problem_ids"]).encode("utf-8")
    R = np.ascontiguousarray(m["R"].astype(np.int8))
    X = np.ascontiguousarray(m["X"].astype("<f8"))
    return {
        "problem_ids_sha256": hashlib.sha256(ids).hexdigest(),
        "R_int8_sha256": hashlib.sha256(ids + b"\0" + R.tobytes()).hexdigest(),
        "X_float64le_sha256": hashlib.sha256(ids + b"\0" + X.tobytes()).hexdigest(),
        "shape": list(R.shape),
    }


def keyed_csv(path: Path, key: str = "problem_id", *, ids=None) -> dict[str, dict]:
    """Preserve file order; never silently overwrite a duplicate row."""
    with Path(path).open(newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        fields = reader.fieldnames or []
        if key not in fields or len(fields) != len(set(fields)):
            raise ValueError(f"{path}: missing {key} or duplicate columns")
        result = {}
        for row in reader:
            value = row[key]
            if not value or value != value.strip() or value in result or None in row or None in row.values():
                raise ValueError(f"{path}: malformed row or duplicate {key} {value!r}")
            result[value] = row
    if not result or (ids is not None and set(result) != set(ids)):
        raise ValueError(f"{path}: task IDs do not match")
    return result


def rewards(rows: dict[str, dict]) -> np.ndarray:
    """Seven historical arms, including no retrieval in column zero."""
    fields = [f"R{i}" for i in range(7)]
    if "R0" not in next(iter(rows.values())):
        fields[0] = "A0"
    try:
        values = np.array([[float(row[k]) for k in fields] for row in rows.values()])
    except (KeyError, ValueError) as exc:
        raise ValueError("expected R0 (or A0), R1, ..., R6") from exc
    if not np.isin(values, [0, 1]).all():
        raise ValueError("whole-document outcomes must be binary and complete")
    return values.astype(int)


def load_compact(per_task: Path, query_features: Path, task_index: Path | None = None) -> dict:
    rows = keyed_csv(per_task)
    X = np.load(query_features, allow_pickle=False)
    if (not isinstance(X, np.ndarray) or X.shape != (len(rows), 14)
            or X.dtype.kind != "f" or not np.isfinite(X).all()):
        raise ValueError("expected one finite 14-dimensional query vector per task")
    if task_index is not None:
        order = {p: i for i, p in enumerate(keyed_csv(task_index, ids=rows))}
        X = X[[order[p] for p in rows]]
    return {"problem_ids": list(rows), "R": rewards(rows), "X": X.astype(np.float64, copy=False), "rows": rows}


@dataclass(frozen=True)
class RoutingData:
    pids: list[str]
    R: np.ndarray
    X: np.ndarray
    label: dict[str, str]
    library: dict[str, str]
    outer: np.ndarray
    inner: np.ndarray
    db: Path | None = None
    freeze: dict | None = None

    def bootstrap(self, draws: int):
        """Reuse the same closure-group draws in both estimators."""
        _, indices = np.unique([self.label[p] for p in self.pids], return_inverse=True)
        counts = np.bincount(indices).astype(float)
        rng = np.random.default_rng(FOLD_SEED)
        n = len(counts)
        weights = np.empty((draws, n), np.int32)
        for i in range(draws):
            weights[i] = np.bincount(rng.integers(0, n, n), minlength=n)
        return indices, counts, weights, weights @ counts


def load_inputs(
    *,
    per_task: Path | None = None,
    query_features: Path | None = None,
    task_index: Path | None = None,
    folds: Path,
    groups: Path,
    db: Path | None = None,
    freeze: Path | None = None,
) -> RoutingData:
    """Load a matched design. If specified, the freeze must verify every input."""
    frozen = json.loads(Path(freeze).read_text()) if freeze is not None else None
    if db is not None:
        import sqlite3
        from adaptcode.matrix import load_matrix

        if query_features is not None or task_index is not None:
            raise ValueError("choose either SQLite or compact query features")
        db = Path(db)
        if file_sha(db) != (frozen["database"]["sha256"] if frozen else DB_SHA):
            raise ValueError("database checksum differs from the freeze")
        with closing(sqlite3.connect(db.resolve().as_uri() + "?mode=ro", uri=True)) as con:
            con.row_factory = sqlite3.Row
            m = load_matrix(con)
        if m["n_incomplete"] or not np.isin(m["R"], [0, 1]).all():
            raise ValueError("incomplete or nonbinary database matrix")
    else:
        if per_task is None or query_features is None:
            raise ValueError("compact mode requires per_task.csv and query_features.npy")
        m = load_compact(per_task, query_features, task_index)
    if frozen is not None:
        if matrix_digests(m) != frozen["matrix"]:
            raise ValueError("task order, outcomes or query features differ from the freeze")
        for name, path in (("groups", groups), ("folds", folds)):
            if file_sha(path) != frozen[name][f"{name}_csv_sha256"]:
                raise ValueError(f"{name}.csv differs from the freeze")
    pids = m["problem_ids"]
    grows, frows = keyed_csv(groups, ids=pids), keyed_csv(folds, ids=pids)
    label = {p: grows[p]["closure_group"] for p in pids}
    library = {p: grows[p]["library"] for p in pids}
    if any(frows[p]["closure_group"] != label[p] for p in pids):
        raise ValueError("folds and groups disagree on closure groups")
    if len({(label[p], library[p]) for p in pids}) != len(set(label.values())):
        raise ValueError("closure group spans libraries")
    if len(set(label.values())) < 5:
        raise ValueError("need at least five closure groups for the five outer folds")
    outer = np.array([int(frows[p]["outer_fold"]) for p in pids])
    inner = np.array([[int(frows[p][f"inner_in_outer{f}"]) for p in pids] for f in range(5)])
    for p, row in m.get("rows", {}).items():
        if any(row.get(k, frows[p][k]) != frows[p][k] for k in ("closure_group", "outer_fold")):
            raise ValueError("per-task outcomes and folds disagree on the held-out design")
    expected = make_folds(label, library, pids, seed=FOLD_SEED)
    if not np.array_equal(outer, expected[0]) or not np.array_equal(inner, expected[1]):
        raise ValueError("folds.csv does not follow the frozen procedure")
    return RoutingData(pids, m["R"].astype(int), m["X"], label, library, outer, inner, db, frozen)


def arguments(*, extension: bool, argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--input-dir", type=Path, default=paths.WHOLE_DOCUMENT)
    ap.add_argument("--per-task", "--matrix-csv", type=Path)
    source = ap.add_mutually_exclusive_group()
    source.add_argument("--query-features", type=Path, help="float64 NPY in per-task CSV order")
    source.add_argument("--db", type=Path, help="read the original SQLite file instead")
    ap.add_argument("--task-index", type=Path, help="CSV with problem_id in query NPY row order")
    ap.add_argument("--groups", type=Path)
    ap.add_argument("--folds", type=Path)
    ap.add_argument("--freeze", type=Path, help="defaults to inputs.json in the input directory when present")
    if extension:
        ap.add_argument("--retrieval-features", type=Path,
                        help="defaults to retrieval_features.csv or the local retrieval/features_by_task.csv")
    else:
        ap.add_argument("--historical-dir", type=Path, help="optional original folds.csv and policies.csv")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--quick", action="store_true", help="fewer seeds and draws for testing only")
    ap.add_argument("--out", type=Path)
    args = ap.parse_args(argv)
    if args.workers < 1:
        ap.error("--workers must be positive")
    if args.db and args.task_index:
        ap.error("--task-index is only used for compact query features")
    root = args.input_dir
    args.out = args.out or paths.ARTIFACTS / ("whole_document_quick" if args.quick else "whole_document")
    args.per_task = args.per_task or root / "per_task.csv"
    if args.freeze is None and (root / "inputs.json").exists():
        args.freeze = root / "inputs.json"
    if extension:
        if args.retrieval_features is None:
            compact = root / "retrieval_features.csv"
            rebuilt = root / "retrieval" / "features_by_task.csv"
            args.retrieval_features = rebuilt if not compact.exists() and rebuilt.is_file() else compact
    elif args.historical_dir is None and (root / "historical").is_dir():
        args.historical_dir = root / "historical"
    data = load_inputs(
        per_task=args.per_task,
        db=args.db,
        freeze=args.freeze,
        query_features=None if args.db else (args.query_features or root / "query_features.npy"),
        task_index=args.task_index,
        groups=args.groups or root / "groups.csv",
        folds=args.folds or root / "folds.csv",
    )
    if data.freeze is None:
        print("No inputs.json supplied; input checksums are not verified against the historical freeze.")
    return args, data


def main():
    import sqlite3
    from adaptcode.matrix import load_matrix

    ap = argparse.ArgumentParser()
    ap.add_argument("--db", type=Path, default=paths.ARTIFACTS / "full" / "adaptcode.db")
    ap.add_argument("--out", type=Path, default=paths.ARTIFACTS / "whole_document_freeze")
    ap.add_argument("--historical-dir", type=Path, required=True)
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    db_sha = file_sha(args.db)
    t_sha = time.perf_counter() - t0
    if db_sha != DB_SHA:
        raise SystemExit(f"database checksum {db_sha} differs from the frozen {DB_SHA}")
    con = sqlite3.connect(args.db.resolve().as_uri() + "?mode=ro", uri=True)
    con.row_factory = sqlite3.Row
    t1 = time.perf_counter()
    m = load_matrix(con)
    t_feat = time.perf_counter() - t1
    pids = m["problem_ids"]
    assert len(pids) == 1000 and m["n_incomplete"] == 0 and not np.isnan(m["R"]).any()
    cl = load_closure(con)
    label, lib = cl["label"], cl["library"]
    outer, inner = make_folds(label, lib, pids, seed=FOLD_SEED)

    old = keyed_csv(args.historical_dir / "folds.csv", ids=pids)
    assert set(old) == set(pids)
    for p in pids:  # the closure only ever merges historical groups
        assert old[p]["origin_group"] == cl["root"][p], p
    old_to_new = {}
    for p in pids:
        old_to_new.setdefault(old[p]["origin_group"], set()).add(label[p])
    assert all(len(v) == 1 for v in old_to_new.values())
    merged = Counter(label[p] for p in pids)
    per_group_roots = {}
    for p in pids:
        per_group_roots.setdefault(label[p], set()).add(cl["root"][p])
    multi_root = {g: sorted(r) for g, r in per_group_roots.items() if len(r) > 1}

    with open(out / "groups.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["problem_id", "library", "origin_root", "closure_group", "joined_by"])
        for p in pids:
            w.writerow([p, lib[p], cl["root"][p], label[p], ";".join(cl["joined_by"][p])])
    with open(out / "folds.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["problem_id", "closure_group", "outer_fold"] + [f"inner_in_outer{f}" for f in range(5)])
        for i, p in enumerate(pids):
            w.writerow([p, label[p], int(outer[i])] + [int(inner[f, i]) for f in range(5)])

    glabels = sorted(set(label.values()))
    info = {
        "frozen_on": "2026-11-03",
        "database": {
            "path": args.db.name,
            "sha256": db_sha,
            "release": "evidence-2026-10-27",
            "checksum_seconds": round(t_sha, 3),
        },
        "model": dict(con.execute("SELECT key, value FROM config")),
        "matrix": matrix_digests(m),
        "feature_extraction_seconds_1000_questions": round(t_feat, 3),
        "groups": {
            "origin_roots": cl["n_roots"],
            "closure_groups": cl["n_groups"],
            "groups_joining_several_roots": multi_root,
            "size_distribution": dict(sorted(Counter(merged.values()).items())),
            "per_library": dict(sorted(Counter(lib[next(p for p in pids if label[p] == g)] for g in glabels).items())),
            "groups_csv_sha256": file_sha(out / "groups.csv"),
        },
        "folds": {
            "seed": FOLD_SEED,
            "outer_sizes": [int((outer == f).sum()) for f in range(5)],
            "outer_groups": [len({label[p] for i, p in enumerate(pids) if outer[i] == f}) for f in range(5)],
            "inner_sizes": [[int((inner[f] == j).sum()) for j in range(3)] for f in range(5)],
            "folds_csv_sha256": file_sha(out / "folds.csv"),
        },
        "code_sha256": {c: file_sha(paths.ROOT / c) for c in CODE},
        "historical_sha256": {f: file_sha(args.historical_dir / f) for f in ("folds.csv", "policies.csv")},
    }
    con.close()
    (out / "inputs.json").write_text(json.dumps(info, indent=1, sort_keys=True) + "\n")
    print(json.dumps({k: info[k] for k in ("groups", "folds", "matrix")}, indent=1))


if __name__ == "__main__":
    main()
