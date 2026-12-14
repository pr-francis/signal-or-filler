"""Synthetic checks at the boundary between the database and the compact CPU analyses."""

import csv
import hashlib
import json
import sqlite3

import numpy as np
import pytest

from adaptcode.config import load_config
from adaptcode.db import add_condition, connect, get_config
from adaptcode.evaluation.hashing import file_sha
from adaptcode.matrix import load_matrix
from adaptcode.pipeline import init_db
from adaptcode.routing.groups import make_folds
from analysis.ds1000 import router_n_sensitivity as sens
from analysis.whole_document import freeze_inputs as inputs
from analysis.whole_document import run_extension as extension
from analysis.whole_document.run_g import historical_inputs


def table(path, header, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["problem_id", *header])
        writer.writerows(rows)
    return path


@pytest.fixture
def design(tmp_path):
    # Numeric question order in G is different from the lexicographic embedding order.
    db = tmp_path / "fixture.db"
    con = connect(db)
    init_db(con, load_config(), "fixture")
    decode = get_config(con, "frozen_decode_hash")
    for i in reversed(range(12)):
        pid = f"ds1000/Numpy/q{i}"
        con.execute("INSERT INTO problems(problem_id,ds1000_id,library,prompt,test_code) VALUES (?,?,?,?,?)",
                    (pid, i, "numpy", "import numpy as np\n" * (i + 1), ""))
        for arm in range(7):
            key = f"{pid}:{arm}"
            add_condition(con, pid, arm, "fixture", decode, 0, key)
            con.execute("INSERT INTO executions(problem_id,arm_id,model_id,decode_hash,passed,exec_success,prompt_hash)"
                        " VALUES (?,?,?,?,?,1,?)", (pid, arm, "fixture", decode, (i + arm) % 2, key))
    con.commit()
    matrix = load_matrix(con)
    con.close()
    ids = matrix["problem_ids"]
    groups = {p: f"Numpy/q{i // 2}" for i, p in enumerate(ids)}
    outer, inner = make_folds(groups, dict.fromkeys(ids, "numpy"), ids)
    paths = {
        "groups": table(tmp_path / "groups.csv", ["library", "closure_group"],
                        [(p, "numpy", groups[p]) for p in reversed(ids)]),
        "folds": table(tmp_path / "folds.csv", ["closure_group", "outer_fold", *[f"inner_in_outer{f}" for f in range(5)]],
                       [(p, groups[p], outer[i], *inner[:, i]) for i, p in enumerate(ids)][::-1]),
        "per_task": table(tmp_path / "per_task.csv", [f"R{i}" for i in range(7)],
                          [(p, *r) for p, r in zip(ids, matrix["R"])]),
        "task_index": table(tmp_path / "task_index.csv", [], [(p,) for p in reversed(ids)]),
        "query_features": tmp_path / "query_features.npy",
        "freeze": tmp_path / "inputs.json",
    }
    np.save(paths["query_features"], matrix["X"][::-1])
    paths["freeze"].write_text(json.dumps({
        "matrix": inputs.matrix_digests(matrix), "database": {"sha256": file_sha(db)},
        "groups": {"groups_csv_sha256": file_sha(paths["groups"])},
        "folds": {"folds_csv_sha256": file_sha(paths["folds"])},
        "code_sha256": {"analysis/results/step3/folds.csv": "0" * 64},
    }))
    return paths


def test_compact_design_matches_read_only_sqlite_after_independent_row_permutations(tmp_path, design, monkeypatch):
    original = inputs.load_inputs(db=tmp_path / "fixture.db", groups=design["groups"], folds=design["folds"],
                                  freeze=design["freeze"])
    monkeypatch.setattr(sqlite3, "connect", lambda *a, **kw: pytest.fail("unexpected database access"))
    compact = inputs.load_inputs(**design)
    assert original.pids == compact.pids and original.label == compact.label
    for name in ("X", "R", "outer", "inner"):
        np.testing.assert_array_equal(getattr(original, name), getattr(compact, name))
    with pytest.raises(ValueError, match="historical folds.csv"):
        historical_inputs(compact, tmp_path)


def test_historical_replay_refuses_an_unassigned_task_without_a_freeze(tmp_path, design):
    design.pop("freeze")
    data = inputs.load_inputs(**design)
    table(tmp_path / "folds.csv", ["fold"], [(p, i % 5 if i else -1) for i, p in enumerate(data.pids)])
    with pytest.raises(ValueError, match="historical folds.csv"):
        historical_inputs(data, tmp_path)


def test_extension_locates_local_features_and_rejects_misaligned_sqlite_baseline(tmp_path, design):
    features = tmp_path / "retrieval" / "features_by_task.csv"
    features.parent.mkdir()
    rows = inputs.keyed_csv(design["per_task"])
    table(features, extension.FIELDS, [(p, *([0] * len(extension.FIELDS))) for p in rows])
    args, data = inputs.arguments(extension=True, argv=["--input-dir", str(tmp_path), "--db", str(tmp_path / "fixture.db")])
    assert args.retrieval_features == features
    rows[data.pids[0]]["outer_fold"] = str((data.outer[0] + 1) % 5)
    with pytest.raises(ValueError, match="held-out design"):
        extension.estimate(data, rows, extension.load_retrieval_features(features, data.pids))


@pytest.mark.parametrize("changed", ["query_features", "folds", "groups", "per_task", "task_index"])
def test_freeze_rejects_changed_values_or_alignment(design, changed):
    path = design[changed]
    if changed == "query_features":
        x = np.load(path)
        x[0, 0] += 0.125
        np.save(path, x)
    elif changed == "per_task":
        path.write_text(path.read_text().replace(",0.0,", ",1.0,", 1))
    elif changed == "task_index":
        path.write_text(path.read_text().replace("/q11", "/q0"))
    else:
        path.write_bytes(path.read_bytes() + b"\n")
    with pytest.raises(ValueError, match="freeze|duplicate"):
        inputs.load_inputs(**design)


def test_retrieval_feature_join_and_held_out_extremes(tmp_path):
    ids = ["a", "b", "c", "d"]
    path = table(tmp_path / "features.csv", extension.FIELDS,
                 [(p, *([v] * 21)) for p, v in zip(reversed(ids), [1000, 4, 3, 2])])
    features = extension.load_retrieval_features(path, ids)
    scaled = extension.fold_features(np.ones((4, 14)), features, np.array([1, 2, 3, 0]), 0)
    assert scaled.shape == (4, 35)
    np.testing.assert_allclose(scaled[:, 14:], np.repeat([[0.0], [0.5], [1.0], [1.0]], 21, axis=1))
    with pytest.raises(ValueError, match="frozen extension"):
        extension.load_retrieval_features(path, ids, verify=True)


@pytest.mark.parametrize("bad", ["nan", "2", ""])
def test_nonbinary_and_missing_rewards_are_not_imputed(bad):
    row = dict.fromkeys([f"R{i}" for i in range(1, 7)], "0")
    with pytest.raises(ValueError):
        inputs.rewards({"x": {**row, "A0": bad}})


def test_embedding_join_and_historical_float32_hex_checksum(tmp_path, design):
    pids = list(inputs.keyed_csv(design["task_index"]))
    vectors = np.eye(384, dtype="<f4")[:len(pids)]
    path = tmp_path / "embeddings.npy"
    np.save(path, vectors)
    ids, x, r = sens.load_arrays(design["per_task"], path, design["task_index"])
    assert ids == sorted(pids)
    assert x.argmax(1).tolist() == [pids.index(p) for p in ids]
    assert r[:, 0].tolist() == [int(p.rsplit("q", 1)[1]) % 2 for p in ids]
    freeze = tmp_path / "freeze.json"
    freeze.write_text(json.dumps({
        "vectors_sha256": hashlib.sha256(x.tobytes().hex().encode()).hexdigest(),
        "ids_sha256": hashlib.sha256("\n".join(ids).encode()).hexdigest(),
    }))
    assert sens.embedding_check(x, ids, freeze)["status"] == "exact match"
    np.save(path, vectors[::-1])
    with pytest.raises(ValueError, match="differ from the freeze"):
        sens.evaluate_on_arrays(design["per_task"], path, embedding_ids=design["task_index"], freeze_json=freeze)


@pytest.mark.parametrize("dim,value", [(383, 0.0), (384, np.inf), (384, np.nan)])
def test_embedding_shape_and_finiteness(tmp_path, dim, value):
    path = tmp_path / "vectors.npy"
    np.save(path, np.full((1, dim), value))
    matrix = table(tmp_path / "matrix.csv", ["A0", *[f"R{i}" for i in range(1, 7)]], [["x", *([1] * 7)]])
    with pytest.raises(ValueError, match="384-dimensional"):
        sens.load_arrays(matrix, path)
