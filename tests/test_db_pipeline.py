"""Storage rules: reward_matrix filters, first-write-wins cache, fake generations refused."""
import json
from pathlib import Path
import subprocess
import sys

import yaml

from adaptcode.config import load_config
from adaptcode.db import add_condition, connect, get_config
from adaptcode.ds1000 import build_test_program
from adaptcode.pipeline import FAKE_MODEL_ID, execute, ingest, init_db


def _seed(con, model_id="real-model"):
    cfg = load_config()
    init_db(con, cfg, model_id)
    con.execute("INSERT INTO problems(problem_id, ds1000_id, library, prompt, test_code) VALUES "
                "('ds1000/Numpy/q0', 0, 'numpy', 'a = 1\\nBEGIN SOLUTION', 'pass')")
    con.execute("INSERT INTO prompts VALUES ('h0','ds1000/Numpy/q0',0,?,?, '[]', 10, 0)",
                (model_id, get_config(con, "frozen_decode_hash")))
    con.commit()
    return cfg


def test_reward_matrix_view_filters(tmp_path):
    con = connect(tmp_path / "t.db")
    _seed(con)
    dh = get_config(con, "frozen_decode_hash")
    rows = [("p", 0, "real-model", dh, 0, 1), ("p", 1, "other-model", dh, 0, 1),
            ("p", 2, "real-model", "otherhash", 0, 1), ("p", 3, "real-model", dh, 1, 1)]
    for r in rows:
        con.execute("INSERT INTO executions(problem_id, arm_id, model_id, decode_hash, sample_idx, passed,"
                    " exec_success) VALUES (?,?,?,?,?,?,1)", r)
    assert [tuple(r) for r in con.execute("SELECT problem_id, arm_id FROM reward_matrix")] == [("p", 0)]


def test_ingest_first_write_wins_and_refuses_fake(tmp_path):
    con = connect(tmp_path / "t.db")
    _seed(con)
    f = tmp_path / "g.jsonl"
    f.write_text("\n".join(json.dumps(g) for g in [
        {"prompt_hash": "h0", "model_id": "real-model", "raw_response": "```python\nresult = 1\n```"},
        {"prompt_hash": "h0", "model_id": "real-model", "raw_response": "```python\nresult = 2\n```"},
        {"prompt_hash": "h0", "model_id": FAKE_MODEL_ID, "raw_response": "x"},
        {"prompt_hash": "nope", "model_id": "real-model", "raw_response": "x"},
    ]))
    s = ingest(con, f, log=lambda *_: None)
    assert s == {"inserted": 1, "already_cached": 1, "unknown_prompt": 1, "refused_fake": 1}
    assert con.execute("SELECT code FROM generations").fetchone()[0] == "result = 1"


def test_scoring_rejects_partial_and_mixed_merges_before_caching(tmp_path):
    db_path = tmp_path / "test.db"
    con = connect(db_path)
    cfg = _seed(con, load_config()["model"]["id"])
    model_id = cfg["model"]["id"]
    dh = get_config(con, "frozen_decode_hash")
    con.execute("INSERT INTO prompts VALUES ('h1','ds1000/Numpy/q0',1,?,?, '[]', 10, 0)", (model_id, dh))
    for arm in (0, 1):
        add_condition(con, "ds1000/Numpy/q0", arm, model_id, dh, 0, f"h{arm}")
    con.commit()
    config = tmp_path / "model.yaml"
    config.write_text(yaml.safe_dump({**cfg, "paths": {**cfg["paths"], "db": str(db_path)}}))
    answers = tmp_path / "merged.jsonl"
    score = Path(__file__).resolve().parents[1] / "scripts/score.py"
    first = {"model_id": model_id, "prompt_hash": "h0", "raw_response": "result = 1"}
    for rows, message in [
        ([first], "missing 1"),
        ([first, first], "duplicate"),
        ([first, {**first, "model_id": "another", "prompt_hash": "h1"}], "unexpected"),
    ]:
        answers.write_text("".join(json.dumps(row) + "\n" for row in rows))
        run = subprocess.run([sys.executable, score, "execute", "--config", config, "--generations", answers],
                             capture_output=True, text=True)
        assert run.returncode == 2 and message in run.stderr
        assert con.execute("SELECT COUNT(*) FROM generations").fetchone()[0] == 0
    con.close()


def test_problems_sharing_a_prompt_each_get_executed(tmp_path, monkeypatch):
    # DS-1000 has problems with identical prompts but different tests (e.g. Pandas q137 / q179):
    # one cached generation, one execution per problem, each against its own test
    con = connect(tmp_path / "t.db")
    cfg = _seed(con)
    con.execute("INSERT INTO problems(problem_id, ds1000_id, library, prompt, test_code) VALUES "
                "('ds1000/Numpy/q1', 1, 'numpy', 'a = 1\\nBEGIN SOLUTION', 'other test')")
    for pid in ("ds1000/Numpy/q0", "ds1000/Numpy/q1"):     # the prompt builder records both conditions
        add_condition(con, pid, 0, "real-model", get_config(con, "frozen_decode_hash"), 0, "h0")
    f = tmp_path / "g.jsonl"
    f.write_text(json.dumps({"prompt_hash": "h0", "model_id": "real-model", "raw_response": "result = 1"}))
    ingest(con, f, log=lambda *_: None)
    seen = []

    def fake_verify_many(jobs, sb, slots, on_result):
        for key, code, test in jobs:
            seen.append((key[0], test))
            on_result(key, {"passed": 1, "exec_success": 1, "error_type": None, "exec_ms": 1.0, "stderr_tail": ""})

    monkeypatch.setattr("adaptcode.sandbox.runner.verify_many", fake_verify_many)
    monkeypatch.setattr("adaptcode.sandbox.runner.image_identity", lambda image: image)
    execute(con, cfg, log=lambda *_: None)
    assert sorted(seen) == [("ds1000/Numpy/q0", "pass"), ("ds1000/Numpy/q1", "other test")]
    assert con.execute("SELECT COUNT(*) FROM reward_matrix").fetchone()[0] == 2
    execute(con, cfg, log=lambda *_: None)          # nothing left to run
    assert len(seen) == 2


def test_frozen_values_are_not_overwritten(tmp_path):
    con = connect(tmp_path / "t.db")
    init_db(con, load_config(), "model-a")
    init_db(con, load_config(), "model-b")
    assert get_config(con, "frozen_model_id") == "model-a"


def test_official_test_program_shape():
    ctx = "def test_execution(s):\n    pass\n"
    prog = build_test_program(ctx, "result = 1\n")
    assert prog == ctx + "\ncode = 'result = 1\\n'\ntest_execution(code)\n\n"
    ctx2 = ctx + "def test_string(s):\n    pass\n"
    assert build_test_program(ctx2, "x").endswith("test_execution(code)\ntest_string(code)\n")


def test_experiment_arms_stay_out_of_the_reward_matrix(tmp_path):
    con = connect(tmp_path / "t.db")
    _seed(con)
    diagnostic_arms = [11, 16, 17, 18, 19, 20]
    con.executemany("INSERT INTO arms VALUES (?, 'diagnostic', 1, 0)", [(a,) for a in diagnostic_arms])
    dh = get_config(con, "frozen_decode_hash")
    for arm in [0, *diagnostic_arms]:
        con.execute("INSERT INTO executions(problem_id, arm_id, model_id, decode_hash, sample_idx, passed,"
                    " exec_success) VALUES ('p',?,'real-model',?,0,1,1)", (arm, dh))
    assert [tuple(r) for r in con.execute("SELECT problem_id, arm_id FROM reward_matrix")] == [("p", 0)]
