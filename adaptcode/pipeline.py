"""Batch pipeline steps: problems -> retrievals -> prompts.jsonl -> (Colab) -> ingest -> execute."""
from __future__ import annotations

import json
import sqlite3
import time
from pathlib import Path
from typing import Any

from adaptcode import ds1000
from adaptcode.config import ARMS, decode_hash, decode_params, model_identity, notebook_require, prompt_hash, sha256_text
from adaptcode.db import add_condition, get_config, set_config
from adaptcode.extract import extract_code
from adaptcode.prompt import build_messages, full_prompt_text, model_tokenizer, truncate_snippets

FAKE_MODEL_ID = "reference-oracle"


def init_db(con: sqlite3.Connection, cfg: dict[str, Any], frozen_model_id: str | None = None) -> dict[str, str]:
    """Write frozen_model_id / frozen_decode_hash once. Existing values are kept."""
    mid = set_config(con, "frozen_model_id", frozen_model_id or cfg["model"]["id"])
    dh = set_config(con, "frozen_decode_hash", decode_hash(cfg))
    if dh != decode_hash(cfg):
        print(f"WARNING: DB frozen_decode_hash {dh[:12]} != current config {decode_hash(cfg)[:12]}; "
              "the pipeline changed since this DB was frozen. Use a new DB.")
    return {"frozen_model_id": mid, "frozen_decode_hash": dh}


def load_problems(con: sqlite3.Connection, cfg: dict[str, Any], per_library: int | None = None) -> int:
    b = cfg["benchmark"]
    rows = ds1000.download(cfg)
    subset = ds1000.select_subset(rows, b["libraries"], per_library or b["per_library"],
                                  b["prefer_perturbation"], b["selection_seed"])
    ds1000.load_into_db(con, subset)
    return len(subset)


def problems(con: sqlite3.Connection) -> list[sqlite3.Row]:
    return con.execute("SELECT * FROM problems ORDER BY library, ds1000_id").fetchall()


def build_retrievals(con: sqlite3.Connection, cfg: dict[str, Any], log=print, arm0_only: bool = False) -> int:
    """Cache top-5 per (problem, source); the k=1 arm is the first of the same ranking. `arm0_only` caches
    only the no-retrieval arm (experiment F's drafts) and loads no index."""
    from adaptcode.index import SourceRetriever, available_sources

    srcs = [] if arm0_only else available_sources(cfg)
    missing = [a["source"] for a in ARMS if a["source"] not in ("none", *srcs)]
    if missing and not arm0_only:
        log(f"WARNING: no index for {sorted(set(missing))}; those arms are skipped")
    probs = problems(con)
    n = 0
    for src in srcs:
        retr = SourceRetriever(cfg, src)
        arms = [a for a in ARMS if a["source"] == src]
        for p in probs:
            have = {r[0] for r in con.execute("SELECT arm_id FROM retrievals WHERE problem_id=?", (p["problem_id"],))}
            if all(a["arm_id"] in have for a in arms):
                continue
            t0 = time.perf_counter()
            hits = retr.search(p["prompt"], k=max(a["top_k"] for a in arms))
            ms = (time.perf_counter() - t0) * 1000
            for a in arms:
                snips = [{k: h[k] for k in ("doc_id", "text", "source_url", "licence", "score")}
                         for h in hits[:a["top_k"]]]
                con.execute("INSERT OR IGNORE INTO retrievals VALUES (?,?,?,?)",
                            (p["problem_id"], a["arm_id"], json.dumps(snips), ms))
                n += 1
        con.commit()
        log(f"[{src}] retrievals cached for {len(probs)} problems")
    for p in probs:
        con.execute("INSERT OR IGNORE INTO retrievals VALUES (?,?,?,?)", (p["problem_id"], 0, "[]", 0.0))
    con.commit()
    return n


def build_prompts(con: sqlite3.Connection, cfg: dict[str, Any], out_path: Path, log=print) -> int:
    tok = model_tokenizer(cfg)
    tr = cfg["pipeline"]["truncation"]
    model_id = get_config(con, "frozen_model_id") or cfg["model"]["id"]
    dh = decode_hash(cfg)
    params = decode_params(cfg)
    pinned = model_identity(cfg)        # a pinned build: every row tells the notebook what to load
    if pinned and pinned["model_id"] != model_id:
        raise ValueError(f"this database is frozen for {model_id!r}, the config pins {pinned['model_id']!r}")
    extra = {"require": notebook_require(pinned)} if pinned else {}
    out_path.parent.mkdir(parents=True, exist_ok=True)
    n, written = 0, set()
    with open(out_path, "w", encoding="utf-8") as fh:
        for p in problems(con):
            for a in ARMS:
                row = con.execute("SELECT snippets_json FROM retrievals WHERE problem_id=? AND arm_id=?",
                                  (p["problem_id"], a["arm_id"])).fetchone()
                if row is None:
                    continue
                snips, ctx_tokens = truncate_snippets(json.loads(row[0]), tok, tr["snippet"], tr["context"])
                messages = build_messages(p["prompt"], snips)
                ph = prompt_hash(model_id, dh, full_prompt_text(messages))
                add_condition(con, p["problem_id"], a["arm_id"], model_id, dh, 0, ph)
                if ph in written:      # problems sharing a prompt share one generation (see execute)
                    continue
                written.add(ph)
                n_tok = len(tok.apply_chat_template(messages, tokenize=True, add_generation_prompt=True))
                con.execute("INSERT OR IGNORE INTO prompts VALUES (?,?,?,?,?,?,?,?)",
                            (ph, p["problem_id"], a["arm_id"], model_id, dh, json.dumps(messages), n_tok, ctx_tokens))
                fh.write(json.dumps({"prompt_hash": ph, "problem_id": p["problem_id"], "arm_id": a["arm_id"],
                                     "model_id": model_id, "decode_hash": dh, "messages": messages,
                                     "params": params, "prompt_tokens": n_tok, **extra}, ensure_ascii=False) + "\n")
                n += 1
    con.commit()
    log(f"wrote {n} prompts -> {out_path}")
    return n


def ingest(con: sqlite3.Connection, gen_path: Path, log=print) -> dict[str, int]:
    """First stored generation per (prompt_hash, model_id, sample_idx) is permanent (§6)."""
    frozen = get_config(con, "frozen_model_id")
    stats = {"inserted": 0, "already_cached": 0, "unknown_prompt": 0, "refused_fake": 0}
    with open(gen_path, encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            g = json.loads(line)
            if g.get("model_id") == FAKE_MODEL_ID and frozen != FAKE_MODEL_ID:
                stats["refused_fake"] += 1
                continue
            pr = con.execute("SELECT p.problem_id, p.arm_id, p.decode_hash, q.prompt FROM prompts p "
                             "JOIN problems q USING(problem_id) WHERE p.prompt_hash=?", (g["prompt_hash"],)).fetchone()
            if pr is None:
                stats["unknown_prompt"] += 1
                continue
            code = extract_code(g.get("raw_response") or "", pr["prompt"])
            cur = con.execute(
                "INSERT OR IGNORE INTO generations(prompt_hash, model_id, decode_hash, sample_idx, provider_version,"
                " problem_id, arm_id, code, raw_response, finish_reason, tokens_in, tokens_out, gen_ms)"
                " VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (g["prompt_hash"], g["model_id"], pr["decode_hash"], int(g.get("sample_idx", 0)),
                 g.get("provider_version"), pr["problem_id"], pr["arm_id"], code, g.get("raw_response"),
                 g.get("finish_reason"), g.get("tokens_in"), g.get("tokens_out"), g.get("gen_ms")))
            stats["inserted" if cur.rowcount else "already_cached"] += 1
    con.commit()
    if stats["refused_fake"]:
        log(f"refused {stats['refused_fake']} '{FAKE_MODEL_ID}' rows: this DB's frozen model is {frozen!r}")
    log(f"ingest: {stats}")
    return stats


def execute(con: sqlite3.Connection, cfg: dict[str, Any], slots: int | None = None,
            limit: int | None = None, log=print) -> dict[str, int]:
    from adaptcode.sandbox.runner import INFRA, image_identity, verify_many

    sb = cfg["sandbox"]
    # Each condition (problem, arm, sample) runs the answer to the exact prompt built for it, against its own
    # test. A few DS-1000 problems share the exact prompt text (e.g. Pandas q137/q179) but have their own
    # tests: where their full prompts are identical they share one generation, which runs once per problem;
    # where their context differs (placebos) each runs its own answer. Matching by question text instead let
    # two answers compete for one slot (correction of 2026-10-27).
    rows = con.execute(
        "SELECT c.problem_id, c.arm_id, c.model_id, c.decode_hash, c.sample_idx, c.prompt_hash, g.code, q.test_code "
        "FROM conditions c JOIN generations g ON g.prompt_hash = c.prompt_hash AND g.model_id = c.model_id "
        "AND g.sample_idx = c.sample_idx JOIN problems q ON q.problem_id = c.problem_id "
        "WHERE NOT EXISTS (SELECT 1 FROM executions e WHERE e.problem_id=c.problem_id AND e.arm_id=c.arm_id "
        "AND e.model_id=c.model_id AND e.decode_hash=c.decode_hash AND e.sample_idx=c.sample_idx) "
        "ORDER BY c.problem_id, c.arm_id, c.sample_idx").fetchall()
    unmapped = con.execute("SELECT COUNT(*) FROM generations g WHERE NOT EXISTS (SELECT 1 FROM conditions c "
                           "WHERE c.prompt_hash = g.prompt_hash)").fetchone()[0]
    if unmapped:
        log(f"WARNING: {unmapped} generations answer no recorded condition; rebuild their prompts "
            "(run.py prompts / experiments) to record which problem and arm they belong to")
    if limit:
        rows = rows[:limit]
    stats = {"todo": len(rows), "passed": 0, "failed": 0, "infra_skipped": 0}
    image = image_identity(sb["image"]) if rows else None
    meta = {(r["problem_id"], r["arm_id"], r["model_id"], r["decode_hash"], r["sample_idx"]):
            (r["prompt_hash"], sha256_text(r["test_code"])) for r in rows}
    t0 = time.time()

    def on_result(key, res):
        if res["error_type"] == INFRA:   # no reward observed != reward 0 (§8.4)
            stats["infra_skipped"] += 1
            log(f"infra failure for {key[:2]}: {res['stderr_tail'][-300:]}")
            return
        con.execute("INSERT INTO executions(problem_id, arm_id, model_id, decode_hash, sample_idx, passed, "
                    "exec_success, error_type, exec_ms, stderr_tail, prompt_hash, test_sha, sandbox_image) "
                    "VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
                    (*key, res["passed"], res["exec_success"], res["error_type"], res["exec_ms"], res["stderr_tail"],
                     *meta[key], image))
        con.commit()
        stats["passed" if res["passed"] else "failed"] += 1
        done = stats["passed"] + stats["failed"]
        if done % 10 == 0 or done == stats["todo"]:
            log(f"executed {done}/{stats['todo']} (pass {stats['passed']}) {time.time() - t0:.0f}s")

    jobs = (((r["problem_id"], r["arm_id"], r["model_id"], r["decode_hash"], r["sample_idx"]), r["code"], r["test_code"])
            for r in rows)
    verify_many(jobs, sb, slots or sb["slots"], on_result)
    log(f"execute: {stats}")
    return stats


def reference_check(con: sqlite3.Connection, cfg: dict[str, Any], slots: int | None = None,
                    limit: int | None = None, log=print) -> dict[str, Any]:
    """Run each problem's reference_code through the same harness (sanity check of the sandbox)."""
    from adaptcode.sandbox.runner import INFRA, verify_many

    sb = cfg["sandbox"]
    rows = con.execute("SELECT problem_id, reference_code, test_code FROM problems WHERE problem_id NOT IN "
                       "(SELECT problem_id FROM reference_checks) ORDER BY library, ds1000_id").fetchall()
    if limit:
        rows = rows[:limit]

    def on_result(pid, res):
        if res["error_type"] == INFRA:
            log(f"infra failure for {pid}: {res['stderr_tail'][-300:]}")
            return
        con.execute("INSERT OR REPLACE INTO reference_checks VALUES (?,?,?,?,?,?)",
                    (pid, res["passed"], res["exec_success"], res["error_type"], res["exec_ms"], res["stderr_tail"]))
        con.commit()
        log(f"{pid}: {'PASS' if res['passed'] else 'FAIL ' + str(res['error_type'])} ({res['exec_ms']:.0f} ms)")

    verify_many(((r["problem_id"], r["reference_code"], r["test_code"]) for r in rows), sb,
                slots or sb["slots"], on_result)
    summ = con.execute("SELECT q.library, COUNT(*) n, SUM(c.passed) p, AVG(c.exec_ms) ms FROM reference_checks c "
                       "JOIN problems q USING(problem_id) GROUP BY q.library").fetchall()
    out = {r["library"]: {"n": r["n"], "passed": r["p"], "mean_exec_ms": round(r["ms"] or 0)} for r in summ}
    tot_n = sum(v["n"] for v in out.values())
    tot_p = sum(v["passed"] for v in out.values())
    out["_total"] = {"n": tot_n, "passed": tot_p, "rate": round(tot_p / tot_n, 4) if tot_n else None}
    log(json.dumps(out, indent=2))
    return out
