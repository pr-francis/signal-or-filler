"""Define candidate features for whole-document routing.

Every field is computed from the three sources' stored top-5 retrievals, which exist before any routing
choice, and from the narrow name facts of the pinned image. No answer, pass or fail, hidden test,
reference or annotation enters. Writes `feature_contract.json` (definitions, unavailable values,
measured costs, identities) and `features_by_task.csv` (1,000 rows, numbers only). From the repository root:

    uv run --extra retrieval python -m analysis.whole_document.feature_contract
"""
from __future__ import annotations

from adaptcode import paths
import csv
import gzip
import json
import math
import sqlite3
import subprocess
import time
from pathlib import Path

import numpy as np

from adaptcode.config import load_config
from adaptcode.evaluation.docs_compat import snippet_library
from adaptcode.l1.features import detect_library
from adaptcode.prompt import model_tokenizer, truncate_snippets
from adaptcode.evaluation.hashing import file_sha

from analysis.whole_document.inventory import DB_SHA, api_tokens, lqns

RES = paths.RETRIEVAL
SOURCES = {"docs": (1, 2), "stackoverflow": (3, 4), "github": (5, 6)}
FIELDS = {
    "libmatch_top1": "1 if the top document's library (experiments.snippet_library) equals the question's "
                     "detected library (L1 rule), else 0",
    "libmatch_share5": "share of the top 5 documents whose library equals the question's detected library",
    "api_overlap_top1": "share of the question's API words (attribute names of dotted names and names of "
                        "code-style calls) that also appear in the kept text of the top document; 0 when the "
                        "question has none (see q_has_api_words)",
    "log_score_top1": "log(1 + BM25 score of the top document); scaled inside each learner's training folds",
    "retained_share_top1": "characters of the top document kept in the prompt (512 Qwen tokens) over its length",
    "over_prefix_top1": "1 if the top document is longer than the 6,000 indexed characters",
    "absent_share5": "among library-qualified names in the kept text of the top 5 whose state is known in the "
                     "pinned image (present, absent from a module, absent from a class), the share absent "
                     "from a module; 0 when none is known (see no_probed_names5)",
    "no_probed_names5": "1 when the kept top-5 text has no library-qualified name with a known state",
    "empty": "1 when the source returned nothing (no query term in its index)",
}


def main():
    cfg = load_config()
    cells = {(r["problem_id"], int(r["action"])): r for r in csv.DictReader(gzip.open(RES / "cells.csv.gz", "rt"))}
    probe = json.load(open(RES / "probe_results.json"))
    db = paths.ARTIFACTS / "full" / "adaptcode.db"
    if file_sha(db) != DB_SHA:
        raise ValueError("database checksum differs from the frozen inventory")
    con = sqlite3.connect(db.as_uri() + "?mode=ro", uri=True)
    qs = dict(con.execute("SELECT problem_id, prompt FROM problems"))
    retr = {(p, a): json.loads(s) for p, a, s in con.execute(
        "SELECT problem_id, arm_id, snippets_json FROM retrievals WHERE arm_id IN (2, 4, 6)")}
    con.close()
    tok = model_tokenizer(cfg)
    tr = cfg["pipeline"]["truncation"]
    limit = cfg["corpora"]["index_max_chars"]

    rows, times = [], []
    for p in sorted(qs):
        t0 = time.perf_counter()
        q = qs[p]
        qlib = detect_library(q).library
        q_api = api_tokens(q)
        row = {"problem_id": p, "q_has_api_words": int(bool(q_api))}
        for s, (a1, a5) in SOURCES.items():
            snips = retr[(p, a5)]
            kept, _ = truncate_snippets(snips, tok, tr["snippet"], tr["context"])
            libs = [snippet_library(s, x) for x in snips]
            names = set().union(*[lqns(k["text"]) for k in kept]) if kept else set()
            states = [probe["names"].get(n, "unknown") for n in names]
            known = [x for x in states if x != "unknown"]
            top_kept = kept[0]["text"] if kept else ""
            row.update({
                f"{s}_empty": int(not snips),
                f"{s}_libmatch_top1": int(bool(libs) and libs[0] == qlib),
                f"{s}_libmatch_share5": round(float(np.mean([x == qlib for x in libs])), 4) if libs else 0.0,
                f"{s}_api_overlap_top1": round(len(q_api & api_tokens(top_kept)) / len(q_api), 4) if q_api else 0.0,
                f"{s}_log_score_top1": round(math.log1p(snips[0]["score"]), 5) if snips else 0.0,
                f"{s}_retained_share_top1": round(len(top_kept) / max(len(snips[0]["text"]), 1), 4) if snips else 0.0,
                f"{s}_over_prefix_top1": int(bool(snips) and len(snips[0]["text"]) > limit),
                f"{s}_absent_share5": round(sum(x == "absent_module" for x in known) / len(known), 4) if known else 0.0,
                f"{s}_no_probed_names5": int(not known),
            })
            # consistency with the inventory: the same top document and kept share
            c1 = cells[(p, a1)]
            assert c1["top1_doc_id"] == (snips[0]["doc_id"] if snips else "")
        times.append((time.perf_counter() - t0) * 1000)
        rows.append(row)
    with open(RES / "features_by_task.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    # warm cost of the name facts inside the pinned image: second pass after the imports
    here = Path(__file__).resolve().parent
    probe_dir = paths.ARTIFACTS / "whole_document" / "probe"
    code = ("import json,sys,time; sys.path.insert(0,'/a'); import compat_probe as c; "
            "req=json.load(open('/w/names.json')); t=time.perf_counter(); [c.resolve(n) for n in req['names']]; "
            "cold=time.perf_counter()-t; t=time.perf_counter(); [c.resolve(n) for n in req['names']]; "
            "warm=time.perf_counter()-t; print(json.dumps({'names':len(req['names']),'first_pass_s':cold,"
            "'warm_pass_s':warm}))")
    t0 = time.perf_counter()
    pr = subprocess.run(["docker", "run", "--rm", "--network", "none", "--memory", "3g", "-v", f"{probe_dir}:/w:ro",
                         "-v", f"{here}:/a:ro", "-e", "HOME=/tmp", "--entrypoint", "python", "adaptcode/ds1000-env:v2",
                         "-c", code], capture_output=True, text=True, timeout=900)
    container_s = time.perf_counter() - t0
    probe_cost = json.loads(pr.stdout) if pr.returncode == 0 else {"error": pr.stderr[-500:]}
    probe_cost["container_wall_s"] = container_s

    inv = json.load(open(RES / "inventory_summary.json"))
    stored_ms = {s: inv["per_source"][s]["stored_retrieval_ms_mean"] for s in SOURCES}
    contract = {
        "status": "candidate fields for G's single extension; G chooses by its own dated amendment before fitting",
        "decision_time": "after the three sources' top-5 retrievals for the question, before the routing choice",
        "fields_per_source": FIELDS, "sources": list(SOURCES),
        "shared_fields": {"q_has_api_words": "1 when the question has at least one API word"},
        "unavailable_values": {"source index missing at deployment": "empty = 1 and every other field of that "
                               "source 0 (a typed no-result state; the service must not route to that source)",
                               "no probed name": "absent_share5 = 0 with no_probed_names5 = 1 (unknown is not "
                               "incompatible)"},
        "excluded": ["any answer or draft", "pass or fail of any action", "hidden tests and references",
                     "annotations", "post-generation diagnostics", "document versions (the corpora have none)"],
        "version_compatibility": "only narrow symbol facts: a name in the kept text that the installed module "
                                 "does not have. Not behaviour, not intent. A change note can name an old API on purpose.",
        "known_limits": ["absent_share5 counts names, so one quoted legacy example can dominate a short text",
                         "names absent from a class may be instance attributes and are not counted as absent",
                         "API words come from regular expressions over prose and code and include some plain words"],
        "costs": {"stored_retrieval_ms_mean_per_source": stored_ms,
                  "all_three_retrievals_ms_mean": round(sum(stored_ms.values()), 3),
                  "feature_computation_ms_per_task_median": round(float(np.median(times)), 3),
                  "feature_computation_ms_per_task_p95": round(float(np.percentile(times, 95)), 3),
                  "name_probe_in_image": probe_cost,
                  "note": "routing on these fields means running all three retrievals and the truncation for every "
                          "request before choosing; a query-only router runs at most one"},
        "identities": {"cells.csv.gz": file_sha(RES / "cells.csv.gz"), "probe_results.json": file_sha(RES / "probe_results.json"),
                       "corpora_and_indexes": "inventory_summary.json identities", "image": inv["identities"]["image"],
                       "tokenizer": [inv["identities"]["tokenizer"], inv["identities"]["tokenizer_revision"]]},
        "features_by_task_csv_sha256": file_sha(RES / "features_by_task.csv"),
        "population_means": {k: round(float(np.mean([r[k] for r in rows])), 4) for k in rows[0] if k != "problem_id"},
    }
    (RES / "feature_contract.json").write_text(json.dumps(contract, indent=1) + "\n")
    print(json.dumps(contract["costs"], indent=1))
    print(json.dumps(contract["population_means"], indent=1))


if __name__ == "__main__":
    main()
