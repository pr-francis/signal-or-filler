"""Trace the source of each of the 6,000 retrieval cells.

Reads questions, stored retrievals, stored prompts, stored generated code and the corpora; never a
hidden test, a reference solution, an execution result or an evaluator log. Writes ids and numbers only
(no corpus text). From the repository root:

    uv run --extra retrieval python -m analysis.whole_document.inventory
"""
from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import re
import sqlite3
import subprocess
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from adaptcode.config import load_config, resolve
from adaptcode.evaluation.docs_compat import snippet_library
from adaptcode import paths
from adaptcode.l1.features import detect_library
from adaptcode.prompt import build_messages, model_tokenizer, truncate_snippets
from adaptcode.evaluation.hashing import file_sha

DB_SHA = "621758059ee0c52f4e06e9fcb9fd7c8eb1bdc4c8f10927b16afc53e454a2c385"
ACTIONS = {1: ("docs", 1), 2: ("docs", 5), 3: ("stackoverflow", 1), 4: ("stackoverflow", 5),
           5: ("github", 1), 6: ("github", 5)}
TOP5 = {"docs": 2, "stackoverflow": 4, "github": 6}
SOURCES = ["docs", "stackoverflow", "github"]
LQN = re.compile(r"(?<![\w.])(np|numpy|pd|pandas|plt|matplotlib|scipy|sklearn|torch|tf|tensorflow|keras)"
                 r"((?:\.[A-Za-z_][A-Za-z0-9_]*)+)")
DOTTED = re.compile(r"(?<![\w.])[A-Za-z_][A-Za-z0-9_]*(?:\.[A-Za-z_][A-Za-z0-9_]*)+")
CALL = re.compile(r"(?<![\w.])([A-Za-z_][A-Za-z0-9_]*)\(")          # code style: no space before '('

CALL_KW = re.compile(r"(?<![\w.])((?:np|numpy|pd|pandas|plt|matplotlib|scipy|sklearn|torch|tf|tensorflow|keras)"
                     r"(?:\.[A-Za-z_][A-Za-z0-9_]*)+)\(([^()\n]{0,300})\)")
KW = re.compile(r"(?<![=!<>])\b([A-Za-z_][A-Za-z0-9_]*)\s*=(?!=)")
PY_BUILTINS = {"print", "len", "range", "int", "float", "str", "list", "dict", "set", "tuple", "zip", "map",
               "sum", "min", "max", "abs", "sorted", "enumerate", "isinstance", "type", "open", "round", "any",
               "all", "if", "for", "while", "return", "def", "lambda", "not", "and", "or", "in", "is", "bool"}


FILE_PARTS = {"html", "htm", "py", "pyx", "txt", "rst", "md", "pdf", "png", "jpg", "svg", "csv", "json", "ipynb",
              "org", "com", "io", "net"}


def lqns(text: str) -> set[str]:
    """Library-qualified names, e.g. np.fft.ifft or pandas.DataFrame.groupby. Parts of a URL or a file
    name are not API names: a match followed by '/' is skipped and a trailing file or domain part is
    dropped ('numpy.all.html' gives 'numpy.all')."""
    out = set()
    text = text or ""
    for m in LQN.finditer(text):
        if text[m.end():m.end() + 1] == "/" or text[max(m.start() - 1, 0):m.start()] == "/":
            continue
        parts = (m.group(1) + m.group(2)).split(".")
        while len(parts) > 1 and parts[-1].lower() in FILE_PARTS:
            parts.pop()
        if len(parts) > 1:
            out.add(".".join(parts))
    return out


def api_tokens(text: str) -> set[str]:
    """Attribute names of dotted names and names of calls, lower case: the API words of a text."""
    toks = {d.split(".")[-1].lower() for d in DOTTED.findall(text or "")}
    toks |= {c.lower() for c in CALL.findall(text or "") if c not in PY_BUILTINS}
    return {t for t in toks if len(t) > 1}


def sha_text(t: str) -> str:
    return hashlib.sha256(t.encode("utf-8")).hexdigest()


def tree_sha(d: Path) -> dict[str, str]:
    return {p.name: file_sha(p) for p in sorted(d.iterdir()) if p.is_file()}


def main():
    from adaptcode.index import SourceRetriever, index_dir

    ap = argparse.ArgumentParser()
    ap.add_argument("--db", type=Path, default=paths.ARTIFACTS / "full" / "adaptcode.db")
    ap.add_argument("--out", type=Path, default=paths.RETRIEVAL)
    ap.add_argument("--image", default="adaptcode/ds1000-env:v2")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    cfg = load_config()
    T = {}
    t_all = time.perf_counter()

    # identities
    t0 = time.perf_counter()
    db_sha = file_sha(args.db)
    if db_sha != DB_SHA:
        raise ValueError(f"database checksum {db_sha} differs from the frozen {DB_SHA}")
    data = resolve(cfg, "data_dir")
    ident = {"database": {"path": args.db.name, "sha256": db_sha},
             "docstores": {s: file_sha(data / f"docstore_{s}.db") for s in SOURCES},
             "indexes": {s: tree_sha(index_dir(cfg, s)) for s in SOURCES},
             "retrieval": cfg["retrieval"], "index_max_chars": cfg["corpora"]["index_max_chars"],
             "truncation": cfg["pipeline"]["truncation"], "tokenizer": cfg["model"]["tokenizer"]}
    ident["tokenizer_revision"] = cfg["model"]["tokenizer_revision"]
    img = subprocess.run(["docker", "image", "inspect", "--format", "{{.Id}}", args.image],
                         capture_output=True, text=True)
    ident["image"] = {"tag": args.image, "id": img.stdout.strip() or "unavailable"}
    T["identities_s"] = time.perf_counter() - t0

    con = sqlite3.connect(args.db.resolve().as_uri() + "?mode=ro", uri=True)
    con.row_factory = sqlite3.Row
    mcfg = dict(con.execute("SELECT key, value FROM config"))
    model_id, dh = mcfg["frozen_model_id"], mcfg["frozen_decode_hash"]
    probs = {r["problem_id"]: dict(r) for r in con.execute("SELECT problem_id, library, prompt FROM problems")}
    pids = sorted(probs)
    retr = {(r["problem_id"], r["arm_id"]): (json.loads(r["snippets_json"]), r["retrieval_ms"])
            for r in con.execute("SELECT problem_id, arm_id, snippets_json, retrieval_ms FROM retrievals")}
    prm, code = {}, {}
    for r in con.execute(
            "SELECT c.problem_id, c.arm_id, p.messages_json, p.prompt_tokens, p.context_tokens, g.code "
            "FROM conditions c JOIN prompts p ON p.prompt_hash = c.prompt_hash "
            "JOIN generations g ON g.prompt_hash = c.prompt_hash AND g.model_id = c.model_id "
            "AND g.sample_idx = c.sample_idx WHERE c.model_id = ? AND c.decode_hash = ? AND c.sample_idx = 0 "
            "AND c.arm_id BETWEEN 0 AND 6", (model_id, dh)):
        prm[(r["problem_id"], r["arm_id"])] = (r["messages_json"], r["prompt_tokens"], r["context_tokens"])
        code[(r["problem_id"], r["arm_id"])] = r["code"]
    con.close()
    assert len(prm) == 7000 and len(retr) == 7000

    # lineage check 1: prompts
    t0 = time.perf_counter()
    tok = model_tokenizer(cfg)
    tr = cfg["pipeline"]["truncation"]
    retained = {}
    prompt_ok, same_prompt = Counter(), {}
    for (p, a), (snips, _) in retr.items():
        if a == 0:
            continue
        kept, _ = truncate_snippets(snips, tok, tr["snippet"], tr["context"])
        retained[(p, a)] = kept
        same_prompt[(p, a)] = build_messages(probs[p]["prompt"], kept) == json.loads(prm[(p, a)][0])
        prompt_ok[(ACTIONS[a][0], same_prompt[(p, a)])] += 1
    T["prompt_rebuild_s"] = time.perf_counter() - t0

    # full-document token counts
    t0 = time.perf_counter()
    docs_seen: dict[tuple[str, str], str] = {}
    for (p, a), (snips, _) in retr.items():
        if a:
            for s in snips:
                docs_seen[(ACTIONS[a][0], s["doc_id"])] = s["text"]
    keys = list(docs_seen)
    full_tokens = {}
    for i in range(0, len(keys), 256):
        batch = keys[i:i + 256]
        enc = tok([docs_seen[k] for k in batch], add_special_tokens=False)["input_ids"]
        for k, ids in zip(batch, enc):
            full_tokens[k] = len(ids)
    T["full_doc_tokenisation_s"] = time.perf_counter() - t0

    # lineage check 2: re-retrieval
    t0 = time.perf_counter()
    rerun_ok, rerun_ms, vocab_of = Counter(), defaultdict(list), {}
    for s in SOURCES:
        rt = SourceRetriever(cfg, s, read_only=True)
        vocab_of[s] = set(rt.tok.get_vocab_dict())
        for p in pids:
            q = probs[p]["prompt"]
            t1 = time.perf_counter()
            got = rt.search(q, 5)
            rerun_ms[s].append((time.perf_counter() - t1) * 1000)
            stored = [x["doc_id"] for x in retr[(p, TOP5[s])][0]]
            rerun_ok[(s, [x["doc_id"] for x in got] == stored)] += 1
            top1 = [x["doc_id"] for x in retr[(p, TOP5[s] - 1)][0]]
            rerun_ok[(s + "_top1", top1 == stored[:1])] += 1
        rt.con.close()
        del rt
    T["rerun_retrieval_s"] = time.perf_counter() - t0

    # query identifier survival
    # An API word of the question survives in the query of a source when the BM25 tokenizer keeps it
    # (not a stop word, two characters or more) and every stem is in that source's index vocabulary.
    from adaptcode.index import make_tokenizer
    fresh = make_tokenizer()
    all_api = sorted(set().union(*[api_tokens(probs[p]["prompt"]) for p in pids]))
    id_lists = list(fresh.streaming_tokenize(all_api, update_vocab=True, allow_empty=True))
    inv = {v: k for k, v in fresh.get_vocab_dict().items()}
    stems_of = {t: [inv[i] for i in ids if inv.get(i)] for t, ids in zip(all_api, id_lists)}

    def survives(token: str, s: str) -> bool:
        st = stems_of.get(token, [])
        return bool(st) and all(x in vocab_of[s] for x in st)

    # names for the compatibility probe
    t0 = time.perf_counter()
    names_all, calls_all = set(), defaultdict(set)
    for (p, a), kept in retained.items():
        for s in kept:
            names_all |= lqns(s["text"])
            for m in CALL_KW.finditer(s["text"]):
                kws = set(KW.findall(m.group(2)))
                if kws:
                    calls_all[m.group(1)] |= kws
    req = {"names": sorted(names_all), "calls": {k: sorted(v) for k, v in sorted(calls_all.items())}}
    probe_dir = paths.ARTIFACTS / "whole_document" / "probe"
    probe_dir.mkdir(parents=True, exist_ok=True)
    (probe_dir / "names.json").write_text(json.dumps(req))
    here = Path(__file__).resolve().parent
    pr = subprocess.run(["docker", "run", "--rm", "--network", "none", "--memory", "3g",
                         "-v", f"{probe_dir}:/w:ro", "-v", f"{here}:/a:ro", "-e", "HOME=/tmp",
                         "--entrypoint", "python", args.image, "/a/compat_probe.py", "/w/names.json"],
                        capture_output=True, text=True, timeout=1800)
    if pr.returncode != 0:
        raise SystemExit(f"compatibility probe failed: {pr.stderr[-2000:]}")
    probe = json.loads(pr.stdout)
    T["compat_probe_s"] = time.perf_counter() - t0
    T["compat_probe_names"] = len(req["names"])
    T["compat_probe_calls"] = len(req["calls"])

    # per-cell rows
    t0 = time.perf_counter()
    rows = []
    for p in pids:
        q = probs[p]["prompt"]
        qlib_det = detect_library(q).library
        qlib = probs[p]["library"]
        q_api = api_tokens(q)
        q_lost = {s: {t for t in q_api if not survives(t, s)} for s in SOURCES}
        code0 = code[(p, 0)]
        for a, (s, k) in ACTIONS.items():
            snips, rms = retr[(p, a)]
            kept = retained[(p, a)]
            libs = [snippet_library(s, x) for x in snips]
            ids = [x["doc_id"] for x in snips]
            texts = [x["text"] for x in snips]
            kept_texts = [x["text"] for x in kept]
            top = snips[0] if snips else None
            ret_api = set().union(*[api_tokens(t) for t in kept_texts]) if kept else set()
            full_names = set().union(*[lqns(t) for t in texts]) if snips else set()
            pref_names = set().union(*[lqns(t[:cfg["corpora"]["index_max_chars"]]) for t in texts]) if snips else set()
            kept_names = set().union(*[lqns(t) for t in kept_texts]) if kept else set()
            states = Counter(probe["names"].get(n, "unknown") for n in kept_names)
            kw_states = Counter()
            for t in kept_texts:
                for m in CALL_KW.finditer(t):
                    if KW.findall(m.group(2)):
                        kw_states[probe["calls"].get(m.group(1), "unknown")] += 1
            c_api = api_tokens(code[(p, a)])
            from_evidence = sorted((c_api & ret_api) - q_api - api_tokens(code0))
            ftok = full_tokens.get((s, top["doc_id"])) if top else None
            rows.append({
                "problem_id": p, "library": qlib, "detected_library": qlib_det, "action": a, "source": s, "k": k,
                "n_returned": len(snips), "empty": int(not snips),
                "prompt_rebuilt_equal": int(same_prompt[(p, a)]),
                "top1_doc_id": ids[0] if ids else "", "top1_score": round(top["score"], 4) if top else "",
                "mean5_score": round(float(np.mean([x["score"] for x in snips])), 4) if snips else "",
                "top1_library": libs[0] if libs else "",
                "top1_libmatch_detected": int(bool(libs) and libs[0] == qlib_det),
                "top1_libmatch_benchmark": int(bool(libs) and libs[0] == qlib),
                "share_libmatch_detected": round(float(np.mean([x == qlib_det for x in libs])), 4) if libs else "",
                "top1_chars": len(texts[0]) if texts else "", "top1_tokens": ftok if ftok is not None else "",
                "top1_over_index_prefix": int(bool(texts) and len(texts[0]) > cfg["corpora"]["index_max_chars"]),
                "share_over_index_prefix": round(float(np.mean([len(t) > cfg["corpora"]["index_max_chars"]
                                                                 for t in texts])), 4) if texts else "",
                "top1_retained_tokens": kept[0]["n_tokens"] if kept else "",
                "top1_retained_char_share": round(len(kept_texts[0]) / max(len(texts[0]), 1), 4) if kept else "",
                "duplicates_in_topk": len(ids) - len(set(sha_text(t) for t in texts)),
                "q_api_tokens": len(q_api), "q_api_tokens_lost_in_query": len(q_lost[s]),
                "q_api_in_retained": len(q_api & ret_api),
                "q_api_retained_share": round(len(q_api & ret_api) / len(q_api), 4) if q_api else "",
                "names_full": len(full_names), "names_index_prefix": len(pref_names), "names_retained": len(kept_names),
                "names_present": states["present"], "names_absent_module": states["absent_module"],
                "names_absent_class": states["absent_class"], "names_unknown": states["unknown"],
                "calls_kw_accepted": kw_states["accepted"], "calls_kw_rejected": kw_states["rejected"],
                "calls_kw_unknown": kw_states["unknown"],
                "code_api_from_evidence": len(from_evidence),
                "retrieval_ms": round(rms or 0.0, 3), "prompt_tokens": prm[(p, a)][1],
                "context_tokens": prm[(p, a)][2],
            })
    T["cells_s"] = time.perf_counter() - t0
    with gzip.open(out / "cells.csv.gz", "wt", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    # corpus-level facts
    t0 = time.perf_counter()
    corpus = {}
    for s in SOURCES:
        dcon = sqlite3.connect(f"file:{data / f'docstore_{s}.db'}?mode=ro", uri=True)
        n = dup = over = 0
        seen, libc = set(), Counter()
        for doc_id, text in dcon.execute("SELECT doc_id, text FROM docs"):
            n += 1
            h = sha_text(text)
            dup += h in seen
            seen.add(h)
            over += len(text) > cfg["corpora"]["index_max_chars"]
            libc[snippet_library(s, {"doc_id": doc_id, "text": text[:cfg["corpora"]["index_max_chars"]]})] += 1
        corpus[s] = {"documents": n, "exact_duplicate_texts": dup, "longer_than_index_prefix": over,
                     "library_composition": dict(libc.most_common()),
                     "licences": dict(dcon.execute("SELECT licence, COUNT(*) FROM docs GROUP BY licence "
                                                   "ORDER BY 2 DESC LIMIT 8").fetchall())}
        dcon.close()
    T["corpus_scan_s"] = time.perf_counter() - t0

    # summary
    def by(src, fn, k=None):
        sel = [r for r in rows if r["source"] == src and (k is None or r["k"] == k)]
        return fn(sel)

    def share(sel, key, cond=lambda v: v == 1):
        vals = [r[key] for r in sel if r[key] != ""]
        return round(float(np.mean([cond(v) for v in vals])), 4) if vals else None

    summ = {"identities": ident, "lineage": {
        "prompt_rebuilt_equal": {f"{s}:{ok}": c for (s, ok), c in sorted(prompt_ok.items())},
        "rerun_top5_equal": {f"{s}:{ok}": c for (s, ok), c in sorted(rerun_ok.items())},
        "rerun_ms_median": {s: round(float(np.median(v)), 3) for s, v in rerun_ms.items()}},
        "probe": {"versions": probe["versions"], "names": dict(Counter(probe["names"].values())),
                  "calls": dict(Counter(probe["calls"].values()))},
        "corpus": corpus, "per_source": {}, "per_library": {}}
    for s in SOURCES:
        sel = [r for r in rows if r["source"] == s]
        top1 = [r for r in sel if r["k"] == 1]
        summ["per_source"][s] = {
            "cells": len(sel), "empty": share(sel, "empty"),
            "top1_other_library_detected": round(1 - share(top1, "top1_libmatch_detected"), 4),
            "top1_other_library_benchmark": round(1 - share(top1, "top1_libmatch_benchmark"), 4),
            "top1_over_index_prefix": share(top1, "top1_over_index_prefix"),
            "top1_retained_char_share_median": float(np.median([r["top1_retained_char_share"] for r in top1
                                                                 if r["top1_retained_char_share"] != ""])),
            "top1_retained_below_half": share(top1, "top1_retained_char_share", lambda v: v < 0.5),
            "duplicates_in_top5_cells": sum(r["duplicates_in_topk"] > 0 for r in sel if r["k"] == 5),
            "q_with_api_tokens": share(top1, "q_api_tokens", lambda v: v > 0),
            "q_api_retained_share_mean_k1": round(float(np.mean([r["q_api_retained_share"] for r in top1
                                                                 if r["q_api_retained_share"] != ""])), 4),
            "q_api_retained_share_mean_k5": round(float(np.mean([r["q_api_retained_share"] for r in sel if r["k"] == 5
                                                                 and r["q_api_retained_share"] != ""])), 4),
            "names_full_index_retained_k5": [int(sum(r[x] for r in sel if r["k"] == 5))
                                             for x in ("names_full", "names_index_prefix", "names_retained")],
            "names_states_k5": {x: int(sum(r[f"names_{x}"] for r in sel if r["k"] == 5))
                                for x in ("present", "absent_module", "absent_class", "unknown")},
            "cells_k5_with_absent_module_name": int(sum(r["names_absent_module"] > 0 for r in sel if r["k"] == 5)),
            "calls_kw_k5": {x: int(sum(r[f"calls_kw_{x}"] for r in sel if r["k"] == 5))
                            for x in ("accepted", "rejected", "unknown")},
            "cells_code_api_from_evidence": int(sum(r["code_api_from_evidence"] > 0 for r in sel)),
            "stored_retrieval_ms_mean": round(float(np.mean([r["retrieval_ms"] for r in top1])), 3),
            "prompt_tokens_mean": {k: round(float(np.mean([r["prompt_tokens"] for r in sel if r["k"] == k])), 1)
                                   for k in (1, 5)},
        }
    for L in sorted({r["library"] for r in rows}):
        sel = [r for r in rows if r["library"] == L and r["k"] == 1]
        summ["per_library"][L] = {s: {"top1_other_library_benchmark":
                                      round(1 - share([r for r in sel if r["source"] == s], "top1_libmatch_benchmark"), 4),
                                      "top1_retained_below_half":
                                      share([r for r in sel if r["source"] == s], "top1_retained_char_share",
                                            lambda v: v < 0.5)} for s in SOURCES}
    summ["query"] = {"tasks_with_api_tokens": sum(bool(api_tokens(probs[p]["prompt"])) for p in pids),
                     "distinct_api_words": len(all_api),
                     "api_words_dropped_by_tokenizer": sorted(t for t in all_api if not stems_of[t])[:60]}
    for s in SOURCES:
        lost = Counter(t for p in pids for t in api_tokens(probs[p]["prompt"]) if not survives(t, s))
        summ["query"][f"lost_in_{s}_query_most_common"] = dict(lost.most_common(20))
        summ["query"][f"tasks_losing_an_api_word_{s}"] = sum(any(not survives(t, s) for t in api_tokens(probs[p]["prompt"]))
                                                             for p in pids)
    T["total_s"] = time.perf_counter() - t_all
    summ["costs_seconds"] = {k: (round(v, 3) if isinstance(v, float) else v) for k, v in T.items()}
    (out / "inventory_summary.json").write_text(json.dumps(summ, indent=1, sort_keys=True) + "\n")
    (out / "probe_results.json").write_text(json.dumps(probe, indent=0, sort_keys=True) + "\n")
    print(json.dumps({k: summ[k] for k in ("lineage", "probe", "per_source", "query", "costs_seconds")}, indent=1))


if __name__ == "__main__":
    main()
