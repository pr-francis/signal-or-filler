"""Prepare HumanEval and MBPP controls, filter overlaps and index other-library passages."""
from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import argparse
import ast
from collections import Counter
import gzip
import hashlib
import io
import json
from multiprocessing import Pool
from pathlib import Path
import re
import subprocess
import sys
import time
import tokenize

import numpy as np

DEMO = Path(__file__).resolve().parents[2]
if str(DEMO) not in sys.path:
    sys.path.insert(0, str(DEMO))

from adaptcode import paths  # noqa: E402

from analysis.ds1000 import n_core as core  # noqa: E402
from analysis.ds1000 import prep_n  # noqa: E402

OUT = paths.CONTROLS / "prep"
WORK = paths.ARTIFACTS / "mixed_workload" / "prep"
WORKERS, BATCH = 6, 400
HUMANEVAL = ("openai/openai_humaneval", "7dce6050a7d6d172f3cc5c32aa97f52fa1a2e544", ["openai_humaneval/test-00000-of-00001.parquet"])
MBPP = ("google-research-datasets/mbpp", "4bb6404fdc6cacfda99d4ac4205087b89d32030c",
        [f"sanitized/{s}-00000-of-00001.parquet" for s in ("train", "test", "validation", "prompt")])
SANDBOX_IMAGE = "adaptcode/ds1000-env:v2"
FLAG = 0.5


def write_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=1, sort_keys=True, ensure_ascii=False) + "\n")


def sha_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_jsonl(path: Path) -> list[dict]:
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as fh:
        return [json.loads(line) for line in fh.read().split("\n") if line]


def write_jsonl(path: Path, rows: list[dict]) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = "".join(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n" for r in rows)
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "wt", encoding="utf-8") as fh:
        fh.write(text)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


# passages
def _other_rows(batch):
    from adaptcode.l1.features import detect_library
    from analysis.whole_document.part_e import segment
    rows, total = [], 0
    for doc_index, text in batch:
        cuts = segment(text)
        total += len(cuts)
        for start, end in cuts:
            if core.library_code(detect_library(text[start:end]).library) < 0:
                rows.append((doc_index, start, end))
    return rows, total


def cmd_passages(_args) -> None:
    from adaptcode.evaluation.docs_compat import DOC_LIB
    from analysis.whole_document import part_e
    WORK.mkdir(parents=True, exist_ok=True)
    report = {}
    ids, _texts, _urls = part_e.load_pages(prep_n.config())
    arr = part_e.load_passages()
    keep = np.asarray([core.library_code(DOC_LIB.get(ids[int(page)].split(".")[0], "other")) < 0 for page in arr[:, 0]])
    table = np.asarray(arr[keep][:, :3], dtype=np.int64)
    np.save(WORK / "passages_other_docs.npy", table)
    report["docs"] = {"passages": int(len(arr)), "other": int(len(table)),
                      "table_sha256": core.sha_text(table.tobytes().hex()),
                      "rule": "page library (document id) none of the seven"}
    for source in ("stackoverflow", "github"):
        started = time.monotonic()
        con = prep_n.docstore(source, one_reader_thread=True)

        def batches():
            cursor = con.execute("SELECT idx, text FROM docs ORDER BY idx")
            while True:
                chunk = cursor.fetchmany(BATCH)
                if not chunk:
                    return
                yield chunk

        rows, total = [], 0
        with Pool(WORKERS) as pool:
            for part, count in pool.imap(_other_rows, batches(), chunksize=1):
                rows.extend(part)
                total += count
        con.close()
        table = np.asarray(rows, dtype=np.int64).reshape(-1, 3)
        table = table[np.lexsort((table[:, 1], table[:, 0]))]
        np.save(WORK / f"passages_other_{source}.npy", table)
        report[source] = {"passages": int(total), "other": int(len(table)),
                          "table_sha256": core.sha_text(table.tobytes().hex()),
                          "rule": "passage library (L1 rules on the passage) none of the seven",
                          "seconds": round(time.monotonic() - started, 1)}
        print(json.dumps({source: report[source]}), flush=True)
    write_json(OUT / "passages_other.json", report)


def index_dir(source: str) -> Path:
    return WORK / "index" / source / "other"


def cmd_index(_args) -> None:
    from analysis.whole_document import part_e
    bm25 = prep_n.config()["retrieval"]["bm25"]
    report = {"k1": bm25["k1"], "b": bm25["b"], "indexes": []}
    for source in core.SOURCES:
        table = np.load(WORK / f"passages_other_{source}.npy")
        started = time.monotonic()
        con = prep_n.docstore(source)
        texts = {i: doc[1] for i, doc in prep_n.fetch(con, table[:, 0]).items()}
        con.close()
        out = index_dir(source)
        stats = part_e.build_p_index(texts, table, bm25["k1"], bm25["b"], out)
        np.save(out / "rows.npy", np.arange(len(table)))
        report["indexes"].append({"source": source, "library": "other", "passages": int(len(table)),
                                  "documents": int(len(set(table[:, 0].tolist()))),
                                  "identifier_vocab": stats["identifier_vocab"], "word_vocab": stats["word_vocab"],
                                  "seconds": round(time.monotonic() - started, 1)})
        print(json.dumps(report["indexes"][-1]), flush=True)
        del texts
    write_json(OUT / "indexes_other.json", report)


# tasks
def download(repo: str, revision: str, files: list[str]) -> list[Path]:
    out = []
    for f in files:
        path = WORK / "data" / repo.replace("/", "__") / f
        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            url = f"https://huggingface.co/datasets/{repo}/resolve/{revision}/{f}"
            subprocess.run(["curl", "-4", "-sSfL", "--max-time", "300", "-o", str(path), url], check=True)
        out.append(path)
    return out


def signature_of(code: str, wanted: set[str] | None = None) -> str:
    """The `def` line of the tested top-level function of the reference code (the first whose name the tests
    call, else the first), rebuilt by `ast.unparse` with no body, decorators or docstring."""
    import copy
    funcs = [n for n in ast.parse(code).body if isinstance(n, ast.FunctionDef)]
    if not funcs:
        raise ValueError("no top-level function")
    node = next((n for n in funcs if wanted and n.name in wanted), funcs[0])
    bare = copy.deepcopy(node)
    bare.body, bare.decorator_list = [ast.Pass()], []
    return ast.unparse(bare).splitlines()[0]


def called_names(tests: list[str]) -> set[str]:
    names = set()
    for line in tests:
        try:
            tree = ast.parse(line)
        except SyntaxError:
            continue
        names |= {n.func.id for n in ast.walk(tree) if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)}
    return names


def mbpp_shown(text: str, signature: str) -> str:
    return f"{text.strip()}\n\n{signature}\n"


def cmd_tasks(_args) -> None:
    import pyarrow.parquet as pq
    rows, private = [], []
    he_files = download(*HUMANEVAL)
    for r in pq.read_table(he_files[0]).to_pylist():
        tid = "HumanEval/" + r["task_id"].split("/")[1]
        private.append({"task_id": tid, "benchmark": "humaneval", "shown": r["prompt"], "entry_point": r["entry_point"],
                        "reference": r["prompt"] + r["canonical_solution"], "test": r["test"] + f"\n\ncheck({r['entry_point']})\n"})
    mb_files = download(*MBPP)
    for path in mb_files:
        split = path.name.split("-")[0]
        for r in pq.read_table(path).to_pylist():
            tid = f"MBPP/{r['task_id']}"
            sig = signature_of(r["code"], called_names(r["test_list"]))
            private.append({"task_id": tid, "benchmark": "mbpp", "split": split, "shown": mbpp_shown(r["prompt"], sig),
                            "entry_point": re.match(r"\s*def\s+(\w+)", sig).group(1), "reference": r["code"],
                            "test": "\n".join(r["test_imports"]) + "\n" + "\n".join(r["test_list"]) + "\n"})
    private.sort(key=lambda r: (r["benchmark"], int(r["task_id"].split("/")[1])))
    sha = write_jsonl(WORK / "tasks.jsonl.gz", private)
    for r in private:
        rows.append({"task_id": r["task_id"], "benchmark": r["benchmark"], "split": r.get("split"),
                     "entry_point": r["entry_point"], "shown_sha256": core.sha_text(r["shown"])})
    files = {str(p.relative_to(WORK)): sha_file(p) for p in he_files + mb_files}
    write_json(OUT / "tasks.json", {"humaneval": {"repo": HUMANEVAL[0], "revision": HUMANEVAL[1]},
                                    "mbpp_sanitized": {"repo": MBPP[0], "revision": MBPP[1]}, "files_sha256": files,
                                    "counts": dict(Counter(r["benchmark"] for r in rows)), "tasks_file_sha256": sha,
                                    "tasks": rows})
    print(json.dumps({"tasks": len(rows), "counts": dict(Counter(r["benchmark"] for r in rows))}))


# retrieve
def cmd_retrieve(_args) -> None:
    from adaptcode.l1.features import detect_library
    from analysis.gitchameleon.u_core import load_index
    tok = prep_n.tokenizer()
    limits = prep_n.config()["pipeline"]["truncation"]
    tasks = read_jsonl(WORK / "tasks.jsonl.gz")
    for t in tasks:
        t["detected"] = detect_library(t["shown"]).library
    public = {t["task_id"]: {"task_id": t["task_id"], "benchmark": t["benchmark"], "detected": t["detected"],
                             "index": t["detected"] if core.library_code(t["detected"]) >= 0 else "other",
                             "sources": {}} for t in tasks}
    for source in core.SOURCES:
        private = []
        groups: dict[str, list[dict]] = {}
        for t in tasks:
            groups.setdefault(public[t["task_id"]]["index"], []).append(t)
        con = prep_n.docstore(source)
        for library, group in sorted(groups.items()):
            if library == "other":
                directory, table = index_dir(source), np.load(WORK / f"passages_other_{source}.npy")
                rows = np.load(directory / "rows.npy")
                position = table
            else:
                directory = prep_n.index_dir(source, library)
                if not (directory / "rows.npy").exists():
                    for t in group:
                        public[t["task_id"]]["sources"][source] = {"reason": "no passages for this library", "units": []}
                        private.append({"task_id": t["task_id"], "units": []})
                    continue
                rows = np.load(directory / "rows.npy")
                position = np.load(core.WORK / f"passages_{source}.npy")[:, :3]
            index = load_index(directory, len(rows))
            for t in group:
                ranked = index.ranked(t["shown"], core.CANDIDATES)
                wanted = {p: tuple(int(v) for v in position[rows[p]][:3]) for p, _ in ranked}
                docs = prep_n.fetch(con, [w[0] for w in wanted.values()])
                texts = {p: docs[d][1][s:e] for p, (d, s, e) in wanted.items()}
                cuts: dict[int, tuple[str, int]] = {}

                def shown(passage: int) -> str:
                    if passage not in cuts:
                        ids = tok.encode(texts[passage], add_special_tokens=False)
                        cuts[passage] = (texts[passage] if len(ids) <= limits["snippet"]
                                         else tok.decode(ids[:limits["snippet"]]), len(ids))
                    return cuts[passage][0]

                kept, skipped = core.select(ranked, shown)
                scores = dict(ranked)
                units, hidden = [], []
                for passage in kept:
                    doc, start, end = wanted[passage]
                    doc_id, _text, url, licence = docs[doc]
                    cut, n_full = cuts[passage]
                    units.append({"unit": f"{doc_id}@{start}-{end}", "score": round(scores[passage], 4),
                                  "tokens_full": n_full, "tokens_kept": min(n_full, limits["snippet"]),
                                  "text_sha256": core.sha_text(cut)})
                    hidden.append({"doc_id": doc_id, "source_url": url, "licence": licence, "text": cut})
                public[t["task_id"]]["sources"][source] = {"reason": "" if units else "no passage shares a word",
                                                           "duplicates_skipped": skipped, "units": units}
                private.append({"task_id": t["task_id"], "units": hidden})
        con.close()
        private.sort(key=lambda r: r["task_id"])
        write_jsonl(WORK / f"units_{source}.jsonl.gz", private)
        print(json.dumps({source: dict(Counter(len(p["sources"][source]["units"]) for p in public.values()))}), flush=True)
    (OUT / "retrieval.jsonl").write_text("".join(json.dumps(public[t["task_id"]], sort_keys=True) + "\n" for t in tasks))


# leakage
SKIP = {tokenize.COMMENT, tokenize.NL, tokenize.NEWLINE, tokenize.INDENT, tokenize.DEDENT, tokenize.ENDMARKER,
        tokenize.ENCODING}


def tokens(text: str) -> list[str]:
    try:
        return [t.string for t in tokenize.generate_tokens(io.StringIO(text).readline) if t.type not in SKIP]
    except (tokenize.TokenError, IndentationError, SyntaxError):
        return re.findall(r"[A-Za-z_]\w*|\d+(?:\.\d+)?|==|!=|<=|>=|\*\*|//|->|\S", text)


def grams(toks: list[str]) -> set:
    return {tuple(toks[i:i + 3]) for i in range(len(toks) - 2)}


def containment(reference: str, unit: str) -> float | None:
    ref = grams(tokens(reference))
    return len(ref & grams(tokens(unit))) / len(ref) if ref else None


def cmd_leakage(_args) -> None:
    tasks = {t["task_id"]: t for t in read_jsonl(WORK / "tasks.jsonl.gz")}
    out = {"flag": FLAG, "rule": "share of the reference solution's token 3-grams in the top unit (gate 5.5.5); "
                                 "HumanEval's reference is prompt plus canonical solution, minus the prompt's own 3-grams",
           "tasks": {}}
    for source in core.SOURCES:
        for row in read_jsonl(WORK / f"units_{source}.jsonl.gz"):
            t = tasks[row["task_id"]]
            reference = t["reference"][len(t["shown"]):] if t["benchmark"] == "humaneval" else t["reference"]
            values = [containment(reference, u["text"]) for u in row["units"]]
            out["tasks"].setdefault(row["task_id"], {})[source] = {"top1": values[0] if values else None,
                                                                   "max_top5": max((v for v in values if v is not None), default=None)}
    flagged = sorted(t for t, v in out["tasks"].items() if any((s["top1"] or 0) >= FLAG for s in v.values()))
    out["flagged_top1"] = flagged
    out["flagged_top1_count"] = len(flagged)
    out["flagged_any_top5_count"] = sum(any((s["max_top5"] or 0) >= FLAG for s in v.values()) for v in out["tasks"].values())
    write_json(OUT / "leakage.json", out)
    print(json.dumps({k: out[k] for k in ("flagged_top1_count", "flagged_any_top5_count")}))


# calibrate
def harness(t: dict) -> str:
    return t["reference"] + "\n\n" + t["test"]


def cmd_calibrate(args) -> None:
    tasks = read_jsonl(WORK / "tasks.jsonl.gz")
    image_id = subprocess.run(["docker", "image", "inspect", SANDBOX_IMAGE, "--format", "{{.Id}}"], check=True,
                              capture_output=True, text=True).stdout.strip()
    rows = []
    started = time.monotonic()
    for t in tasks:
        t0 = time.monotonic()
        r = subprocess.run(["docker", "run", "--rm", "-i", "--network", "none", "--cpus", "1", "--memory", "2g",
                            "--memory-swap", "2g", "--pids-limit", "256", "--read-only", "--tmpfs", "/tmp:rw,exec,size=512m",
                            "--user", "10001:10001", "--cap-drop", "ALL", "--security-opt", "no-new-privileges",
                            "--entrypoint", "timeout", SANDBOX_IMAGE, "60", "python", "-"],
                           input=harness(t), capture_output=True, text=True)
        last = (r.stderr.strip().splitlines() or [""])[-1][:200]
        rows.append({"task_id": t["task_id"], "exit": r.returncode, "seconds": round(time.monotonic() - t0, 2),
                     "error": "" if r.returncode == 0 else last.split(":")[0]})
    write_jsonl(OUT / f"calibration_pass{args.pass_}.jsonl", rows)
    summary = {"pass": args.pass_, "image": SANDBOX_IMAGE, "image_id": image_id, "tasks": len(rows),
               "passed": sum(r["exit"] == 0 for r in rows), "failed": [r["task_id"] for r in rows if r["exit"] != 0],
               "errors": dict(Counter(r["error"] for r in rows if r["exit"] != 0)),
               "seconds": round(time.monotonic() - started, 1)}
    write_json(OUT / f"calibration_pass{args.pass_}_summary.json", summary)
    print(json.dumps({k: summary[k] for k in ("pass", "tasks", "passed", "errors", "seconds")}))


# certify
def cmd_certify(_args) -> None:
    public = [json.loads(x) for x in (OUT / "retrieval.jsonl").read_text().split("\n") if x]
    by_bench = Counter(r["benchmark"] for r in public)
    out = {"tasks": len(public), "by_benchmark": dict(by_bench),
           "detected_library": {b: dict(Counter(r["detected"] for r in public if r["benchmark"] == b)) for b in by_bench},
           "index_used": dict(Counter(r["index"] for r in public)), "sources": {}}
    for source in core.SOURCES:
        units = [r["sources"][source]["units"] for r in public]
        kept = [u["tokens_kept"] for us in units for u in us]
        out["sources"][source] = {"units_per_task": dict(Counter(len(u) for u in units)),
                                  "tasks_without_units": sum(not u for u in units),
                                  "duplicates_skipped": sum(r["sources"][source].get("duplicates_skipped", 0) for r in public),
                                  "units_cut_at_512": sum(u["tokens_full"] > u["tokens_kept"] for us in units for u in us),
                                  "tokens_kept": core.summary(kept) if kept else None}
    leak = OUT / "leakage.json"
    if leak.exists():
        L = json.loads(leak.read_text())
        out["leakage_flagged_top1"] = L["flagged_top1_count"]
    write_json(OUT / "certify.json", out)
    print(json.dumps(out, indent=1))


ALIASES = {"scikit-learn": "sklearn", "pillow": "PIL", "beautifulsoup4": "bs4", "pyyaml": "yaml",
           "opencv-python": "cv2", "python-dateutil": "dateutil"}


def retrieval_rows(queries: list[dict], sources: tuple[str, ...]) -> dict[str, dict[str, list[dict]]]:
    """Retriever v2 for arbitrary request texts: the index of the detected library (N's for the seven, the
    `other` index otherwise), five units per source with N's duplicate rule. Returns, per source, per id,
    the units with their text."""
    from adaptcode.l1.features import detect_library
    from analysis.gitchameleon.u_core import load_index
    tok = prep_n.tokenizer()
    limits = prep_n.config()["pipeline"]["truncation"]
    out: dict[str, dict[str, list[dict]]] = {}
    for q in queries:
        q["detected"] = detect_library(q["text"]).library
        q["index"] = q["detected"] if core.library_code(q["detected"]) >= 0 else "other"
    for source in sources:
        out[source] = {}
        con = prep_n.docstore(source)
        groups: dict[str, list[dict]] = {}
        for q in queries:
            groups.setdefault(q["index"], []).append(q)
        for library, group in sorted(groups.items()):
            if library == "other":
                directory, position = index_dir(source), np.load(WORK / f"passages_other_{source}.npy")
            else:
                directory = prep_n.index_dir(source, library)
                if not (directory / "rows.npy").exists():
                    for q in group:
                        out[source][q["id"]] = []
                    continue
                position = np.load(core.WORK / f"passages_{source}.npy")[:, :3]
            rows = np.load(directory / "rows.npy")
            index = load_index(directory, len(rows))
            for q in group:
                ranked = index.ranked(q["text"], core.CANDIDATES)
                wanted = {p: tuple(int(v) for v in position[rows[p]][:3]) for p, _ in ranked}
                docs = prep_n.fetch(con, [w[0] for w in wanted.values()])
                texts = {p: docs[d][1][s:e] for p, (d, s, e) in wanted.items()}
                cuts: dict[int, tuple[str, int]] = {}

                def shown(passage: int) -> str:
                    if passage not in cuts:
                        ids = tok.encode(texts[passage], add_special_tokens=False)
                        cuts[passage] = (texts[passage] if len(ids) <= limits["snippet"]
                                         else tok.decode(ids[:limits["snippet"]]), len(ids))
                    return cuts[passage][0]

                kept, _skipped = core.select(ranked, shown)
                out[source][q["id"]] = [{"doc_id": docs[wanted[p][0]][0], "text": cuts[p][0],
                                         "tokens_full": cuts[p][1]} for p in kept]
        con.close()
    return out


def cmd_retrieve_u(_args) -> None:
    """evaluator's 'wider library coverage if U advances': StackOverflow and GitHub units for U's 184 tasks,
    from the request text, and how often they name the task's own library (label-free)."""
    from analysis.mixed_workload.version_flag import pins
    u = paths.ARTIFACTS / "gitchameleon" / "qwen-7b" / "prompts.jsonl"
    rows = [json.loads(x) for x in u.read_text(encoding="utf-8").split("\n") if x]
    queries = [{"id": r["problem_id"], "text": r["messages"][-1]["content"]} for r in rows if r["condition"] == "A0"]
    for q in queries:
        found = pins(q["text"])
        q["library"] = found[0][0] if found else None
    units = retrieval_rows(queries, ("stackoverflow", "github"))
    report = {"tasks": len(queries), "index_used": dict(Counter(q["index"] for q in queries)), "sources": {}}
    for source, per in units.items():
        top1 = any5 = 0
        for q in queries:
            name = ALIASES.get(q["library"], q["library"]) or ""
            pat = re.compile(rf"\b{re.escape(name)}\b", re.I) if name else None
            us = per[q["id"]]
            if pat and us and pat.search(us[0]["text"]):
                top1 += 1
            if pat and any(pat.search(x["text"]) for x in us):
                any5 += 1
        report["sources"][source] = {"units_per_task": dict(Counter(len(v) for v in per.values())),
                                     "top1_names_the_task_library": top1, "any_of_five_names_it": any5}
        write_jsonl(WORK / f"u_units_{source}.jsonl.gz", [{"id": k, "units": v} for k, v in sorted(per.items())])
    report["libraries"] = dict(Counter(q["library"] for q in queries).most_common())
    write_json(OUT / "u_coverage.json", report)
    print(json.dumps({k: report[k] for k in ("tasks", "index_used", "sources")}, indent=1))


def cmd_flags(_args) -> None:
    """How often the version feature fires on each family's request text (label-free)."""
    import sqlite3
    from analysis.mixed_workload.version_flag import pins
    families = {}
    con = sqlite3.connect(f"file:{core.WORK.parent / 'full' / 'adaptcode.db'}?mode=ro", uri=True)
    families["ds1000"] = [q for (q,) in con.execute("SELECT prompt FROM problems")]
    con.close()
    tasks = read_jsonl(WORK / "tasks.jsonl.gz")
    families["humaneval"] = [t["shown"] for t in tasks if t["benchmark"] == "humaneval"]
    families["mbpp"] = [t["shown"] for t in tasks if t["benchmark"] == "mbpp"]
    u = paths.ARTIFACTS / "gitchameleon" / "qwen-7b" / "prompts.jsonl"
    if u.exists():
        rows = [json.loads(x) for x in u.read_text(encoding="utf-8").split("\n") if x]
        seen = {}
        for r in rows:
            seen.setdefault(r.get("task_id") or r.get("problem_id"), r["messages"][-1]["content"])
        families["gitchameleon_a0_request"] = list(seen.values())
    out = {}
    for name, texts in families.items():
        found = [pins(t) for t in texts]
        out[name] = {"requests": len(texts), "flagged": sum(bool(f) for f in found),
                     "libraries": dict(Counter(n for f in found for n, _v in f).most_common(12))}
    write_json(OUT / "version_flag.json", out)
    print(json.dumps(out, indent=1))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="step", required=True)
    for name in ("passages", "index", "tasks", "retrieve", "leakage", "certify", "flags", "retrieve_u"):
        sub.add_parser(name)
    c = sub.add_parser("calibrate")
    c.add_argument("--pass", dest="pass_", type=int, choices=(1, 2), required=True)
    args = ap.parse_args()
    {"passages": cmd_passages, "index": cmd_index, "tasks": cmd_tasks, "retrieve": cmd_retrieve,
     "leakage": cmd_leakage, "calibrate": cmd_calibrate, "certify": cmd_certify, "flags": cmd_flags, "retrieve_u": cmd_retrieve_u}[args.step](args)


if __name__ == "__main__":
    main()
