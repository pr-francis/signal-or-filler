"""Build DS-1000 passage indexes, retrieve candidates and match filler.

Use the original whole-document database for question order and library labels."""
from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import argparse
from collections import Counter, defaultdict
import gzip
import json
from multiprocessing import Pool
from pathlib import Path
import sqlite3
import sys
import time

import numpy as np

DEMO = Path(__file__).resolve().parents[2]
if str(DEMO) not in sys.path:
    sys.path.insert(0, str(DEMO))

from adaptcode import paths  # noqa: E402

from analysis.ds1000 import n_core as core  # noqa: E402

OUT, WORK = core.OUT, core.WORK
DB = paths.ARTIFACTS / "full" / "adaptcode.db"
WORKERS = 6
BATCH = 400


def write_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True, ensure_ascii=False) + "\n", encoding="utf-8")


def config() -> dict:
    import yaml
    return yaml.safe_load((paths.CONFIGS / "ds1000.yaml").read_text())


def docstore(source: str, *, one_reader_thread: bool = False) -> sqlite3.Connection:
    """Read-only. `one_reader_thread` is for the passage step, where the pool's feeder thread is the
    only reader of the connection."""
    from adaptcode.config import resolve
    return sqlite3.connect(f"file:{resolve(config(), 'data_dir') / f'docstore_{source}.db'}?mode=ro", uri=True,
                           check_same_thread=not one_reader_thread)


def database() -> sqlite3.Connection:
    from adaptcode.evaluation.hashing import file_sha
    from analysis.whole_document.inventory import DB_SHA
    if file_sha(str(DB)) != DB_SHA:
        raise SystemExit("the full-run database differs from the checksum R froze")
    return sqlite3.connect(f"file:{DB}?mode=ro", uri=True)


def questions() -> list[dict]:
    from adaptcode.l1.features import detect_library
    con = database()
    rows = [{"problem_id": p, "library": lib, "prompt": q, "detected": detect_library(q).library}
            for p, lib, q in con.execute("SELECT problem_id, library, prompt FROM problems ORDER BY problem_id")]
    con.close()
    if len(rows) != 1000:
        raise SystemExit("expected the 1,000 DS-1000 questions")
    return rows


def tokenizer():
    from adaptcode.prompt import get_tokenizer
    from analysis.whole_document.part_e import QWEN_REV
    return get_tokenizer(config()["model"]["tokenizer"], QWEN_REV)


def fetch(con: sqlite3.Connection, indexes) -> dict[int, tuple[str, str, str, str]]:
    from adaptcode.corpora import get_docs
    indexes = sorted({int(i) for i in indexes})
    out = {}
    for at in range(0, len(indexes), 800):
        out.update(get_docs(con, indexes[at:at + 800]))
    return out


# passages
def _cut_batch(batch):
    from adaptcode.l1.features import detect_library
    from analysis.whole_document.part_e import segment
    rows, total = [], 0
    for doc_index, text in batch:
        total += len(segment(text))
        rows.extend(core.passage_rows(doc_index, text, detect_library(text).library, True))
    return rows, total


def cmd_passages(_args) -> None:
    from adaptcode.evaluation.docs_compat import DOC_LIB
    from analysis.whole_document import part_e
    WORK.mkdir(parents=True, exist_ok=True)
    report = {"max_chars": part_e.MAX_CHARS, "libraries": list(core.LIBRARIES), "sources": {}}

    # documentation: the passages from `part_e.py`, with the library of the page's document id
    started = time.monotonic()
    ids, _texts, _urls = part_e.load_pages(config())
    arr = part_e.load_passages()
    codes = np.asarray([core.library_code(DOC_LIB.get(ids[int(page)].split(".")[0], "other")) for page in arr[:, 0]])
    table = np.column_stack([arr, codes, codes])[codes >= 0].astype(np.int64)
    np.save(WORK / "passages_docs.npy", table)
    report["sources"]["docs"] = source_report(len(ids), len(arr), table, time.monotonic() - started,
                                              reused="R Part E passages " + part_e.passages_sha(arr)[:12])
    print(json.dumps({"docs": report["sources"]["docs"]["passages_kept_by_passage_rule"]}), flush=True)

    for source in ("stackoverflow", "github"):
        started = time.monotonic()
        con = docstore(source, one_reader_thread=True)
        n_docs = docstore(source).execute("SELECT count(*) FROM docs").fetchone()[0]

        def batches():
            cursor = con.execute("SELECT idx, text FROM docs ORDER BY idx")
            while True:
                chunk = cursor.fetchmany(BATCH)
                if not chunk:
                    return
                yield chunk

        rows, total = [], 0
        with Pool(WORKERS) as pool:
            for part, count in pool.imap(_cut_batch, batches(), chunksize=1):
                rows.extend(part)
                total += count
        con.close()
        table = np.asarray(rows, dtype=np.int64).reshape(-1, 5)
        table = table[np.lexsort((table[:, 1], table[:, 0]))]
        np.save(WORK / f"passages_{source}.npy", table)
        report["sources"][source] = source_report(n_docs, total, table, time.monotonic() - started)
        print(json.dumps({source: report["sources"][source]["passages_kept_by_passage_rule"]}), flush=True)
    write_json(OUT / "passages.json", report)


def source_report(n_docs: int, n_passages: int, table: np.ndarray, seconds: float, reused: str = "") -> dict:
    by_passage = {lib: int((table[:, 3] == i).sum()) for i, lib in enumerate(core.LIBRARIES)}
    by_document = {lib: int((table[:, 4] == i).sum()) for i, lib in enumerate(core.LIBRARIES)}
    both = table[(table[:, 3] >= 0) & (table[:, 4] >= 0)]
    return {"documents": int(n_docs), "passages": int(n_passages),
            "passages_kept_by_passage_rule": by_passage, "passages_kept_by_document_rule": by_document,
            "kept_by_passage_rule_total": int((table[:, 3] >= 0).sum()),
            "kept_by_document_rule_total": int((table[:, 4] >= 0).sum()),
            "labelled_by_both_rules": int(len(both)),
            "same_library_under_both_rules": int((both[:, 3] == both[:, 4]).sum()),
            "table_sha256": core.sha_text(table.tobytes().hex()), "seconds": round(seconds, 1),
            **({"reused": reused} if reused else {})}


# index
def index_dir(source: str, library: str) -> Path:
    return WORK / "index" / source / library


def cmd_index(_args) -> None:
    from analysis.whole_document import part_e
    bm25 = config()["retrieval"]["bm25"]
    report = {"k1": bm25["k1"], "b": bm25["b"], "library_rule": core.LIBRARY_RULE, "indexes": []}
    for source in core.SOURCES:
        table = np.load(WORK / f"passages_{source}.npy")
        con = docstore(source)
        for code, library in enumerate(core.LIBRARIES):
            rows = np.flatnonzero(table[:, 3] == code)
            if not len(rows):
                report["indexes"].append({"source": source, "library": library, "passages": 0})
                continue
            started = time.monotonic()
            texts = {i: doc[1] for i, doc in fetch(con, table[rows, 0]).items()}
            out = index_dir(source, library)
            stats = part_e.build_p_index(texts, table[rows, :3], bm25["k1"], bm25["b"], out)
            np.save(out / "rows.npy", rows)
            del texts
            report["indexes"].append({"source": source, "library": library, "passages": int(len(rows)),
                                      "documents": int(len(set(table[rows, 0].tolist()))),
                                      "identifier_vocab": stats["identifier_vocab"],
                                      "word_vocab": stats["word_vocab"],
                                      "seconds": round(time.monotonic() - started, 1)})
            print(json.dumps(report["indexes"][-1]), flush=True)
        con.close()
    write_json(OUT / "indexes.json", report)


# retrieve
def cmd_retrieve(_args) -> None:
    from analysis.gitchameleon.u_core import load_index
    tok = tokenizer()
    limits = config()["pipeline"]["truncation"]
    qs = questions()
    public = {q["problem_id"]: {"problem_id": q["problem_id"], "library": q["library"],
                                "detected": q["detected"], "sources": {}} for q in qs}
    for source in core.SOURCES:
        table = np.load(WORK / f"passages_{source}.npy")
        con = docstore(source)
        private = []
        by_library = defaultdict(list)
        for q in qs:
            by_library[q["detected"]].append(q)
        for library, group in sorted(by_library.items()):
            directory = index_dir(source, library)
            if not (directory / "rows.npy").exists():
                for q in group:
                    public[q["problem_id"]]["sources"][source] = {"reason": "no passages for this library",
                                                                  "duplicates_skipped": 0, "units": []}
                    private.append({"problem_id": q["problem_id"], "units": []})
                continue
            rows = np.load(directory / "rows.npy")
            index = load_index(directory, len(rows))
            for q in group:
                ranked = index.ranked(q["prompt"], core.CANDIDATES)
                wanted = {p: tuple(int(v) for v in table[rows[p], :3]) for p, _ in ranked}
                docs = fetch(con, [w[0] for w in wanted.values()])
                texts = {p: docs[d][1][s:e] for p, (d, s, e) in wanted.items()}
                cuts: dict[int, tuple[str, int]] = {}

                def shown(passage: int) -> str:
                    if passage not in cuts:
                        ids = tok.encode(texts[passage], add_special_tokens=False)
                        cuts[passage] = (texts[passage] if len(ids) <= limits["snippet"]
                                         else tok.decode(ids[:limits["snippet"]]), len(ids))
                    return cuts[passage][0]

                pool, _ = core.select(ranked, shown, core.PLACEBO_POOL)
                kept, skipped = core.select(ranked, shown)
                assert pool[:len(kept)] == kept
                scores = dict(ranked)
                units, hidden = [], []
                for passage in kept:
                    doc, start, end = wanted[passage]
                    doc_id, _text, url, licence = docs[doc]
                    cut, n_full = cuts[passage]
                    units.append({"unit": f"{doc_id}@{start}-{end}", "library": library,
                                  "score": round(scores[passage], 4), "tokens_full": n_full,
                                  "tokens_kept": min(n_full, limits["snippet"]),
                                  "text_sha256": core.sha_text(cut)})
                    hidden.append({"doc_id": doc_id, "source_url": url, "licence": licence, "text": cut,
                                   "full_text": texts[passage]})
                public[q["problem_id"]]["sources"][source] = {
                    "reason": "" if units else "no passage shares a word with the question",
                    "duplicates_skipped": skipped, "units": units}
                private.append({"problem_id": q["problem_id"], "units": hidden,
                                "pool": [{"doc_id": docs[wanted[p][0]][0], "source_url": docs[wanted[p][0]][2],
                                          "licence": docs[wanted[p][0]][3], "full_text": texts[p]}
                                         for p in pool[len(kept):]]})
        con.close()
        private.sort(key=lambda r: r["problem_id"])
        with gzip.open(WORK / f"units_{source}.jsonl.gz", "wt", encoding="utf-8") as stream:
            for row in private:
                stream.write(json.dumps(row, ensure_ascii=False) + "\n")
        print(json.dumps({source: Counter(len(p["sources"][source]["units"]) for p in public.values())}),
              flush=True)
    (OUT / "retrieval_v2.jsonl").write_text("".join(json.dumps(public[q["problem_id"]], sort_keys=True) + "\n"
                                                     for q in qs))


def load_units(source: str, field: str = "units") -> dict[str, list[dict]]:
    with gzip.open(WORK / f"units_{source}.jsonl.gz", "rt", encoding="utf-8") as stream:
        return {row["problem_id"]: row.get(field) or [] for row in map(json.loads, stream)}


# placebo
def cmd_placebo(_args) -> None:
    from analysis.gitchameleon.u_core import placebo_units
    tok = tokenizer()
    qs = questions()
    detected = {q["problem_id"]: q["detected"] for q in qs}
    public = {q["problem_id"]: {"problem_id": q["problem_id"], "arms": {}} for q in qs}
    for source in core.SOURCES:
        real = load_units(source)
        full = {p: [len(tok.encode(u["full_text"], add_special_tokens=False)) for u in units]
                for p, units in real.items()}
        kept = {p: [len(tok.encode(u["text"], add_special_tokens=False)) for u in units]
                for p, units in real.items()}
        pools = load_units(source, "pool")
        pool_lengths = {p: [len(tok.encode(u["full_text"], add_special_tokens=False)) for u in units]
                        for p, units in pools.items()}
        for arm, (arm_source, k) in core.ARMS.items():
            if arm_source != source:
                continue
            texts = {p: [u["full_text"] for u in units[:k]] for p, units in real.items()}
            lengths_k = {p: values[:k] for p, values in full.items()}
            # second choice, used only when no donor's own top k can be cut to the real lengths:
            # the donor's top k followed by the rest of its ranked pool
            wide = {p: real[p][:k] + pools[p] for p in real}
            wide_texts = {p: [u["full_text"] for u in units] for p, units in wide.items()}
            wide_lengths = {p: full[p][:k] + pool_lengths[p] for p in real}
            private = []
            for q in qs:
                p = q["problem_id"]
                lengths = kept[p][:k]
                donors = [d for d in real if detected[d] != detected[p] and len(real[d]) >= len(lengths) > 0]
                key = f"{source}:{k}:"
                choice = placebo_units(p, lengths, donors, texts, lengths_k, tok, order_key=key,
                                       seed=core.PLACEBO_SEED)
                from_pool = False
                if not choice["exact"]:
                    second = placebo_units(p, lengths, donors, wide_texts, wide_lengths, tok, order_key=key,
                                           seed=core.PLACEBO_SEED)
                    if second["exact"]:
                        choice, from_pool = second, True
                units = []
                if choice["donor"] is not None:
                    donor_units = wide[choice["donor"]] if from_pool else real[choice["donor"]]
                    for text, index in zip(choice["units"], choice["positions"]):
                        donor_unit = donor_units[index]
                        units.append({"doc_id": donor_unit["doc_id"], "source_url": donor_unit["source_url"],
                                      "licence": donor_unit["licence"], "text": text})
                public[p]["arms"][str(arm)] = {"donor": choice["donor"],
                                               "donor_library": detected.get(choice["donor"]),
                                               "donor_fits": choice["shortfall_tokens"] == 0,
                                               "donor_unit_order": choice["positions"],
                                               "uses_donor_pool": from_pool,
                                               "shortfall_tokens": choice["shortfall_tokens"],
                                               "real_tokens": lengths, "placebo_tokens": choice["lengths"],
                                               "same_lengths": choice["lengths"] == lengths,
                                               "text_sha256": [core.sha_text(u["text"]) for u in units]}
                private.append({"problem_id": p, "units": units})
            with gzip.open(WORK / f"placebo_arm{arm}.jsonl.gz", "wt", encoding="utf-8") as stream:
                for row in private:
                    stream.write(json.dumps(row, ensure_ascii=False) + "\n")
            rows = [public[q["problem_id"]]["arms"][str(arm)] for q in qs]
            print(json.dumps({"arm": arm, "with_units": sum(bool(r["real_tokens"]) for r in rows),
                              "from_pool": sum(r["uses_donor_pool"] for r in rows),
                              "same_lengths": sum(r["same_lengths"] and bool(r["real_tokens"]) for r in rows)}),
                  flush=True)
    (OUT / "placebo.jsonl").write_text("".join(json.dumps(public[q["problem_id"]], sort_keys=True) + "\n"
                                                for q in qs))


# bound
CRB_DOCS = paths.ARTIFACTS / "full" / "analysis" / "crb_docs.json"
CRB_CHECK = paths.ARTIFACTS / "full" / "analysis" / "crb_check.json"


def cmd_bound(_args) -> None:
    """Conditions GD and GP. GD shows passages of the documentation pages that CodeRAG-Bench lists
    as correct for a problem. That list is derived from the reference solutions, so GD is a bound:
    no policy may use it, and nothing here feeds back into retriever v2. GP is its matched placebo.

    For one problem: the passages of its listed pages are scored against the question, each in the
    index of its own library; they are read best first (ties in page order), a passage whose shown
    text repeats an earlier one is skipped, and the first five are kept, each cut at 512 tokens.
    A problem whose pages give fewer than five passages keeps what there is."""
    from adaptcode.evaluation.docs_compat import checked_crb, correct_docs
    from adaptcode.prompt import build_messages, full_prompt_text
    from adaptcode.evaluation.hashing import file_sha
    from analysis.whole_document.inventory import api_tokens
    from analysis.gitchameleon.u_core import load_index, placebo_units

    tok = tokenizer()
    limits = config()["pipeline"]["truncation"]
    qs = {q["problem_id"]: q for q in questions()}
    listed = checked_crb(CRB_DOCS, CRB_CHECK)
    table = np.load(WORK / "passages_docs.npy")
    con = docstore("docs")
    doc_index = {doc_id: idx for idx, doc_id in con.execute("SELECT idx, doc_id FROM docs")}
    rows_of_page = defaultdict(list)
    for row, page in enumerate(table[:, 0]):
        rows_of_page[int(page)].append(row)
    indexes, _position = {}, {}
    for library in core.LIBRARIES:
        directory = index_dir("docs", library)
        if (directory / "rows.npy").exists():
            rows = np.load(directory / "rows.npy")
            indexes[library] = (load_index(directory, len(rows)), rows)

    def tokens(messages) -> int:
        return len(tok.apply_chat_template(messages, tokenize=True, add_generation_prompt=True))

    public, private = {}, {}
    for problem_id in sorted(listed):
        q = qs[problem_id]
        pages = [doc_index[title] for title in dict.fromkeys(listed[problem_id])]
        candidates = [row for page in pages for row in rows_of_page.get(page, [])]
        scores = {}
        for library in {core.LIBRARIES[int(table[row, 3])] for row in candidates}:
            index, rows = indexes[library]
            where = {int(r): i for i, r in enumerate(rows)}
            ranked = dict(index.ranked(q["prompt"], len(rows)))
            for row in candidates:
                if int(row) in where:
                    scores[row] = ranked.get(where[int(row)], 0.0)
        docs = fetch(con, pages)
        texts = {row: docs[int(table[row, 0])][1][int(table[row, 1]):int(table[row, 2])] for row in candidates}
        cuts: dict[int, tuple[str, int]] = {}

        def shown(row: int) -> str:
            if row not in cuts:
                ids = tok.encode(texts[row], add_special_tokens=False)
                cuts[row] = (texts[row] if len(ids) <= limits["snippet"] else tok.decode(ids[:limits["snippet"]]),
                             len(ids))
            return cuts[row][0]

        # every passage of a listed page may be shown, also one that shares no word with the question
        order = [(row, scores.get(row, 0.0) + 1.0) for row in candidates]
        pool, _ = core.select(order, shown, core.PLACEBO_POOL)
        kept, skipped = core.select(order, shown)
        units, hidden = [], []
        for row in kept:
            doc_id, _text, url, licence = docs[int(table[row, 0])]
            cut, n_full = cuts[row]
            units.append({"unit": f"{doc_id}@{int(table[row, 1])}-{int(table[row, 2])}",
                          "library": core.LIBRARIES[int(table[row, 3])], "score": round(scores.get(row, 0.0), 4),
                          "tokens_full": n_full, "tokens_kept": min(n_full, limits["snippet"]),
                          "text_sha256": core.sha_text(cut)})
            hidden.append({"doc_id": doc_id, "source_url": url, "licence": licence, "text": cut,
                           "full_text": texts[row]})
        stored_units, stored_cut = correct_docs(con, tok, listed[problem_id], limits)
        q_api = api_tokens(q["prompt"])

        def api_share(items) -> float | None:
            found = set().union(*[api_tokens(u["text"]) for u in items]) if items else set()
            return len(q_api & found) / len(q_api) if q_api else None

        public[problem_id] = {
            "problem_id": problem_id, "library": q["library"], "detected": q["detected"],
            "listed_pages": len(pages), "passages_of_listed_pages": len(candidates),
            "duplicates_skipped": skipped, "units": units,
            "prompt_tokens": tokens(build_messages(q["prompt"], hidden)),
            "prompt_sha256": core.sha_text(full_prompt_text(build_messages(q["prompt"], hidden))),
            "api_share": api_share(hidden),
            "stored": {"pages_shown": len(stored_units), "a_page_is_cut": bool(stored_cut),
                       "prompt_tokens": tokens(build_messages(q["prompt"], stored_units)),
                       "api_share": api_share(stored_units)}}
        private[problem_id] = {"units": hidden,
                               "pool": [{"doc_id": docs[int(table[row, 0])][0],
                                         "source_url": docs[int(table[row, 0])][2],
                                         "licence": docs[int(table[row, 0])][3], "full_text": texts[row]}
                                        for row in pool[len(kept):]]}
    con.close()

    # GP: the shared matched placebo, donors from another detected library
    full = {p: [len(tok.encode(u["full_text"], add_special_tokens=False)) for u in v["units"]]
            for p, v in private.items()}
    kept_lengths = {p: [len(tok.encode(u["text"], add_special_tokens=False)) for u in v["units"]]
                    for p, v in private.items()}
    own_texts = {p: [u["full_text"] for u in v["units"]] for p, v in private.items()}
    wide = {p: v["units"] + v["pool"] for p, v in private.items()}
    wide_texts = {p: [u["full_text"] for u in units] for p, units in wide.items()}
    wide_lengths = {p: [len(tok.encode(text, add_special_tokens=False)) for text in texts]
                    for p, texts in wide_texts.items()}
    # last choice, for the few problems whose five long units no other bound problem can match: the
    # documentation passages that retriever v2 ranked for a question of another library
    v2_units, v2_pool = load_units("docs"), load_units("docs", "pool")
    far = {p: v2_units[p] + v2_pool[p] for p in v2_units if v2_units[p]}
    far_texts = {p: [u["full_text"] for u in units] for p, units in far.items()}
    far_lengths: dict[str, list[int]] = {}
    placebo_private = {}
    for problem_id in sorted(private):
        q = qs[problem_id]
        lengths = kept_lengths[problem_id]
        donors = [d for d in private if qs[d]["detected"] != q["detected"]]
        choice = placebo_units(problem_id, lengths, donors, own_texts, full, tok, order_key="GP:",
                               seed=core.PLACEBO_SEED)
        from_pool = False
        if not choice["exact"]:
            second = placebo_units(problem_id, lengths, donors, wide_texts, wide_lengths, tok, order_key="GP:",
                                   seed=core.PLACEBO_SEED)
            if second["exact"]:
                choice, from_pool = second, True
        from_retriever = False
        if not choice["exact"]:
            if not far_lengths:
                far_lengths.update({p: [len(tok.encode(text, add_special_tokens=False)) for text in texts]
                                    for p, texts in far_texts.items()})
            others = [d for d in far if qs[d]["detected"] != q["detected"]]
            third = placebo_units(problem_id, lengths, others, far_texts, far_lengths, tok, order_key="GP:",
                                  seed=core.PLACEBO_SEED)
            if third["exact"]:
                choice, from_pool, from_retriever = third, False, True
        units = []
        if choice["donor"] is not None:
            donor_units = (far[choice["donor"]] if from_retriever else
                           wide[choice["donor"]] if from_pool else private[choice["donor"]]["units"])
            for text, index in zip(choice["units"], choice["positions"]):
                unit = donor_units[index]
                units.append({"doc_id": unit["doc_id"], "source_url": unit["source_url"],
                              "licence": unit["licence"], "text": text})
        q_api = api_tokens(q["prompt"])
        found = set().union(*[api_tokens(u["text"]) for u in units]) if units else set()
        messages = build_messages(q["prompt"], units)
        public[problem_id]["placebo"] = {
            "donor": choice["donor"], "donor_library": qs[choice["donor"]]["detected"] if choice["donor"] else None,
            "uses_donor_pool": from_pool, "uses_retriever_passages": from_retriever,
            "shortfall_tokens": choice["shortfall_tokens"],
            "real_tokens": lengths, "placebo_tokens": choice["lengths"],
            "same_lengths": choice["lengths"] == lengths, "prompt_tokens": tokens(messages),
            "prompt_sha256": core.sha_text(full_prompt_text(messages)),
            "api_share": len(q_api & found) / len(q_api) if q_api else None,
            "text_sha256": [core.sha_text(u["text"]) for u in units]}
        placebo_private[problem_id] = units
    for name, rows in (("units_gd", {p: v["units"] for p, v in private.items()}), ("placebo_gp", placebo_private)):
        with gzip.open(WORK / f"{name}.jsonl.gz", "wt", encoding="utf-8") as stream:
            for problem_id in sorted(rows):
                stream.write(json.dumps({"problem_id": problem_id, "units": rows[problem_id]},
                                        ensure_ascii=False) + "\n")
    (OUT / "bound.jsonl").write_text("".join(json.dumps(public[p], sort_keys=True) + "\n" for p in sorted(public)))

    rows = list(public.values())

    def mean_share(values) -> float | None:
        values = [v for v in values if v is not None]
        return round(100 * float(np.mean(values)), 1) if values else None

    summary = {
        "status": "preparation; a bound derived from reference solutions; nothing frozen, no model called",
        "inputs": {"crb_docs_sha256": file_sha(str(CRB_DOCS)), "crb_check_sha256": file_sha(str(CRB_CHECK))},
        "problems": len(rows),
        "by_benchmark_library": dict(sorted(Counter(r["library"] for r in rows).items())),
        "units_per_problem": dict(sorted(Counter(len(r["units"]) for r in rows).items())),
        "problems_with_fewer_than_5_units": sum(len(r["units"]) < core.TOP_K for r in rows),
        "units": sum(len(r["units"]) for r in rows),
        "units_cut_at_512_tokens": sum(u["tokens_full"] > limits["snippet"] for r in rows for u in r["units"]),
        "units_sharing_no_word_with_the_question": sum(u["score"] == 0 for r in rows for u in r["units"]),
        "duplicates_skipped": sum(r["duplicates_skipped"] for r in rows),
        "problems_whose_pages_have_more_than_5_passages": sum(r["passages_of_listed_pages"] > core.TOP_K
                                                              for r in rows),
        "api_word_share_pct": {"gd": mean_share(r["api_share"] for r in rows),
                               "stored_whole_pages": mean_share(r["stored"]["api_share"] for r in rows),
                               "gp": mean_share(r["placebo"]["api_share"] for r in rows)},
        "prompt_tokens": {"gd": core.summary(r["prompt_tokens"] for r in rows),
                          "stored_whole_pages": core.summary(r["stored"]["prompt_tokens"] for r in rows),
                          "gp": core.summary(r["placebo"]["prompt_tokens"] for r in rows)},
        "stored_prompts_with_a_cut_page": sum(r["stored"]["a_page_is_cut"] for r in rows),
        "placebo": {"same_lengths": sum(r["placebo"]["same_lengths"] for r in rows),
                    "from_the_donor_pool": sum(r["placebo"]["uses_donor_pool"] for r in rows),
                    "from_retriever_passages": sum(r["placebo"]["uses_retriever_passages"] for r in rows),
                    "shares_a_unit_with_its_real_prompt": sum(
                        bool(set(r["placebo"]["text_sha256"]) & {u["text_sha256"] for u in r["units"]})
                        for r in rows),
                    "without_donor": sum(r["placebo"]["donor"] is None for r in rows),
                    "equal_to_its_real_prompt": sum(r["placebo"]["prompt_sha256"] == r["prompt_sha256"]
                                                    for r in rows),
                    "donor_libraries": dict(sorted(Counter(r["placebo"]["donor_library"] for r in rows
                                                           if r["placebo"]["donor"]).items()))},
    }
    write_json(OUT / "bound.json", summary)
    print(json.dumps(summary, indent=1))


# certify
def cmd_certify(_args) -> None:
    from adaptcode.evaluation.docs_compat import snippet_library
    from adaptcode.prompt import build_messages, full_prompt_text, truncate_snippets
    from analysis.whole_document.inventory import api_tokens

    tok = tokenizer()
    limits = config()["pipeline"]["truncation"]
    qs = questions()
    by_id = {q["problem_id"]: q for q in qs}
    public = {r["problem_id"]: r for r in map(json.loads, (OUT / "retrieval_v2.jsonl").read_text().splitlines())}
    placebo_public = {r["problem_id"]: r for r in map(json.loads, (OUT / "placebo.jsonl").read_text().splitlines())}
    con = database()
    stored_prompts = {sha for (sha,) in ((core.sha_text(full_prompt_text(json.loads(m))),) for (m,) in
                                         con.execute("SELECT messages_json FROM prompts"))}
    stored_retrievals = {(p, a): json.loads(s) for p, a, s in
                         con.execute("SELECT problem_id, arm_id, snippets_json FROM retrievals WHERE arm_id BETWEEN 1 AND 6")}
    con.close()

    def tokens(messages) -> int:
        return len(tok.apply_chat_template(messages, tokenize=True, add_generation_prompt=True))

    def describe(units_by_problem: dict[str, list[dict]], library_of) -> dict:
        """One arm: what its prompts hold, by the same measures for every retriever."""
        rows = []
        for q in qs:
            units = units_by_problem.get(q["problem_id"]) or []
            kept, _ctx = truncate_snippets(units, tok, limits["snippet"], limits["context"]) if units else ([], 0)
            messages = build_messages(q["prompt"], kept)
            q_api = api_tokens(q["prompt"])
            found = set().union(*[api_tokens(u["text"]) for u in kept]) if kept else set()
            libraries = [library_of(u) for u in units]
            texts = [u["text"] for u in kept]
            rows.append({"n": len(units), "tokens": tokens(messages),
                         "prompt_sha": core.sha_text(full_prompt_text(messages)),
                         "cut": sum(len(tok.encode(u["text"], add_special_tokens=False)) > limits["snippet"]
                                    for u in units),
                         "top1_other_library": (libraries[0] != q["library"]) if libraries else None,
                         "any_other_library": any(x != q["library"] for x in libraries) if libraries else None,
                         "duplicates": len(texts) - len(set(texts)),
                         "api_share": len(q_api & found) / len(q_api) if q_api else None})
        with_units = [r for r in rows if r["n"]]
        shares = [r["api_share"] for r in rows if r["api_share"] is not None]
        return {"questions_with_units": len(with_units), "questions_without_units": len(rows) - len(with_units),
                "units": sum(r["n"] for r in rows), "units_cut_at_512_tokens": sum(r["cut"] for r in rows),
                "top1_from_another_library_than_the_benchmark_label_pct":
                    core.share(r["top1_other_library"] for r in with_units),
                "any_unit_from_another_library_pct": core.share(r["any_other_library"] for r in with_units),
                "questions_with_a_duplicate_unit": sum(r["duplicates"] > 0 for r in rows),
                "api_word_share_pct": round(100 * float(np.mean(shares)), 1) if shares else None,
                "prompt_tokens": core.summary(r["tokens"] for r in rows),
                "prompts_equal_to_a_stored_prompt": sum(r["prompt_sha"] in stored_prompts for r in rows),
                "prompt_shas": [r["prompt_sha"] for r in rows]}

    arms = {}
    for arm, (source, k) in core.ARMS.items():
        v2 = load_units(source)
        v2_library = {u["text"]: lib for p, units in v2.items()
                      for u, lib in zip(units, [x["library"] for x in public[p]["sources"][source]["units"]])}
        placebo = {row["problem_id"]: row["units"] for row in map(
            json.loads, gzip.open(WORK / f"placebo_arm{arm}.jsonl.gz", "rt", encoding="utf-8"))}
        donor_library = {p: placebo_public[p]["arms"][str(arm)]["donor_library"] for p in placebo}
        result = {
            "source": source, "k": k,
            "v2": describe({p: units[:k] for p, units in v2.items()}, lambda u: v2_library[u["text"]]),
            "stored": describe({p: stored_retrievals[(p, arm)] for p in by_id},
                               lambda u: snippet_library(source, u)),
        }
        owner = {id(u): p for p, units in placebo.items() for u in units}
        result["placebo"] = describe(placebo, lambda u: donor_library[owner[id(u)]])
        # the stored units are whole documents, so `describe` counts their cuts from the text; the v2 and
        # placebo units are stored already cut, so their cuts come from the retrieval record
        v2_cut = sum(u["tokens_full"] > limits["snippet"]
                     for p in by_id for u in public[p]["sources"][source]["units"][:k])
        result["v2"]["units_cut_at_512_tokens"] = v2_cut
        result["placebo"].pop("units_cut_at_512_tokens")
        rows = [placebo_public[q["problem_id"]]["arms"][str(arm)] for q in qs]
        active = [r for r in rows if r["real_tokens"]]
        result["placebo_match"] = {"with_units": len(active), "same_lengths": sum(r["same_lengths"] for r in active),
                                   "donor_fits": sum(r["donor_fits"] for r in active),
                                   "from_the_donor_pool": sum(r["uses_donor_pool"] for r in active),
                                   "without_donor": sum(r["donor"] is None for r in active),
                                   "donor_libraries": dict(sorted(Counter(r["donor_library"] for r in active).items()))}
        real_shas, placebo_shas = result["v2"].pop("prompt_shas"), result["placebo"].pop("prompt_shas")
        result["stored"].pop("prompt_shas")
        empty = {core.sha_text(full_prompt_text(build_messages(q["prompt"], []))) for q in qs}
        result["new_prompts"] = {"v2": sum(s not in stored_prompts and s not in empty for s in real_shas),
                                 "placebo": sum(s not in stored_prompts and s not in empty for s in placebo_shas),
                                 "placebo_equal_to_its_real_prompt": sum(a == b and a not in empty
                                                                         for a, b in zip(real_shas, placebo_shas))}
        arms[str(arm)] = result
        print(json.dumps({"arm": arm, "v2_units": result["v2"]["units"],
                          "api_v2": result["v2"]["api_word_share_pct"],
                          "api_stored": result["stored"]["api_word_share_pct"],
                          "api_placebo": result["placebo"]["api_word_share_pct"]}), flush=True)

    coverage = {}
    for source in core.SOURCES:
        table = defaultdict(Counter)
        for q in qs:
            item = public[q["problem_id"]]["sources"][source]
            table[q["detected"]]["questions"] += 1
            table[q["detected"]]["with_5_units"] += len(item["units"]) == core.TOP_K
            table[q["detected"]]["with_no_unit"] += not item["units"]
            table[q["detected"]]["duplicates_skipped"] += item["duplicates_skipped"]
        coverage[source] = {lib: dict(c) for lib, c in sorted(table.items())}
    detection = Counter((q["library"], q["detected"]) for q in qs)
    result = {
        "status": "preparation, label-free; nothing frozen, no model called",
        "settings": {"top_k": core.TOP_K, "candidates": core.CANDIDATES, "placebo_seed": core.PLACEBO_SEED,
                     "library_rule": core.LIBRARY_RULE, "snippet_tokens": limits["snippet"],
                     "context_tokens": limits["context"]},
        "question_library": {"detected_equals_benchmark_label": sum(n for (a, b), n in detection.items() if a == b),
                             "detected_other": sum(n for (_a, b), n in detection.items() if b == "other"),
                             "disagreements": {f"{a} read as {b}": n for (a, b), n in sorted(detection.items())
                                               if a != b}},
        "coverage_by_detected_library": coverage,
        "arms": arms,
        "generation_plan_7b": {"new_real_prompts": sum(a["new_prompts"]["v2"] for a in arms.values()),
                               "new_placebo_prompts": sum(a["new_prompts"]["placebo"] for a in arms.values())},
    }
    write_json(OUT / "certification.json", result)
    print(json.dumps({"question_library": result["question_library"],
                      "generation_plan_7b": result["generation_plan_7b"]}, indent=1))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="step", required=True)
    for name, function in (("passages", cmd_passages), ("index", cmd_index), ("retrieve", cmd_retrieve),
                           ("placebo", cmd_placebo), ("bound", cmd_bound), ("certify", cmd_certify)):
        sub.add_parser(name).set_defaults(function=function)
    args = parser.parse_args()
    args.function(args)


if __name__ == "__main__":
    main()
