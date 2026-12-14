"""Compare retrieval methods on the documentation corpus.

Three retrievers over the same 34,003 docs pages, with the same whole-question query and the same budget
(top 5, each returned unit cut to 512 Qwen tokens, prompt template v1):

- C, control: the current prefix BM25 index (first 6,000 characters of each page); whole pages returned.
- P: passages of at most 1,200 characters (blank lines, then lines; top-level def/class with `ast` when an
  oversized block parses), Lucene BM25 (k1 0.9, b 0.4) over the current word tokens plus unstemmed
  identifier tokens (dotted names whole and in parts).
- H: P's top 50 fused with a dense top 50 (BAAI/bge-small-en-v1.5, ONNX on CPU) by reciprocal rank
  fusion (k = 60). Built only when `feasibility-h` shows that it fits the four-CPU-hour ceiling.

Reads the questions, the docs corpus, the five annotated useful docs spans of labels.csv (evaluation only)
and the pinned image for name facts. Never a hidden test, a reference solution, an execution result or a
stored answer. Committed outputs hold ids and numbers only; everything with corpus
text stays in the gitignored artifacts/whole_document/part_e/. From the repository root:

    uv run --extra retrieval python -m analysis.whole_document.part_e passages
    uv run --extra retrieval python -m analysis.whole_document.part_e build-p

For the comparison, put the authorized labels.csv in the private Part E work
directory. Run feasibility-h, threads-h, run --retriever C, run --retriever P,
project-h, then (if the projection allows it) build-h and run --retriever H.
The last step is summarise. Add --extra onnx for encoder steps.
"""
from __future__ import annotations

import argparse
import ast
import csv
import gzip
import hashlib
import json
import re
import resource
import sqlite3
import subprocess
import sys
import textwrap
import time
import warnings
from collections import Counter
from pathlib import Path

import numpy as np

from adaptcode import paths
from adaptcode.evaluation.hashing import file_sha
from analysis.whole_document.inventory import CALL_KW, DB_SHA, KW, api_tokens, lqns

HERE = Path(__file__).resolve().parent
RES = paths.RETRIEVAL
WORK = paths.ARTIFACTS / "whole_document" / "part_e"
DB = paths.ARTIFACTS / "full" / "adaptcode.db"
IMAGE = "adaptcode/ds1000-env:v2"

MAX_CHARS = 1200             # passage length cap (section 8)
TOP_K = 5                    # returned units, as the control's 5-snippet action
CAND = 50                    # P and dense candidates fused by H
RRF_K = 60
DEEP = 1000                  # depth for the rank of an annotated span
SPAN_PACKETS = (6, 21, 27, 31, 35)   # the five useful spans that are docs pages (labels.csv)
QWEN_REV = "c03e6d358207e414f1eca0bb1891e29f1db0e242"
ENC_REPO = "BAAI/bge-small-en-v1.5"
ENC_REV = "5c38ec7c405ec4b44b94cc5a9bb96e735b38267a"
ENC_ONNX_SHA = "828e1496d7fabb79cfa4dcd84fa38625c0d3d21da474a00f08db0f559940cf35"
ENC_DIM = 384
ENC_PASSAGE_TOKENS = 256
ENC_QUERY_TOKENS = 512
ENC_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "
ENC_THREADS = 1              # amendment 4: 8 threads cost 2.5 times the CPU of 1 for identical vectors
H_WORKERS = 2               # single-thread encoder processes run side by side for the build
H_CHUNK = 4096              # passages tokenized and length-sorted together
ENC_BATCH = 64
ORT_VERSION = "1.22.0"
FEAS_SEED = [20261104, 25, 8]
FEAS_N = 1000
N_QUESTIONS = 1000
CEILING_CPU_S = 4 * 3600
PRIOR_CPU_S = 15 * 60        # Upper bound on CPU time for parts A to D
RESERVE_CPU_S = 30 * 60      # used by the first (8-thread) projection only: P build, runs, probe, summary
SUMMARY_RESERVE_S = 300      # probe and summary, added to the measured P run as the H run's own reserve
MARGIN = 1.25                # safety factor on the projected encoder cost

DOTTED = re.compile(r"(?<![\w.])[A-Za-z_][A-Za-z0-9_]*(?:\.[A-Za-z_][A-Za-z0-9_]*)+")


# helpers
def cpu_s() -> float:
    r = resource.getrusage(resource.RUSAGE_SELF)
    return r.ru_utime + r.ru_stime


def rss_mb() -> float:
    for line in open("/proc/self/status"):
        if line.startswith("VmRSS:"):
            return int(line.split()[1]) / 1024
    return float("nan")


def peak_rss_mb() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024


def dir_bytes(d: Path) -> int:
    return sum(p.stat().st_size for p in d.rglob("*") if p.is_file())


def norm(text: str) -> str:
    return " ".join((text or "").split())


def call_key(name: str, keywords) -> str:
    """Same key as compat_probe_calls.call_key."""
    return name + "|" + ",".join(sorted(keywords))


def ledger(step: str, cpu: float, wall: float, extra: dict | None = None) -> None:
    """Append one step's measured CPU seconds to the run ledger (the ceiling is checked against it)."""
    WORK.mkdir(parents=True, exist_ok=True)
    path = WORK / "cpu_ledger.json"
    rows = json.loads(path.read_text()) if path.exists() else []
    rows.append({"step": step, "cpu_s": round(cpu, 2), "wall_s": round(wall, 2), **(extra or {}),
                 "at": time.strftime("%Y-%m-%dT%H:%M:%S%z")})
    path.write_text(json.dumps(rows, indent=1) + "\n")


def ledger_total() -> float:
    path = WORK / "cpu_ledger.json"
    return sum(r["cpu_s"] for r in json.loads(path.read_text())) if path.exists() else 0.0


# passages
def _line_spans(text: str) -> list[tuple[int, int]]:
    """(start, end) of every line, newline included; lines are split at '\\n' only."""
    return [(m.start(), m.end()) for m in re.finditer(r"[^\n]*\n|[^\n]+$", text)]


def _ast_cuts(block: str) -> list[int]:
    """0-based line numbers (> 0) where a top-level def or class (with its decorators) starts, when the
    block parses as Python after removing its common indentation; [] when it does not parse."""
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            tree = ast.parse(textwrap.dedent(block))
    except (SyntaxError, ValueError, RecursionError, MemoryError):
        return []
    cuts = set()
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            first = min([node.lineno] + [d.lineno for d in node.decorator_list])
            if first > 1:
                cuts.add(first - 1)
    return sorted(cuts)


def _pieces(text: str, max_chars: int, stats: Counter | None = None):
    """Atomic pieces in page order: a blank-line block when it fits; otherwise its top-level def/class
    units (if it parses), then its lines, then fixed cuts of a single over-long line."""
    stats = stats if stats is not None else Counter()
    blocks, cur = [], []
    for s, e in _line_spans(text):
        if text[s:e].strip():
            cur.append((s, e))
        elif cur:
            blocks.append(cur)
            cur = []
    if cur:
        blocks.append(cur)
    for blk in blocks:
        s, e = blk[0][0], blk[-1][1]
        if e - s <= max_chars:
            yield s, e
            continue
        stats["oversized_blocks"] += 1
        cuts = _ast_cuts(text[s:e])
        stats["oversized_blocks_cut_by_ast"] += bool(cuts)
        units, prev = [], 0
        for c in cuts + [len(blk)]:
            if c > prev:
                units.append(blk[prev:c])
            prev = c
        for unit in units:
            us, ue = unit[0][0], unit[-1][1]
            if ue - us <= max_chars:
                yield us, ue
                continue
            stats["units_split_at_lines"] += 1
            for ls, le in unit:
                if le - ls <= max_chars:
                    yield ls, le
                else:
                    stats["single_lines_cut"] += 1
                    yield from _cut_line(text, ls, le, max_chars)


def _cut_line(text: str, ls: int, le: int, max_chars: int):
    """Cut one over-long line after its last whitespace that keeps a piece within max_chars (a hard cut
    at max_chars only when the window has no whitespace), so words stay whole."""
    pos = ls
    while le - pos > max_chars:
        window = text[pos:pos + max_chars]
        ws = max((window.rfind(c) for c in (" ", "\t", "\r", "\f", "\v")), default=-1)
        end = pos + ws + 1 if ws > 0 else pos + max_chars
        yield pos, end
        pos = end
    if le > pos:
        yield pos, le


def segment(text: str, max_chars: int = MAX_CHARS, stats: Counter | None = None) -> list[tuple[int, int]]:
    """Passages of one page as exact (start, end) character slices of at most max_chars: consecutive
    pieces are packed greedily while the slice still fits. Whitespace-only slices are dropped."""
    out, cur = [], None
    for s, e in _pieces(text, max_chars, stats):
        if cur is not None and e - cur[0] <= max_chars:
            cur = (cur[0], e)
        else:
            if cur is not None:
                out.append(cur)
            cur = (s, e)
    if cur is not None:
        out.append(cur)
    return [(s, e) for s, e in out if text[s:e].strip()]


def identifier_tokens(text: str) -> list[str]:
    """Unstemmed identifier tokens: every dotted name whole and each part of two or more characters,
    lower case, in an 'id:' namespace kept apart from the stemmed word tokens."""
    out = []
    for m in DOTTED.finditer(text or ""):
        name = m.group(0).lower()
        out.append("id:" + name)
        out.extend("id:" + p for p in name.split(".") if len(p) >= 2)
    return out


def load_pages(cfg) -> tuple[list[str], list[str], list[str]]:
    from adaptcode.config import resolve
    con = sqlite3.connect(f"file:{resolve(cfg, 'data_dir') / 'docstore_docs.db'}?mode=ro", uri=True)
    rows = con.execute("SELECT idx, doc_id, text, source_url FROM docs ORDER BY idx").fetchall()
    con.close()
    assert [r[0] for r in rows] == list(range(len(rows))), "docstore idx is not 0..n-1"
    return [r[1] for r in rows], [r[2] for r in rows], [r[3] for r in rows]


def all_passages(texts: list[str], stats: Counter | None = None) -> np.ndarray:
    """(n, 3) int64 array of (page idx, start, end) in page order."""
    rows = [(i, s, e) for i, t in enumerate(texts) for s, e in segment(t, MAX_CHARS, stats)]
    return np.asarray(rows, dtype=np.int64).reshape(-1, 3)


def passages_sha(arr: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(arr, dtype="<i8").tobytes()).hexdigest()


def build_passages(cfg) -> dict:
    """Rebuild the passage table from the authorized local docstore."""
    RES.mkdir(parents=True, exist_ok=True)
    _, texts, _ = load_pages(cfg)
    stats: Counter = Counter()
    arr = all_passages(texts, stats)
    if not len(arr):
        raise ValueError("no nonempty passages in the documentation store")
    record = RES / "part_e_passages.json"
    digest = passages_sha(arr)
    if record.exists() and json.loads(record.read_text())["passages_sha256"] != digest:
        raise ValueError("rebuilt passages differ from the frozen checksum")
    WORK.mkdir(parents=True, exist_ok=True)
    np.save(WORK / "passages.npy", arr)
    lens = arr[:, 2] - arr[:, 1]
    per_page = np.bincount(arr[:, 0], minlength=len(texts))
    covered = sum(len("".join(texts[i][s:e].split())) for i, s, e in arr)
    total = sum(len("".join(t.split())) for t in texts)
    out = {"passages": int(len(arr)), "pages": len(texts), "pages_without_passage": int((per_page == 0).sum()),
           "pages_with_one_passage": int((per_page == 1).sum()),
           "passages_per_page": {"median": float(np.median(per_page)), "p90": float(np.percentile(per_page, 90)),
                                 "max": int(per_page.max())},
           "passage_chars": {"mean": round(float(lens.mean()), 1), "median": float(np.median(lens)),
                             "p90": float(np.percentile(lens, 90)), "max": int(lens.max())},
           "non_space_characters_covered_share": round(covered / max(total, 1), 6),
           "segmentation_events": dict(stats), "max_chars": MAX_CHARS, "passages_sha256": digest}
    if not record.exists():
        record.write_text(json.dumps(out, indent=1) + "\n")
    return out


def cmd_passages(args, cfg) -> None:
    c0, w0 = cpu_s(), time.perf_counter()
    out = build_passages(cfg)
    ledger("passages", cpu_s() - c0, time.perf_counter() - w0)
    print(json.dumps(out, indent=1))


def load_passages() -> np.ndarray:
    arr = np.load(WORK / "passages.npy")
    pinned = json.loads((RES / "part_e_passages.json").read_text())["passages_sha256"]
    if passages_sha(arr) != pinned:
        raise ValueError("passages.npy differs from the committed passage checksum")
    return arr


# P index
def build_p_index(texts: list[str], arr: np.ndarray, k1: float, b: float, out: Path) -> dict:
    """Lucene BM25 (adaptcode.index.lucene_weights) over word tokens plus identifier tokens. A passage's
    length is its word tokens plus its identifier tokens."""
    import bm25s
    from adaptcode.index import lucene_weights, make_tokenizer
    tok = make_tokenizer()
    ident: dict[str, int] = {}
    wv, wc, iv, ic, lens = [], [], [], [], np.zeros(len(arr), dtype=np.int32)
    gen = tok.streaming_tokenize(texts[i][s:e] for i, s, e in arr)
    for j, ((i, s, e), ids) in enumerate(zip(arr, gen)):
        u, c = np.unique(np.asarray(ids, dtype=np.int32), return_counts=True)
        wv.append(u)
        wc.append(c.astype(np.float32))
        itoks = identifier_tokens(texts[i][s:e])
        cnt = Counter(ident.setdefault(t, len(ident)) for t in itoks)
        keys = sorted(cnt)
        iv.append(np.asarray(keys, dtype=np.int32))
        ic.append(np.asarray([cnt[x] for x in keys], dtype=np.float32))
        lens[j] = len(ids) + len(itoks)
    n_word = max(tok.get_vocab_dict().values()) + 1
    voc = np.concatenate([np.concatenate([w, x + n_word]) for w, x in zip(wv, iv)]).astype(np.int32)
    tf = np.concatenate([np.concatenate([w, x]) for w, x in zip(wc, ic)]).astype(np.float32)
    doc_ptr = np.zeros(len(arr) + 1, dtype=np.int64)
    np.cumsum([len(w) + len(x) for w, x in zip(wv, iv)], out=doc_ptr[1:])
    n_vocab = n_word + len(ident)
    csc = lucene_weights(voc, tf, doc_ptr, lens, n_vocab, k1, b)
    retriever = bm25s.BM25(k1=k1, b=b, method="lucene")
    retriever.scores = {"data": csc.data, "indices": csc.indices.astype(np.int32), "indptr": csc.indptr,
                        "num_docs": len(arr)}
    id_vocab = {t: n_word + j for t, j in ident.items()}
    retriever.vocab_dict = {**tok.get_vocab_dict(), **id_vocab}
    retriever.unique_token_ids_set = set(range(n_vocab))
    retriever.nonoccurrence_array = None
    out.mkdir(parents=True, exist_ok=True)
    retriever.save(str(out), show_progress=False)
    tok.save_vocab(str(out))
    tok.save_stopwords(str(out))
    (out / "identifier_vocab.json").write_text(json.dumps(id_vocab, sort_keys=True))
    return {"passages": int(len(arr)), "word_vocab": int(n_word), "identifier_vocab": len(ident),
            "nnz": int(csc.nnz), "mean_length_tokens": round(float(lens.mean()), 2)}


class PIndex:
    """Passage BM25 with identifier tokens (built by `build-p`)."""

    def __init__(self, cfg, path: Path | None = None, passages: np.ndarray | None = None):
        import bm25s
        from adaptcode.config import resolve
        from adaptcode.index import make_tokenizer
        path = path or WORK / "p_index"
        self.bm25 = bm25s.BM25.load(str(path), mmap=True)
        self.tok = make_tokenizer()
        self.tok.load_vocab(str(path))
        self.tok.load_stopwords(str(path))
        self.ident = json.loads((path / "identifier_vocab.json").read_text())
        self.passages = load_passages() if passages is None else passages
        self.con = sqlite3.connect(f"file:{resolve(cfg, 'data_dir') / 'docstore_docs.db'}?mode=ro", uri=True)

    def query_ids(self, query: str) -> list[int]:
        ids = list(self.tok.streaming_tokenize([query], update_vocab=False, allow_empty=False))
        words = [i for i in ids[0] if i in self.bm25.unique_token_ids_set] if ids else []
        return words + [self.ident[t] for t in identifier_tokens(query) if t in self.ident]

    def ranked(self, query: str, k: int) -> list[tuple[int, float]]:
        q = self.query_ids(query)
        if not q:
            return []
        docs, scores = self.bm25.retrieve([q], k=min(k, len(self.passages)), show_progress=False, n_threads=1)
        return [(int(d), float(s)) for d, s in zip(docs[0], scores[0])]

    def units(self, ranked: list[tuple[int, float]]) -> list[dict]:
        from adaptcode.corpora import get_docs
        if not ranked:
            return []
        pages = get_docs(self.con, sorted({int(self.passages[p, 0]) for p, _ in ranked}))
        out = []
        for p, score in ranked:
            page, s, e = (int(x) for x in self.passages[p])
            doc_id, text, url, lic = pages[page]
            out.append({"unit": f"{doc_id}@{s}-{e}", "pidx": p, "doc_id": doc_id, "page": page, "start": s,
                        "end": e, "text": text[s:e], "source_url": url, "licence": lic, "score": score})
        return out

    def search(self, query: str, k: int = TOP_K) -> list[dict]:
        return self.units(self.ranked(query, k))


def cmd_build_p(args, cfg) -> None:
    c0, w0 = cpu_s(), time.perf_counter()
    _, texts, _ = load_pages(cfg)
    arr = load_passages()
    rc = cfg["retrieval"]["bm25"]
    out = WORK / "p_index"
    stats = build_p_index(texts, arr, rc["k1"], rc["b"], out)
    stats.update({"k1": rc["k1"], "b": rc["b"], "storage_bytes": dir_bytes(out), "peak_rss_mb": round(peak_rss_mb()),
                  "files": {p.name: file_sha(p) for p in sorted(out.iterdir())}})
    (WORK / "p_build.json").write_text(json.dumps(stats, indent=1) + "\n")
    ledger("build-p", cpu_s() - c0, time.perf_counter() - w0, {"peak_rss_mb": stats["peak_rss_mb"]})
    print(json.dumps(stats, indent=1))


# dense encoder
def encoder_dir() -> Path:
    from huggingface_hub import snapshot_download
    return Path(snapshot_download(ENC_REPO, revision=ENC_REV, local_files_only=True,
                                  allow_patterns=["onnx/model.onnx", "tokenizer.json", "config.json",
                                                  "1_Pooling/config.json"]))


class Encoder:
    """bge-small-en-v1.5 through ONNX Runtime on CPU: CLS vector, L2-normalised."""

    def __init__(self, threads: int = ENC_THREADS, spinning: str | None = None):
        import onnxruntime as ort
        from tokenizers import Tokenizer
        assert ort.__version__ == ORT_VERSION, f"onnxruntime {ort.__version__}, pinned {ORT_VERSION}"
        d = encoder_dir()
        model_path = d / "onnx" / "model.onnx"
        assert file_sha(model_path) == ENC_ONNX_SHA, "encoder ONNX file differs from the pinned checksum"
        assert json.loads((d / "1_Pooling" / "config.json").read_text()).get("pooling_mode_cls_token") is True
        so = ort.SessionOptions()
        so.intra_op_num_threads = threads
        so.inter_op_num_threads = 1
        if spinning is not None:
            so.add_session_config_entry("session.intra_op.allow_spinning", spinning)
        self.sess = ort.InferenceSession(str(model_path), so, providers=["CPUExecutionProvider"])
        self.inputs = {i.name for i in self.sess.get_inputs()}
        self.tok = Tokenizer.from_file(str(d / "tokenizer.json"))
        self.tok.no_padding()
        self.identity = {"repo": ENC_REPO, "revision": ENC_REV, "onnx_sha256": ENC_ONNX_SHA,
                         "tokenizer_sha256": file_sha(d / "tokenizer.json"), "onnxruntime": ort.__version__,
                         "threads": threads, "batch": ENC_BATCH, "pooling": "cls", "normalise": "l2",
                         "passage_max_tokens": ENC_PASSAGE_TOKENS, "query_max_tokens": ENC_QUERY_TOKENS,
                         "query_prefix": ENC_QUERY_PREFIX}

    def tokenize(self, texts: list[str], max_len: int):
        self.tok.enable_truncation(max_length=max_len)
        return self.tok.encode_batch(texts)

    def encode_tokenized(self, encs, batch: int = ENC_BATCH) -> np.ndarray:
        out = np.zeros((len(encs), ENC_DIM), dtype=np.float32)
        order = np.argsort([len(e.ids) for e in encs], kind="stable")
        for b0 in range(0, len(order), batch):
            idx = order[b0:b0 + batch]
            width = max(len(encs[i].ids) for i in idx)
            ids = np.zeros((len(idx), width), dtype=np.int64)
            mask = np.zeros_like(ids)
            tt = np.zeros_like(ids)
            for r, i in enumerate(idx):
                n = len(encs[i].ids)
                ids[r, :n] = encs[i].ids
                mask[r, :n] = 1
                tt[r, :n] = encs[i].type_ids
            feeds = {"input_ids": ids, "attention_mask": mask, "token_type_ids": tt}
            h = self.sess.run(None, {k: v for k, v in feeds.items() if k in self.inputs})[0][:, 0, :]
            out[idx] = h / np.linalg.norm(h, axis=1, keepdims=True)
        return out

    def encode_query(self, query: str) -> np.ndarray:
        return self.encode_tokenized(self.tokenize([ENC_QUERY_PREFIX + query], ENC_QUERY_TOKENS))[0]


def cmd_feasibility_h(args, cfg) -> None:
    """Measure the encoder's CPU cost on a seeded sample of passages and project the full build and the
    1,000 query encodings. No question, query or span is read."""
    c0, w0 = cpu_s(), time.perf_counter()
    _, texts, _ = load_pages(cfg)
    arr = load_passages()
    enc = Encoder(args.threads)
    t0 = cpu_s()
    encs = enc.tokenize([texts[i][s:e] for i, s, e in arr], ENC_PASSAGE_TOKENS)
    tok_cpu = cpu_s() - t0
    ntok = np.asarray([len(e.ids) for e in encs])
    rng = np.random.default_rng(FEAS_SEED)
    pick = np.sort(rng.choice(len(arr), size=min(FEAS_N, len(arr)), replace=False))
    e0, ew = cpu_s(), time.perf_counter()
    enc.encode_tokenized([encs[i] for i in pick])
    enc_cpu, enc_wall = cpu_s() - e0, time.perf_counter() - ew
    per_tok = enc_cpu / float(ntok[pick].sum())
    proj_passages = per_tok * float(ntok.sum())
    proj_queries = 2 * per_tok * N_QUESTIONS * ENC_QUERY_TOKENS      # upper bound, doubled for longer inputs
    spent = ledger_total() + (cpu_s() - c0)
    proj_total = PRIOR_CPU_S + spent + RESERVE_CPU_S + MARGIN * (proj_passages + tok_cpu + proj_queries)
    out = {"encoder": enc.identity, "passages": int(len(arr)), "passage_tokens_total": int(ntok.sum()),
           "passage_tokens_mean": round(float(ntok.mean()), 1),
           "passages_reaching_256_tokens": int((ntok >= ENC_PASSAGE_TOKENS).sum()),
           "sample": {"seed": FEAS_SEED, "n": int(len(pick)), "tokens": int(ntok[pick].sum()),
                      "cpu_s": round(enc_cpu, 2), "wall_s": round(enc_wall, 2),
                      "cpu_ms_per_token": round(1000 * per_tok, 4)},
           "tokenize_all_passages_cpu_s": round(tok_cpu, 2),
           "projected_passage_encode_cpu_s": round(proj_passages, 1),
           "projected_passage_encode_wall_s": round(enc_wall / enc_cpu * proj_passages, 1) if enc_cpu else None,
           "projected_query_encode_cpu_s_upper": round(proj_queries, 1),
           "ceiling_cpu_s": CEILING_CPU_S, "prior_parts_a_to_d_cpu_s": PRIOR_CPU_S,
           "part_e_spent_cpu_s": round(spent, 1), "reserve_cpu_s": RESERVE_CPU_S, "margin": MARGIN,
           "projected_r_total_cpu_s": round(proj_total, 1), "feasible": bool(proj_total <= CEILING_CPU_S),
           "peak_rss_mb": round(peak_rss_mb())}
    (RES / "part_e_feasibility_h.json").write_text(json.dumps(out, indent=1) + "\n")
    ledger("feasibility-h", cpu_s() - c0, time.perf_counter() - w0)
    print(json.dumps(out, indent=1))


def cmd_threads_h(args, cfg) -> None:
    """Compare encoder thread settings on the fixed passage sample."""
    c0, w0 = cpu_s(), time.perf_counter()
    _, texts, _ = load_pages(cfg)
    arr = load_passages()
    rng = np.random.default_rng(FEAS_SEED)
    pick = np.sort(rng.choice(len(arr), size=FEAS_N, replace=False))
    res, ref = [], None
    for threads, spin in ((1, "1"), (2, "0"), (4, "0"), (8, "0")):
        enc = Encoder(threads, spinning=spin)
        encs = enc.tokenize([texts[i][s:e] for i, s, e in arr[pick]], ENC_PASSAGE_TOKENS)
        t0, tw = cpu_s(), time.perf_counter()
        emb = enc.encode_tokenized(encs)
        cpu, wall = cpu_s() - t0, time.perf_counter() - tw
        ref = emb if ref is None else ref
        res.append({"threads": threads, "spinning": spin, "cpu_s": round(cpu, 2), "wall_s": round(wall, 2),
                    "max_abs_diff_vs_first": float(np.abs(emb - ref).max())})
        print(res[-1], flush=True)
    ledger("feasibility-h-thread-settings", cpu_s() - c0, time.perf_counter() - w0)
    out = {"sample": {"seed": FEAS_SEED, "n": FEAS_N}, "settings": res}
    (RES / "part_e_h_threads.json").write_text(json.dumps(out, indent=1) + "\n")


def cmd_project_h(args, cfg) -> None:
    """Amendment 4's CPU rule, applied after the P build and the C and P runs: H is built only if the R
    total stays within the ceiling with the encoder projection (1 thread) multiplied by the margin."""
    m8 = json.loads((RES / "part_e_feasibility_h.json").read_text())
    th = json.loads((RES / "part_e_h_threads.json").read_text())
    one = next(r for r in th["settings"] if r["threads"] == 1)
    per_tok = one["cpu_s"] / m8["sample"]["tokens"]
    proj_passages = per_tok * m8["passage_tokens_total"]
    proj_tok = m8["tokenize_all_passages_cpu_s"]
    proj_queries = 2 * per_tok * N_QUESTIONS * ENC_QUERY_TOKENS
    led = json.loads((WORK / "cpu_ledger.json").read_text())
    run_p = sum(r["cpu_s"] for r in led if r["step"] == "run-P")
    assert run_p > 0 and any(r["step"] == "run-C" for r in led), "run C and P before applying the rule"
    spent = sum(r["cpu_s"] for r in led)
    reserve = run_p + SUMMARY_RESERVE_S
    total = PRIOR_CPU_S + spent + reserve + MARGIN * (proj_passages + proj_tok + proj_queries)
    out = {"rule": "prior + spent + (measured P run + 300 s) + 1.25 x (passage encode + tokenization + query upper "
                   "bound) <= 14,400 CPU s", "threads": ENC_THREADS, "cpu_ms_per_token_1_thread": round(1000 * per_tok, 4),
           "projected_passage_encode_cpu_s": round(proj_passages, 1), "tokenize_all_passages_cpu_s": proj_tok,
           "projected_query_encode_cpu_s_upper": round(proj_queries, 1), "prior_parts_a_to_d_cpu_s": PRIOR_CPU_S,
           "part_e_spent_cpu_s": round(spent, 1), "reserve_cpu_s": round(reserve, 1), "margin": MARGIN,
           "projected_r_total_cpu_s": round(total, 1), "ceiling_cpu_s": CEILING_CPU_S,
           "build_h": bool(total <= CEILING_CPU_S)}
    (RES / "part_e_h_decision.json").write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out, indent=1))


def cmd_encode_shard(args, cfg) -> None:
    """One single-thread encoder process over passages [lo, hi) (called by build-h)."""
    _, texts, _ = load_pages(cfg)
    arr = load_passages()
    enc = Encoder()
    parts = []
    for c in range(args.lo, args.hi, H_CHUNK):
        sl = arr[c:min(c + H_CHUNK, args.hi)]
        parts.append(enc.encode_tokenized(enc.tokenize([texts[i][s:e] for i, s, e in sl], ENC_PASSAGE_TOKENS)))
    np.save(WORK / f"h_shard_{args.lo}_{args.hi}.npy", np.concatenate(parts) if parts else
            np.zeros((0, ENC_DIM), dtype=np.float32))


def cmd_build_h(args, cfg) -> None:
    dec = json.loads((RES / "part_e_h_decision.json").read_text())
    if not dec["build_h"]:
        raise SystemExit("H does not fit the ceiling (part_e_h_decision.json); not built (amendment 4)")
    c0, w0 = cpu_s(), time.perf_counter()
    arr = load_passages()
    enc = Encoder()                                   # identity and checksum checks only
    bounds = np.linspace(0, len(arr), H_WORKERS + 1).astype(int)
    shards = list(zip(bounds[:-1].tolist(), bounds[1:].tolist()))
    procs = [subprocess.Popen([sys.executable, "-m", "analysis.whole_document.part_e", "encode-shard", "--lo", str(lo),
                               "--hi", str(hi)], cwd=paths.ROOT) for lo, hi in shards]
    codes = [p.wait() for p in procs]
    if any(codes):
        raise SystemExit(f"an encoder shard failed: {codes}")
    ch = resource.getrusage(resource.RUSAGE_CHILDREN)
    emb = np.concatenate([np.load(WORK / f"h_shard_{lo}_{hi}.npy") for lo, hi in shards])
    assert emb.shape == (len(arr), ENC_DIM)
    np.save(WORK / "h_embeddings.npy", emb)
    for lo, hi in shards:
        (WORK / f"h_shard_{lo}_{hi}.npy").unlink()
    cpu = cpu_s() - c0 + ch.ru_utime + ch.ru_stime
    stats = {"encoder": enc.identity, "passages": int(len(arr)), "workers": H_WORKERS, "chunk": H_CHUNK,
             "embedding_bytes": int(emb.nbytes), "embeddings_sha256": file_sha(WORK / "h_embeddings.npy"),
             "cpu_s": round(cpu, 1), "wall_s": round(time.perf_counter() - w0, 1),
             "peak_rss_mb_parent": round(peak_rss_mb()), "peak_rss_mb_largest_worker": round(ch.ru_maxrss / 1024)}
    (WORK / "h_build.json").write_text(json.dumps(stats, indent=1) + "\n")
    ledger("build-h", cpu, time.perf_counter() - w0, {"peak_rss_mb": stats["peak_rss_mb_largest_worker"]})
    print(json.dumps(stats, indent=1))


def rrf(lists: list[list[int]], k: int = RRF_K) -> list[int]:
    """Reciprocal rank fusion of ranked id lists (rank 1 first). Ties: better rank in the first list
    (absent counts as its length + 1), then in the second, then the smaller id."""
    pos = [{x: r for r, x in enumerate(lst, 1)} for lst in lists]
    score: dict[int, float] = {}
    for p in pos:
        for x, r in p.items():
            score[x] = score.get(x, 0.0) + 1.0 / (k + r)
    return sorted(score, key=lambda x: (-score[x],) + tuple(p.get(x, len(lst) + 1) for p, lst in zip(pos, lists))
                  + (x,))


class HIndex:
    def __init__(self, cfg):
        self.p = PIndex(cfg)
        self.enc = Encoder()
        self.emb = np.load(WORK / "h_embeddings.npy")

    def dense_ranked(self, query: str, k: int) -> list[int]:
        """Exact inner-product search (vectors are L2-normalised); ties by passage number."""
        sims = self.emb @ self.enc.encode_query(query)
        top = np.argpartition(-sims, min(k, len(sims) - 1))[:k]
        return [int(x) for x in sorted(top, key=lambda i: (-sims[i], i))]

    def fused(self, query: str) -> list[int]:
        return rrf([[x for x, _ in self.p.ranked(query, CAND)], self.dense_ranked(query, CAND)])

    def search(self, query: str, k: int = TOP_K) -> list[dict]:
        return self.p.units([(x, float("nan")) for x in self.fused(query)[:k]])


# scoring runs
def questions() -> tuple[dict[str, dict], dict[str, str]]:
    assert file_sha(DB) == DB_SHA, "database checksum differs from the frozen one"
    con = sqlite3.connect(f"file:{Path(DB).resolve()}?mode=ro", uri=True)
    qs = {p: {"library": lib, "prompt": q} for p, lib, q in
          con.execute("SELECT problem_id, library, prompt FROM problems ORDER BY problem_id")}
    mcfg = dict(con.execute("SELECT key, value FROM config"))
    stored = dict(con.execute(
        "SELECT c.problem_id, p.messages_json FROM conditions c JOIN prompts p ON p.prompt_hash = c.prompt_hash "
        "WHERE c.model_id = ? AND c.decode_hash = ? AND c.sample_idx = 0 AND c.arm_id = 2",
        (mcfg["frozen_model_id"], mcfg["frozen_decode_hash"])))
    con.close()
    assert len(qs) == N_QUESTIONS
    return qs, stored


def span_rows() -> list[dict]:
    rows = {int(r["review_order"]): r for r in csv.DictReader(open(WORK / "labels.csv", encoding="utf-8"))}
    out = []
    for o in SPAN_PACKETS:
        r = rows[o]
        assert r["useful_fact"] == "yes" and r["action"] in ("1", "2"), f"packet {o} is not a docs useful span"
        out.append({"packet": o, "problem_id": r["problem_id"], "doc_id": r["useful_doc_id"], "span": r["useful_span"]})
    return out


def first_hit(units: list[dict], span: str, doc_id: str | None) -> int | None:
    """1-based position of the first unit whose text contains the span (whitespace-normalised), from the
    annotated page only when doc_id is given."""
    sp = norm(span)
    for r, u in enumerate(units, 1):
        if (doc_id is None or u["doc_id"] == doc_id) and sp in norm(u["text"]):
            return r
    return None


def cmd_run(args, cfg) -> None:
    from adaptcode.evaluation.docs_compat import snippet_library
    from adaptcode.l1.features import detect_library
    from adaptcode.prompt import build_messages, get_tokenizer, truncate_snippets
    name = args.retriever
    c0, w0 = cpu_s(), time.perf_counter()
    qs, stored = questions()
    tok = get_tokenizer(cfg["model"]["tokenizer"], QWEN_REV)
    tr = cfg["pipeline"]["truncation"]
    page_ids, texts, _ = load_pages(cfg)
    rss0, l0 = rss_mb(), cpu_s()
    if name == "C":
        from adaptcode.index import SourceRetriever
        rt = SourceRetriever(cfg, "docs", read_only=True)

        def search(q):
            return [{**u, "unit": u["doc_id"], "page": u["idx"], "start": 0, "end": len(u["text"])}
                    for u in rt.search(q, TOP_K)]

        def deep(q):
            ids = list(rt.tok.streaming_tokenize([q], update_vocab=False, allow_empty=False))
            ids = [[i for i in ids[0] if i in rt.bm25.unique_token_ids_set]] if ids else [[]]
            if not ids[0]:
                return []
            d, _ = rt.bm25.retrieve(ids, k=DEEP, show_progress=False, n_threads=1)
            return [(int(x), 0, len(texts[int(x)])) for x in d[0]]
    elif name == "P":
        rt = PIndex(cfg)
        search = lambda q: rt.search(q, TOP_K)                                  # noqa: E731
        deep = lambda q: [tuple(int(v) for v in rt.passages[p]) for p, _ in rt.ranked(q, DEEP)]  # noqa: E731
    elif name == "H":
        rt = HIndex(cfg)
        search = lambda q: rt.search(q, TOP_K)                                  # noqa: E731
        deep = lambda q: [tuple(int(v) for v in rt.p.passages[p]) for p in rt.fused(q)]  # noqa: E731
    else:
        raise SystemExit("--retriever must be C, P or H")
    load_cpu, rss1 = cpu_s() - l0, rss_mb()
    search("How do I sort a pandas DataFrame by one column?")          # warm-up, made-up query, not timed
    rows, lat = [], []
    for p, q in qs.items():
        t1 = time.perf_counter()
        units = search(q["prompt"])
        lat.append((time.perf_counter() - t1) * 1000)
        kept, ctx = truncate_snippets(units, tok, tr["snippet"], tr["context"]) if units else ([], 0)
        msgs = build_messages(q["prompt"], kept)
        rows.append({
            "problem_id": p, "library": q["library"], "detected_library": detect_library(q["prompt"]).library,
            "units": [{"unit": u["unit"], "doc_id": u["doc_id"], "page": int(u["page"]), "start": int(u["start"]),
                       "end": int(u["end"]), "library": snippet_library("docs", {"doc_id": u["doc_id"]}),
                       "text_sha": hashlib.sha256(u["text"].encode()).hexdigest()[:16],
                       "kept_tokens": k["n_tokens"], "cut": int(k["text"] != u["text"]), "kept_text": k["text"]}
                      for u, k in zip(units, kept)],
            "context_tokens": ctx,
            "prompt_tokens": len(tok.apply_chat_template(msgs, tokenize=True, add_generation_prompt=True)),
            "latency_ms": lat[-1], "q_api": sorted(api_tokens(q["prompt"])),
            "stored_prompt_equal": int(json.loads(stored[p]) == msgs) if name == "C" and p in stored else None,
        })
    rss2 = rss_mb()
    arr = None if name == "C" else load_passages()
    by_q = {r["problem_id"]: r for r in rows}
    spans = []
    for sp in span_rows():
        lst = [{"doc_id": page_ids[pg], "text": texts[pg][s:e]} for pg, s, e in deep(qs[sp["problem_id"]]["prompt"])]
        row = by_q[sp["problem_id"]]
        top_full = [{"doc_id": u["doc_id"], "text": texts[u["page"]][u["start"]:u["end"]]} for u in row["units"]]
        top_kept = [{"doc_id": u["doc_id"], "text": u["kept_text"]} for u in row["units"]]
        rec = {"packet": sp["packet"], "problem_id": sp["problem_id"], "retriever": name, "deep_list_length": len(lst)}
        for mode, did in (("strict", sp["doc_id"]), ("loose", None)):
            rec[f"{mode}_rank"] = first_hit(lst, sp["span"], did)
            rec[f"{mode}_in_top5"] = int(first_hit(top_full, sp["span"], did) is not None)
            rec[f"{mode}_kept_in_prompt"] = int(first_hit(top_kept, sp["span"], did) is not None)
        if name == "H":
            dl = [{"doc_id": page_ids[int(rt.p.passages[x, 0])],
                   "text": texts[int(rt.p.passages[x, 0])][int(rt.p.passages[x, 1]):int(rt.p.passages[x, 2])]}
                  for x in rt.dense_ranked(qs[sp["problem_id"]]["prompt"], DEEP)]
            rec["dense_only_strict_rank"] = first_hit(dl, sp["span"], sp["doc_id"])
            rec["dense_only_loose_rank"] = first_hit(dl, sp["span"], None)
        if arr is not None:
            page = page_ids.index(sp["doc_id"])
            rec["span_inside_one_passage"] = int(any(norm(sp["span"]) in norm(texts[page][s:e])
                                                     for pg, s, e in arr[arr[:, 0] == page]))
        rec["context_tokens"] = row["context_tokens"]
        rec["prompt_tokens"] = row["prompt_tokens"]
        spans.append(rec)
    out = {"retriever": name, "rows": rows, "spans": spans, "load_cpu_s": round(load_cpu, 2),
           "rss_before_load_mb": round(rss0), "rss_after_load_mb": round(rss1), "rss_after_run_mb": round(rss2),
           "peak_rss_mb": round(peak_rss_mb()),
           "latency_ms": {"median": round(float(np.median(lat)), 3), "p95": round(float(np.percentile(lat, 95)), 3),
                          "mean": round(float(np.mean(lat)), 3)},
           "run_cpu_s": round(cpu_s() - c0, 2)}
    WORK.mkdir(parents=True, exist_ok=True)
    with gzip.open(WORK / f"run_{name}.json.gz", "wt") as fh:
        json.dump(out, fh)
    ledger(f"run-{name}", cpu_s() - c0, time.perf_counter() - w0, {"peak_rss_mb": out["peak_rss_mb"]})
    print(json.dumps({k: v for k, v in out.items() if k != "rows"}, indent=1))


# summary
def calls_in(text: str) -> list[tuple[str, tuple[str, ...]]]:
    out = []
    for m in CALL_KW.finditer(text or ""):
        kws = tuple(sorted(set(KW.findall(m.group(2)))))
        if kws:
            out.append((m.group(1), kws))
    return out


def keyword_conflict(per_unit_states: list[list[tuple[str, str]]]) -> bool:
    """True when one function is called with keywords the installed version rejects in one returned unit
    and with keywords it accepts in another unit."""
    by_name: dict[str, set[tuple[int, str]]] = {}
    for i, calls in enumerate(per_unit_states):
        for n, s in calls:
            by_name.setdefault(n, set()).add((i, s))
    for v in by_name.values():
        rej = {i for i, s in v if s == "rejected"}
        acc = {i for i, s in v if s == "accepted"}
        if rej and acc and len(rej | acc) > 1:
            return True
    return False


def probe(names: set[str], calls: set[tuple[str, tuple[str, ...]]]) -> dict:
    d = (WORK / "probe").resolve()
    d.mkdir(parents=True, exist_ok=True)
    (d / "names.json").write_text(json.dumps({"names": sorted(names), "calls": [[n, list(k)] for n, k in sorted(calls)]}))
    pr = subprocess.run(["docker", "run", "--rm", "--network", "none", "--memory", "3g", "-v", f"{d}:/w:ro",
                         "-v", f"{HERE}:/a:ro", "-e", "HOME=/tmp", "--entrypoint", "python", IMAGE,
                         "/a/compat_probe.py", "/w/names.json"], capture_output=True, text=True, timeout=1800)
    if pr.returncode != 0:
        raise SystemExit(f"compatibility probe failed: {pr.stderr[-2000:]}")
    return json.loads(pr.stdout)


def query_metrics(row: dict, pr: dict) -> dict:
    units = row["units"]
    libs = [u["library"] for u in units]
    kept = [u["kept_text"] for u in units]
    names = set().union(*[lqns(t) for t in kept]) if kept else set()
    st = Counter(pr["names"].get(n, "unknown") for n in names)
    states = [[(n, pr["calls"].get(call_key(n, k), "unknown")) for n, k in calls_in(t)] for t in kept]
    cst = Counter(s for unit in states for _, s in unit)
    ret_api = set().union(*[api_tokens(t) for t in kept]) if kept else set()
    q_api = set(row["q_api"])
    return {
        "problem_id": row["problem_id"], "library": row["library"], "n_units": len(units), "empty": int(not units),
        "top1_library": libs[0] if libs else "",
        "top1_other_library_benchmark": int(libs[0] != row["library"]) if libs else "",
        "top1_other_library_detected": int(libs[0] != row["detected_library"]) if libs else "",
        "share_top5_benchmark_library": round(float(np.mean([x == row["library"] for x in libs])), 4) if libs else "",
        "mixed_library_top5": int(len(set(libs)) > 1),
        "distinct_pages_top5": len({u["page"] for u in units}),
        "duplicate_texts_top5": len(units) - len({u["text_sha"] for u in units}),
        "units_cut_at_512": sum(u["cut"] for u in units),
        "context_tokens": row["context_tokens"], "prompt_tokens": row["prompt_tokens"],
        "names_retained": len(names), "names_present": st["present"], "names_absent_module": st["absent_module"],
        "names_absent_class": st["absent_class"], "names_unknown": st["unknown"],
        "calls_kw_accepted": cst["accepted"], "calls_kw_rejected": cst["rejected"], "calls_kw_unknown": cst["unknown"],
        "keyword_conflict": int(keyword_conflict(states)),
        "q_api_retained_share": round(len(q_api & ret_api) / len(q_api), 4) if q_api else "",
        "latency_ms": round(row["latency_ms"], 3),
        "top5_units": ";".join(u["unit"] for u in units),
    }


def summarise_rows(qm: list[dict]) -> dict:
    def mean(key):
        vals = [r[key] for r in qm if r[key] != ""]
        return round(float(np.mean(vals)), 4) if vals else None

    def dist(key):
        v = [r[key] for r in qm]
        return {"mean": round(float(np.mean(v)), 1), "median": float(np.median(v)), "p95": float(np.percentile(v, 95))}
    return {
        "questions": len(qm), "empty_share": mean("empty"),
        "top1_other_library_benchmark": mean("top1_other_library_benchmark"),
        "top1_other_library_detected": mean("top1_other_library_detected"),
        "share_top5_benchmark_library_mean": mean("share_top5_benchmark_library"),
        "mixed_library_top5_share": mean("mixed_library_top5"),
        "distinct_pages_top5_mean": mean("distinct_pages_top5"),
        "questions_with_duplicate_texts_in_top5": int(sum(r["duplicate_texts_top5"] > 0 for r in qm)),
        "units_cut_at_512_mean": mean("units_cut_at_512"),
        "context_tokens": dist("context_tokens"), "prompt_tokens": dist("prompt_tokens"),
        "names_states": {x: int(sum(r[f"names_{x}"] for r in qm)) for x in ("present", "absent_module", "absent_class",
                                                                           "unknown")},
        "questions_with_absent_module_name": int(sum(r["names_absent_module"] > 0 for r in qm)),
        "calls_kw": {x: int(sum(r[f"calls_kw_{x}"] for r in qm)) for x in ("accepted", "rejected", "unknown")},
        "questions_with_rejected_keyword": int(sum(r["calls_kw_rejected"] > 0 for r in qm)),
        "questions_with_keyword_conflict": int(sum(r["keyword_conflict"] for r in qm)),
        "q_api_retained_share_mean": mean("q_api_retained_share"),
    }


def cmd_summarise(args, cfg) -> None:
    import bm25s
    import Stemmer
    from adaptcode.config import resolve
    from adaptcode.index import index_dir
    c0, w0 = cpu_s(), time.perf_counter()
    runs = {n: json.load(gzip.open(WORK / f"run_{n}.json.gz", "rt")) for n in ("C", "P", "H")
            if (WORK / f"run_{n}.json.gz").exists()}
    assert "C" in runs and "P" in runs, "run C and P first"
    names, calls = set(), set()
    for run in runs.values():
        for row in run["rows"]:
            for u in row["units"]:
                names |= lqns(u["kept_text"])
                calls |= set(calls_in(u["kept_text"]))
    p0 = time.perf_counter()
    pr = probe(names, calls)
    probe_wall = time.perf_counter() - p0
    by_ret, qrows = {}, []
    for name, run in runs.items():
        qm = [query_metrics(r, pr) for r in run["rows"]]
        qrows += [{"retriever": name, **r} for r in qm]
        s = summarise_rows(qm)
        s["latency_ms"] = run["latency_ms"]
        s["memory_mb"] = {"rss_before_load": run["rss_before_load_mb"], "rss_after_load": run["rss_after_load_mb"],
                          "rss_after_run": run["rss_after_run_mb"], "peak_rss": run["peak_rss_mb"]}
        s["load_cpu_s"] = run["load_cpu_s"]
        if name == "C":
            eq = [r["stored_prompt_equal"] for r in run["rows"] if r["stored_prompt_equal"] is not None]
            s["control_prompt_equals_stored_docs5_prompt"] = f"{sum(eq)}/{len(eq)}"
        by_ret[name] = s
    spans = [r for run in runs.values() for r in run["spans"]]
    storage = {"C": dir_bytes(index_dir(cfg, "docs")),
               "P": dir_bytes(WORK / "p_index") + (WORK / "passages.npy").stat().st_size}
    if "H" in runs:
        storage["H"] = (storage["P"] + (WORK / "h_embeddings.npy").stat().st_size
                        + (encoder_dir() / "onnx" / "model.onnx").stat().st_size)
    builds = {}
    for name, f in (("P", WORK / "p_build.json"), ("H", WORK / "h_build.json")):
        if f.exists():
            builds[name] = {k: v for k, v in json.loads(f.read_text()).items() if k != "files"}
    feas = json.loads((RES / "part_e_feasibility_h.json").read_text())
    part_a = json.loads((RES / "inventory_summary.json").read_text())["identities"]
    docs_index = {p.name: file_sha(p) for p in sorted(index_dir(cfg, "docs").iterdir()) if p.is_file()}
    ident = {"database_sha256": DB_SHA,
             "docs_docstore_sha256": file_sha(resolve(cfg, "data_dir") / "docstore_docs.db"),
             "docs_index_files_sha256": docs_index,
             "p_index_files_sha256": json.loads((WORK / "p_build.json").read_text())["files"],
             "passages_sha256": json.loads((RES / "part_e_passages.json").read_text())["passages_sha256"],
             "qwen_tokenizer": {"name": cfg["model"]["tokenizer"], "revision": QWEN_REV},
             "image": IMAGE, "probe_versions": pr["versions"], "encoder": feas["encoder"],
             "bm25s": bm25s.__version__, "pystemmer": getattr(Stemmer, "__version__", "unknown")}
    ident["matches_part_a"] = {"docs_docstore": ident["docs_docstore_sha256"] == part_a["docstores"]["docs"],
                               "docs_index": docs_index == part_a["indexes"]["docs"]}
    led = json.loads((WORK / "cpu_ledger.json").read_text())
    part_e_cpu = sum(r["cpu_s"] for r in led) + (cpu_s() - c0) + probe_wall
    out = {"protocol": "Whole-page BM25, passage BM25 and hybrid retrieval", "identities": ident,
           "settings": {"top_k": TOP_K, "per_unit_budget_tokens": cfg["pipeline"]["truncation"]["snippet"],
                        "context_cap_tokens": cfg["pipeline"]["truncation"]["context"],
                        "query": "whole question text", "max_passage_chars": MAX_CHARS, "bm25": cfg["retrieval"]["bm25"],
                        "candidates_fused": CAND, "rrf_k": RRF_K, "span_rank_depth": DEEP},
           "retrievers_run": sorted(runs), "label_free_all_questions": by_ret, "spans": spans, "builds": builds,
           "storage_bytes": storage,
           "h_feasibility": {"first_projection_8_threads": {k: feas[k] for k in (
                                 "feasible", "projected_passage_encode_cpu_s", "projected_r_total_cpu_s",
                                 "passage_tokens_total", "sample")},
                             "thread_settings": json.loads((RES / "part_e_h_threads.json").read_text())["settings"],
                             "decision": json.loads((RES / "part_e_h_decision.json").read_text())
                             if (RES / "part_e_h_decision.json").exists() else None},
           "cpu": {"part_e_cpu_s": round(part_e_cpu, 1), "prior_parts_a_to_d_cpu_s": PRIOR_CPU_S,
                   "r_total_cpu_s": round(part_e_cpu + PRIOR_CPU_S, 1), "ceiling_cpu_s": CEILING_CPU_S,
                   "probe_wall_s": round(probe_wall, 2), "ledger": led,
                   "note": "the probe runs in a container; its wall time is counted as CPU time"},
           "probe": {"names": dict(Counter(pr["names"].values())), "calls": dict(Counter(pr["calls"].values()))},
           "note": ("Retrieval diagnostics only. Five annotated spans (one automated reading, amendment 1) cannot "
                    "separate retrievers or show more correct generated code; no generation was run.")}
    (RES / "comparison.json").write_text(json.dumps(out, indent=1) + "\n")
    with gzip.GzipFile(RES / "part_e_queries.csv.gz", "wb", mtime=0) as gz:
        import io
        buf = io.StringIO()
        w = csv.DictWriter(buf, fieldnames=list(qrows[0]))
        w.writeheader()
        w.writerows(qrows)
        gz.write(buf.getvalue().encode())
    sf = ["packet", "problem_id", "retriever", "strict_rank", "strict_in_top5", "strict_kept_in_prompt", "loose_rank",
          "loose_in_top5", "loose_kept_in_prompt", "span_inside_one_passage", "deep_list_length",
          "dense_only_strict_rank", "dense_only_loose_rank", "context_tokens", "prompt_tokens"]
    with open(RES / "part_e_spans.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=sf)
        w.writeheader()
        for r in sorted(spans, key=lambda r: (r["packet"], r["retriever"])):
            w.writerow({k: "" if r.get(k) is None else r.get(k) for k in sf})
    ledger("summarise", cpu_s() - c0 + probe_wall, time.perf_counter() - w0,
           {"note": "includes the container probe's wall time, counted as CPU"})
    print(json.dumps({k: out[k] for k in ("retrievers_run", "label_free_all_questions", "storage_bytes", "cpu")},
                     indent=1))
    print(json.dumps(spans, indent=1))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("command", choices=["passages", "feasibility-h", "threads-h", "build-p", "run", "project-h", "build-h",
                                        "encode-shard", "summarise"])
    ap.add_argument("--retriever", choices=["C", "P", "H"])
    ap.add_argument("--threads", type=int, default=8, help="feasibility-h only: the recorded first run used 8")
    ap.add_argument("--lo", type=int)
    ap.add_argument("--hi", type=int)
    args = ap.parse_args(argv)
    from adaptcode.config import load_config
    cfg = load_config()
    {"passages": cmd_passages, "feasibility-h": cmd_feasibility_h, "threads-h": cmd_threads_h, "build-p": cmd_build_p, "run": cmd_run,
     "project-h": cmd_project_h, "build-h": cmd_build_h, "encode-shard": cmd_encode_shard,
     "summarise": cmd_summarise}[args.command](args, cfg)


if __name__ == "__main__":
    main()
