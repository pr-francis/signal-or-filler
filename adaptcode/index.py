"""BM25 indexes (bm25s): one per source.

bm25s's own `index()` keeps every document as a Python list of ints, which does not fit a
200K-file GitHub corpus in a few GB. We therefore tokenize with bm25s's Tokenizer (lower-case,
English stopwords, Snowball English stemmer), keep only compact per-document (term, tf) arrays,
compute the Lucene BM25 term weights vectorised (same formula as bm25s method="lucene"), and
hand the resulting CSC matrix to a `bm25s.BM25` object for saving, loading and top-k retrieval.
"""
from __future__ import annotations

import json
import sqlite3
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import scipy.sparse as sp

from adaptcode.config import resolve
from adaptcode.corpora import docstore_path, get_docs, iter_docs, open_docstore

if TYPE_CHECKING:
    from bm25s.tokenization import Tokenizer


def index_dir(cfg: dict[str, Any], source: str) -> Path:
    return resolve(cfg, "data_dir") / "indexes" / source


def make_tokenizer() -> Tokenizer:
    import Stemmer
    from bm25s.tokenization import Tokenizer

    stemmer = Stemmer.Stemmer("english")
    return Tokenizer(lower=True, stopwords="en", stemmer=stemmer.stemWord)


def _peak_rss_mb() -> float:
    import resource
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024


def lucene_weights(voc: np.ndarray, tf: np.ndarray, doc_ptr: np.ndarray, doc_len: np.ndarray,
                   n_vocab: int, k1: float, b: float) -> sp.csc_matrix:
    """(n_docs x n_vocab) BM25 weight matrix, Lucene variant (Kamphuis et al., 2020)."""
    n_docs = len(doc_len)
    avg = float(doc_len.mean()) if n_docs else 1.0
    df = np.bincount(voc, minlength=n_vocab).astype(np.float64)
    idf = np.log(1.0 + (n_docs - df + 0.5) / (df + 0.5)).astype(np.float32)
    rep_len = np.repeat(doc_len.astype(np.float32), np.diff(doc_ptr))
    tfc = tf / (k1 * ((1 - b) + b * rep_len / avg) + tf)
    data = (idf[voc] * tfc).astype(np.float32)
    del rep_len, tfc
    csr = sp.csr_matrix((data, voc, doc_ptr), shape=(n_docs, n_vocab))
    return csr.tocsc()


def build_index(cfg: dict[str, Any], source: str, log=print) -> dict[str, Any]:
    import bm25s

    t0 = time.time()
    rcfg = cfg["retrieval"]["bm25"]
    max_chars = cfg["corpora"].get("index_max_chars")
    con = open_docstore(docstore_path(cfg, source))
    n_docs = con.execute("SELECT COUNT(*) FROM docs").fetchone()[0]
    if n_docs == 0:
        raise RuntimeError(f"docstore for {source} is empty; run `download` first")
    tok = make_tokenizer()
    voc_parts, tf_parts, lens = [], [], np.zeros(n_docs, dtype=np.int32)
    for i, ids in enumerate(tok.streaming_tokenize(iter_docs(con, max_chars))):
        arr = np.asarray(ids, dtype=np.int32)
        u, c = np.unique(arr, return_counts=True)
        voc_parts.append(u)
        tf_parts.append(c.astype(np.float32))
        lens[i] = len(arr)
        if (i + 1) % 20000 == 0:
            log(f"[{source}] tokenized {i + 1}/{n_docs} (vocab {len(tok.stem_to_sid)}, "
                f"peak RSS {_peak_rss_mb():.0f} MB)")
    con.close()
    doc_ptr = np.zeros(n_docs + 1, dtype=np.int64)
    np.cumsum([len(v) for v in voc_parts], out=doc_ptr[1:])
    voc = np.concatenate(voc_parts)
    tf = np.concatenate(tf_parts)
    del voc_parts, tf_parts
    vocab = tok.get_vocab_dict()
    n_vocab = max(vocab.values()) + 1
    csc = lucene_weights(voc, tf, doc_ptr, lens, n_vocab, rcfg["k1"], rcfg["b"])
    del voc, tf

    retriever = bm25s.BM25(k1=rcfg["k1"], b=rcfg["b"], method=rcfg.get("method", "lucene"))
    retriever.scores = {"data": csc.data, "indices": csc.indices.astype(np.int32),
                        "indptr": csc.indptr, "num_docs": n_docs}
    retriever.vocab_dict = vocab
    retriever.unique_token_ids_set = set(vocab.values())
    retriever.nonoccurrence_array = None          # only used by BM25L / BM25+
    out = index_dir(cfg, source)
    out.mkdir(parents=True, exist_ok=True)
    retriever.save(str(out), show_progress=False)
    tok.save_vocab(str(out))
    tok.save_stopwords(str(out))
    stats = {"source": source, "n_docs": int(n_docs), "n_vocab": int(n_vocab), "nnz": int(csc.nnz),
             "build_s": round(time.time() - t0, 1), "peak_rss_mb": round(_peak_rss_mb()),
             "index_max_chars": max_chars, "k1": rcfg["k1"], "b": rcfg["b"]}
    (out / "build_stats.json").write_text(json.dumps(stats, indent=2))
    log(f"[{source}] index built: {stats}")
    return stats


class SourceRetriever:
    """Loaded BM25 index + docstore for one source."""

    def __init__(self, cfg: dict[str, Any], source: str, *, read_only: bool = False):
        import bm25s

        d = index_dir(cfg, source)
        self.source = source
        self.bm25 = bm25s.BM25.load(str(d), mmap=True)
        self.tok = make_tokenizer()
        self.tok.load_vocab(str(d))
        self.tok.load_stopwords(str(d))
        path = docstore_path(cfg, source)
        if read_only:
            # Frozen docstores have no WAL or rollback journal.
            self.con = sqlite3.connect(path.resolve().as_uri() + '?mode=ro&immutable=1', uri=True)
        else:
            self.con = open_docstore(path)

    def search(self, query: str, k: int) -> list[dict[str, Any]]:
        # update_vocab=False: unseen surface forms still map through a known stem; unknown stems drop.
        ids = list(self.tok.streaming_tokenize([query], update_vocab=False, allow_empty=False))
        ids = [[i for i in ids[0] if i in self.bm25.unique_token_ids_set]] if ids else [[]]
        if not ids[0]:
            return []
        docs, scores = self.bm25.retrieve(ids, k=k, show_progress=False, n_threads=1)
        idxs = [int(i) for i in docs[0]]
        meta = get_docs(self.con, idxs)
        out = []
        for i, s in zip(idxs, scores[0]):
            doc_id, text, url, lic = meta[i]
            out.append({"doc_id": doc_id, "text": text, "source_url": url, "licence": lic,
                        "score": float(s), "idx": i})
        return out


def available_sources(cfg: dict[str, Any]) -> list[str]:
    from adaptcode.config import SOURCES
    return [s for s in SOURCES if (index_dir(cfg, s) / "params.index.json").exists()]
