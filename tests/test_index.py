"""The memory-lean index builder must give the same scores as bm25s's own index()."""
import bm25s
import numpy as np

from adaptcode.index import lucene_weights, make_tokenizer

CORPUS = [
    "pandas DataFrame groupby aggregates rows by key columns",
    "numpy array reshape changes the shape of an ndarray without copying data",
    "matplotlib pyplot plot draws lines; use legend to label each line",
    "scipy stats ttest_ind computes the t-test for two independent samples",
    "sklearn LinearRegression fit predict on a numpy array",
    "groupby then transform in pandas keeps the original index",
    "reshape a numpy array to two dimensions with reshape(-1, 2)",
]
QUERIES = ["how to reshape numpy array", "pandas groupby transform", "t-test scipy", "plot legend"]


def lean_retriever(corpus, k1=0.9, b=0.4):
    tok = make_tokenizer()
    voc, tf, lens = [], [], []
    for ids in tok.streaming_tokenize(corpus):
        u, c = np.unique(np.asarray(ids, dtype=np.int32), return_counts=True)
        voc.append(u)
        tf.append(c.astype(np.float32))
        lens.append(len(ids))
    ptr = np.zeros(len(corpus) + 1, dtype=np.int64)
    np.cumsum([len(v) for v in voc], out=ptr[1:])
    vocab = tok.get_vocab_dict()
    csc = lucene_weights(np.concatenate(voc), np.concatenate(tf), ptr, np.array(lens), max(vocab.values()) + 1, k1, b)
    r = bm25s.BM25(k1=k1, b=b, method="lucene")
    r.scores = {"data": csc.data, "indices": csc.indices.astype(np.int32), "indptr": csc.indptr,
                "num_docs": len(corpus)}
    r.vocab_dict = vocab
    r.unique_token_ids_set = set(vocab.values())
    r.nonoccurrence_array = None
    return r, tok


def test_lean_index_matches_bm25s_native():
    lean, tok = lean_retriever(CORPUS)
    ntok = make_tokenizer()
    native = bm25s.BM25(k1=0.9, b=0.4, method="lucene")
    native.index(ntok.tokenize(CORPUS, return_as="tuple", show_progress=False), show_progress=False)
    for q in QUERIES:
        qa = list(tok.streaming_tokenize([q], update_vocab=False, allow_empty=False))
        qb = list(ntok.streaming_tokenize([q], update_vocab=False, allow_empty=False))
        sa = lean.get_scores_from_ids([i for i in qa[0] if i in lean.unique_token_ids_set])
        sb = native.get_scores_from_ids([i for i in qb[0] if i in native.unique_token_ids_set])
        np.testing.assert_allclose(sa, sb, rtol=1e-5, atol=1e-6)
        assert int(np.argmax(sa)) == int(np.argmax(sb))


def test_lean_index_retrieves_relevant_doc():
    lean, tok = lean_retriever(CORPUS)
    q = list(tok.streaming_tokenize(["scipy t-test independent samples"], update_vocab=False, allow_empty=False))
    docs, _ = lean.retrieve([q[0]], k=1, show_progress=False)
    assert int(docs[0][0]) == 3
