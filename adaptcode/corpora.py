"""CodeRAG-Bench corpora: stream, filter to the seven DS-1000 libraries, store in a per-source docstore.

Each source gets `data/docstore_<source>.db` with one row per document (the retrieval unit;
no re-chunking). Parquet shards are read batch-by-batch so memory stays small.
"""
from __future__ import annotations

import ast
import re
import sqlite3
import time
from pathlib import Path
from typing import Any, Iterator

from adaptcode.config import resolve

PARQUET_REVISION = "refs/convert/parquet"

_SO_RE = re.compile(r"\b(?:pandas|numpy|matplotlib|scipy|sklearn|scikit-learn|torch|pytorch|tensorflow|keras)\b"
                    r"|\b(?:np|pd|plt)\.\w",
                    re.IGNORECASE)
_GH_RE = re.compile(r"^\s*(?:import|from)\s+(?:numpy|pandas|matplotlib|sklearn|scipy|torch|tensorflow|keras)\b",
                    re.MULTILINE)


def docstore_path(cfg: dict[str, Any], source: str) -> Path:
    return resolve(cfg, "data_dir") / f"docstore_{source}.db"


def open_docstore(path: Path, create: bool = False) -> sqlite3.Connection:
    if create:
        path.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(str(path))
    con.execute("CREATE TABLE IF NOT EXISTS docs (idx INTEGER PRIMARY KEY, doc_id TEXT NOT NULL,"
                " text TEXT NOT NULL, source_url TEXT, licence TEXT)")
    con.execute("CREATE TABLE IF NOT EXISTS info (key TEXT PRIMARY KEY, value TEXT)")
    return con


def _parquet_files(repo: str) -> list[str]:
    from huggingface_hub import HfApi

    files = HfApi().list_repo_files(repo, repo_type="dataset", revision=PARQUET_REVISION)
    return sorted(f for f in files if f.endswith(".parquet"))


def _iter_parquet(repo: str, columns: list[str], batch_size: int = 512) -> Iterator[dict[str, Any]]:
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download

    for fname in _parquet_files(repo):
        local = hf_hub_download(repo, fname, repo_type="dataset", revision=PARQUET_REVISION)
        pf = pq.ParquetFile(local)
        for batch in pf.iter_batches(batch_size=batch_size, columns=columns):
            cols = {c: batch.column(c).to_pylist() for c in columns}
            for i in range(batch.num_rows):
                yield {c: cols[c][i] for c in columns}
        del pf


def _meta(m: Any) -> dict[str, Any]:
    if isinstance(m, dict):
        return m
    if isinstance(m, str) and m:
        try:
            return ast.literal_eval(m)
        except (ValueError, SyntaxError):
            return {}
    return {}


def _rows_docs(repo: str) -> Iterator[tuple[str, str, str, str]]:
    for r in _iter_parquet(repo, ["doc_id", "doc_content"]):
        if r["doc_content"]:
            yield r["doc_id"], r["doc_content"], r["doc_id"], "unknown"


def _iter_jsonl_http(repo: str, files: list[str], max_bytes: int | None = None) -> Iterator[dict[str, Any]]:
    """Stream JSON lines straight from the Hub (no local copy), resuming with HTTP Range on drops."""
    import json
    import urllib.request

    for fname in files:
        url = f"https://huggingface.co/datasets/{repo}/resolve/main/{fname}"
        pos, retries = 0, 0
        while max_bytes is None or pos < max_bytes:
            try:
                req = urllib.request.Request(url, headers={"Range": f"bytes={pos}-"})
                with urllib.request.urlopen(req, timeout=120) as resp:
                    for raw in resp:
                        if not raw.endswith(b"\n"):
                            break                  # partial line at a dropped connection; re-read it
                        pos += len(raw)
                        retries = 0
                        yield json.loads(raw)
                        if max_bytes is not None and pos >= max_bytes:
                            break
                    else:
                        break                      # end of file
            except (OSError, ValueError) as e:
                retries += 1
                if retries > 5:
                    raise
                time.sleep(5 * retries)
                print(f"[{fname}] reconnecting at byte {pos} ({e!r})")


def _rows_stackoverflow(repo: str, files: list[str] | None = None,
                        max_bytes: int | None = None) -> Iterator[tuple[str, str, str, str]]:
    # The parquet conversion of this repo covers only the oldest ~1.4M posts (mostly pre-pandas
    # era: 0.5 % match the five libraries). The raw JSONL shards are read newest-first instead.
    rows = _iter_jsonl_http(repo, files, max_bytes) if files else _iter_parquet(repo, ["text", "meta"])
    for r in rows:
        text = r["text"] or ""
        if not _SO_RE.search(text):
            continue
        meta = _meta(r["meta"])
        url = meta.get("url", "")
        yield (url.rsplit("/", 1)[-1] if url else ""), text, url, "CC BY-SA"


def _rows_github(repo: str, files: list[str] | None = None,
                 max_bytes: int | None = None) -> Iterator[tuple[str, str, str, str]]:
    # The Hub's parquet conversion is partial; list raw shards in corpora.github.jsonl_files
    # to read more of the corpus.
    rows = _iter_jsonl_http(repo, files, max_bytes) if files else _iter_parquet(repo, ["text", "meta"])
    for r in rows:
        text = r["text"] or ""
        if not _GH_RE.search(text):
            continue
        meta = _meta(r["meta"])
        src = f"{meta.get('repo_name', '')}/{meta.get('path', '')}"
        yield meta.get("id", src), text, src, meta.get("license", "unknown")


ROW_FNS = {"docs": _rows_docs, "stackoverflow": _rows_stackoverflow, "github": _rows_github}


def build_docstore(cfg: dict[str, Any], source: str, cap: int | None = None, log=print) -> int:
    """Stream the source, filter, and write the docstore. Idempotent: rebuilds from scratch."""
    scfg = cfg["corpora"][source]
    cap = cap if cap is not None else scfg.get("cap")
    path = docstore_path(cfg, source)
    if path.exists():
        path.unlink()
    con = open_docstore(path, create=True)
    t0 = time.time()
    n, buf = 0, []
    kwargs = {}
    if source in ("stackoverflow", "github"):
        kwargs = {"files": scfg.get("jsonl_files"), "max_bytes": scfg.get("max_bytes_per_file")}
    for row in ROW_FNS[source](scfg["hf_repo"], **kwargs):
        buf.append((n, *row))
        n += 1
        if len(buf) >= 2000:
            con.executemany("INSERT INTO docs VALUES (?,?,?,?,?)", buf)
            con.commit()
            buf.clear()
            log(f"[{source}] {n} docs kept ({time.time() - t0:.0f}s)")
        if cap and n >= cap:
            break
    if buf:
        con.executemany("INSERT INTO docs VALUES (?,?,?,?,?)", buf)
    con.execute("INSERT OR REPLACE INTO info VALUES ('n_docs', ?)", (str(n),))
    con.execute("INSERT OR REPLACE INTO info VALUES ('cap', ?)", (str(cap),))
    con.commit()
    con.close()
    log(f"[{source}] done: {n} docs in {time.time() - t0:.0f}s -> {path}")
    return n


def iter_docs(con: sqlite3.Connection, max_chars: int | None = None) -> Iterator[str]:
    for (text,) in con.execute("SELECT text FROM docs ORDER BY idx"):
        yield text[:max_chars] if max_chars else text


def get_docs(con: sqlite3.Connection, idxs: list[int]) -> dict[int, tuple[str, str, str, str]]:
    if not idxs:
        return {}
    q = ",".join("?" * len(idxs))
    rows = con.execute(f"SELECT idx, doc_id, text, source_url, licence FROM docs WHERE idx IN ({q})", idxs)
    return {r[0]: (r[1], r[2], r[3], r[4]) for r in rows}
