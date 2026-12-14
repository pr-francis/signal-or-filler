"""Build the listed-page input for the reference-assisted DS-1000 diagnostic.

    python -m analysis.crb_docs path/to/code-rag-bench-ds1000.parquet

Supply local CodeRAG-Bench DS-1000 Parquet shards in source order. The
result goes to the private artifact tree. Run analysis/crb_check.py in the
benchmark sandbox to resolve the titles against the installed versions.
"""

from __future__ import annotations

import argparse
import ast
import json
from pathlib import Path

from adaptcode.evaluation.hashing import file_sha
from adaptcode.paths import ARTIFACTS

DEFAULT_OUT = ARTIFACTS / "full" / "analysis" / "crb_docs.json"


def _unpack(value):
    if not isinstance(value, str):
        return value
    try:
        return json.loads(value)
    except json.JSONDecodeError:
        return ast.literal_eval(value)


def listed_pages(rows) -> list[dict]:
    """Project only IDs and titles, retaining rank, ties, duplicates and empty lists."""
    result, seen = [], set()
    for row in rows:
        metadata = _unpack(row.get("metadata")) or {}
        library = row.get("library", metadata.get("library"))
        number = row.get("library_problem_id", metadata.get("library_problem_id"))
        if not isinstance(library, str) or not library.strip() or not str(number).isdecimal():
            raise ValueError("expected library and library_problem_id")
        key = library, int(number)
        if key in seen:
            raise ValueError(f"duplicate DS-1000 task: {key}")
        seen.add(key)
        docs = _unpack(row["docs"])
        if docs is None:
            docs = []
        if not isinstance(docs, list):
            raise ValueError(f"expected a list of pages for {key}")
        titles = []
        for doc in docs:
            title = doc.get("title") if isinstance(doc, dict) else doc
            if not isinstance(title, str) or not title.strip():
                raise ValueError(f"missing page title for {key}")
            titles.append({"title": title})
        result.append({"library": library, "library_problem_id": key[1], "docs": titles})
    if not result:
        raise ValueError("no DS-1000 tasks")
    return result


def parquet_rows(shards):
    import pyarrow.parquet as pq

    for shard in shards:
        with pq.ParquetFile(shard) as source:
            names = set(source.schema_arrow.names)
            columns = ["docs"]
            if {"library", "library_problem_id"} <= names:
                columns.extend(["library", "library_problem_id"])
            else:
                columns.append("metadata")
            for batch in source.iter_batches(columns=columns):
                yield from batch.to_pylist()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("shards", nargs="+", type=Path)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args(argv)
    rows = listed_pages(parquet_rows(args.shards))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(rows, ensure_ascii=False) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "tasks": len(rows),
                "with_pages": sum(bool(r["docs"]) for r in rows),
                "titles": len({d["title"] for r in rows for d in r["docs"]}),
                "sha256": file_sha(args.out),
            }
        )
    )


if __name__ == "__main__":
    main()
