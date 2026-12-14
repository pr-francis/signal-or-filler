"""Cut DS-1000 passages and match filler from other libraries by tokenizer length."""
from __future__ import annotations

from adaptcode import paths
import hashlib
from pathlib import Path

import numpy as np

DEMO = Path(__file__).resolve().parents[2]
OUT = paths.DS1000
WORK = paths.ARTIFACTS / "ds1000"
SOURCES = ("docs", "stackoverflow", "github")
LIBRARIES = ("numpy", "pandas", "matplotlib", "sklearn", "scipy", "pytorch", "tensorflow")   # DS-1000's seven
ARMS = {1: ("docs", 1), 2: ("docs", 5), 3: ("stackoverflow", 1), 4: ("stackoverflow", 5),
        5: ("github", 1), 6: ("github", 5)}

# Passage settings
TOP_K = 5
CANDIDATES = 50                     # ranked passages examined when duplicates are skipped
PLACEBO_SEED = 20261111
PLACEBO_POOL = 20                   # a donor's ranked passages that may serve when its top k are too short
LIBRARY_RULE = "passage"            # StackOverflow and GitHub: the L1 rules on the passage text


def sha_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def library_code(name: str) -> int:
    """Index in LIBRARIES, or -1 for any other library or none."""
    return LIBRARIES.index(name) if name in LIBRARIES else -1


def passage_rows(doc_index: int, text: str, doc_library: str, by_passage: bool):
    """(doc index, start, end, passage library code, document library code) for every passage of one
    document that belongs to one of the seven libraries by either rule. `by_passage` is False for the
    documentation corpus, whose pages carry their library in the document id."""
    from adaptcode.l1.features import detect_library
    from analysis.whole_document.part_e import segment

    doc_code = library_code(doc_library)
    rows = []
    for start, end in segment(text):
        code = library_code(detect_library(text[start:end]).library) if by_passage else doc_code
        if code >= 0 or doc_code >= 0:
            rows.append((doc_index, start, end, code, doc_code))
    return rows


def select(ranked: list[tuple[int, float]], shown, k: int = TOP_K) -> tuple[list[int], int]:
    """The first k ranked passages with a positive score, skipping any passage whose shown text is an
    exact duplicate of a kept one. `shown(passage)` is the text that would be put in the prompt, after
    the cut at the token limit, so two passages that differ only beyond the cut count as duplicates.
    Ties keep the lower passage number first. Returns the kept passages and the number skipped."""
    ordered = sorted(((p, s) for p, s in ranked if s > 0), key=lambda item: (-item[1], item[0]))
    kept, seen, skipped = [], set(), 0
    for passage, _score in ordered:
        key = shown(passage).strip()
        if key in seen:
            skipped += 1
            continue
        seen.add(key)
        kept.append(passage)
        if len(kept) == k:
            break
    return kept, skipped


def summary(values) -> dict:
    values = list(values)
    if not values:
        return {"n": 0}
    arr = np.asarray(values, dtype=float)
    return {"n": int(arr.size), "mean": round(float(arr.mean()), 2), "median": float(np.median(arr)),
            "p90": float(np.percentile(arr, 90)), "max": float(arr.max())}


def share(flags) -> float | None:
    flags = list(flags)
    return round(100 * sum(bool(f) for f in flags) / len(flags), 1) if flags else None
