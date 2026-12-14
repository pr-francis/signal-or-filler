"""Retrieve installed documentation and length-matched filler for GitChameleon."""
from __future__ import annotations

from adaptcode import paths
import ast
import builtins
import hashlib
import json
import keyword
from pathlib import Path
import re

import numpy as np

DEMO = Path(__file__).resolve().parents[2]
OUT = paths.GITCHAMELEON
WORK = paths.ARTIFACTS / "gitchameleon"
ROSTER = OUT / "roster.jsonl"  # task_id and group_id only

# Retrieval settings
WALK = {"max_depth": 6, "max_units": 60000, "max_seconds": 240, "max_doc_chars": 20000, "import_seconds": 20}
MAX_CHARS = 1200          # passage length cap, header line included (the passage rule of experiment N)
HEADER_MAX = 200          # the qualified name and signature that start every passage
TOP_K = 3                 # units in the prompt, as in the benchmark's own retrieval setting
CANDIDATES = 50           # ranked passages examined when duplicates are skipped
UNIT_TOKENS = 512         # each unit is cut to this many Qwen tokens
PLACEBO_SEED = 20261111
QWEN_TOKENIZER = "Qwen/Qwen2.5-Coder-7B-Instruct"
QWEN_REV = "c03e6d358207e414f1eca0bb1891e29f1db0e242"      # the revision R Part E pinned
CONTEXT_HEADER = "The following retrieved context may help. It may also be irrelevant.\n\n"
CONTEXT_BLOCK = "[Retrieved context {i}/{k}: {snippet} (source: {source})]"
IMPORT_NAMES = {"pillow": "PIL", "scikit-learn": "sklearn"}


def sha_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def file_sha(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


# roster
def exposure_path() -> Path:
    """Default mask for both the freeze manifest and the exposure sensitivity analysis."""
    path = OUT / "prior_exposure.json"
    csv_path = path.with_suffix(".csv")
    return csv_path if csv_path.is_file() and not path.is_file() else path


def roster() -> list[dict]:
    """E's 184 tasks with their library group and local image, in numeric task order."""
    from adaptcode.evaluation import gitchameleon as vp

    cases, envs = vp.load_cases(), vp.bundle()
    rows = []
    for line in ROSTER.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        prompt = json.loads(line)
        if not re.fullmatch(r"gitchameleon2/(0|[1-9][0-9]*)", prompt["task_id"]) or not prompt["group_id"]:
            raise ValueError("invalid GitChameleon roster record")
        example_id = prompt["task_id"].split("/", 1)[1]
        task = cases[example_id].task          # the visible test of the case is never touched here
        env = envs[task.environment_key]
        rows.append({"example_id": example_id, "task_id": task.task_id, "task": task,
                     "group_id": prompt["group_id"], "environment_key": task.environment_key,
                     "image_id": env["image_id"], "library": task.library.casefold(),
                     "version": env["installed_target_version"]})
    rows.sort(key=lambda row: int(row["example_id"]))
    if (len({r["task_id"] for r in rows}) != 184 or len(rows) != 184
            or len({row["environment_key"] for row in rows}) != 62 or len({row["group_id"] for row in rows}) != 19):
        raise ValueError("expected 184 tasks in 62 environments and 19 library groups")
    return rows


def import_name(library: str) -> str:
    key = library.casefold().replace("_", "-")
    return IMPORT_NAMES.get(key, key.replace("-", "_"))


def query_text(task) -> str:
    """The retrieval query: the two model-visible text fields of a task."""
    return task.problem + "\n" + task.starting_code


# units, passages
def unit_header(unit: dict) -> str:
    """One line: the qualified name and the signature, cut to HEADER_MAX characters."""
    signature = " ".join((unit.get("s") or "").split())
    return (unit["q"] + signature)[:HEADER_MAX]


def unit_body(unit: dict) -> str:
    body = (unit.get("d") or "").strip("\n")
    names = unit.get("names") or []
    if unit.get("k") == "module" and names:
        body = (body + "\n\n" if body.strip() else "") + "Public names: " + ", ".join(names)
    return body


def unit_passages(unit: dict, max_chars: int = MAX_CHARS) -> list[tuple[int, int]]:
    """(start, end) slices of the unit's body; every passage is the header line plus one slice, and
    the whole passage stays within max_chars. A unit without a body gives one header-only passage."""
    from analysis.whole_document.part_e import segment

    body = unit_body(unit)
    if not body.strip():
        return [(0, 0)]
    room = max_chars - len(unit_header(unit)) - 1
    return segment(body, room) or [(0, 0)]


def passage_text(unit: dict, start: int, end: int) -> str:
    body = unit_body(unit)[start:end]
    return unit_header(unit) + ("\n" + body if body else "")


def corpus_passages(units: list[dict]) -> tuple[list[str], list[tuple[int, int, int]]]:
    """Every passage text of a corpus with its (unit index, start, end), in unit order."""
    texts, rows = [], []
    for index, unit in enumerate(units):
        for start, end in unit_passages(unit):
            texts.append(passage_text(unit, start, end))
            rows.append((index, start, end))
    return texts, rows


# index
def build_index(texts: list[str], out: Path, k1: float, b: float) -> dict:
    """R Part E's passage index (Lucene BM25 over word tokens plus identifier tokens), unchanged."""
    from analysis.whole_document import part_e

    arr = np.asarray([(i, 0, len(text)) for i, text in enumerate(texts)], dtype=np.int64).reshape(-1, 3)
    return part_e.build_p_index(texts, arr, k1, b, out)


def load_index(path: Path, n_passages: int):
    """The stored index with R Part E's query path (`PIndex.query_ids`, `PIndex.ranked`)."""
    import bm25s
    from adaptcode.index import make_tokenizer
    from analysis.whole_document import part_e

    index = part_e.PIndex.__new__(part_e.PIndex)
    index.bm25 = bm25s.BM25.load(str(path), mmap=False)
    index.tok = make_tokenizer()
    index.tok.load_vocab(str(path))
    index.tok.load_stopwords(str(path))
    index.ident = json.loads((path / "identifier_vocab.json").read_text())
    index.passages = np.zeros((n_passages, 3), dtype=np.int64)
    return index


def select_units(ranked: list[tuple[int, float]], bodies: list[str], k: int = TOP_K) -> tuple[list[int], int]:
    """The first k ranked passages with a positive score, skipping any passage whose body text is an
    exact duplicate of a higher-ranked kept one. Ties keep the lower passage number first."""
    ordered = sorted(((p, s) for p, s in ranked if s > 0), key=lambda item: (-item[1], item[0]))
    kept, seen, skipped = [], set(), 0
    for passage, _score in ordered:
        key = bodies[passage].strip()
        if key in seen:
            skipped += 1
            continue
        seen.add(key)
        kept.append(passage)
        if len(kept) == k:
            break
    return kept, skipped


# placebo
def donor_order(task_id: str, donors: list[str], seed: int = PLACEBO_SEED) -> list[str]:
    return sorted(donors, key=lambda donor: sha_text(f"{seed}:{task_id}:{donor}"))


def assignment(real_lengths: list[int], donor_lengths: list[int]) -> tuple[list[int], int] | None:
    """Which donor unit serves each real position, and how many tokens are missing in total.

    The donor's longest units go to the longest real units, so a donor fits whenever its units can
    cover the real lengths in some order. Returns None when the donor has fewer units than needed."""
    if len(donor_lengths) < len(real_lengths):
        return None
    positions = sorted(range(len(real_lengths)), key=lambda i: (-real_lengths[i], i))
    donors = sorted(range(len(donor_lengths)), key=lambda i: (-donor_lengths[i], i))[:len(real_lengths)]
    chosen = [0] * len(real_lengths)
    shortfall = 0
    for position, donor in zip(positions, donors):
        chosen[position] = donor
        shortfall += max(0, real_lengths[position] - donor_lengths[donor])
    return chosen, shortfall


def placebo_units(task_id: str, real_lengths: list[int], donors: list[str], donor_texts: dict[str, list[str]],
                  donor_lengths: dict[str, list[int]], tokenizer, order_key: str = "",
                  seed: int = PLACEBO_SEED) -> dict:
    """The matched placebo of one result: the units of the first donor, in the fixed order, that can
    be cut to exactly the real token lengths without two of its cut units becoming the same text.

    When no donor does that, the donor with the smallest total shortfall is used and marked. A
    result without units gets no placebo. `order_key` separates the donor orders of different arms."""
    if not real_lengths:
        return {"donor": None, "exact": True, "shortfall_tokens": 0, "units": [], "lengths": [], "positions": []}
    best = None
    for donor in donor_order(order_key + task_id, donors, seed):
        plan = assignment(real_lengths, donor_lengths.get(donor) or [])
        if plan is None:
            continue
        chosen, shortfall = plan
        if best is not None and shortfall >= best[1] and shortfall > 0:
            continue
        cuts = [cut_to_tokens(donor_texts[donor][index], wanted, tokenizer)
                for index, wanted in zip(chosen, real_lengths)]
        lengths = [count for _text, count in cuts]
        texts = [text for text, _count in cuts]
        missing = sum(abs(want - got) for want, got in zip(real_lengths, lengths))
        if len(set(texts)) < len(texts):
            missing += 10 ** 6            # two units became the same text: only as a last resort
        candidate = {"donor": donor, "exact": missing == 0, "shortfall_tokens": shortfall,
                     "units": texts, "lengths": lengths, "positions": chosen}
        if missing == 0:
            return candidate
        if best is None or missing < best[2]:
            best = (candidate, shortfall, missing)
    if best is None:
        return {"donor": None, "exact": False, "shortfall_tokens": sum(real_lengths), "units": [],
                "lengths": [], "positions": []}
    return best[0]


def placebo_from_pool(task_id: str, real_lengths: list[int], donors: list[str], pool_texts: dict[str, list[str]],
                      pool_lengths: dict[str, list[int]], tokenizer, seed: int = PLACEBO_SEED) -> dict:
    """The top-50 donor search (evaluator's decision of 11 November 2026). Donors are read in the fixed
    order of `donor_order`. For one donor, the real positions are served longest first (ties by position),
    each by the best-ranked passage of the donor's ranked pool (its top 50, duplicates skipped) that is not
    used yet, is long enough, and can be cut to exactly the real length without repeating a text already
    cut. The first donor that serves every position exactly supplies the placebo. When no donor does,
    the old rule (`placebo_units` on each donor's top units) gives the closest one, marked."""
    if not real_lengths:
        return {"donor": None, "exact": True, "shortfall_tokens": 0, "units": [], "lengths": [], "positions": []}
    order = sorted(range(len(real_lengths)), key=lambda i: (-real_lengths[i], i))
    for donor in donor_order(task_id, donors, seed):
        texts, lengths = pool_texts.get(donor) or [], pool_lengths.get(donor) or []
        used, cut_texts, chosen, units = set(), set(), [None] * len(real_lengths), [None] * len(real_lengths)
        for position in order:
            wanted = real_lengths[position]
            for index, n in enumerate(lengths):
                if index in used or n < wanted:
                    continue
                text, count = cut_to_tokens(texts[index], wanted, tokenizer)
                if count != wanted or text in cut_texts:
                    continue
                used.add(index)
                cut_texts.add(text)
                chosen[position], units[position] = index, text
                break
            if chosen[position] is None:
                break
        if all(c is not None for c in chosen):
            return {"donor": donor, "exact": True, "shortfall_tokens": 0, "units": units,
                    "lengths": list(real_lengths), "positions": chosen}
    top = {d: pool_texts[d][:len(real_lengths)] for d in donors if d in pool_texts}
    top_lengths = {d: pool_lengths[d][:len(real_lengths)] for d in donors if d in pool_lengths}
    return placebo_units(task_id, real_lengths, donors, top, top_lengths, tokenizer, seed=seed)


def cut_to_tokens(text: str, n_tokens: int, tokenizer) -> tuple[str, int]:
    """The text cut so that it counts exactly n_tokens tokens when it is tokenized again.

    Decoding the first n token ids and tokenizing the result does not always give n tokens back, so
    nearby cut points are tried (n, n+1, n-1, n+2, ...), then character prefixes around that point,
    then a nearby prefix closed by one mark (newline, space, full stop), and the first cut that re-counts
    to n is used. When the text is shorter than n tokens, or no
    nearby cut re-counts to n, the closest result is returned with its own count, and the caller
    records the mismatch."""
    ids = tokenizer.encode(text, add_special_tokens=False)
    if len(ids) <= n_tokens:
        return text, len(ids)
    closest = None
    for step in range(0, 9):
        for size in ((n_tokens + step, n_tokens - step) if step else (n_tokens,)):
            if not 0 < size <= len(ids):
                continue
            cut = tokenizer.decode(ids[:size])
            count = len(tokenizer.encode(cut, add_special_tokens=False))
            if count == n_tokens:
                return cut, count
            if closest is None or abs(count - n_tokens) < abs(closest[1] - n_tokens):
                closest = (cut, count)
    # no token boundary re-counts to n: try character prefixes of the text around that point
    anchor = len(tokenizer.decode(ids[:n_tokens]))
    for step in range(1, 41):
        for size in (anchor + step, anchor - step):
            if not 0 < size <= len(text):
                continue
            cut = text[:size]
            if len(tokenizer.encode(cut, add_special_tokens=False)) == n_tokens:
                return cut, n_tokens
    # some texts have no prefix of exactly n tokens (the count jumps from n-1 to n+1): then a
    # nearby prefix gets one closing mark (a newline, a space, a full stop or a blank line)
    for size in range(min(anchor + 8, len(text)), max(anchor - 40, 0), -1):
        for pad in ("\n", " ", ".", "\n\n"):
            for cut in (text[:size] + pad, text[:size].rstrip() + pad):
                if len(tokenizer.encode(cut, add_special_tokens=False)) == n_tokens:
                    return cut, n_tokens
    return closest


# prompts
def context_messages(task, units: list[dict]) -> list[dict[str, str]]:
    """E's baseline conversation with a context block in front of the user message (CANDIDATE
    wrapper: the header and block of prompt template v1). Without units it is E's prompt exactly."""
    from adaptcode.evaluation.conversation import baseline_messages

    messages = baseline_messages(task)
    if not units:
        return messages
    k = len(units)
    blocks = [CONTEXT_BLOCK.format(i=i + 1, k=k, snippet=unit["text"], source=unit["source"])
              for i, unit in enumerate(units)]
    user = CONTEXT_HEADER + "\n\n".join(blocks) + "\n\n" + messages[1]["content"]
    return [messages[0], {"role": "user", "content": user}]


def source_label(library: str, version: str, qualified_name: str) -> str:
    return f"{library} {version} installed documentation, {qualified_name}"


# certification
_GENERIC = set(keyword.kwlist) | set(dir(builtins)) | {"self", "cls", "args", "kwargs"}
_WORD = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_DOTTED = re.compile(r"(?<![\w.])[A-Za-z_][A-Za-z0-9_]*(?:\.[A-Za-z_][A-Za-z0-9_]*)+")


def _starter_names_ast(tree) -> tuple[set[str], set[str]]:
    words: set[str] = set()
    defined: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                words.update(alias.name.split("."))
                defined.add(alias.asname or "")
        elif isinstance(node, ast.ImportFrom):
            words.update((node.module or "").split("."))
            for alias in node.names:
                words.add(alias.name)
                defined.add(alias.asname or "")
        elif isinstance(node, ast.Attribute):
            words.add(node.attr)
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            words.add(node.func.id)
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            defined.add(node.name)
            if not isinstance(node, ast.ClassDef):
                arguments = node.args
                for arg in arguments.args + arguments.kwonlyargs + getattr(arguments, "posonlyargs", []):
                    defined.add(arg.arg)
        elif isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store):
            defined.add(node.id)
    return words, defined


_IMPORT = re.compile(r"^[ \t]*import[ \t]+(.+)$", re.MULTILINE)
_FROM = re.compile(r"^[ \t]*from[ \t]+([\w.]+)[ \t]+import[ \t]+(.+)$", re.MULTILINE)
_DEF = re.compile(r"^[ \t]*(?:async[ \t]+)?def[ \t]+(\w+)[ \t]*\(([^)]*)", re.MULTILINE)
_CLASS = re.compile(r"^[ \t]*class[ \t]+(\w+)", re.MULTILINE)
_ASSIGN = re.compile(r"^[ \t]*(\w+)[ \t]*(?::[^=\n]+)?=(?!=)", re.MULTILINE)


def _starter_names_text(code: str) -> tuple[set[str], set[str]]:
    """The same names read with patterns, for a starter that stops in the middle of a statement
    (67 of the 184 starters do, for example `return np.`) and so cannot be parsed."""
    words: set[str] = set()
    defined: set[str] = set()

    def imported(listing: str) -> None:
        for part in listing.replace("(", " ").replace(")", " ").split(","):
            pieces = part.split()
            if not pieces:
                continue
            words.update(pieces[0].split("."))
            if len(pieces) >= 3 and pieces[1] == "as":
                defined.add(pieces[2])

    # an import list in brackets over several lines becomes one line
    code = re.sub(r"import[ \t]*\(([^)]*)\)?", lambda m: "import " + " ".join(m.group(1).split()), code)
    for match in _IMPORT.finditer(code):
        imported(match.group(1))
    for match in _FROM.finditer(code):
        words.update(match.group(1).split("."))
        imported(match.group(2))
    for match in _DEF.finditer(code):
        defined.add(match.group(1))
        for argument in match.group(2).split(","):
            name = re.match(r"[ \t*]*(\w+)", argument)
            if name:
                defined.add(name.group(1))
    defined.update(match.group(1) for match in _CLASS.finditer(code))
    defined.update(match.group(1) for match in _ASSIGN.finditer(code))
    words.update(match.group(1) for match in re.finditer(r"\.([A-Za-z_]\w*)", code))
    words.update(match.group(1) for match in re.finditer(r"(?<![\w.])([A-Za-z_]\w*)[ \t]*\(", code))
    return words, defined


def api_words(task) -> list[str]:
    """Names in the task's own text that look like API names: the parts of dotted names in the
    problem and the starter, plus the imported, called and attribute names of the starter. Python
    keywords, builtins, one-letter names and the names the starter itself defines (its functions,
    classes, arguments, assignments and import aliases) are left out. Lower case, sorted."""
    words: set[str] = set()
    for text in (task.problem, task.starting_code):
        for match in _DOTTED.finditer(text or ""):
            words.update(match.group(0).split("."))
    code = task.starting_code or ""
    try:
        more, defined = _starter_names_ast(ast.parse(code))
    except (SyntaxError, ValueError):
        more, defined = _starter_names_text(code)
    words |= more
    return sorted({w.lower() for w in words
                   if len(w) > 1 and w not in _GENERIC and w not in defined and w != "*"})


def words_found(words: list[str], text: str) -> int:
    present = {match.group(0).lower() for match in _WORD.finditer(text)}
    return sum(word in present for word in words)


def summary(values: list[float]) -> dict:
    if not values:
        return {"n": 0}
    arr = np.asarray(values, dtype=float)
    return {"n": int(arr.size), "mean": round(float(arr.mean()), 2), "median": float(np.median(arr)),
            "p90": float(np.percentile(arr, 90)), "min": float(arr.min()), "max": float(arr.max())}
