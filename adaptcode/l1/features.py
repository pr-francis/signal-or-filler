"""L1: rule-based library detection and the 14-d context vector x(q) (Tech Spec §3)."""
from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

import numpy as np
import yaml

RULES_PATH = Path(__file__).with_name("library_rules.yaml")
D = 14

_IMPORT_RE = re.compile(r"^\s*import\s+(.+)$|^\s*from\s+([\w\.]+)\s+import\b", re.MULTILINE)
_IMPORT_STMT_RE = re.compile(r"^\s*(?:import\s+\S.*|from\s+[\w\.]+\s+import\s+\S.*)$", re.MULTILINE)
_CODE_LINE_RE = re.compile(r"^\s*(?:import\s|from\s+[\w\.]+\s+import\s|def\s|[\w\.\[\]'\"]+\s*=(?!=))", re.MULTILINE)
_DOTTED_RE = re.compile(r"\w+\.\w+")
_ERROR_RE = re.compile(r"Traceback|Error|Exception")


@lru_cache(maxsize=1)
def rules() -> dict:
    with open(RULES_PATH, encoding="utf-8") as fh:
        r = yaml.safe_load(fh)
    r["_kw"] = {lib: [re.compile(p, re.IGNORECASE) for p in pats] for lib, pats in r["keywords"].items()}
    return r


@dataclass
class Detection:
    library: str
    rule: str                      # 'import' | 'keyword' | 'fallback'
    imported: list[str] = field(default_factory=list)


def imported_libraries(text: str) -> list[str]:
    """Libraries explicitly imported in the text, mapped through the alias table."""
    alias = rules()["import_alias"]
    found: list[str] = []
    for m in _IMPORT_RE.finditer(text):
        if m.group(1) is not None:          # import a.b as c, d
            mods = [part.strip().split(" as ")[0].strip() for part in m.group(1).split(",")]
        else:
            mods = [m.group(2)]
        for mod in mods:
            top = mod.split(".")[0].strip()
            lib = alias.get(top)
            if lib and lib not in found:
                found.append(lib)
    return found


def detect_library(text: str) -> Detection:
    r = rules()
    imported = imported_libraries(text)
    if imported:
        for lib in r["priority"]:
            if lib in imported:
                return Detection(lib, "import", imported)
    for lib, pats in r["_kw"].items():
        if any(p.search(text) for p in pats):
            return Detection(lib, "keyword", imported)
    return Detection("other", "fallback", imported)


def normalize_label(label: str) -> str:
    return rules()["label_alias"].get(label.strip().lower(), "other")


def features(text: str, library: str | None = None) -> np.ndarray:
    """x(q) in R^14. `library` overrides detection (e.g. metadata labels)."""
    libs = rules()["libraries"]
    lib = library if library is not None else detect_library(text).library
    x = np.zeros(D, dtype=float)
    x[0] = 1.0
    x[1 + libs.index(lib if lib in libs else "other")] = 1.0
    n_tokens = len(text.split())
    x[9] = min(1.0, math.log(1 + n_tokens) / math.log(513))
    x[10] = 1.0 if ("```" in text or "<code>" in text or _CODE_LINE_RE.search(text)) else 0.0
    n_imp = len({s.strip() for s in _IMPORT_STMT_RE.findall(text)})
    x[11] = min(n_imp, 5) / 5
    x[12] = min(len(_DOTTED_RE.findall(text)), 20) / 20
    x[13] = 1.0 if _ERROR_RE.search(text) else 0.0
    return x


FEATURE_NAMES = ["bias"] + [f"lib_{n}" for n in
                            ["numpy", "pandas", "scipy", "sklearn", "matplotlib", "tensorflow", "pytorch", "other"]] + \
                ["log_length", "has_code_context", "n_imports", "api_density", "has_error_text"]


def library_of(x: np.ndarray) -> str:
    return rules()["libraries"][int(np.argmax(x[1:9]))]
