"""Allowlisted GitChameleon inputs and visible-check jobs.

The upstream dataset mixes tasks, visible assertions, references and annotations.
Only this ingestion boundary receives raw records. Downstream prompt/check code
receives frozen typed projections; it never receives the original dictionary.
No upstream evaluator is imported: it runs hidden and visible tests together.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import re
from typing import Any, Iterable

from pathlib import Path
from adaptcode.paths import ARTIFACTS

DATASET = ARTIFACTS / "gitchameleon" / "dataset.jsonl"
BUNDLE = ARTIFACTS / "gitchameleon" / "local_environment_bundle.json"

ADAPTER_VERSION = "gitchameleon-visible-v1"

PYTHON_PATCHES = {"3.7": "3.7.17", "3.9": "3.9.19", "3.10": "3.10.14"}


def digest(value: Any) -> str:
    text = json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _text(row: dict[str, Any], key: str, *, optional: bool = False) -> str:
    value = row.get(key)
    if optional and value is None:
        return ""
    if not isinstance(value, str) or (not optional and not value.strip()):
        raise ValueError(f"{key} must be {'an optional' if optional else 'a nonempty'} string")
    return value


@dataclass(frozen=True)
class Task:
    example_id: str
    problem: str
    starting_code: str
    python_version: str
    library: str
    version: str
    additional_dependencies: str = ""
    extra_dependencies: str = ""

    @property
    def task_id(self) -> str:
        return f"gitchameleon2/{self.example_id}"

    def environment(self) -> dict[str, str]:
        if self.python_version not in PYTHON_PATCHES:
            raise ValueError(f"unsupported Python version {self.python_version!r}; reserve this task explicitly")
        # Preserve both declarations. Do not execute these strings on the host.
        return {
            "python": PYTHON_PATCHES[self.python_version],
            "library": self.library,
            "version": self.version,
            "additional_dependencies": self.additional_dependencies,
            "extra_dependencies": self.extra_dependencies,
        }

    @property
    def environment_key(self) -> str:
        return digest(self.environment())


@dataclass(frozen=True)
class VisibleCase:
    task: Task
    test: str


def project_record(row: dict[str, Any]) -> VisibleCase:
    """Project only declared task fields and upstream's explicit visible `test`.

    `solution`, `docs`, solution API annotations and every other field are ignored,
    including unknown future fields. There is no fallback to a hidden test file.
    """
    example_id = _text(row, "example_id")
    if not re.fullmatch(r"0|[1-9][0-9]*", example_id):
        raise ValueError("example_id must be a canonical nonnegative integer string")
    task = Task(
        example_id=example_id,
        problem=_text(row, "problem"),
        starting_code=_text(row, "starting_code", optional=True),
        python_version=_text(row, "python_version"),
        library=_text(row, "library"),
        version=_text(row, "version"),
        additional_dependencies=_text(row, "additional_dependencies", optional=True),
        extra_dependencies=_text(row, "extra_dependencies", optional=True),
    )
    return VisibleCase(task, _text(row, "test"))


def project_records(rows: Iterable[dict[str, Any]]) -> list[VisibleCase]:
    out = [project_record(row) for row in rows]
    ids = [case.task.example_id for case in out]
    if len(ids) != len(set(ids)):
        raise ValueError("duplicate example_id in benchmark snapshot")
    return sorted(out, key=lambda case: int(case.task.example_id))


def _neutral(text: str) -> str:
    # Neutralize every standalone dotted numeric token, rather than only the
    # declared target version: a statement may mention a different/older version.
    # Decimal data can also match. Such conservative merges are reported for
    # review; this candidate rule does not establish complete family coverage.
    return " ".join(re.sub(r"(?<![\w.])\d+(?:\.\d+)+(?![\w.])", "<VERSION>", text).split())


DATASET_SHA256 = "978c7c581cad399989cb8399ec208ddd0edb6260ef576b3ce442aeaae455609e"

BUNDLE_SHA256 = "54e0a9080f3657fa88e07af70da44f76f9c3ba41d54058d7360d54d9044819e2"


def sha_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha_text(text: str) -> str:
    return sha_bytes(text.encode("utf-8"))


def file_sha(path: Path) -> str:
    return sha_bytes(Path(path).read_bytes())


def canonical(value) -> str:
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"))


def load_cases() -> dict:
    """Allowlisted projections (task text, starter, declarations, visible test) by example id."""

    if file_sha(DATASET) != DATASET_SHA256:
        raise ValueError("pinned GitChameleon dataset bytes changed")
    rows = (json.loads(line) for line in DATASET.read_text(encoding="utf-8").splitlines() if line.strip())
    return {case.task.example_id: case for case in project_records(rows)}


def bundle() -> dict:
    if file_sha(BUNDLE) != BUNDLE_SHA256:
        raise ValueError("F environment bundle changed")
    return {row["environment_key"]: row for row in json.loads(BUNDLE.read_text())["environments"]}


def evidence(row: dict, kind: str):
    """Read the pinned environment files from final/<environment_key>/ beside the private bundle."""
    item = row["evidence"][kind]
    key = row["environment_key"]
    relative = Path(item["path"])
    if not re.fullmatch(r"[0-9a-f]{64}", key) or relative.parent.name != key:
        raise ValueError("invalid environment evidence path")
    path = BUNDLE.parent / "final" / key / relative.name
    data = path.read_bytes()
    if sha_bytes(data) != item["sha256"]:
        raise ValueError(f"{kind} evidence changed for {row['environment_key']}")
    return data.decode("utf-8") if kind == "build_recipe" else json.loads(data)
