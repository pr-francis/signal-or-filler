"""Stable checksums for local inputs and evaluation records."""

import hashlib
import json
from pathlib import Path
from typing import Any


def file_sha(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def canonical(value: Any) -> str:
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def sha(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def record_sha(record: dict[str, Any], field: str) -> str:
    """Identity of a record excluding its own checksum field."""
    return sha(canonical({key: value for key, value in record.items() if key != field}))
