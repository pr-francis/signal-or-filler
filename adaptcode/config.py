"""Configuration loading and the cache-key hashes of Tech Spec §6."""
from __future__ import annotations

import hashlib
import json
from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml

from adaptcode import paths

DEFAULT_CONFIG = paths.CONFIGS / "ds1000.yaml"

# Spec §2 arm table. arm 7 (Concatenate-All) is not built in the demo.
ARMS: list[dict[str, Any]] = [
    {"arm_id": 0, "source": "none", "top_k": 0},
    {"arm_id": 1, "source": "docs", "top_k": 1},
    {"arm_id": 2, "source": "docs", "top_k": 5},
    {"arm_id": 3, "source": "stackoverflow", "top_k": 1},
    {"arm_id": 4, "source": "stackoverflow", "top_k": 5},
    {"arm_id": 5, "source": "github", "top_k": 1},
    {"arm_id": 6, "source": "github", "top_k": 5},
]
N_ARMS = len(ARMS)
SOURCES = ["docs", "stackoverflow", "github"]


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


@lru_cache(maxsize=8)
def _load(path: str) -> dict[str, Any]:
    with open(path, encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def load_config(path: str | Path | None = None) -> dict[str, Any]:
    return _load(str(Path(path) if path else DEFAULT_CONFIG))


def resolve(cfg: dict[str, Any], key: str) -> Path:
    """Resolve a paths.* entry relative to the project root."""
    p = Path(cfg["paths"][key])
    return p if p.is_absolute() else paths.ROOT / p


def config_hash(cfg: dict[str, Any]) -> str:
    return sha256_text(json.dumps(cfg, sort_keys=True))


def decode_params(cfg: dict[str, Any]) -> dict[str, Any]:
    m = cfg["model"]
    return {"temperature": m["temperature"], "top_p": m["top_p"],
            "max_tokens": m["max_tokens"], "stop": list(m["stop"])}


def decode_hash(cfg: dict[str, Any]) -> str:
    """sha256 over decoding params + the three frozen pipeline items (spec §6)."""
    from adaptcode.prompt import template_sha  # local import: avoids a cycle

    p = cfg["pipeline"]
    payload = dict(decode_params(cfg))
    payload.update({
        "template_sha": template_sha(),
        "truncation": p["truncation"],
        "extraction_rule_version": p["extraction_rule_version"],
    })
    return sha256_text(json.dumps(payload, sort_keys=True))


def prompt_hash(model_id: str, dhash: str, full_prompt_text: str) -> str:
    return sha256_text(model_id + "‖" + dhash + "‖" + full_prompt_text)


def model_identity(cfg: dict[str, Any]) -> dict[str, Any] | None:
    """The pinned build of a config whose model section names its revisions (experiment F), else None.
    `provider_version` is the string the Colab notebook writes for that build."""
    m = cfg["model"]
    if "revision" not in m:
        return None
    pv = f"{m['engine'].replace('==', '-')}/{m['hf_repo']}@{m['revision'][:12]}"
    if m["tokenizer"] != m["hf_repo"]:
        pv += f"+tokenizer/{m['tokenizer']}@{m['tokenizer_revision'][:12]}"
    return {"model_id": m["id"], "hf_repo": m["hf_repo"], "revision": m["revision"], "tokenizer": m["tokenizer"],
            "tokenizer_revision": m["tokenizer_revision"], "chat_template_sha256": m["chat_template_sha256"],
            "engine": m["engine"], "provider_version": pv, "load": dict(m["load"])}


def notebook_require(model: dict[str, Any]) -> dict[str, Any]:
    """What every prompt row asks the notebook to load. The B/C rows pinned only the revision and engine
    (the notebook's default model); a config-pinned build also names its model, tokenizer and settings."""
    if "tokenizer_revision" not in model:
        return {"revision": model["revision"], "engine": model["engine"]}
    return {"model": model["hf_repo"], **{k: model[k] for k in ("revision", "tokenizer", "tokenizer_revision",
                                                                  "chat_template_sha256", "engine", "load")}}
