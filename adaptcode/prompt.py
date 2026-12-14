"""Prompt template v1, snippet truncation (Tech Spec §8.2) and prompt building."""
from __future__ import annotations

import json
from functools import lru_cache
from typing import Any

from adaptcode.config import sha256_text

SYSTEM_PROMPT = (
    "You are an expert Python data-science programmer. Solve the problem below. "
    "Reply with exactly one ```python fenced code block containing only the code that goes "
    "where the solution belongs (right after 'BEGIN SOLUTION' or '# SOLUTION START'). "
    "Do not repeat the setup code that is already given, do not print or plot anything unless "
    "asked, and do not add explanations."
)
CONTEXT_HEADER = "The following retrieved context may help. It may also be irrelevant.\n\n"
CONTEXT_BLOCK = "[Retrieved context {i}/{k}: {snippet} (source: {source})]"
PROBLEM_HEADER = "Problem:\n"


def template_sha() -> str:
    return sha256_text("\x1f".join([SYSTEM_PROMPT, CONTEXT_HEADER, CONTEXT_BLOCK, PROBLEM_HEADER, "v1"]))


@lru_cache(maxsize=2)
def get_tokenizer(name: str, revision: str | None = None):
    import os
    os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")   # tokenizer only; silence the no-torch notice
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(name, revision=revision)


def model_tokenizer(cfg: dict[str, Any]):
    """The config's tokenizer, at its pinned revision when the config names one."""
    m = cfg["model"]
    return get_tokenizer(m["tokenizer"], m["tokenizer_revision"]) if "tokenizer_revision" in m \
        else get_tokenizer(m["tokenizer"])


def per_snippet_budget(k: int, snippet_max: int = 512, context_max: int = 2600) -> int:
    """Each snippet <= 512 tokens; when k*512 exceeds the cap every snippet gets floor(cap/k)."""
    if k <= 0:
        return 0
    return snippet_max if k * snippet_max <= context_max else context_max // k


def truncate_tokens(text: str, max_tokens: int, tokenizer) -> tuple[str, int]:
    ids = tokenizer.encode(text, add_special_tokens=False)
    if len(ids) <= max_tokens:
        return text, len(ids)
    return tokenizer.decode(ids[:max_tokens]), max_tokens


def truncate_snippets(snippets: list[dict[str, Any]], tokenizer, snippet_max: int = 512,
                      context_max: int = 2600) -> tuple[list[dict[str, Any]], int]:
    budget = per_snippet_budget(len(snippets), snippet_max, context_max)
    out, total = [], 0
    for s in snippets:
        text, n = truncate_tokens(s["text"], budget, tokenizer)
        out.append({**s, "text": text, "n_tokens": n})
        total += n
    assert total <= context_max
    return out, total


def build_messages(problem_prompt: str, snippets: list[dict[str, Any]]) -> list[dict[str, str]]:
    """One template for all arms; arm 0 (no snippets) omits the context block entirely."""
    user = ""
    if snippets:
        k = len(snippets)
        blocks = [CONTEXT_BLOCK.format(i=i + 1, k=k, snippet=s["text"], source=s.get("source_url") or s["doc_id"])
                  for i, s in enumerate(snippets)]
        user = CONTEXT_HEADER + "\n\n".join(blocks) + "\n\n"
    user += PROBLEM_HEADER + problem_prompt
    return [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user}]


def full_prompt_text(messages: list[dict[str, str]]) -> str:
    return json.dumps(messages, ensure_ascii=False, sort_keys=True)
