"""W part B's answer contract (preparation, not frozen): the complete-module contract of K's follow-up
(`adaptcode/service/contracts.py`, `complete_module_v1`, on `main` at `3d78528`), adapted to the abstention
control: the retrieved context of template v1 goes before the task, and no visible test is shown (evaluator:
public task text and a mechanical signature, no hidden assertions). Extraction is the service's rule
(`adaptcode/service/core.py` `extract_service_code`: the first ```python or unlabelled fence, unclosed fences
run to the end, otherwise the raw text). The scorer runs the extracted module, then the task's own tests.
"""
from __future__ import annotations

from adaptcode.prompt import CONTEXT_BLOCK, CONTEXT_HEADER

CONTRACT = "w_b_complete_module_v1"
# K's MODULE_SYSTEM without its last sentence, which is about visible tests that part B does not show.
SYSTEM = (
    "Solve the task as a complete, standalone Python 3.11 module using only the "
    "Python standard library. Include every required function definition and import, "
    "including imports used by annotations. Preserve the requested entry point and "
    "signature. No setup or starter code is pre-executed: include any required starter "
    "code in your answer. Return exactly one ```python fenced code block containing "
    "the entire module, without explanations or a test runner."
)


def messages(shown: str, units: list[dict]) -> list[dict[str, str]]:
    """The no-retrieval prompt when `units` is empty; otherwise the same context block as template v1."""
    user = ""
    if units:
        k = len(units)
        user = CONTEXT_HEADER + "\n\n".join(
            CONTEXT_BLOCK.format(i=i + 1, k=k, snippet=u["text"], source=u.get("source_url") or u["doc_id"])
            for i, u in enumerate(units)) + "\n\n"
    user += "Task:\n" + shown
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}]


def extract(raw: str) -> str:
    import re
    opening = re.search(r"^```[ \t]*(?:python)?[ \t]*\r?\n", raw, re.MULTILINE | re.IGNORECASE)
    if opening:
        body = raw[opening.end():]
        closing = re.search(r"^```[ \t]*\r?$", body, re.MULTILINE)
        if closing:
            body = body[:closing.start()]
    else:
        body = raw
    return body.strip("\r\n")


def program(module: str, test: str) -> str:
    """What the scorer runs: the answer's module, then the task's own tests (HumanEval: its `check` and a
    call on the entry point; MBPP: its imports and assertions)."""
    return module + "\n\n" + test
