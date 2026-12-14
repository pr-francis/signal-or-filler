"""GitChameleon task formatting and module extraction."""

from __future__ import annotations

import re
from typing import Protocol

TEMPLATE_VERSION = "gitchameleon-module-prompt-v1"
EXTRACTION_VERSION = "gitchameleon-module-extraction-v1"

ACCEPTED_MODULE_VERSION = "raw-on-extraction-error-v1"


class TaskInput(Protocol):
    example_id: str
    problem: str
    starting_code: str
    python_version: str
    library: str
    version: str
    additional_dependencies: str
    extra_dependencies: str


SYSTEM = (
    "You are an expert Python programmer. Solve the task for the declared Python and library "
    "versions. Reply with exactly one ```python fenced code block containing the complete executable "
    "Python module, including needed imports and function definitions. Complete the starter code "
    "and preserve its required interface. Do not include explanations."
)

_FENCES = re.compile(
    r"^[ \t]*```[ \t]*([^\r\n`]*)\r?\n(.*?)(?:^[ \t]*```[ \t]*\r?$|\Z)",
    re.MULTILINE | re.DOTALL,
)


def baseline_messages(task: TaskInput) -> list[dict[str, str]]:
    """Read the explicit public task fields; tests and annotations are not inputs."""
    dependencies = [f"Python: {task.python_version}", f"Library: {task.library}=={task.version}"]
    if task.additional_dependencies:
        dependencies.append(f"Additional dependencies: {task.additional_dependencies}")
    if task.extra_dependencies:
        dependencies.append(f"Extra dependencies: {task.extra_dependencies}")
    user = (
        "Declared environment:\n"
        + "\n".join(dependencies)
        + "\n\nTask:\n"
        + task.problem
        + "\n\nStarter code:\n```python\n"
        + task.starting_code
        + "\n```"
    )
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}]


def extract_module(raw: str) -> str:
    """First Python/unlabelled fence, else raw code, with no code-line rewriting.

    An unclosed qualifying fence runs to the end of the answer. A response containing
    only fences for other languages is rejected rather than treating their contents
    as Python. Imports, repeated starter lines and indentation are preserved.
    """
    if not isinstance(raw, str):
        raise TypeError("the model response must be text")
    found_fence = False
    for match in _FENCES.finditer(raw):
        found_fence = True
        language = match.group(1).strip().lower()
        if language in ("", "python", "py"):
            return match.group(2).strip("\r\n")
    if found_fence:
        raise ValueError("the response has no Python or unlabelled code fence")
    return raw.strip("\r\n")


def accepted_module(raw: str) -> tuple[str, str | None]:
    """Accept the first text response, preserving raw bytes on format failure.

    A wrong-language fenced response is an answer, not an infrastructure retry.
    Its unchanged markers remain in the selected module and naturally reach the
    inherited syntax check. Strict extract_module remains available for legacy
    callers; production records explicitly select this acceptance contract.
    """
    try:
        return extract_module(raw), None
    except ValueError as error:
        return raw, str(error)
