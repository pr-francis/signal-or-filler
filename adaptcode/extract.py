"""Code-extraction rule v2 (Tech Spec §8.2).

1. Take the first fenced code block if one exists (an unterminated fence, as produced by the
   "```\\n\\n" stop sequence, runs to the end of the reply); else the full reply text.
2. Strip fence markers and the language tag.
3. Apply DS-1000's own answer post-processing (test_ds1000.py `postprocess`): cut at
   `</code>` / `\\nEND SOLUTION`, remove `<code>`.
4. Drop lines that duplicate a line of the prompt's code context verbatim (ignoring trailing
   whitespace), so the completion does not overwrite the harness's test inputs with the prompt's
   examples. "Code context" = the setup block the prompt hands over (see prompt_code_context);
   prose/example code elsewhere in the question is not used, because reference solutions
   legitimately repeat it.
   Lines without any word character (e.g. a lone ")") are kept.
   Import statements are kept: re-importing is harmless, and the harness's exec_context does
   not always repeat the prompt's imports (dropping them broke reference solutions).
   v2: step 4 is skipped when the code context clears the figure (`plt.clf()`). Those are
   "copy the previous plot and change it" tasks: the answer has to redraw the plot, so the
   repeated lines are needed (v1 broke Matplotlib q47 and q64 this way).
   v2 also returns no trailing newline, like DS-1000's reference answers: some harnesses append
   to the last line (TensorFlow q35 has `[insert].numpy()`).
The result is the body for the harness's `[insert]` slot.

Candidate v3 step (not part of the frozen v2 pipeline; used by `analysis/indent_rule.py`):
5. In function-style prompts (the setup ends inside `def f(...):`), an answer whose first code line
   (comments skipped) is not indented is indented by the body's indentation, as DS-1000's reference answers are. The
   harness puts `[insert]` right under the `def` line, so an unindented body never compiles.
"""
from __future__ import annotations

import re

RULE_VERSION = "v2"
_WORD_RE = re.compile(r"\w")          # bracket-only lines such as ")" are never dropped
_IMPORT_RE = re.compile(r"^\s*(?:import\s|from\s+[\w\.]+\s+import\s)")
_FENCE_RE =re.compile(r"```[ \t]*([\w+\-.]*)[ \t]*\n(.*?)(?:```|\Z)", re.DOTALL)


def ds1000_postprocess(code: str) -> str:
    code = code.split("</code>")[0]
    code = code.replace("```python", "")
    code = code.split("```")[0]
    code = code.split("\nEND SOLUTION")[0]
    code = code.replace("<code>", "")
    return code


_CODE_BLOCK_RE = re.compile(r"<code>\n?(.*?)</code>", re.DOTALL)


def prompt_code_context(prompt: str) -> str:
    """The setup code the prompt gives: its last closed <code>...</code> block (DS-1000 'A:'
    section), else everything before '# SOLUTION START' (Matplotlib-style prompts), else ''."""
    prompt = prompt or ""
    tail = prompt.rsplit("<code>", 1)[-1] if "<code>" in prompt else ""
    if tail.strip() and "</code>" not in tail:     # function-style prompt: unclosed setup block
        return tail
    blocks = _CODE_BLOCK_RE.findall(prompt)
    if blocks:
        return blocks[-1]
    if "# SOLUTION START" in (prompt or ""):
        return prompt.split("# SOLUTION START")[0]
    return ""


def is_function_style(prompt: str) -> bool:
    """The setup block is left open inside a function definition (DS-1000 'def f(...):' tasks)."""
    tail = (prompt or "").rsplit("<code>", 1)[-1] if "<code>" in (prompt or "") else ""
    return "</code>" not in tail and re.search(r"^\s*def \w+\(", tail, re.M) is not None


def indent_function_body(code: str, prompt: str) -> str:
    """Step 5 (candidate v3): indent an unindented answer to a function-style prompt."""
    if not code.strip() or not is_function_style(prompt):
        return code
    first = next((ln for ln in code.splitlines() if ln.strip() and not ln.lstrip().startswith("#")), "")
    if not first or first[:1] in (" ", "\t"):
        return code
    body = [ln for ln in prompt_code_context(prompt).splitlines() if ln.strip()][-1]
    pad = body[:len(body) - len(body.lstrip())] or "    "
    return "\n".join(pad + ln if ln.strip() else ln for ln in code.splitlines())


def extract_code(raw: str, prompt: str = "") -> str:
    raw = raw or ""
    m = _FENCE_RE.search(raw)
    body = m.group(2) if m else raw
    body = ds1000_postprocess(body)
    context = prompt_code_context(prompt)
    redraw = "plt.clf()" in context
    prompt_lines = set() if redraw else {ln.rstrip() for ln in context.splitlines() if ln.strip()}
    kept = [ln for ln in body.splitlines()
            if not (_WORD_RE.search(ln) and ln.rstrip() in prompt_lines and not _IMPORT_RE.match(ln))]
    while kept and not kept[0].strip():
        kept.pop(0)
    while kept and not kept[-1].strip():
        kept.pop()
    return "\n".join(kept)
