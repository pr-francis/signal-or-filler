import pytest

from adaptcode.config import decode_hash, load_config, prompt_hash
from adaptcode.extract import extract_code, indent_function_body
from adaptcode.prompt import build_messages, full_prompt_text, per_snippet_budget, truncate_snippets


class WsTokenizer:
    """Whitespace 'tokenizer' with the encode/decode surface the truncation code uses."""

    def encode(self, text, add_special_tokens=False):
        return text.split()

    def decode(self, ids):
        return " ".join(ids)


def test_snippet_budget_matches_spec():
    assert per_snippet_budget(0) == 0
    assert per_snippet_budget(1) == 512
    assert per_snippet_budget(5) == 512            # 5 x 512 = 2560 <= 2600
    assert per_snippet_budget(6) == 433            # Concatenate-All: floor(2600 / 6)


def test_truncation_caps_each_snippet_and_total():
    tok = WsTokenizer()
    snips = [{"doc_id": f"d{i}", "text": "w " * 900} for i in range(5)]
    out, total = truncate_snippets(snips, tok)
    assert all(s["n_tokens"] == 512 for s in out) and total == 2560
    out6, total6 = truncate_snippets(snips + [snips[0]], tok)
    assert all(s["n_tokens"] == 433 for s in out6) and total6 <= 2600
    short, t = truncate_snippets([{"doc_id": "x", "text": "a b c"}], tok)
    assert short[0]["text"] == "a b c" and t == 3


@pytest.mark.integration
def test_truncation_with_qwen_tokenizer():
    try:
        from adaptcode.prompt import model_tokenizer
        tok = model_tokenizer(load_config())
    except Exception as e:  # offline
        pytest.skip(f"Qwen tokenizer unavailable: {e}")
    text = "df.groupby('a').agg({'b': 'sum'}) " * 400
    out, total = truncate_snippets([{"doc_id": "x", "text": text}] * 5, tok)
    assert total <= 2600
    assert all(len(tok.encode(s["text"], add_special_tokens=False)) <= 514 for s in out)


def test_template_arm0_has_no_context_block():
    m0 = build_messages("Problem text", [])
    assert m0[0]["role"] == "system" and "Retrieved context" not in m0[1]["content"]
    m2 = build_messages("Problem text", [{"doc_id": "pandas.merge", "text": "merge docs", "source_url": "pandas.merge"},
                                         {"doc_id": "7", "text": "so post", "source_url": "https://stackoverflow.com/q/7"}])
    u = m2[1]["content"]
    assert "[Retrieved context 1/2: merge docs (source: pandas.merge)]" in u
    assert "(source: https://stackoverflow.com/q/7)]" in u
    assert u.endswith("Problem:\nProblem text")


def test_hashes_are_deterministic_and_sensitive():
    cfg = load_config()
    dh = decode_hash(cfg)
    assert dh == decode_hash(cfg) and len(dh) == 64
    t = full_prompt_text(build_messages("p", []))
    assert prompt_hash("m", dh, t) == prompt_hash("m", dh, t)
    assert prompt_hash("m", dh, t) != prompt_hash("m2", dh, t)


PROMPT = """Problem:
How do I get the dimensions of an array?
A:
<code>
import numpy as np
a = np.array([[1,2],[3,4]])
</code>
result = ... # put solution in this variable
BEGIN SOLUTION
<code>
"""


def test_extract_first_fenced_block():
    raw = "Here you go:\n```python\nresult = a.shape\n```\nAnd another:\n```python\nprint(1)\n```"
    assert extract_code(raw, PROMPT) == "result = a.shape"


def test_extract_unterminated_fence_from_stop_sequence():
    raw = "```python\nimport numpy as np\na = np.array([[1,2],[3,4]])\nresult = a.shape"
    # prompt lines are dropped so the harness's test input is not overwritten; imports stay
    assert extract_code(raw, PROMPT) == "import numpy as np\nresult = a.shape"


def test_extract_no_fence_and_ds1000_tags():
    raw = "result = a.shape\n</code>\nEND SOLUTION\nexplanation"
    assert extract_code(raw, PROMPT) == "result = a.shape"
    assert extract_code("<code>\nresult = a.shape\nEND SOLUTION", PROMPT) == "result = a.shape"


def test_extract_function_body_keeps_indentation():
    prompt = ("Problem:\nTranspose it, e.g. f(df=x) for `x = 1`\nA:\n<code>\nimport pandas as pd\n"
              "example_df = pd.DataFrame({'a': [1]})\ndef f(df=example_df):\n"
              "    # return the solution in this function\n    ### BEGIN SOLUTION")
    raw = "```python\ndef f(df=example_df):\n    result = df.T\n    return result\n```"
    assert extract_code(raw, prompt) == "    result = df.T\n    return result"


def test_indent_function_body():
    prompt = ("Problem:\nRaise to a power\nA:\n<code>\nimport numpy as np\ndef f(a, power=5):\n"
              "    # return the solution in this function\n    ### BEGIN SOLUTION")
    assert indent_function_body("result = a ** power\n\nreturn result", prompt) == \
        "    result = a ** power\n\n    return result"
    assert indent_function_body("    return a ** power", prompt) == "    return a ** power"
    # not a function-style prompt: unchanged
    assert indent_function_body("result = a ** 2", "A:\n<code>\nimport numpy as np\n</code>\nBEGIN SOLUTION\n<code>") \
        == "result = a ** 2"


def test_lines_outside_the_setup_block_are_kept():
    prompt = ("Problem:\nMy attempt:\nregressor = Ridge()\nfails.\nA:\n<code>\nimport numpy as np\nX = load_data()\n"
              "</code>\nregressor = ... # put solution in this variable\nBEGIN SOLUTION\n<code>\n")
    raw = "```python\nX = load_data()\nregressor = Ridge()\n```"
    assert extract_code(raw, prompt) == "regressor = Ridge()"


def test_redraw_tasks_keep_repeated_lines():
    # setup ends with plt.clf(), so the answer must redraw the plot (Matplotlib q47 / q64)
    prompt = ("import matplotlib.pyplot as plt\n\nfig, ax = plt.subplots()\nax.plot([1, 2])\nplt.show()\n"
              "plt.clf()\n\n# Copy the previous plot but add a grid\n# SOLUTION START\n")
    raw = "```python\nfig, ax = plt.subplots()\nax.plot([1, 2])\nax.grid()\n```"
    assert extract_code(raw, prompt) == "fig, ax = plt.subplots()\nax.plot([1, 2])\nax.grid()"


def test_extract_empty():
    assert extract_code("", PROMPT) == ""
