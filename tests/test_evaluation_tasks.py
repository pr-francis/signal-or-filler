"""Allowlisted task projections, environment identity and full-module prompts."""
from dataclasses import dataclass, replace

import pytest

from adaptcode.evaluation.gitchameleon import project_record, project_records
from adaptcode.evaluation.conversation import baseline_messages, extract_module


def record(**changes):
    row = {"example_id": "9001", "problem": "Using fixture 1.0, return twice the input.",
           "starting_code": "def double(value):\n    pass", "python_version": "3.10",
           "library": "fixture", "version": "1.0", "additional_dependencies": None,
           "test": "assert double(3) == 6", "solution": "SEALED_REFERENCE",
           "docs": ["SEALED_DOC_PAGE"], "solution_api_call": "SEALED_API",
           "hidden_test": "raise RuntimeError('SEALED_HIDDEN')"}
    return row | changes


def test_sealed_content_cannot_change_the_task_or_prompt():
    a = project_record(record())
    # Arbitrary objects, not just strings: sealed fields must not even be serialized.
    b = project_record(record(solution=object(), docs=object(), hidden_test=object(),
                              solution_api_call=object(), api_calls=object(), future_field=object()))
    assert a == b
    assert baseline_messages(a.task) == baseline_messages(b.task)
    assert "SEALED" not in str(a)


def test_environment_identity_includes_both_dependency_fields_and_python_patch():
    task = project_record(record()).task
    assert task.environment()["python"] == "3.10.14"
    assert task.environment_key != replace(task, additional_dependencies="fixture-dep==1").environment_key
    assert task.environment_key != replace(task, extra_dependencies="fixture-dep==1").environment_key
    assert task.environment_key != replace(task, python_version="3.9").environment_key


def test_missing_visible_test_never_falls_back_to_a_reference_or_hidden_test():
    row = record()
    del row["test"]
    with pytest.raises(ValueError, match="test"):
        project_record(row)


def test_unsupported_environment_and_duplicate_ids_are_explicit():
    case = project_record(record(python_version="9.9"))
    with pytest.raises(ValueError, match="unsupported Python"):
        case.task.environment()
    with pytest.raises(ValueError, match="duplicate"):
        project_records([record(), record()])
    with pytest.raises(ValueError, match="example_id"):
        project_record(record(example_id="../1"))


@dataclass(frozen=True)
class PublicFixture:
    example_id: str = "synthetic"
    problem: str = "Return twice the supplied value."
    starting_code: str = "import math\n\ndef double(value):\n    pass"
    python_version: str = "3.10"
    library: str = "fixture"
    version: str = "1.0"
    additional_dependencies: str = "example==2.0"
    extra_dependencies: str = "extra==3.0"
    # Deliberate extra attributes prove the prompt does not serialize its input.
    test: str = "VISIBLE_TEST_SENTINEL"
    solution: str = "SEALED_SOLUTION_SENTINEL"
    docs: str = "SEALED_DOCS_SENTINEL"
    api_calls: str = "SEALED_API_SENTINEL"


def test_prompt_reads_only_public_fields_and_declares_full_module():
    task = PublicFixture()
    messages = baseline_messages(task)
    text = "\n".join(m["content"] for m in messages)
    for value in (task.python_version, task.library, task.version, task.problem, task.starting_code,
                  task.additional_dependencies, task.extra_dependencies):
        assert value in text
    assert "complete executable Python module" in text
    assert "SENTINEL" not in text
    altered = PublicFixture(solution="different secret", test="different test", docs="different docs",
                            api_calls="different annotation")
    assert baseline_messages(altered) == messages


@pytest.mark.parametrize("wrapper", ["```python\n{}\n```", "```\n{}\n```", "```py\n{}\n```", "{}",
                                    "```python\n{}"])
def test_extraction_preserves_imports_starter_lines_and_indentation(wrapper):
    code = "import math\n\ndef double(value):\n    return value * 2"
    assert extract_module(wrapper.format(code)) == code


def test_extraction_keeps_ds1000_like_text_and_first_python_block():
    code = "value = '<code>literal</code>'\n# END SOLUTION\nprint(value)"
    assert extract_module(f"Explanation.\n```python\n{code}\n```\n```python\nwrong = 1\n```") == code
    assert extract_module("```json\n{}\n```\n```python\nanswer = 2\n```") == "answer = 2"
    with pytest.raises(ValueError, match="no Python"):
        extract_module("```javascript\nlet answer = 2;\n```")
    with pytest.raises(TypeError):
        extract_module(None)
