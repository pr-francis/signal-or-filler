"""Sandbox tests. Skipped (not faked) when Docker or the image is unavailable."""
import pytest

from adaptcode.config import load_config
from adaptcode.sandbox.runner import classify, docker_available, image_exists, verify

CFG = load_config()
SB = dict(CFG["sandbox"])


@pytest.fixture(scope="module")
def needs_docker():
    if not (docker_available() and image_exists(SB["image"])):
        pytest.skip("Docker or sandbox image not available")


CTX = '''
import numpy as np
exec_context = r"""
import numpy as np
a = test_input
[insert]
"""
def test_execution(solution: str):
    code = exec_context.replace("[insert]", solution)
    env = {"test_input": np.array([[1, 2], [3, 4]])}
    exec(code, env)
    assert env["result"] == (2, 2)
def test_string(solution: str):
    assert "while" not in solution
'''


def test_classify_without_docker():
    assert classify(0, "") == (None, 1)
    assert classify(3, "ADAPTCODE_TIMEOUT") == ("Timeout", 0)
    tb = 'Traceback (most recent call last):\n  File "<test_program>", line 9, in test_string\nAssertionError\n'
    assert classify(1, tb) == ("SurfaceConstraintViolation", 1)
    tb2 = 'Traceback (most recent call last):\n  File "<string>", line 4, in <module>\nNameError: name \'x\' is not defined\n'
    assert classify(1, tb2) == ("NameError", 0)


@pytest.mark.integration
def test_pass_fail_and_surface_violation(needs_docker):
    assert verify("result = a.shape\n", CTX, SB)["passed"] == 1
    r = verify("result = a.size\n", CTX, SB)
    assert r["passed"] == 0 and r["error_type"] == "AssertionError" and r["exec_success"] == 1
    r = verify("result = undefined_name\n", CTX, SB)
    assert r["passed"] == 0 and r["error_type"] == "NameError" and r["exec_success"] == 0
    r = verify("i = 0\nwhile i < 1:\n    i += 1\nresult = a.shape\n", CTX, SB)
    assert r["passed"] == 0 and r["error_type"] == "SurfaceConstraintViolation"


@pytest.mark.integration
def test_hardening_network_and_readonly(needs_docker):
    r = verify("import socket\nsocket.create_connection(('1.1.1.1', 53), timeout=3)\n", None, SB)
    assert r["passed"] == 0
    r = verify("open('/opt/x', 'w').write('x')\n", None, SB)
    assert r["passed"] == 0 and r["error_type"] in ("OSError", "PermissionError")
    assert verify("open('/tmp/ok.txt', 'w').write('x')\nimport os\nassert os.getuid() == 10001\n", None, SB)["passed"] == 1


@pytest.mark.integration
def test_timeout(needs_docker):
    sb = dict(SB, timeout_s=2, hard_kill_s=30)
    r = verify("while True:\n    pass\n", None, sb)
    assert r["passed"] == 0 and r["error_type"] == "Timeout"
