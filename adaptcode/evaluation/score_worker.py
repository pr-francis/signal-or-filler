"""Self-contained Python 3.7+ worker, used only after committed final choices.

The host supplies exactly one selected module and one pinned official hidden
pytest file. No source dataset, solution, credentials, network or host mount.
"""
import hashlib
import json
import os
import subprocess
import sys

CONTRACT = "gitchameleon-hidden-score-worker-v1"


def main():
    request = json.loads(sys.stdin.buffer.read(2 * 1024 * 1024 + 1).decode())
    if (not isinstance(request, dict) or set(request) != {"example_id", "module", "hidden_pytest"}
            or not isinstance(request["example_id"], str) or not request["example_id"].isdigit()
            or any(not isinstance(request[k], str) for k in ("module", "hidden_pytest"))):
        raise ValueError("invalid sealed scorer input")
    os.chdir("/tmp")
    code_path = "sample_" + request["example_id"] + ".py"
    with open(code_path, "w", encoding="utf-8", newline="") as output:
        output.write(request["module"])
    with open("test_sample.py", "w", encoding="utf-8", newline="") as output:
        output.write(request["hidden_pytest"])
    environment = dict(os.environ)
    environment["PYTEST_DISABLE_PLUGIN_AUTOLOAD"] = "1"
    environment["PYTHONDONTWRITEBYTECODE"] = "1"
    environment["PYTHONPATH"] = "/tmp"
    result = {"contract": CONTRACT,
              "module_sha256": hashlib.sha256(request["module"].encode()).hexdigest(),
              "hidden_pytest_sha256": hashlib.sha256(request["hidden_pytest"].encode()).hexdigest()}
    # Match the audited upstream sample filename, pytest invocation and whole
    # directory collection. Suppress raw logs; scores never return to the model.
    try:
        with open(os.devnull, "wb") as sink:
            completed = subprocess.run([sys.executable, "-m", "pytest", "--disable-warnings", "-q", "/tmp"],
                                       stdout=sink, stderr=sink, env=environment, timeout=240)
        result.update(status="scored" if completed.returncode in (0, 1, 2) else "unavailable",
                      passed=completed.returncode == 0, exit_code=completed.returncode,
                      reason="pytest_exit")
    except subprocess.TimeoutExpired:
        result.update(status="scored", passed=False, exit_code=None, reason="task_timeout_240_seconds")
    print(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    main()
