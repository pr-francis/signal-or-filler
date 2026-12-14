"""Separate sealed scoring transport. Never imported by generation or feedback.

Only a verified final-choice stage may authorize reading official hidden bytes.
This transport receives a single pinned asset and exact selected answer.
"""
from __future__ import annotations

import json
from pathlib import Path
import subprocess
import time
import uuid

from adaptcode.evaluation.hashing import canonical, record_sha, sha
from adaptcode.evaluation.runner import _bounded_process, _OutputLimit, docker_arguments, remove_container


def score(job: dict, module: str, hidden_pytest: str) -> dict:
    if (sha(module) != job["module_sha256"] or not job["task_id"].startswith("gitchameleon2/")
            or not job["task_id"].split("/")[-1].isdigit()):
        raise ValueError("sealed job does not match the committed selected module")
    image = job["environment"]
    rc, out, err = _bounded_process(["docker", "image", "inspect", "--format", "{{.Id}}", image], b"", 20, 4096)
    if rc or err or out.decode().strip() != image:
        raise ValueError("frozen scorer image is unavailable")
    worker = Path(__file__).with_name("score_worker.py").read_text()
    request = {"example_id": job["task_id"].split("/")[-1], "module": module, "hidden_pytest": hidden_pytest}
    payload = canonical(request).encode()
    if len(payload) > 2 * 1024 * 1024:
        raise ValueError("sealed job exceeds the scorer input cap")
    name = "adaptcode-e-score-" + uuid.uuid4().hex
    started = time.monotonic()
    result = {"status": "unavailable", "passed": None, "reason": "scorer_transport"}
    try:
        rc, out, err = _bounded_process(docker_arguments(image, name, worker), payload, 250, 32768)
        if rc == 0 and not err:
            observed = json.loads(out)
            if (set(observed) == {"contract", "module_sha256", "hidden_pytest_sha256", "status", "passed", "exit_code", "reason"}
                    and observed["contract"] == "gitchameleon-hidden-score-worker-v1"
                    and observed["module_sha256"] == sha(module)
                    and observed["hidden_pytest_sha256"] == sha(hidden_pytest)
                    and observed["status"] in ("scored", "unavailable")
                    and type(observed["passed"]) is bool):
                result = observed
    except (OSError, ValueError, _OutputLimit, subprocess.TimeoutExpired):
        pass
    finally:
        if not remove_container(name):
            result = {"status": "unavailable", "passed": None, "reason": "scorer_cleanup_unavailable"}
    row = {**job, "worker_sha256": sha(worker), "hidden_pytest_sha256": sha(hidden_pytest),
           "result": result, "elapsed_ms": round((time.monotonic() - started) * 1000)}
    return {**row, "receipt_sha256": record_sha(row, "receipt_sha256")}
