"""L3 grounding verifier: one fresh, hardened Docker container per execution (cold path, §8.1).

Contract: verify(...) -> {passed, exec_success, error_type, exec_ms, stderr_tail}. Never raises.
"""
from __future__ import annotations

import re
import shutil
import subprocess
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Callable, Iterable

from adaptcode.ds1000 import build_test_program

SANDBOX_DIR = Path(__file__).resolve().parent
_EXC_RE = re.compile(r"^([A-Za-z_][\w\.]*(?:Error|Exception|Exit|Interrupt|Warning)|AssertionError|StopIteration)\b")
INFRA = "InfraError"


def docker_available() -> bool:
    if not shutil.which("docker"):
        return False
    try:
        return subprocess.run(["docker", "info"], capture_output=True, timeout=20).returncode == 0
    except Exception:
        return False


def image_exists(image: str) -> bool:
    try:
        return subprocess.run(["docker", "image", "inspect", image], capture_output=True,
                              timeout=20).returncode == 0
    except Exception:
        return False


def image_identity(image: str) -> str:
    """'<tag>@<image id>', stored with every execution so a verdict names the environment that gave it."""
    try:
        iid = subprocess.run(["docker", "image", "inspect", "--format", "{{.Id}}", image], capture_output=True,
                             text=True, timeout=20).stdout.strip()
    except Exception:
        iid = ""
    return f"{image}@{iid or 'unknown'}"


def build_image(image: str) -> int:
    return subprocess.run(["docker", "build", "-t", image, str(SANDBOX_DIR)]).returncode


def docker_cmd(sb: dict[str, Any], name: str) -> list[str]:
    return [
        "docker", "run", "--rm", "-i", "--name", name,
        "--network", "none",
        "--cpus", str(sb["cpus"]),
        "--memory", str(sb["memory"]), "--memory-swap", str(sb["memory"]),
        "--pids-limit", str(sb["pids_limit"]),
        "--read-only", "--tmpfs", "/tmp:rw,exec,size=512m",
        "--user", "10001:10001",
        "--cap-drop", "ALL", "--security-opt", "no-new-privileges",
        "-e", f"ADAPTCODE_TIMEOUT={sb['timeout_s']}",
        sb["image"],
    ]


def classify(returncode: int, stderr: str) -> tuple[str | None, int]:
    """-> (error_type, exec_success)."""
    if returncode == 0:
        return None, 1
    if returncode == 3 or "ADAPTCODE_TIMEOUT" in stderr:
        return "Timeout", 0
    if returncode == 137:
        return "OOMKilled", 0
    if returncode == 125:
        return INFRA, 0
    lines = [ln for ln in stderr.strip().splitlines() if ln.strip()]
    exc = None
    for ln in reversed(lines):
        m = _EXC_RE.match(ln.strip())
        if m:
            exc = m.group(1).split(".")[-1]
            break
    if exc == "AssertionError" and re.search(r"line \d+, in test_string", stderr):
        return "SurfaceConstraintViolation", 1
    if exc == "AssertionError" and re.search(r"line \d+, in (test_execution|exec_test)\n", stderr) \
            and not re.search(r'File "<string>"', stderr):
        return "AssertionError", 1         # code ran; the harness's correctness check failed
    return exc or f"ExitCode{returncode}", 0


def run_program(program: str, sb: dict[str, Any]) -> dict[str, Any]:
    name = f"adaptcode-{uuid.uuid4().hex[:12]}"
    t0 = time.perf_counter()
    try:
        proc = subprocess.run(docker_cmd(sb, name), input=program.encode("utf-8"),
                              capture_output=True, timeout=sb["hard_kill_s"])
        rc, stderr = proc.returncode, proc.stderr.decode("utf-8", "replace")
    except subprocess.TimeoutExpired:
        subprocess.run(["docker", "kill", name], capture_output=True)
        rc, stderr = 3, "ADAPTCODE_TIMEOUT (hard kill)"
    except Exception as e:  # docker missing, etc.
        return {"passed": 0, "exec_success": 0, "error_type": INFRA,
                "exec_ms": (time.perf_counter() - t0) * 1000, "stderr_tail": repr(e)[-2000:]}
    err, ok = classify(rc, stderr)
    return {"passed": int(rc == 0), "exec_success": ok, "error_type": err,
            "exec_ms": (time.perf_counter() - t0) * 1000, "stderr_tail": stderr[-2000:]}


def verify(code: str, test_code: str | None, sb: dict[str, Any]) -> dict[str, Any]:
    """Official DS-1000 verdict when test_code is given; otherwise just execute the code."""
    try:
        program = build_test_program(test_code, code) if test_code else code
        return run_program(program, sb)
    except Exception as e:
        return {"passed": 0, "exec_success": 0, "error_type": INFRA, "exec_ms": 0.0,
                "stderr_tail": repr(e)[-2000:]}


def verify_many(jobs: Iterable[tuple[Any, str, str | None]], sb: dict[str, Any], slots: int,
                on_result: Callable[[Any, dict[str, Any]], None]) -> None:
    """jobs: (key, code, test_code). `on_result` is called from the main thread."""
    with ThreadPoolExecutor(max_workers=max(1, slots)) as ex:
        futs = {ex.submit(verify, code, test, sb): key for key, code, test in jobs}
        from concurrent.futures import as_completed
        for f in as_completed(futs):
            on_result(futs[f], f.result())
