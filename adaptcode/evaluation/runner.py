"""Bounded subprocesses and isolated Python containers."""

from __future__ import annotations

import os
import selectors
import subprocess
import time

MAX_OUTPUT_BYTES = 32768


class _OutputLimit(Exception):
    pass


def _bounded_process(
    argv: list[str], payload: bytes, timeout: float, output_limit: int = MAX_OUTPUT_BYTES
) -> tuple[int, bytes, bytes]:
    """Drain both pipes with an aggregate cap; never buffer arbitrary job output."""
    process = subprocess.Popen(argv, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    deadline = time.monotonic() + timeout
    outputs = {"stdout": bytearray(), "stderr": bytearray()}
    offset = 0
    selector = selectors.DefaultSelector()
    try:
        for stream, kind, events in (
            (process.stdin, "stdin", selectors.EVENT_WRITE),
            (process.stdout, "stdout", selectors.EVENT_READ),
            (process.stderr, "stderr", selectors.EVENT_READ),
        ):
            os.set_blocking(stream.fileno(), False)
            selector.register(stream, events, kind)
        while selector.get_map():
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise subprocess.TimeoutExpired(argv, timeout)
            for key, _ in selector.select(min(remaining, 0.1)):
                stream, kind = key.fileobj, key.data
                if kind == "stdin":
                    try:
                        offset += os.write(stream.fileno(), payload[offset : offset + 65536])
                    except BlockingIOError:
                        continue
                    except BrokenPipeError:
                        offset = len(payload)
                    if offset >= len(payload):
                        selector.unregister(stream)
                        stream.close()
                else:
                    try:
                        chunk = os.read(stream.fileno(), 4096)
                    except BlockingIOError:
                        continue
                    if not chunk:
                        selector.unregister(stream)
                        stream.close()
                    else:
                        outputs[kind].extend(chunk)
                        if sum(len(value) for value in outputs.values()) > output_limit:
                            raise _OutputLimit("runner output limit exceeded")
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise subprocess.TimeoutExpired(argv, timeout)
        return process.wait(timeout=remaining), bytes(outputs["stdout"]), bytes(outputs["stderr"])
    finally:
        selector.close()
        if process.poll() is None:
            process.kill()
            process.wait(timeout=5)
        for stream in (process.stdin, process.stdout, process.stderr):
            if not stream.closed:
                stream.close()


def docker_arguments(image: str, name: str, worker: str) -> list[str]:
    """Use argument vectors throughout: no shell, source paths or mounted assets."""
    return [
        "docker",
        "run",
        "--rm",
        "--pull",
        "never",
        "--interactive",
        "--name",
        name,
        "--network",
        "none",
        "--cpus",
        "1",
        "--memory",
        "2g",
        "--memory-swap",
        "2g",
        "--pids-limit",
        "256",
        "--read-only",
        "--tmpfs",
        "/tmp:rw,nosuid,nodev,noexec,size=512m",
        "--user",
        "10001:10001",
        "--cap-drop",
        "ALL",
        "--security-opt",
        "no-new-privileges:true",
        "--log-driver",
        "none",
        "--workdir",
        "/tmp",
        "--entrypoint",
        "python",
        image,
        "-c",
        worker,
    ]


def remove_container(name: str, *, process=None) -> bool:
    """Stop our exact container immediately, then establish removal on either engine."""
    try:
        process = process or _bounded_process
        # Some Docker-compatible engines apply their stop grace during forced
        # removal. An explicit SIGKILL avoids extending task execution into it.
        process(["docker", "kill", "--signal", "KILL", name], b"", 5, 4096)
        rc, _, err = process(["docker", "rm", "--force", name], b"", 20, 4096)
        missing = name.encode() in err and b"no such container" in err.lower()
        return rc == 0 or rc == 1 and missing
    except (OSError, subprocess.TimeoutExpired, _OutputLimit):
        return False
