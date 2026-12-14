"""Offline checks of the local environment probes and cleanup."""
import json
import subprocess

import pytest

from adaptcode.evaluation import environments as backend

IMAGE = "sha256:" + "a" * 64


def isolation():
    return {"python": "3.7.17", "uid": 10001, "gid": 10001, "memory_max": 2 * 1024**3,
            "swap_max": 0, "pids_max": 256, "cpu_quota": 100000, "cpu_period": 100000, "cap_eff": "0000000000000000",
            "no_new_privs": "1", "root_readonly": True, "interfaces": ["lo"], "external_network_blocked": True,
            "tmpfs_mount": ["tmpfs /tmp tmpfs rw,nosuid,nodev,noexec,relatime,size=524288k 0 0"]}


@pytest.mark.parametrize("change", [{"memory_max": "max"}, {"swap_max": 1024}, {"pids_max": 1024}, {"cpu_quota": 200000},
    {"cpu_quota": 0, "cpu_period": 0}, {"uid": 0}, {"cap_eff": "1"}, {"no_new_privs": "0"},
    {"root_readonly": False}, {"interfaces": ["eth0", "lo"]}, {"external_network_blocked": False},
    {"tmpfs_mount": ["tmpfs /tmp tmpfs rw,size=524288k 0 0"]}])
def test_probe_cannot_claim_isolation_with_weakened_controls(change):
    backend.validate_isolation(isolation(), "3.7.17")
    with pytest.raises(ValueError):
        backend.validate_isolation(isolation() | change, "3.7.17")


class FakeCommands:
    def __init__(self, *, timeout=False):
        self.calls = []
        self.timeout = timeout

    def run(self, argv, payload=b"", **kwargs):
        self.calls.append((argv, payload, kwargs))
        if argv[1:3] == ["image", "inspect"]:
            return 0, json.dumps([{"Id": IMAGE}]).encode(), b""
        if self.timeout:
            raise subprocess.TimeoutExpired(argv, 3)
        return 0, b'{"ok":true}', b""


def test_isolated_transport_uses_no_mounts_or_shell_and_always_cleans(monkeypatch):
    commands = FakeCommands()
    cleanup = []
    monkeypatch.setattr(backend, "_bounded_process", lambda argv, *args: (cleanup.append(argv) or (0, b"", b"")))
    result = backend.isolated_json(commands, IMAGE, "trusted worker", {"fixture": "made-up"})
    argv = commands.calls[-1][0]
    assert argv[:2] == ["docker", "run"]
    assert ["--network", "none"] == argv[argv.index("--network"):argv.index("--network") + 2]
    assert "--volume" not in argv and "--mount" not in argv and "-v" not in argv
    assert "--read-only" in argv and "--cap-drop" in argv
    assert result["record"] == {"ok": True}
    assert cleanup and cleanup[-1][1:3] == ["rm", "--force"]


def test_timed_out_transport_still_removes_exact_private_container(monkeypatch):
    commands = FakeCommands(timeout=True)
    cleanup = []
    monkeypatch.setattr(backend, "_bounded_process", lambda argv, *args: (cleanup.append(argv) or (0, b"", b"")))
    with pytest.raises(subprocess.TimeoutExpired):
        backend.isolated_json(commands, IMAGE, "trusted worker", seconds=3)
    assert len(cleanup) == 2 and cleanup[0][-1].startswith("adaptcode-e-engineering-")
    assert cleanup[0][-1] == cleanup[1][-1]


def test_engineering_stderr_still_rejects_probe_but_diagnostic_is_bounded(monkeypatch):
    class StderrCommands(FakeCommands):
        def run(self, argv, payload=b"", **kwargs):
            if argv[1:3] == ["image", "inspect"]:
                return super().run(argv, payload, **kwargs)
            return 7, b"synthetic output", b"cache warning " + b"x" * 3000

    monkeypatch.setattr(backend, "_bounded_process", lambda *args: (0, b"", b""))
    with pytest.raises(backend.EngineeringProbeError) as caught:
        backend.isolated_json(StderrCommands(), IMAGE, "trusted worker", engineering_diagnostics=True)
    diagnostic = caught.value.probe_diagnostic
    assert diagnostic["returncode"] == 7 and len(diagnostic["stderr_tail"]) == 2000
    assert diagnostic["stdout_tail"] == "synthetic output"
    assert "never model feedback" in diagnostic["scope"]
    with pytest.raises(backend.EngineeringProbeError) as caught:
        backend.isolated_json(StderrCommands(), IMAGE, "trusted worker")
    assert "stderr_tail" not in caught.value.probe_diagnostic
    assert "stdout_tail" not in caught.value.probe_diagnostic


def test_large_lock_metadata_channel_is_bounded_and_cleans(monkeypatch):
    class Commands:
        def run(self, argv, payload, **kwargs):
            assert kwargs["cap"] == 1024 * 1024 and kwargs["seconds"] == 60
            assert argv[:2] == ["docker", "run"] and "--network" in argv
            return 0, b'{"packages":[]}', b""
    monkeypatch.setattr(backend, "image_identity", lambda *args: {"image_id": IMAGE})
    cleanup = []
    monkeypatch.setattr(backend, "_bounded_process", lambda argv, *args: (cleanup.append(argv) or (0, b"", b"")))
    result = backend.metadata_json(Commands(), IMAGE, "trusted metadata worker")
    assert result["record"] == {"packages": []} and cleanup[-1][1:3] == ["rm", "--force"]
