"""Environment identity, installed packages and isolation validation."""

from __future__ import annotations

import hashlib
import json
import re
import time
import uuid

from packaging.utils import canonicalize_name

from adaptcode.evaluation.gitchameleon import digest
from adaptcode.evaluation.runner import _bounded_process, docker_arguments, remove_container

IMAGE_RE = re.compile(r"sha256:[0-9a-f]{64}")
IMPORTS = {"pillow": "PIL", "scikit-learn": "sklearn"}


class Commands:
    """One global deadline and bounded capture, including image pulls/builds."""

    def __init__(self, seconds: int):
        self.deadline = time.monotonic() + seconds

    def run(self, argv: list[str], payload: bytes = b"", *, seconds: int = 120, cap: int = 1024 * 1024):
        remaining = self.deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError("engineering preflight wall limit reached")
        return _bounded_process(argv, payload, min(seconds, remaining), cap)


def image_identity(commands: Commands, image: str) -> dict:
    rc, out, _ = commands.run(["docker", "image", "inspect", image], seconds=20)
    if rc:
        raise RuntimeError("image inspection failed")
    rows = json.loads(out)
    if not isinstance(rows, list) or len(rows) != 1 or not IMAGE_RE.fullmatch(rows[0].get("Id", "")):
        raise ValueError("invalid image identity receipt")
    row = rows[0]
    return {
        "image_id": row["Id"],
        "repo_digests": row.get("RepoDigests", []),
        "architecture": row.get("Architecture"),
        "os": row.get("Os"),
        "rootfs_layers": row.get("RootFS", {}).get("Layers", []),
    }


class EngineeringProbeError(RuntimeError):
    """A rejected probe, with optional bounded metadata for engineering only."""

    def __init__(self, returncode: int, stdout: bytes, stderr: bytes, *, diagnostics: bool):
        super().__init__("isolated probe process unavailable")
        self.probe_diagnostic = {
            "returncode": returncode,
            "stdout_sha256": hashlib.sha256(stdout).hexdigest(),
            "stderr_sha256": hashlib.sha256(stderr).hexdigest(),
        }
        if diagnostics:
            self.probe_diagnostic.update(
                stdout_tail=stdout.decode("utf-8", "replace")[-500:],
                stderr_tail=stderr.decode("utf-8", "replace")[-2000:],
                scope="trusted engineering probe only; never model feedback",
            )


def isolated_json(
    commands: Commands,
    image: str,
    worker: str,
    payload: dict | None = None,
    *,
    seconds=30,
    engineering_diagnostics=False,
) -> dict:
    """Transport for trusted frozen workers; no mounts, pull, shell or unbounded logs.

    Worker/module identities and committed-stage authorization are checked by the
    production caller. This preflight calls it only on hardcoded synthetic probes.
    """
    if not IMAGE_RE.fullmatch(image):
        raise ValueError("immutable local image ID required")
    if image_identity(commands, image)["image_id"] != image:
        raise ValueError("local image identity changed")
    name = "adaptcode-e-engineering-" + uuid.uuid4().hex
    started = time.monotonic()
    result = None
    try:
        rc, out, err = commands.run(
            docker_arguments(image, name, worker),
            json.dumps(payload or {}, sort_keys=True).encode(),
            seconds=seconds,
            cap=32768,
        )
        if rc != 0 or err:
            raise EngineeringProbeError(rc, out, err, diagnostics=engineering_diagnostics)
        record = json.loads(out)
        if not isinstance(record, dict):
            raise ValueError("isolated worker must return one object")
        result = {
            "image_id": image,
            "worker_sha256": hashlib.sha256(worker.encode()).hexdigest(),
            "input_sha256": digest(payload or {}),
            "record": record,
            "elapsed_ms": round((time.monotonic() - started) * 1000),
        }
    finally:
        # Cleanup gets a separate short bound even when the global work budget
        # expired. It is still covered by the workflow's twenty-minute hard cap.
        if not remove_container(name, process=_bounded_process):
            raise RuntimeError("container cleanup not established")
    return result


ISOLATION_PROBE = """import errno,json,os,pathlib,socket,sys
root=pathlib.Path('/sys/fs/cgroup')
status={line.split(':',1)[0]:line.split(':',1)[1].strip() for line in pathlib.Path('/proc/self/status').read_text().splitlines() if ':' in line}
quota,period=map(int,(root/'cpu.max').read_text().split())
result={'python':sys.version.split()[0],'uid':os.getuid(),'gid':os.getgid(),'memory_max':int((root/'memory.max').read_text()),'swap_max':int((root/'memory.swap.max').read_text()),'pids_max':int((root/'pids.max').read_text()),'cpu_quota':quota,'cpu_period':period,'cap_eff':status['CapEff'],'no_new_privs':status['NoNewPrivs'],'root_readonly':bool(os.statvfs('/').f_flag & os.ST_RDONLY),'interfaces':sorted(os.listdir('/sys/class/net')),'tmpfs_mount':[line for line in pathlib.Path('/proc/mounts').read_text().splitlines() if line.split()[1]=='/tmp']}
try:
 socket.create_connection(('1.1.1.1',443),timeout=2).close()
 result['external_network_blocked']=False
except OSError:
 result['external_network_blocked']=True
print(json.dumps(result))
"""


def validate_isolation(record: dict, patch: str) -> None:
    if (
        record.get("python") != patch
        or record.get("uid") != 10001
        or record.get("gid") != 10001
        or record.get("memory_max") != 2 * 1024**3
        or record.get("swap_max") != 0
        or record.get("pids_max") != 256
        or type(record.get("cpu_period")) is not int
        or record["cpu_period"] <= 0
        or record.get("cpu_quota") != record.get("cpu_period")
        or int(record.get("cap_eff", "1"), 16) != 0
        or record.get("no_new_privs") != "1"
        or record.get("root_readonly") is not True
        or record.get("interfaces") != ["lo"]
        or record.get("external_network_blocked") is not True
    ):
        raise ValueError("declared isolation/resources not established")
    mounts = record.get("tmpfs_mount")
    if not isinstance(mounts, list) or len(mounts) != 1:
        raise ValueError("private tmpfs not established")
    mount = mounts[0].split()
    if (
        len(mount) < 4
        or mount[2] != "tmpfs"
        or not {"rw", "nosuid", "nodev", "noexec", "size=524288k"} <= set(mount[3].split(","))
    ):
        raise ValueError("private bounded tmpfs settings differ")


def package_probe(spec: dict) -> str:
    module = IMPORTS.get(canonicalize_name(spec["library"]), canonicalize_name(spec["library"]).replace("-", "_"))
    return (
        "import hashlib,importlib,json,pathlib,subprocess,sys\n"
        "def checksum(path):\n"
        "    value=hashlib.sha256()\n"
        "    with path.open('rb') as stream:\n"
        "        for chunk in iter(lambda:stream.read(1048576),b''):\n"
        "            value.update(chunk)\n"
        "    return value.hexdigest()\n"
        "importlib.import_module(" + repr(module) + ")\n"
        "wheels=pathlib.Path('/opt/adaptcode-wheels')\n"
        "print(json.dumps({'python':sys.version.split()[0],"
        "'packages':json.loads(subprocess.check_output([sys.executable,'-m','pip','list','--format=json'])),"
        "'wheels':[{'filename':p.name,'sha256':checksum(p)} for p in sorted(wheels.iterdir()) if p.is_file()],"
        "'system_packages':subprocess.check_output(['dpkg-query','-W','-f=${binary:Package} ${Version}\\n']).decode().splitlines()}))"
    )


def metadata_json(commands: Commands, image: str, worker: str) -> dict:
    """Bounded 1MiB census metadata channel; never used for benchmark feedback."""
    if not IMAGE_RE.fullmatch(image) or image_identity(commands, image)["image_id"] != image:
        raise ValueError("immutable census image identity mismatch")
    name = "adaptcode-e-metadata-" + uuid.uuid4().hex
    started = time.monotonic()
    try:
        rc, out, err = commands.run(docker_arguments(image, name, worker), b"{}", seconds=60, cap=1024 * 1024)
        if rc or err:
            raise EngineeringProbeError(rc, out, err, diagnostics=True)
        value = json.loads(out)
        if not isinstance(value, dict):
            raise ValueError("invalid census metadata object")
        return {
            "image_id": image,
            "record": value,
            "worker_sha256": hashlib.sha256(worker.encode()).hexdigest(),
            "elapsed_ms": round((time.monotonic() - started) * 1000),
        }
    finally:
        if not remove_container(name, process=_bounded_process):
            raise RuntimeError("census metadata container cleanup unavailable")


def engine(commands):
    rc, out, err = commands.run(["docker", "info", "--format", "{{json .}}"], seconds=20)
    if rc or err:
        raise RuntimeError("local container engine identity unavailable")
    value = json.loads(out)
    # Podman's Docker compatibility API returns a newly generated Docker ID on
    # every info call. Bind the stable host/store/runtime fields instead.
    fields = (
        "Name",
        "ServerVersion",
        "DockerRootDir",
        "Driver",
        "CgroupDriver",
        "CgroupVersion",
        "SecurityOptions",
        "OperatingSystem",
        "KernelVersion",
    )
    result = {key: value.get(key) for key in fields}
    if (
        not result["Name"]
        or result["CgroupVersion"] != "2"
        or result["CgroupDriver"] != "systemd"
        or "name=rootless" not in result["SecurityOptions"]
        or not result["DockerRootDir"]
        or "/tmp/" in result["DockerRootDir"]
    ):
        raise RuntimeError("persistent rootless local cgroup-v2 engine required")
    return result
