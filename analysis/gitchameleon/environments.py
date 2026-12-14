"""Check the local engine and the package inventory of each GitChameleon image."""
from __future__ import annotations

from adaptcode import paths
from datetime import datetime, timezone
import json
from pathlib import Path
import time

DEMO = Path(__file__).resolve().parents[2]
OUT = paths.GITCHAMELEON
ENGINE_FIELDS = ("Name", "ServerVersion", "DockerRootDir", "Driver", "CgroupDriver", "CgroupVersion",
                 "SecurityOptions", "OperatingSystem", "KernelVersion")


def now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def engine_record() -> dict:
    """The engine as it is now, beside the record that the environment bundle pins, with the fields that differ."""
    from adaptcode.evaluation.hashing import canonical, sha
    from adaptcode.evaluation import environments as cpu
    from adaptcode.evaluation.environments import engine
    from adaptcode.evaluation import gitchameleon as vp

    bundle = json.loads(vp.BUNDLE.read_text())
    if vp.file_sha(vp.BUNDLE) != vp.BUNDLE_SHA256:
        raise SystemExit("F's environment bundle changed")
    current = engine(cpu.Commands(30))       # raises unless rootless, cgroup v2, systemd, persistent store
    pinned = bundle["engine"]
    changed = sorted(key for key in ENGINE_FIELDS if current.get(key) != pinned.get(key))
    # Compare and hash the full identity locally; the report omits host names and store paths.
    def public_engine(record):
        return {k: record[k] for k in ENGINE_FIELDS if k not in {"Name", "DockerRootDir"} and k in record}

    return {"recorded_utc": now(), "engine": public_engine(current), "engine_sha256": sha(canonical(current)),
            "f_bundle_sha256": vp.BUNDLE_SHA256, "f_bundle_engine": public_engine(pinned),
            "f_bundle_engine_sha256": bundle["engine_sha256"], "fields_that_differ": changed,
            "same_as_f_bundle": not changed}


def attest_one(row: dict) -> dict:
    """Repeat the per-image checks for one environment row of the bundle."""
    from packaging.utils import canonicalize_name
    from adaptcode.evaluation import environments as cpu
    from adaptcode.evaluation import gitchameleon as vp

    lock = vp.evidence(row, "package_lock")
    commands = cpu.Commands(300)
    started = time.monotonic()
    record = {"environment_key": row["environment_key"], "image_id": row["image_id"],
              "library": row["declared_spec"]["library"], "version": row["declared_spec"]["version"],
              "python": row["declared_spec"]["python"], "started_utc": now()}
    try:
        identity = cpu.image_identity(commands, row["image_id"])
        installed = cpu.metadata_json(commands, row["image_id"], cpu.package_probe(row["declared_spec"]))
        raw = installed["record"]
        packages = sorted(raw["packages"], key=lambda p: canonicalize_name(p["name"]))
        native = cpu.isolated_json(commands, row["image_id"], cpu.ISOLATION_PROBE)
        cpu.validate_isolation(native["record"], row["declared_spec"]["python"])
        versions = {canonicalize_name(p["name"]): p["version"] for p in packages}
        checks = {"image_identity": identity["image_id"] == row["image_id"],
                  "python": raw["python"] == lock["python_version"],
                  "packages": packages == lock["packages"],
                  "wheels": raw["wheels"] == lock["wheels"],
                  "system_packages": raw["system_packages"] == lock["system_packages"],
                  "target_version": versions.get(canonicalize_name(row["target_distribution"]))
                  == row["installed_target_version"],
                  "isolation": True}
        record.update(status="passed" if all(checks.values()) else "failed", checks=checks,
                      installed_record_sha256=vp.sha_text(vp.canonical(raw)),
                      isolation_record=native["record"])
    except Exception as error:      # an unattested image is an infrastructure result
        record.update(status="failed", error=f"{type(error).__name__}: {str(error)[:500]}")
        diagnostic = getattr(error, "probe_diagnostic", None)
        if diagnostic:
            record["probe_diagnostic"] = diagnostic
    record["elapsed_seconds"] = round(time.monotonic() - started, 3)
    return record


def attested(key: str, row: dict, engine_sha256: str) -> bool:
    path = OUT / "attestation" / f"{key}.json"
    if not path.is_file():
        return False
    record = json.loads(path.read_text())
    return (record.get("status") == "passed" and record.get("environment_key") == key
            and record.get("image_id") == row["image_id"] and record.get("engine_sha256") == engine_sha256)


def attest_all(rows: dict[str, dict], engine_sha256: str, *, log=print) -> dict:
    """Reuse a successful check only for the same environment, image and engine."""
    directory = OUT / "attestation"
    directory.mkdir(parents=True, exist_ok=True)
    for key in sorted(rows):
        path = directory / f"{key}.json"
        if not attested(key, rows[key], engine_sha256):
            record = attest_one(rows[key])
            record["engine_sha256"] = engine_sha256
            path.write_text(json.dumps(record, indent=2, sort_keys=True) + "\n", encoding="utf-8")
            log(json.dumps({"environment": key[:12], "library": record["library"],
                            "version": record["version"], "status": record["status"],
                            "seconds": record["elapsed_seconds"]}), flush=True)
    records = [json.loads((directory / f"{key}.json").read_text()) for key in sorted(rows)]
    failed = [r["environment_key"] for r in records if r["status"] != "passed"]
    return {"environments": len(records), "passed": len(records) - len(failed), "failed": failed}
