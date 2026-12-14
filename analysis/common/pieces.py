r"""Generation in resumable pieces: split a frozen prompt file, carry pieces to Colab, bring answers back, merge.

    uv run python analysis/common/pieces.py split --prompts P.jsonl --label L \
        --batch-size 64 --batches-per-piece 4 --env PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
        [--canary C.jsonl] --out DIR
    ... pieces.py bundle  --manifest DIR/manifest.json --work W --pieces p002,p003 [--replicate p001] --out B.tar.gz
    ... pieces.py collect --tar answers.tar.gz --work W        # what a Colab session sent back
    ... pieces.py status  --manifest DIR/manifest.json --work W
    ... pieces.py merge   --manifest DIR/manifest.json --prompts P.jsonl --work W --out generations.jsonl --report R.json
    ... pieces.py compare --a A.jsonl --b B.jsonl [--out R.json]   # agreement of two answer files, prompt by prompt

The split fixes everything before any answer exists: the batches (consecutive rows of the prompt file, so a
prompt is always generated together with the same other prompts), the pieces (consecutive batches), and the
pin (the build and load settings that every row of the file already requires, plus the batch size, the
environment variables, the GPU and the runner's own checksum). Joined in order, the pieces are the prompt
file byte for byte. The manifest holds no time stamp, so splitting the same file the same way gives the
same manifest, and the merge checks exactly that.

The merge proves that every prompt has exactly one answer, made by the pinned build under the pinned
settings, in its pinned batch, by a session whose recorded environment matches the pin. Where a batch was
answered more than once (a replicate, a canary, or a batch run twice by mistake) the answer of the
earliest complete attempt is used (session ids start with their UTC start time; ties go to the earlier
line), every other attempt is kept as a receipt, and the agreement between attempts is reported. Batches
that were started but not finished are listed as receipts too. Nothing is ever deleted.

The variant step writes a copy of a prompt file whose rows ask for other load settings. It exists only for
settings tests on made-up prompts; a frozen prompt file is never rewritten.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import io
import json
from pathlib import Path, PurePosixPath
import shutil
import sys
import tarfile

DEMO = Path(__file__).resolve().parents[2]
if str(DEMO) not in sys.path:
    sys.path.insert(0, str(DEMO))

from analysis.common import piece_runner as pr  # noqa: E402

RUNNER = Path(pr.__file__).resolve()
BASE_ENV = {"VLLM_WORKER_MULTIPROC_METHOD": "spawn", "CUDA_DEVICE_ORDER": "PCI_BUS_ID", "CUDA_VISIBLE_DEVICES": "0"}
STANDARD = ("prompt_hash", "model_id", "sample_idx", "provider_version", "raw_response", "finish_reason",
            "stop_reason", "tokens_in", "tokens_out", "gen_ms")
COLLECTABLE = ("attempts", "sessions", "logs")


# split

def rows_of(raw: bytes, name: str) -> list[bytes]:
    """The file's lines with their newlines; refuses blank lines and a missing final newline."""
    if not raw.endswith(b"\n"):
        raise SystemExit(f"{name}: the last row has no newline")
    lines = raw.splitlines(keepends=True)
    if any(not line.strip() for line in lines):
        raise SystemExit(f"{name}: blank line")
    return lines


def batches_of(lines: list[bytes], batch_size: int, name: str) -> tuple[list[dict], list[list[bytes]]]:
    rows = [json.loads(line) for line in lines]
    keys = [pr.row_key(r) for r in rows]
    if len(set(keys)) != len(keys):
        raise SystemExit(f"{name}: a prompt hash and sample index occur twice")
    entries, chunks = [], []
    for start in range(0, len(lines), batch_size):
        part = keys[start:start + batch_size]
        entries.append({"rows": len(part), "keys_sha256": pr.keys_sha256(part)})
        chunks.append(lines[start:start + batch_size])
    return entries, chunks


def the_require(lines: list[bytes], name: str) -> dict:
    rows = [json.loads(line) for line in lines]
    requires = {pr.canon(r.get("require")) for r in rows}
    if len(requires) != 1:
        raise SystemExit(f"{name}: rows require different builds or settings")
    require = rows[0].get("require") or {}
    missing = [f for f in pr.REQUIRE_FIELDS if f not in require]
    if missing:
        raise SystemExit(f"{name}: rows do not pin {missing}; only config-pinned prompt files can be split")
    if any("logprobs" in r for r in rows):
        raise SystemExit(f"{name}: rows that ask for logprobs are not supported")
    if len({r["model_id"] for r in rows}) != 1:
        raise SystemExit(f"{name}: rows name different model ids")
    return {f: require[f] for f in pr.REQUIRE_FIELDS}


def derive(prompt_raw: bytes, label: str, batch_size: int, batches_per_piece: int, env: dict, gpu: str,
           canary_raw: bytes | None, runner_sha: str) -> tuple[dict, dict[str, bytes]]:
    """The manifest and the files of a split, computed without touching the disk."""
    if batch_size < 1 or batches_per_piece < 1:
        raise SystemExit("batch size and batches per piece must be positive")
    lines = rows_of(prompt_raw, "prompt file")
    pin = the_require(lines, "prompt file")
    pin.update({"batch_size": batch_size, "env": {**BASE_ENV, **env}, "gpu": gpu, "runner_sha256": runner_sha})
    pin["provider_version"] = pr.provider_version(pin)
    entries, chunks = batches_of(lines, batch_size, "prompt file")
    files, pieces = {}, []
    for n, first in enumerate(range(0, len(entries), batches_per_piece), start=1):
        pid = f"p{n:03d}"
        data = b"".join(line for chunk in chunks[first:first + batches_per_piece] for line in chunk)
        files[f"pieces/{pid}.jsonl"] = data
        pieces.append({"id": pid, "file": f"pieces/{pid}.jsonl", "sha256": pr.sha256(data),
                       "rows": sum(e["rows"] for e in entries[first:first + batches_per_piece]),
                       "batches": [{"batch": first + i, **e} for i, e in enumerate(entries[first:first + batches_per_piece])]})
    canary = None
    if canary_raw is not None:
        c_lines = rows_of(canary_raw, "canary file")
        if the_require(c_lines, "canary file") != {f: pin[f] for f in pr.REQUIRE_FIELDS}:
            raise SystemExit("the canary rows require another build or settings than the prompt file")
        c_entries, _ = batches_of(c_lines, batch_size, "canary file")
        files["pieces/canary.jsonl"] = canary_raw
        canary = {"id": pr.CANARY, "file": "pieces/canary.jsonl", "sha256": pr.sha256(canary_raw), "rows": len(c_lines),
                  "batches": [{"batch": i, **e} for i, e in enumerate(c_entries)]}
    manifest = {"format": pr.FORMAT, "label": label,
                "prompt_file": {"sha256": pr.sha256(prompt_raw), "rows": len(lines), "bytes": len(prompt_raw)},
                "pin": pin, "pin_sha256": pr.pin_sha256(pin), "batches_per_piece": batches_per_piece,
                "batches": len(entries), "pieces": pieces, "canary": canary}
    return manifest, files


def manifest_bytes(manifest: dict) -> bytes:
    return (json.dumps(manifest, indent=1, sort_keys=True, ensure_ascii=False) + "\n").encode("utf-8")


def parse_env(items: list[str]) -> dict:
    env = {}
    for item in items or []:
        name, _, value = item.partition("=")
        if not name or not _:
            raise SystemExit(f"--env takes NAME=VALUE, not {item!r}")
        env[name] = value
    return env


def split(prompts: Path, label: str, batch_size: int, batches_per_piece: int, env: dict, gpu: str,
          canary: Path | None, out: Path) -> dict:
    if (out / "manifest.json").exists():
        raise SystemExit(f"{out} already holds a split; use a new folder")
    manifest, files = derive(prompts.read_bytes(), label, batch_size, batches_per_piece, env, gpu,
                             canary.read_bytes() if canary else None, pr.sha256(RUNNER.read_bytes()))
    for rel, data in files.items():
        (out / rel).parent.mkdir(parents=True, exist_ok=True)
        (out / rel).write_bytes(data)
    shutil.copyfile(RUNNER, out / "piece_runner.py")
    raw = manifest_bytes(manifest)
    (out / "manifest.json").write_bytes(raw)
    print(json.dumps({"manifest": str(out / "manifest.json"), "manifest_sha256": pr.sha256(raw),
                      "pin_sha256": manifest["pin_sha256"], "prompts": manifest["prompt_file"]["rows"],
                      "batches": manifest["batches"], "pieces": len(manifest["pieces"]),
                      "canary_rows": (manifest["canary"] or {}).get("rows")}, indent=1))
    return manifest


# audit and merge

def jsonl_lines(text: str) -> list[str]:
    """The lines of a JSON-lines text, split on newline only (str.splitlines() would also split inside a
    string at U+2028, U+2029 or U+0085, which json.dumps(ensure_ascii=False) does not escape)."""
    return [line for line in text.split("\n") if line.strip()]


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in jsonl_lines(path.read_text(encoding="utf-8"))]


def sessions_of(work: Path) -> dict[str, dict]:
    out = {}
    for path in sorted((work / "sessions").glob("*.jsonl")) if (work / "sessions").exists() else []:
        text = path.read_text(encoding="utf-8")
        records = {}
        for line in text.split("\n"):
            try:
                d = json.loads(line)
            except json.JSONDecodeError:
                continue                           # a torn last line of a stopped session
            records.setdefault(d["kind"], d)
        out[path.stem] = records
    return out


def prefix_chars(a: str, b: str) -> int:
    n = 0
    for x, y in zip(a, b):
        if x != y:
            break
        n += 1
    return n


def compare_answers(a: dict, b: dict) -> dict:
    same_text = a["raw_response"] == b["raw_response"]
    return {"same_text": same_text, "same_ids": a.get("output_ids_sha256") == b.get("output_ids_sha256"),
            "same_prompt_ids": a.get("prompt_ids_sha256") == b.get("prompt_ids_sha256"),
            "first_difference_at_char": None if same_text else prefix_chars(a["raw_response"], b["raw_response"])}


def audit(manifest_path: Path, work: Path, prompts: Path | None = None) -> dict:
    """Everything the merge proves, computed from the files; `errors` lists what stops a merge."""
    raw = manifest_path.read_bytes()
    manifest, root = json.loads(raw), manifest_path.parent
    pin, errors = manifest["pin"], []
    report = {"label": manifest["label"], "manifest_sha256": pr.sha256(raw), "pin_sha256": manifest["pin_sha256"],
              "pin": pin, "prompt_file": manifest["prompt_file"], "batches": manifest["batches"],
              "pieces": len(manifest["pieces"])}
    if pr.pin_sha256(pin) != manifest["pin_sha256"]:
        errors.append("the manifest's pin does not match its checksum")
    if prompts is not None:
        canary_raw = (root / "pieces" / "canary.jsonl").read_bytes() if manifest.get("canary") else None
        again, _ = derive(prompts.read_bytes(), manifest["label"], pin["batch_size"], manifest["batches_per_piece"],
                          {k: v for k, v in pin["env"].items() if k not in BASE_ENV or BASE_ENV[k] != v}, pin["gpu"],
                          canary_raw, pin["runner_sha256"])
        report["manifest_rederived_from_prompt_file"] = manifest_bytes(again) == raw
        if not report["manifest_rederived_from_prompt_file"]:
            errors.append("splitting the prompt file again does not give this manifest")
    rows = {}
    for entry in manifest["pieces"] + ([manifest["canary"]] if manifest.get("canary") else []):
        data = (root / entry["file"]).read_bytes()
        if pr.sha256(data) != entry["sha256"]:
            errors.append(f"{entry['file']} differs from the manifest")
        rows[entry["id"]] = {pr.row_key(r): r for r in map(json.loads, jsonl_lines(data.decode("utf-8")))}

    sessions = sessions_of(work)
    good_sessions, session_rows = set(), []
    for sid, rec in sessions.items():
        start, loaded, end = rec.get("start"), rec.get("loaded"), rec.get("end")
        problems = []
        if start is None:
            problems.append("no start record")
        else:
            env = start.get("environment", {})
            if start.get("pin_sha256") != manifest["pin_sha256"]:
                problems.append("another pin")
            if start.get("manifest_sha256") != report["manifest_sha256"]:
                problems.append("another manifest")
            if start.get("runner_sha256") != pin["runner_sha256"]:
                problems.append("another runner")
            if env.get("gpu") != pin["gpu"]:
                problems.append(f"GPU {env.get('gpu')!r}")
            if f"vllm=={(env.get('packages') or {}).get('vllm')}" != pin["engine"]:
                problems.append("another vLLM")
            if start.get("env_set") != pin["env"]:
                problems.append("other environment variables")
        if loaded is not None:
            if loaded.get("provider_version") != pin["provider_version"]:
                problems.append("another build")
            if loaded.get("chat_template_sha256") != pin["chat_template_sha256"]:
                problems.append("another chat template")
        if loaded is not None and not problems:
            good_sessions.add(sid)
        session_rows.append({"session": sid,
                             "started_utc": (start or {}).get("started_utc"),
                             "pieces": (start or {}).get("pieces"), "replicate": (start or {}).get("replicate"),
                             "environment": (start or {}).get("environment"),
                             "load_seconds": (loaded or {}).get("load_seconds"),
                             "kv_cache": (loaded or {}).get("kv_cache"),
                             "gpu_memory_after_load": (loaded or {}).get("gpu_memory_after_load"),
                             "outcome": ("refused: " + rec["refused"]["reason"] if "refused" in rec else
                                         "ended" if end else "loaded, stopped before its end" if loaded else
                                         "stopped before the engine loaded"),
                             "generate_seconds": (end or {}).get("generate_seconds"),
                             "problems": problems})
        if problems and loaded is not None:
            errors.append(f"session {sid}: {', '.join(problems)}")
    report["sessions"] = session_rows

    # environment fields that differ between sessions that loaded the engine
    flat = {}
    for s in session_rows:
        if s["session"] in good_sessions:
            env = s["environment"] or {}
            values = {k: v for k, v in env.items() if k != "packages"}
            values.update({f"package {k}": v for k, v in (env.get("packages") or {}).items()})
            values["kv_cache_tokens"] = (s["kv_cache"] or {}).get("tokens")
            for k, v in values.items():
                flat.setdefault(k, defaultdict(list))[pr.canon(v)].append(s["session"])
    report["environment_differences"] = {k: {v: ss for v, ss in d.items()} for k, d in flat.items() if len(d) > 1}

    attempts, interrupted, torn_files = defaultdict(list), [], []
    for pid in rows:
        expected = {b["batch"]: b for b in pr.piece_entry(manifest, pid)["batches"]}
        for f in pr.scan_piece(work, pid):
            if f["torn"]:
                torn_files.append(f"attempts/{pid}/{f['session']}.jsonl")
            for a in f["interrupted"]:
                interrupted.append({"piece": pid, "batch": a["batch"], "session": a["session"], "purpose": a["purpose"],
                                    "answers_written": len(a["answers"])})
            for a in f["complete"]:
                where = f"attempts/{pid}/{f['session']}.jsonl batch {a['batch']}"
                bad = []
                if f["session"] not in good_sessions:
                    bad.append("its session is unknown or does not match the pin")
                if a["done"].get("pin_sha256") != manifest["pin_sha256"]:
                    bad.append("another pin")
                if a["batch"] not in expected or a["done"]["keys_sha256"] != expected[a["batch"]]["keys_sha256"]:
                    bad.append("not a batch of this piece")
                for ans in a["answers"]:
                    row = rows[pid].get(ans["key"])
                    if row is None or ans["prompt_hash"] != row["prompt_hash"]:
                        bad.append(f"unknown prompt {ans['key'][:16]}")
                        continue
                    if ans["provider_version"] != pin["provider_version"] or ans["model_id"] != row["model_id"]:
                        bad.append(f"{ans['key'][:16]} from another build")
                    if "prompt_tokens" in row and ans["tokens_in"] != row["prompt_tokens"]:
                        bad.append(f"{ans['key'][:16]} has {ans['tokens_in']} prompt tokens, not {row['prompt_tokens']}")
                if bad:
                    errors.append(f"{where}: {'; '.join(sorted(set(bad)))}")
                    continue
                attempts[(pid, a["batch"])].append(a)
    report["interrupted_attempts"] = interrupted
    report["torn_files"] = torn_files

    chosen, missing, dup_rows = {}, [], []
    for entry in manifest["pieces"]:
        for b in entry["batches"]:
            done = sorted(attempts.get((entry["id"], b["batch"]), []), key=lambda a: (a["session"], a["position"]))
            if not done:
                missing.append({"piece": entry["id"], "batch": b["batch"]})
                continue
            primary = done[0]
            for ans in primary["answers"]:
                chosen[ans["key"]] = ans
            for other in done[1:]:
                by_key = {x["key"]: x for x in other["answers"]}
                for ans in primary["answers"]:
                    dup_rows.append({"key": ans["key"], "piece": entry["id"], "batch": b["batch"],
                                     "primary": primary["session"], "other": other["session"],
                                     "purpose": other["purpose"], **compare_answers(ans, by_key[ans["key"]])})
    report["batches_complete"] = manifest["batches"] - len(missing)
    report["batches_missing"] = missing
    total = sum(len(v) for k, v in rows.items() if k != pr.CANARY)
    report["prompts"] = total
    report["prompts_answered"] = len(chosen)
    report["answers_exactly_once"] = not missing and len(chosen) == total
    report["duplicates"] = summary_of(dup_rows)

    if manifest.get("canary"):
        canary_attempts = sorted((a for (pid, _b), lst in attempts.items() if pid == pr.CANARY for a in lst),
                                 key=lambda a: (a["session"], a["position"]))
        per_session = defaultdict(dict)
        for a in canary_attempts:
            for ans in a["answers"]:
                per_session[a["session"]].setdefault(ans["key"], ans)
        order = sorted(per_session)
        canary_rows = []
        if order:
            ref = per_session[order[0]]
            for sid in order[1:]:
                for key, ans in ref.items():
                    if key in per_session[sid]:
                        canary_rows.append({"key": key, "primary": order[0], "other": sid,
                                            **compare_answers(ans, per_session[sid][key])})
        report["canary"] = {"sessions": order, "reference_session": order[0] if order else None,
                            "complete_per_session": {s: len(v) for s, v in per_session.items()},
                            "agreement_with_reference": summary_of(canary_rows)}
        # the same prompt answered in another batch: the canary against the merged answer
        cross = []
        for sid in order:
            for key, ans in per_session[sid].items():
                if key in chosen:
                    cross.append({"key": key, "primary": chosen[key]["session"], "other": sid,
                                  "same_session": chosen[key]["session"] == sid, **compare_answers(chosen[key], ans)})
        report["canary_against_main_batches"] = {
            "same_session": summary_of([c for c in cross if c["same_session"]]),
            "other_session": summary_of([c for c in cross if not c["same_session"]])}
    report["errors"] = errors
    report["_chosen"] = chosen
    return report


def summary_of(pairs: list[dict]) -> dict:
    return {"pairs": len(pairs), "same_text": sum(p["same_text"] for p in pairs),
            "same_output_ids": sum(p["same_ids"] for p in pairs),
            "same_prompt_ids": sum(p["same_prompt_ids"] for p in pairs),
            "differing": [{k: p[k] for k in ("key", "primary", "other", "first_difference_at_char") if k in p}
                          for p in pairs if not p["same_text"]]}


def public(report: dict) -> dict:
    return {k: v for k, v in report.items() if not k.startswith("_")}


def status(manifest_path: Path, work: Path) -> dict:
    report = audit(manifest_path, work)
    missing = Counter(m["piece"] for m in report["batches_missing"])
    manifest = json.loads(manifest_path.read_text())
    lines = []
    for entry in manifest["pieces"]:
        n = len(entry["batches"])
        lines.append(f"{entry['id']}: {n - missing.get(entry['id'], 0)}/{n} batches done")
    print("\n".join(lines))
    print(json.dumps({k: public(report)[k] for k in ("batches_complete", "batches", "prompts_answered", "prompts",
                                                     "interrupted_attempts", "errors")}, indent=1))
    return report


def merge(manifest_path: Path, prompts: Path, work: Path, out: Path, report_path: Path) -> dict:
    report = audit(manifest_path, work, prompts)
    if report["errors"] or not report["answers_exactly_once"]:
        report_path.write_text(json.dumps(public(report), indent=1, sort_keys=True) + "\n")
        raise SystemExit(f"not merged: {len(report['errors'])} errors, {len(report['batches_missing'])} batches "
                         f"missing (see {report_path})")
    chosen = report["_chosen"]
    order = [pr.row_key(json.loads(line)) for line in jsonl_lines(prompts.read_text(encoding="utf-8"))]
    assert sorted(order) == sorted(chosen) and len(set(order)) == len(order)
    text = "".join(json.dumps({**{k: chosen[k_][k] for k in STANDARD},
                               "piece": chosen[k_]["piece"], "batch": chosen[k_]["batch"],
                               "session": chosen[k_]["session"], "prompt_ids_sha256": chosen[k_]["prompt_ids_sha256"],
                               "output_ids_sha256": chosen[k_]["output_ids_sha256"]}, ensure_ascii=False) + "\n"
                   for k_ in order)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text, encoding="utf-8")
    report["merged"] = {"path": out.name, "sha256": pr.sha256(text), "rows": len(order)}
    report_path.write_text(json.dumps(public(report), indent=1, sort_keys=True) + "\n")
    print(json.dumps({k: public(report)[k] for k in ("answers_exactly_once", "prompts_answered", "merged",
                                                     "interrupted_attempts", "torn_files")}, indent=1))
    return report


# transport

def bundle(manifest_path: Path, work: Path, pieces: list[str], replicate: list[str], out: Path) -> str:
    """One file to drag into a Colab session: the runner, the manifest, the pieces it will answer (and
    the canary) and the earlier attempts of those pieces, so it resumes where they stopped."""
    manifest, root = json.loads(manifest_path.read_text()), manifest_path.parent
    wanted = list(dict.fromkeys(pieces + replicate + ([pr.CANARY] if manifest.get("canary") else [])))
    members = {"piece_runner.py": root / "piece_runner.py", "manifest.json": manifest_path}
    for pid in wanted:
        entry = pr.piece_entry(manifest, pid)
        members[entry["file"]] = root / entry["file"]
        folder = work / "attempts" / pid
        for f in sorted(folder.glob("*.jsonl")) if folder.exists() else []:
            members[f"attempts/{pid}/{f.name}"] = f
    out.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(out, "w:gz", format=tarfile.PAX_FORMAT) as tar:
        for name, path in members.items():
            data = path.read_bytes()
            info = tarfile.TarInfo(name)
            info.size, info.mtime, info.mode = len(data), 0, 0o644
            tar.addfile(info, io.BytesIO(data))
    sha = pr.sha256(out.read_bytes())
    print(json.dumps({"bundle": str(out), "sha256": sha, "files": len(members),
                      "manifest_sha256": pr.sha256(manifest_path.read_bytes()),
                      "pieces": pieces, "replicate": replicate}, indent=1))
    return sha


def collect(tar_path: Path, work: Path) -> dict:
    """Unpack what a session sent back. A file may only be new, identical, or a longer copy of the local
    one (the same session, downloaded later); anything else is refused and nothing is written."""
    plan, counts = [], Counter()
    with tarfile.open(tar_path, "r:*") as tar:
        for m in tar.getmembers():
            if m.isdir():
                continue
            parts = PurePosixPath(m.name).parts
            if not m.isfile() or m.name.startswith("/") or ".." in parts or not parts or parts[0] not in COLLECTABLE:
                if parts and parts[0] in ("piece_runner.py", "manifest.json", "pieces"):
                    counts["skipped (inputs)"] += 1
                    continue
                raise SystemExit(f"{tar_path}: refusing member {m.name!r}")
            data = tar.extractfile(m).read()
            target = work.joinpath(*parts)
            if target.exists():
                old = target.read_bytes()
                if old == data:
                    counts["identical"] += 1
                    continue
                if not data.startswith(old):
                    raise SystemExit(f"{m.name}: differs from the local copy and does not extend it")
                counts["extended"] += 1
            else:
                counts["new"] += 1
            plan.append((target, data))
    for target, data in plan:
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)
    print(dict(counts))
    return dict(counts)


def answers_of(path: Path) -> dict[str, dict]:
    """Answers by prompt key, from a merged file, a notebook file or an attempt file (answers only)."""
    out = {}
    for d in read_jsonl(path):
        if d.get("kind") not in (None, "answer"):
            continue
        key = pr.row_key(d)
        if key in out:
            raise SystemExit(f"{path}: {key[:16]} answered twice")
        out[key] = d
    return out


def compare(a: Path, b: Path) -> dict:
    left, right = answers_of(a), answers_of(b)
    common = sorted(set(left) & set(right))
    pairs = [{"key": k, "primary": str(a.name), "other": str(b.name), **compare_answers(left[k], right[k])} for k in common]
    result = {"a": {"path": str(a), "sha256": pr.sha256(a.read_bytes()), "answers": len(left)},
              "b": {"path": str(b), "sha256": pr.sha256(b.read_bytes()), "answers": len(right)},
              "common": len(common), **summary_of(pairs),
              "same_tokens_out": sum(left[k]["tokens_out"] == right[k]["tokens_out"] for k in common),
              "same_finish_reason": sum(left[k]["finish_reason"] == right[k]["finish_reason"] for k in common)}
    return result


def variant(prompts: Path, items: list[str], out: Path) -> dict:
    """A copy of a made-up prompt file whose rows ask for other load settings (settings tests only).
    VALUE 'default' removes the setting, so the engine's own default applies."""
    change = {}
    for k, v in parse_env(items).items():
        change[k] = None if v == "default" else float(v) if "." in v else int(v)
    rows = read_jsonl(prompts)
    for r in rows:
        merged = {**r["require"]["load"], **change}
        r["require"]["load"] = {k: v for k, v in merged.items() if v is not None}
    out.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    result = {"out": str(out), "sha256": pr.sha256(out.read_bytes()), "load": rows[0]["require"]["load"]}
    print(json.dumps(result))
    return result


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="step", required=True)
    s = sub.add_parser("split")
    s.add_argument("--prompts", type=Path, required=True)
    s.add_argument("--label", required=True)
    s.add_argument("--batch-size", type=int, required=True)
    s.add_argument("--batches-per-piece", type=int, required=True)
    s.add_argument("--env", action="append", default=[])
    s.add_argument("--gpu", default="Tesla T4")
    s.add_argument("--canary", type=Path)
    s.add_argument("--out", type=Path, required=True)
    b = sub.add_parser("bundle")
    b.add_argument("--manifest", type=Path, required=True)
    b.add_argument("--work", type=Path, required=True)
    b.add_argument("--pieces", default="")
    b.add_argument("--replicate", default="")
    b.add_argument("--out", type=Path, required=True)
    c = sub.add_parser("collect")
    c.add_argument("--tar", type=Path, required=True)
    c.add_argument("--work", type=Path, required=True)
    st = sub.add_parser("status")
    st.add_argument("--manifest", type=Path, required=True)
    st.add_argument("--work", type=Path, required=True)
    m = sub.add_parser("merge")
    m.add_argument("--manifest", type=Path, required=True)
    m.add_argument("--prompts", type=Path, required=True)
    m.add_argument("--work", type=Path, required=True)
    m.add_argument("--out", type=Path, required=True)
    m.add_argument("--report", type=Path, required=True)
    cp = sub.add_parser("compare")
    cp.add_argument("--a", type=Path, required=True)
    cp.add_argument("--b", type=Path, required=True)
    cp.add_argument("--out", type=Path)
    v = sub.add_parser("variant")
    v.add_argument("--prompts", type=Path, required=True)
    v.add_argument("--load", action="append", required=True, help="NAME=VALUE; VALUE 'default' removes the setting")
    v.add_argument("--out", type=Path, required=True)
    args = ap.parse_args(argv)
    def ids(text):
        return ([x for x in text.split(",") if x])
    if args.step == "split":
        split(args.prompts, args.label, args.batch_size, args.batches_per_piece, parse_env(args.env), args.gpu,
              args.canary, args.out)
    elif args.step == "bundle":
        bundle(args.manifest, args.work, ids(args.pieces), ids(args.replicate), args.out)
    elif args.step == "collect":
        collect(args.tar, args.work)
    elif args.step == "status":
        status(args.manifest, args.work)
    elif args.step == "merge":
        merge(args.manifest, args.prompts, args.work, args.out, args.report)
    elif args.step == "compare":
        result = compare(args.a, args.b)
        text = json.dumps(result, indent=1, sort_keys=True) + "\n"
        if args.out:
            args.out.write_text(text)
        print(json.dumps({k: v for k, v in result.items() if k != "differing"}, indent=1))
    elif args.step == "variant":
        variant(args.prompts, args.load, args.out)

if __name__ == "__main__":
    main()
