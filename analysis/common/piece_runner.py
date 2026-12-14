"""Answer the pieces of a frozen prompt file on a Colab T4, in a process of its own, and resume after any stop.

This file is copied into the Colab session as it is, so it uses only the standard library and vLLM. The
split step (`pieces.py split`) writes its checksum into the manifest, and the runner refuses to start if
its own bytes differ.

    python piece_runner.py --manifest manifest.json --manifest-sha256 <sha> --pieces p002,p003 --account session-2
    python piece_runner.py ... --replicate p001     # answer a finished piece again, to measure agreement

What it refuses: a manifest with another checksum; a piece file with another checksum; a row whose model,
revision, tokenizer, chat template, engine or load settings differ from the pinned ones; another GPU;
another vLLM version; another chat template; a prompt whose token count differs from the count of the
split; earlier answers in the work folder that were made under another pin; and a process in which torch
or vLLM is already loaded (the pinned environment variables would not take effect). There is no option to
change a setting: everything comes from the manifest.

How it resumes. The prompt file is cut into batches of a fixed size, and the batches are fixed before any
answer exists, so a prompt is always generated together with the same other prompts. Each session writes
its own files and never rewrites a file:
    attempts/<piece>/<session>.jsonl   batch_start, the answers, batch_done (checksum of the answers)
    sessions/<session>.jsonl           start (environment), loaded (engine), end
    logs/<session>.log                 everything the process and the engine printed
A batch counts as done when a batch_done line with the right checksum follows its answers. A batch that
was started but not finished stays in its file as a receipt, and the next session generates the whole
batch again. If a canary piece exists, every session answers it first, so agreement between sessions
is measured every time.
"""
from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import os
from pathlib import Path
import re
import secrets
import subprocess
import sys
import time

FORMAT = "adaptcode-pieces-v1"
REQUIRE_FIELDS = ("model", "revision", "tokenizer", "tokenizer_revision", "chat_template_sha256", "engine", "load")
PACKAGES = ("vllm", "torch", "transformers", "tokenizers", "triton", "xformers", "flashinfer-python")
ACCOUNT = re.compile(r"^[a-z0-9][a-z0-9-]{0,31}$")
CANARY = "canary"


class Refused(Exception):
    """The runner will not start or continue: the inputs or the environment differ from the pin."""


# identities

def sha256(data: bytes | str) -> str:
    return hashlib.sha256(data.encode("utf-8") if isinstance(data, str) else data).hexdigest()


def canon(obj) -> str:
    return json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",", ":"))


def row_key(row: dict) -> str:
    return f"{row['prompt_hash']}#{int(row.get('sample_idx', 0))}"


def keys_sha256(keys: list[str]) -> str:
    return sha256("\n".join(keys))


def pin_sha256(pin: dict) -> str:
    return sha256(canon(pin))


def provider_version(pin: dict) -> str:
    """The string the project's notebook writes for a build (see adaptcode.config.model_identity)."""
    pv = f"{pin['engine'].replace('==', '-')}/{pin['model']}@{pin['revision'][:12]}"
    if pin["tokenizer"] != pin["model"]:
        pv += f"+tokenizer/{pin['tokenizer']}@{pin['tokenizer_revision'][:12]}"
    return pv


def now() -> str:
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def new_session_id() -> str:
    """Sorts by start time; the merge takes the earliest complete attempt of a batch as its answer."""
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "-" + secrets.token_hex(4)


# reading

def load_manifest(path: Path, expected_sha: str) -> tuple[dict, bytes]:
    raw = path.read_bytes()
    if sha256(raw) != expected_sha:
        raise Refused(f"manifest {path} has sha256 {sha256(raw)}, not the expected {expected_sha}")
    manifest = json.loads(raw)
    if manifest.get("format") != FORMAT:
        raise Refused(f"manifest format {manifest.get('format')!r} is not {FORMAT}")
    if pin_sha256(manifest["pin"]) != manifest["pin_sha256"]:
        raise Refused("the manifest's pin does not match its own checksum")
    return manifest, raw


def piece_entry(manifest: dict, piece_id: str) -> dict:
    if piece_id == CANARY and manifest.get("canary"):
        return manifest["canary"]
    for p in manifest["pieces"]:
        if p["id"] == piece_id:
            return p
    raise Refused(f"no piece {piece_id!r} in the manifest")


def load_piece(manifest: dict, root: Path, piece_id: str) -> list[tuple[dict, list[dict]]]:
    """[(batch entry, rows)], after checking the file's checksum, every row's pinned build and the batches."""
    entry = piece_entry(manifest, piece_id)
    raw = (root / entry["file"]).read_bytes()
    if sha256(raw) != entry["sha256"]:
        raise Refused(f"piece {piece_id}: sha256 {sha256(raw)}, not {entry['sha256']}")
    # split on newline only: str.splitlines() also splits inside JSON strings at U+2028, U+2029 and U+0085,
    # which json.dumps(ensure_ascii=False) leaves as they are (N's prompt files hold 34 of U+2028)
    rows = [json.loads(line) for line in raw.decode("utf-8").split("\n") if line]
    pin = manifest["pin"]
    for r in rows:
        require = r.get("require") or {}
        for field in REQUIRE_FIELDS:
            if require.get(field) != pin[field]:
                raise Refused(f"piece {piece_id}: a row asks for {field}={require.get(field)!r}, the pin is {pin[field]!r}")
        if "logprobs" in r:
            raise Refused(f"piece {piece_id}: rows that ask for logprobs are not supported")
    out, start = [], 0
    for b in entry["batches"]:
        batch_rows = rows[start:start + b["rows"]]
        start += b["rows"]
        if len(batch_rows) != b["rows"] or keys_sha256([row_key(r) for r in batch_rows]) != b["keys_sha256"]:
            raise Refused(f"piece {piece_id}: batch {b['batch']} does not hold the prompts the manifest lists")
        out.append((b, batch_rows))
    if start != len(rows):
        raise Refused(f"piece {piece_id}: {len(rows) - start} rows outside the listed batches")
    return out


def read_attempt_file(path: Path) -> dict:
    """Parse one session's attempt file of one piece. Returns its complete batches (with their answers),
    the batches that were started but not finished, and whether the last line was torn by a stop."""
    session = path.stem
    text = path.read_text(encoding="utf-8")
    lines = text.split("\n")
    torn = None
    if lines and lines[-1] == "":
        lines.pop()
    elif lines:                                   # no newline at the end: the last write was cut
        torn = lines.pop()
    parsed = []
    for i, line in enumerate(lines):
        try:
            parsed.append(json.loads(line))
        except json.JSONDecodeError:
            if i == len(lines) - 1 and torn is None:
                torn = line
                break
            raise Refused(f"{path}: line {i + 1} is not JSON and is not the last line")
    complete, interrupted, open_batch, position = [], [], None, 0
    for d in parsed:
        if d.get("session") != session:
            raise Refused(f"{path}: a line of session {d.get('session')!r} in the file of session {session}")
        kind = d.get("kind")
        if kind == "batch_start":
            if open_batch is not None:
                interrupted.append(open_batch)
            open_batch = {"batch": d["batch"], "purpose": d.get("purpose"), "start": d, "answers": [],
                          "session": session, "position": position}
            position += 1
        elif kind == "answer":
            if open_batch is None or d.get("batch") != open_batch["batch"]:
                raise Refused(f"{path}: an answer outside its batch")
            open_batch["answers"].append(d)
        elif kind == "batch_done":
            if open_batch is None or d.get("batch") != open_batch["batch"]:
                raise Refused(f"{path}: batch_done without its batch_start")
            ok = (d.get("answers_sha256") == sha256("\n".join(canon(a) for a in open_batch["answers"]))
                  and d.get("n") == len(open_batch["answers"])
                  and d.get("keys_sha256") == keys_sha256([a["key"] for a in open_batch["answers"]]))
            if not ok:
                raise Refused(f"{path}: batch {d['batch']} does not match its batch_done checksum")
            open_batch["done"] = d
            complete.append(open_batch)
            open_batch = None
        else:
            raise Refused(f"{path}: unknown line kind {kind!r}")
    if open_batch is not None:
        interrupted.append(open_batch)
    return {"session": session, "complete": complete, "interrupted": interrupted, "torn": torn is not None}


def scan_piece(work: Path, piece_id: str) -> list[dict]:
    folder = work / "attempts" / piece_id
    return [read_attempt_file(p) for p in sorted(folder.glob("*.jsonl"))] if folder.exists() else []


def done_batches(manifest: dict, work: Path, piece_id: str) -> set[int]:
    """Batches of the piece that some session finished under this pin; refuses work done under another."""
    entry = piece_entry(manifest, piece_id)
    expected = {b["batch"]: b["keys_sha256"] for b in entry["batches"]}
    done = set()
    for f in scan_piece(work, piece_id):
        for a in f["complete"]:
            d = a["done"]
            if d.get("pin_sha256") != manifest["pin_sha256"]:
                raise Refused(f"attempts/{piece_id}/{f['session']}.jsonl holds answers made under another pin")
            if expected.get(a["batch"]) != d["keys_sha256"]:
                raise Refused(f"attempts/{piece_id}/{f['session']}.jsonl: batch {a['batch']} holds other prompts")
            done.add(a["batch"])
    return done


# environment

def run_text(cmd: str) -> str:
    try:
        return subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=60).stdout.strip()
    except Exception as exc:                       # noqa: BLE001 - recorded, never fatal
        return f"unavailable: {exc}"


def environment() -> dict:
    from importlib import metadata
    import platform
    versions = {}
    for name in PACKAGES:
        try:
            versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            versions[name] = None
    return {"python": sys.version.split()[0], "platform": platform.platform(),
            "gpu": next(iter(run_text("nvidia-smi --query-gpu=name --format=csv,noheader").splitlines()), None),
            "gpu_driver": run_text("nvidia-smi --query-gpu=driver_version --format=csv,noheader"),
            "gpu_memory_total": run_text("nvidia-smi --query-gpu=memory.total --format=csv,noheader"),
            "cuda_version": next((line.split("CUDA Version:")[1].strip(" |") for line in run_text("nvidia-smi").splitlines()
                                  if "CUDA Version:" in line), None),
            "packages": versions}


class VllmEngine:
    """The pinned build, loaded with exactly the manifest's settings."""

    def __init__(self, pin: dict):
        for name in ("torch", "vllm"):
            if name in sys.modules:
                raise Refused(f"{name} is already imported in this process; run the runner as its own process")
        os.environ.update(pin["env"])
        t0 = time.time()
        import vllm
        from vllm import LLM, SamplingParams
        if f"vllm=={vllm.__version__}" != pin["engine"]:
            raise Refused(f"vllm {vllm.__version__} is installed, the pin is {pin['engine']}")
        self.SamplingParams = SamplingParams
        # the tokenizer's revision is passed even when it is the model's own repository, so nothing is
        # taken from the repository's latest state
        self.llm = LLM(model=pin["model"], revision=pin["revision"], tokenizer=pin["tokenizer"],
                       tokenizer_revision=pin["tokenizer_revision"], **pin["load"])
        self.tok = self.llm.get_tokenizer()
        template = sha256(self.tok.chat_template or "")
        if template != pin["chat_template_sha256"]:
            raise Refused(f"chat template {template} is not the pinned {pin['chat_template_sha256']}")
        kv = None
        try:
            cache = self.llm.llm_engine.vllm_config.cache_config
            kv = {"num_gpu_blocks": cache.num_gpu_blocks, "block_size": cache.block_size,
                  "tokens": cache.num_gpu_blocks * cache.block_size}
        except Exception as exc:                   # noqa: BLE001 - recorded only
            kv = {"unavailable": repr(exc)[:200]}
        self.info = {"provider_version": provider_version({**pin, "engine": f"vllm=={vllm.__version__}"}),
                     "chat_template_sha256": template, "load_seconds": round(time.time() - t0, 1),
                     "kv_cache": kv, "gpu_memory_after_load": run_text(
                         "nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader")}

    def prompt_ids(self, row: dict) -> list[int]:
        ids = self.tok.apply_chat_template(row["messages"], tokenize=True, add_generation_prompt=True)
        return list(ids["input_ids"] if hasattr(ids, "keys") else ids)

    def generate(self, rows: list[dict], ids: list[list[int]]) -> list[dict]:
        def params(r):
            p = r["params"]
            return self.SamplingParams(temperature=p["temperature"], top_p=p["top_p"], max_tokens=p["max_tokens"],
                                       stop=p["stop"], seed=p.get("seed", 0))
        outs = self.llm.generate([{"prompt_token_ids": x} for x in ids], [params(r) for r in rows], use_tqdm=False)
        result = []
        for o in outs:
            c = o.outputs[0]
            result.append({"raw_response": c.text, "finish_reason": c.finish_reason, "stop_reason": str(c.stop_reason),
                           "tokens_in": len(o.prompt_token_ids), "tokens_out": len(c.token_ids),
                           "output_ids_sha256": sha256(canon(list(c.token_ids)))})
        return result


# the session

def append(path: Path, text: str) -> None:
    """One write, then flush and fsync, so a stop leaves either the whole text or a torn last line."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as fh:
        fh.write(text)
        fh.flush()
        os.fsync(fh.fileno())


def run_session(manifest_path: Path, manifest_sha: str, pieces: list[str], replicate: list[str], account: str,
                work: Path | None = None, engine_factory=None, env_probe=environment, session_id: str | None = None,
                log=print, runner_path: Path | None = None) -> str:
    """Answer the requested pieces' unfinished batches (and the replicate pieces' batches) in one session."""
    manifest, _raw = load_manifest(manifest_path, manifest_sha)
    pin, root = manifest["pin"], manifest_path.parent
    work = work or root
    own = sha256((runner_path or Path(__file__)).read_bytes())
    if own != pin["runner_sha256"]:
        raise Refused(f"this runner has sha256 {own}; the manifest pins {pin['runner_sha256']}")
    if not ACCOUNT.match(account):
        raise Refused("the account label must be 1 to 32 lower-case letters, digits or dashes")
    if set(pieces) & set(replicate):
        raise Refused("a piece cannot be both answered and replicated in one session")
    plan = []                                      # (piece, purpose, batch entry, rows)
    if manifest.get("canary"):
        plan += [(CANARY, "canary", b, rows) for b, rows in load_piece(manifest, root, CANARY)]
    for pid in pieces:
        if pid == CANARY:
            raise Refused("the canary is answered at the start of every session; do not list it")
        finished = done_batches(manifest, work, pid)
        plan += [(pid, "answer", b, rows) for b, rows in load_piece(manifest, root, pid) if b["batch"] not in finished]
    for pid in replicate:
        plan += [(pid, "replicate", b, rows) for b, rows in load_piece(manifest, root, pid)]

    sid = session_id or new_session_id()
    session_file = work / "sessions" / f"{sid}.jsonl"
    env = env_probe()
    gpu = env.get("gpu")
    start = {"kind": "start", "session": sid, "account": account, "started_utc": now(), "label": manifest["label"],
             "manifest_sha256": manifest_sha, "pin_sha256": manifest["pin_sha256"], "runner_sha256": own,
             "pieces": pieces, "replicate": replicate, "planned_batches": [[p, u, b["batch"]] for p, u, b, _ in plan],
             "environment": env, "env_set": pin["env"]}
    append(session_file, canon(start) + "\n")
    log(f"session {sid} on {account}: {len(plan)} batches planned ({sum(len(r) for *_, r in plan)} prompts)")
    if gpu != pin["gpu"]:
        append(session_file, canon({"kind": "refused", "session": sid, "reason": f"gpu {gpu!r}"}) + "\n")
        raise Refused(f"GPU {gpu!r} is not the pinned {pin['gpu']!r}")
    try:
        engine = (engine_factory or VllmEngine)(pin)
    except Refused as exc:
        append(session_file, canon({"kind": "refused", "session": sid, "reason": str(exc)}) + "\n")
        raise
    if engine.info["provider_version"] != pin["provider_version"]:
        raise Refused(f"the engine reports {engine.info['provider_version']}, the pin is {pin['provider_version']}")
    append(session_file, canon({"kind": "loaded", "session": sid, "loaded_utc": now(), **engine.info}) + "\n")
    log(f"loaded {engine.info['provider_version']} in {engine.info['load_seconds']} s; kv cache {engine.info['kv_cache']}")

    t_session, done_count = time.time(), 0
    for pid, purpose, b, rows in plan:
        keys = [row_key(r) for r in rows]
        attempt_file = work / "attempts" / pid / f"{sid}.jsonl"
        ids = [engine.prompt_ids(r) for r in rows]
        for r, x in zip(rows, ids):
            if "prompt_tokens" in r and len(x) != r["prompt_tokens"]:
                raise Refused(f"{r['prompt_hash'][:12]}: {len(x)} prompt tokens here, {r['prompt_tokens']} at the split")
        append(attempt_file, canon({"kind": "batch_start", "session": sid, "piece": pid, "batch": b["batch"],
                                    "purpose": purpose, "keys_sha256": b["keys_sha256"], "started_utc": now()}) + "\n")
        t0 = time.time()
        outs = engine.generate(rows, ids)
        seconds = time.time() - t0
        answers = []
        for r, key, x, o in zip(rows, keys, ids, outs):
            answers.append({"kind": "answer", "session": sid, "piece": pid, "batch": b["batch"], "key": key,
                            "prompt_hash": r["prompt_hash"], "sample_idx": int(r.get("sample_idx", 0)),
                            "model_id": r["model_id"], "provider_version": engine.info["provider_version"],
                            "prompt_ids_sha256": sha256(canon(x)), "gen_ms": seconds * 1000 / len(rows), **o})
        lines = [canon(a) for a in answers]
        done = {"kind": "batch_done", "session": sid, "piece": pid, "batch": b["batch"], "purpose": purpose,
                "n": len(lines), "keys_sha256": b["keys_sha256"], "answers_sha256": sha256("\n".join(lines)),
                "pin_sha256": manifest["pin_sha256"], "seconds": round(seconds, 2), "finished_utc": now(),
                "tokens_in": sum(a["tokens_in"] for a in answers), "tokens_out": sum(a["tokens_out"] for a in answers)}
        append(attempt_file, "\n".join(lines + [canon(done)]) + "\n")
        done_count += 1
        log(f"{pid} batch {b['batch']} ({purpose}) done: {len(rows)} prompts in {seconds:.1f} s "
            f"[{done_count}/{len(plan)}, {time.time() - t_session:.0f} s]")
    append(session_file, canon({"kind": "end", "session": sid, "ended_utc": now(), "batches_done": done_count,
                                "generate_seconds": round(time.time() - t_session, 1),
                                "gpu_memory_after_run": run_text(
                                    "nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader")}) + "\n")
    log(f"DONE session {sid}")
    return sid


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manifest", type=Path, required=True)
    ap.add_argument("--manifest-sha256", required=True, help="the checksum of the frozen manifest, typed in by hand")
    ap.add_argument("--pieces", default="", help="comma-separated piece ids whose unfinished batches to answer")
    ap.add_argument("--replicate", default="", help="comma-separated piece ids to answer again in full")
    ap.add_argument("--account", required=True, help="a label for the Colab account, such as session-2 (no e-mail)")
    ap.add_argument("--work", type=Path, default=None, help="folder of attempts/, sessions/, logs/ (default: the manifest's)")
    args = ap.parse_args(argv)
    def split(s):
        return ([x for x in s.split(",") if x])
    work = args.work or args.manifest.parent
    sid = new_session_id()
    log_path = work / "logs" / f"{sid}.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    print(f"session {sid}; log {log_path}", flush=True)
    # From here on, this process and the engine it spawns write into the session's log.
    fd = os.open(log_path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o644)
    os.dup2(fd, 1)
    os.dup2(fd, 2)

    def log(msg: str) -> None:
        print(f"[runner {now()}] {msg}", flush=True)

    try:
        run_session(args.manifest.resolve(), args.manifest_sha256, split(args.pieces), split(args.replicate),
                    args.account, work=work.resolve(), session_id=sid, log=log)
    except Refused as exc:
        log(f"REFUSED: {exc}")
        return 3
    return 0


if __name__ == "__main__":
    sys.exit(main())
