"""Extract documentation from the GitChameleon images and build per-environment indexes."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import gzip
import json
from pathlib import Path
import sys
import time
import uuid

DEMO = Path(__file__).resolve().parents[2]
if str(DEMO) not in sys.path:
    sys.path.insert(0, str(DEMO))

from adaptcode import paths  # noqa: E402

from analysis.gitchameleon import environments as env  # noqa: E402
from analysis.gitchameleon import u_core as core  # noqa: E402

HERE = Path(__file__).resolve().parent
OUT, WORK = core.OUT, core.WORK
HOST_SECONDS = 330              # per image: the walk's own limit plus start-up and transfer
OUTPUT_CAP = 384 * 1024 * 1024  # bytes of documentation accepted from one image
PARALLEL_IMAGES = 2


def write_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True, ensure_ascii=False) + "\n", encoding="utf-8")


def recorded_engine() -> str:
    if not (OUT / "engine.json").exists():
        raise SystemExit("run `engine` first")
    current = env.engine_record()
    stored = json.loads((OUT / "engine.json").read_text())
    if current["engine_sha256"] != stored["engine_sha256"]:
        raise SystemExit("the container engine changed since `engine` was recorded; run `engine` and `attest` again")
    return current["engine_sha256"]


def require_attested() -> None:
    from adaptcode.evaluation import gitchameleon as vp
    engine_sha256 = recorded_engine()
    for key, row in vp.bundle().items():
        if not env.attested(key, row, engine_sha256):
            raise SystemExit(f"environment {key[:12]} is not attested under the current engine; run `attest`")


# engine
def cmd_engine(_args) -> None:
    record = env.engine_record()
    write_json(OUT / "engine.json", record)
    print(json.dumps({"fields_that_differ": record["fields_that_differ"],
                      "engine": record["engine"]["ServerVersion"]}))


def cmd_attest(_args) -> None:
    from adaptcode.evaluation import gitchameleon as vp
    summary = env.attest_all(vp.bundle(), recorded_engine())
    print(json.dumps(summary))
    if summary["failed"]:
        raise SystemExit("one or more environment checks failed")


# corpus
def run_worker(image: str, payload: dict) -> tuple[list[dict], dict, dict]:
    """One documentation walk in a fresh container with the evaluator’s isolation settings (no network, read-only
    root, 1 CPU, 2 GiB, unprivileged user). Returns the units, the worker's summary and the receipt."""
    from adaptcode.evaluation.runner import _bounded_process, docker_arguments, remove_container

    worker = (HERE / "doc_worker.py").read_text(encoding="utf-8")
    name = "adaptcode-u-docs-" + uuid.uuid4().hex
    started = time.monotonic()
    try:
        rc, out, err = _bounded_process(docker_arguments(image, name, worker),
                                        json.dumps(payload, sort_keys=True).encode(), HOST_SECONDS, OUTPUT_CAP)
    finally:
        if not remove_container(name):
            raise RuntimeError("documentation container cleanup not established")
    units, summary, stray = [], None, []
    for line in out.decode("utf-8", "replace").splitlines():
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except ValueError:          # the worker's last-resort traceback, kept for the error message
            stray.append(line[:200])
            continue
        if "summary" in row:
            summary = row["summary"]
        else:
            units.append(row)
    if rc != 0 or summary is None or summary.get("status") != "ok":
        raise RuntimeError(f"documentation walk failed (rc {rc}): {json.dumps(summary)[:300]} "
                           f"{err[-300:]!r} {' | '.join(stray[-6:])}")
    if stray:
        raise RuntimeError("the worker printed lines that are not units: " + " | ".join(stray[:3]))
    receipt = {"worker_sha256": core.sha_text(worker), "payload": payload, "output_bytes": len(out),
               "elapsed_seconds": round(time.monotonic() - started, 2)}
    return units, summary, receipt


def corpus_one(key: str, row: dict) -> dict:
    path = WORK / "corpus" / f"{key}.jsonl.gz"
    record_path = WORK / "corpus" / f"{key}.json"
    if path.exists() and record_path.exists():
        return json.loads(record_path.read_text())
    module = core.import_name(row["declared_spec"]["library"])
    payload = {"module": module, "roots": [module, "_" + module], **core.WALK}
    record = {"environment_key": key, "image_id": row["image_id"], "module": module,
              "library": row["declared_spec"]["library"].casefold(),
              "version": row["installed_target_version"]}
    try:
        units, summary, receipt = run_worker(row["image_id"], payload)
        text = "".join(json.dumps(unit, sort_keys=True, ensure_ascii=False) + "\n" for unit in units)
        path.parent.mkdir(parents=True, exist_ok=True)
        with gzip.GzipFile(path, "wb", mtime=0) as stream:
            stream.write(text.encode("utf-8"))
        record.update(status="ok", units=len(units), corpus_sha256=core.sha_text(text),
                      corpus_chars=sum(len(u.get("d") or "") for u in units), walk=summary, **receipt)
    except Exception as error:
        record.update(status="failed", error=f"{type(error).__name__}: {str(error)[:600]}")
    if record["status"] == "ok":
        write_json(record_path, record)
    return record


def cmd_corpus(args) -> None:
    from adaptcode.evaluation import gitchameleon as vp
    require_attested()
    rows = vp.bundle()
    keys = sorted(rows) if not args.only else [k for k in sorted(rows) if k.startswith(args.only)]

    def job(key):
        record = corpus_one(key, rows[key])
        print(json.dumps({"environment": key[:12], "library": record["library"], "version": record["version"],
                          "status": record["status"], "units": record.get("units"),
                          "seconds": record.get("elapsed_seconds"),
                          "stopped_by": (record.get("walk") or {}).get("stopped_by"),
                          "error": record.get("error")}), flush=True)
        return record

    with ThreadPoolExecutor(PARALLEL_IMAGES) as pool:
        records = list(pool.map(job, keys))
    if args.only:
        return
    failed = [r["environment_key"] for r in records if r["status"] != "ok"]
    manifest = {"walk_settings": core.WALK, "worker_sha256": core.file_sha(HERE / "doc_worker.py"),
                "environments": len(records), "failed": failed,
                "units_total": sum(r.get("units", 0) for r in records),
                "rows": [{k: r.get(k) for k in ("environment_key", "image_id", "library", "version", "module",
                                                "status", "units", "corpus_sha256", "corpus_chars", "walk",
                                                "output_bytes", "elapsed_seconds", "error")} for r in records]}
    write_json(OUT / "corpus_manifest.json", manifest)
    print(json.dumps({"environments": len(records), "failed": len(failed), "units": manifest["units_total"]}))


def load_units(key: str) -> list[dict]:
    with gzip.open(WORK / "corpus" / f"{key}.jsonl.gz", "rt", encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def corpus_rows() -> dict[str, dict]:
    manifest = json.loads((OUT / "corpus_manifest.json").read_text())
    if manifest["failed"]:
        raise SystemExit("the corpus is incomplete; see corpus_manifest.json")
    return {row["environment_key"]: row for row in manifest["rows"]}


# index
def cmd_index(_args) -> None:
    import yaml
    cfg = yaml.safe_load((paths.CONFIGS / "ds1000.yaml").read_text())["retrieval"]["bm25"]
    rows, out_rows = corpus_rows(), []
    for key in sorted(rows):
        units = load_units(key)
        if core.sha_text("".join(json.dumps(u, sort_keys=True, ensure_ascii=False) + "\n" for u in units)) \
                != rows[key]["corpus_sha256"]:
            raise SystemExit(f"corpus {key[:12]} differs from its manifest checksum")
        texts, passages = core.corpus_passages(units)
        directory = WORK / "index" / key
        stats = core.build_index(texts, directory, cfg["k1"], cfg["b"])
        lengths = [len(t) for t in texts]
        out_rows.append({"environment_key": key, "library": rows[key]["library"], "version": rows[key]["version"],
                         "units": len(units), "passages": len(texts),
                         "passages_sha256": core.sha_text(json.dumps(passages)),
                         "passage_chars": core.summary(lengths), "longest_passage": max(lengths, default=0),
                         "identifier_vocab": stats["identifier_vocab"], "word_vocab": stats["word_vocab"]})
        print(json.dumps({"environment": key[:12], "library": rows[key]["library"], "passages": len(texts)}),
              flush=True)
    write_json(OUT / "index_manifest.json", {"k1": cfg["k1"], "b": cfg["b"], "max_chars": core.MAX_CHARS,
                                             "header_max": core.HEADER_MAX, "rows": out_rows})


# retrieve
def tokenizer():
    from adaptcode.prompt import get_tokenizer
    return get_tokenizer(core.QWEN_TOKENIZER, core.QWEN_REV)


def cmd_retrieve(_args) -> None:
    index_rows = {r["environment_key"]: r for r in json.loads((OUT / "index_manifest.json").read_text())["rows"]}
    tok = tokenizer()
    tasks = core.roster()
    by_env: dict[str, list[dict]] = {}
    for row in tasks:
        by_env.setdefault(row["environment_key"], []).append(row)
    public, private = [], []
    for key in sorted(by_env):
        units = load_units(key)
        texts, passages = core.corpus_passages(units)
        if core.sha_text(json.dumps(passages)) != index_rows[key]["passages_sha256"]:
            raise SystemExit(f"passages of {key[:12]} differ from the index manifest")
        bodies = [core.unit_body(units[u])[s:e] for u, s, e in passages]
        index = core.load_index(WORK / "index" / key, len(texts))
        for row in by_env[key]:
            ranked = index.ranked(core.query_text(row["task"]), core.CANDIDATES)
            kept, skipped = core.select_units(ranked, bodies)
            # the task's ranked pool (up to 50 passages, duplicates skipped): the donor side of the top-50
            # donor search of the placebo (evaluator's decision of 11 November)
            pool, _ = core.select_units(ranked, bodies, core.CANDIDATES)
            assert pool[:len(kept)] == kept
            scores = dict(ranked)
            out_units, private_units = [], []
            for passage in kept:
                unit_index, start, end = passages[passage]
                unit = units[unit_index]
                ids = tok.encode(texts[passage], add_special_tokens=False)
                text = texts[passage] if len(ids) <= core.UNIT_TOKENS else tok.decode(ids[:core.UNIT_TOKENS])
                out_units.append({"name": unit["q"], "kind": unit["k"], "start": start, "end": end,
                                  "score": round(scores[passage], 4), "tokens_full": len(ids),
                                  "tokens_kept": min(len(ids), core.UNIT_TOKENS),
                                  "text_sha256": core.sha_text(text)})
                private_units.append({"name": unit["q"], "text": text, "full_text": texts[passage],
                                      "source": core.source_label(row["library"], row["version"], unit["q"])})
            public.append({"task_id": row["task_id"], "group_id": row["group_id"], "environment_key": key,
                           "library": row["library"], "version": row["version"],
                           "duplicates_skipped": skipped, "units": out_units})
            private.append({"task_id": row["task_id"], "units": private_units,
                            "pool": [{"name": units[passages[p][0]]["q"], "full_text": texts[p],
                                      "source": core.source_label(row["library"], row["version"],
                                                                  units[passages[p][0]]["q"])} for p in pool]})
    order = {row["task_id"]: i for i, row in enumerate(tasks)}
    public.sort(key=lambda r: order[r["task_id"]])
    private.sort(key=lambda r: order[r["task_id"]])
    (OUT / "retrieval_d.jsonl").write_text("".join(json.dumps(r, sort_keys=True) + "\n" for r in public))
    (WORK / "units_d.jsonl").write_text("".join(json.dumps(r, sort_keys=True, ensure_ascii=False) + "\n"
                                                for r in private), encoding="utf-8")
    print(json.dumps({"tasks": len(public), "with_3_units": sum(len(r["units"]) == core.TOP_K for r in public),
                      "with_no_unit": sum(not r["units"] for r in public)}))


# placebo
def cmd_placebo(_args) -> None:
    tok = tokenizer()
    tasks = core.roster()
    group = {row["task_id"]: row["group_id"] for row in tasks}
    real = {r["task_id"]: r["units"] for r in map(json.loads, (WORK / "units_d.jsonl").read_text().splitlines())}
    kept_lengths = {task: [len(tok.encode(u["text"], add_special_tokens=False)) for u in units]
                    for task, units in real.items()}
    pools = {r["task_id"]: r["pool"] for r in map(json.loads, (WORK / "units_d.jsonl").read_text().splitlines())}
    pool_texts = {task: [u["full_text"] for u in units] for task, units in pools.items()}
    pool_lengths = {task: [len(tok.encode(t, add_special_tokens=False)) for t in texts]
                    for task, texts in pool_texts.items()}
    public, private = [], []
    for row in tasks:
        task = row["task_id"]
        donors = [other for other in real if group[other] != group[task]]
        # evaluator's decision of 11 November: the deterministic top-50 donor search
        choice = core.placebo_from_pool(task, kept_lengths[task], donors, pool_texts, pool_lengths, tok)
        units = []
        if choice["donor"] is not None:
            for text, index in zip(choice["units"], choice["positions"]):
                donor_unit = pools[choice["donor"]][index]
                units.append({"name": donor_unit["name"], "text": text, "source": donor_unit["source"]})
        lengths = choice["lengths"]
        public.append({"task_id": task, "donor_task_id": choice["donor"],
                       "donor_group_id": group.get(choice["donor"]), "donor_fits": choice["shortfall_tokens"] == 0,
                       "donor_unit_order": choice["positions"],
                       "shortfall_tokens": choice["shortfall_tokens"], "real_tokens": kept_lengths[task],
                       "placebo_tokens": lengths, "same_lengths": lengths == kept_lengths[task],
                       "names": [u["name"] for u in units],
                       "text_sha256": [core.sha_text(u["text"]) for u in units]})
        private.append({"task_id": task, "units": units})
    (OUT / "placebo_p.jsonl").write_text("".join(json.dumps(r, sort_keys=True) + "\n" for r in public))
    (WORK / "units_p.jsonl").write_text("".join(json.dumps(r, sort_keys=True, ensure_ascii=False) + "\n"
                                                for r in private), encoding="utf-8")
    print(json.dumps({"tasks": len(public), "same_lengths": sum(r["same_lengths"] for r in public),
                      "donor_fits": sum(r["donor_fits"] for r in public)}))


# certify
def cmd_certify(_args) -> None:
    from collections import Counter, defaultdict
    from adaptcode.evaluation.conversation import baseline_messages

    tok = tokenizer()
    tasks = core.roster()
    d_public = [json.loads(line) for line in (OUT / "retrieval_d.jsonl").read_text().splitlines()]
    p_public = [json.loads(line) for line in (OUT / "placebo_p.jsonl").read_text().splitlines()]
    d_units = {r["task_id"]: r["units"] for r in map(json.loads, (WORK / "units_d.jsonl").read_text().splitlines())}
    p_units = {r["task_id"]: r["units"] for r in map(json.loads, (WORK / "units_p.jsonl").read_text().splitlines())}
    corpus = corpus_rows()
    index_rows = {r["environment_key"]: r for r in json.loads((OUT / "index_manifest.json").read_text())["rows"]}

    def tokens(messages) -> int:
        return len(tok.apply_chat_template(messages, tokenize=True, add_generation_prompt=True))

    per_task, by_library = [], defaultdict(list)
    prompts = {"A0": [], "D": [], "P": []}
    for row, d_row in zip(tasks, d_public):
        task = row["task"]
        assert d_row["task_id"] == row["task_id"]
        words = core.api_words(task)
        d_text = "\n".join(u["text"] for u in d_units[row["task_id"]])
        p_text = "\n".join(u["text"] for u in p_units[row["task_id"]])
        counts = {"A0": tokens(baseline_messages(task)),
                  "D": tokens(core.context_messages(task, d_units[row["task_id"]])),
                  "P": tokens(core.context_messages(task, p_units[row["task_id"]]))}
        for name, value in counts.items():
            prompts[name].append(value)
        item = {"task_id": row["task_id"], "library": row["library"], "units": len(d_row["units"]),
                "api_words": len(words), "api_words_in_d": core.words_found(words, d_text),
                "api_words_in_p": core.words_found(words, p_text), "prompt_tokens": counts}
        per_task.append(item)
        by_library[row["library"]].append(item)

    def share(items, field):
        with_words = [i for i in items if i["api_words"]]
        if not with_words:
            return None
        return round(100 * sum(i[field] / i["api_words"] for i in with_words) / len(with_words), 1)

    environments_by_library = defaultdict(list)
    for key, row in corpus.items():
        environments_by_library[row["library"]].append(key)
    libraries = []
    for library in sorted(by_library):
        items, keys = by_library[library], sorted(environments_by_library[library])
        libraries.append({"library": library, "tasks": len(items), "environments": len(keys),
                          "units_per_environment": core.summary([corpus[k]["units"] for k in keys]),
                          "passages_per_environment": core.summary([index_rows[k]["passages"] for k in keys]),
                          "tasks_with_3_units": sum(i["units"] == core.TOP_K for i in items),
                          "api_word_share_d": share(items, "api_words_in_d"),
                          "api_word_share_p": share(items, "api_words_in_p")})
    kinds = Counter(u["kind"] for r in d_public for u in r["units"])
    walks = [corpus[k]["walk"] for k in sorted(corpus)]
    result = {
        "status": "preparation, label-free; nothing frozen, no model called",
        "settings": {"walk": core.WALK, "max_chars": core.MAX_CHARS, "header_max": core.HEADER_MAX,
                     "top_k": core.TOP_K, "candidates": core.CANDIDATES, "unit_tokens": core.UNIT_TOKENS,
                     "placebo_seed": core.PLACEBO_SEED,
                     "tokenizer": {"name": core.QWEN_TOKENIZER, "revision": core.QWEN_REV}},
        "corpus": {"environments": len(corpus), "units": sum(r["units"] for r in corpus.values()),
                   "passages": sum(r["passages"] for r in index_rows.values()),
                   "walks_stopped_by": dict(Counter(w["stopped_by"] or "finished" for w in walks)),
                   "environments_with_modules_cut_by_depth": sum(bool(w["modules_cut_by_depth"]) for w in walks),
                   "modules_cut_by_depth": sum(w["modules_cut_by_depth"] for w in walks),
                   "import_errors": sum(w["import_error_count"] for w in walks),
                   "docs_cut_at_max_chars": sum(w["docs_cut"] for w in walks),
                   "longest_passage_chars": max(r["longest_passage"] for r in index_rows.values())},
        "retrieval_d": {"tasks": len(d_public),
                        "tasks_with_at_least_1_unit": sum(bool(r["units"]) for r in d_public),
                        "tasks_with_3_units": sum(len(r["units"]) == core.TOP_K for r in d_public),
                        "unit_kinds": dict(sorted(kinds.items())),
                        "units_cut_at_512_tokens": sum(u["tokens_full"] > core.UNIT_TOKENS
                                                       for r in d_public for u in r["units"]),
                        "unit_tokens": core.summary([u["tokens_kept"] for r in d_public for u in r["units"]]),
                        "duplicates_skipped": sum(r["duplicates_skipped"] for r in d_public),
                        "tasks_with_api_words": sum(bool(i["api_words"]) for i in per_task),
                        "api_word_share_d": share(per_task, "api_words_in_d"),
                        "api_word_share_p": share(per_task, "api_words_in_p")},
        "placebo_p": {"tasks": len(p_public), "same_lengths": sum(r["same_lengths"] for r in p_public),
                      "donor_fits": sum(r["donor_fits"] for r in p_public),
                      "without_donor": sum(r["donor_task_id"] is None for r in p_public),
                      "donor_libraries": dict(sorted(Counter(
                          next(t["library"] for t in tasks if t["task_id"] == r["donor_task_id"])
                          for r in p_public if r["donor_task_id"]).items())),
                      "shares_text_with_d": sum(bool(set(d["text_sha256"] for d in dr["units"])
                                                     & set(pr["text_sha256"]))
                                                for dr, pr in zip(d_public, p_public))},
        "prompt_tokens": {name: core.summary(values) for name, values in prompts.items()},
        "by_library": libraries,
    }
    write_json(OUT / "certification.json", result)
    print(json.dumps({k: result[k] for k in ("corpus", "retrieval_d", "placebo_p", "prompt_tokens")}, indent=1))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="step", required=True)
    for name, function in (("engine", cmd_engine), ("attest", cmd_attest), ("corpus", cmd_corpus),
                           ("index", cmd_index), ("retrieve", cmd_retrieve), ("placebo", cmd_placebo),
                           ("certify", cmd_certify)):
        step = sub.add_parser(name)
        step.set_defaults(function=function)
        if name == "corpus":
            step.add_argument("--only", default="", help="environment key prefix, for a trial walk (no manifest)")
    args = parser.parse_args()
    args.function(args)


if __name__ == "__main__":
    main()
