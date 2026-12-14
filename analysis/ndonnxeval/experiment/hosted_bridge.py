"""Prepare blinded prompts and score responses on the evaluator's machine.

Keep the map from prompt hashes to tasks and arms private. Check the answer
manifests and prompt coverage before reading tests. Score each distinct
candidate in a fresh container and report aggregate counts.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import os
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

from analysis.ndonnxeval import fresh_feasibility
from analysis.ndonnxeval.experiment import MODELS, RECALL_PROBE_SIZE
from analysis.ndonnxeval.experiment import prepare, score_and_analyse
from analysis.ndonnxeval.experiment.prepare import canonical_json, sha256_text, task_id
from analysis.gitchameleon import u_core


def _read_json(path: str | os.PathLike[str]) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _read_jsonl(path: str | os.PathLike[str]) -> list[dict]:
    rows: list[dict] = []
    with Path(path).open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def _read_gzip_jsonl(path: str | os.PathLike[str]) -> list[dict]:
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def _sha256_file(path: str | os.PathLike[str]) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _write_json(path: Path, value: Any) -> bytes:
    raw = (json.dumps(value, indent=1, sort_keys=True, ensure_ascii=False) + "\n").encode("utf-8")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(raw)
    return raw


def _eligible_ids(results_dir: Path) -> list[str]:
    """The calibrated eligible ids minus the tasks the attribution check excluded."""
    calibration = _read_json(results_dir / "calibration_ndonnxeval.r1.json")
    attribution = _read_json(results_dir / "attribution_check.json")
    return [t for t in calibration["eligible"] if t not in set(attribution.get("not_exercised", []))]


def _sealed_tasks(work: Path, results_dir: Path) -> tuple[Mapping[str, Any], list[dict], list[str]]:
    """The field map, the eligible sealed tasks in calibration order, and their ids."""
    nd = _read_json(results_dir / "field_map.json")["ndonnxeval"]
    eligible_ids = _eligible_ids(results_dir)
    relative = Path(nd["data_file"])
    if relative.is_absolute() or ".." in relative.parts:
        raise ValueError("the data file must be relative to the sealed repository")
    direct = work / "sealed" / "ndonnxeval" / "repository" / relative
    if direct.is_file():
        repository = direct
    else:
        st = fresh_feasibility.Store(out=results_dir, work=work)
        repository = fresh_feasibility.ndonnx_root(st) / relative
    sealed_root = work / "sealed" / "ndonnxeval" / "repository"
    if not repository.resolve().is_relative_to(sealed_root.resolve()):
        raise ValueError("the data file must be inside the sealed repository")
    if "data_file_sha256" in nd and _sha256_file(repository) != nd["data_file_sha256"]:
        raise ValueError("sealed input differs from its field-map checksum")
    id_field = nd.get("id_field", "id")
    rows = fresh_feasibility.rows_of(repository.read_text(encoding="utf-8"), nd.get("format", "jsonl"))
    by_id = {str(row[id_field]): row for row in rows}
    if len(rows) != len(by_id) or len(set(eligible_ids)) != len(eligible_ids):
        raise ValueError("duplicate sealed or eligible task ID")
    missing = [identifier for identifier in eligible_ids if identifier not in by_id]
    if missing:
        raise ValueError(f"the sealed NdonnxEval repository is missing {len(missing)} eligible tasks")
    return nd, [by_id[identifier] for identifier in eligible_ids], eligible_ids


def _sealed_texts(nd: Mapping[str, Any], tasks: Sequence[Mapping[str, Any]]) -> list[str]:
    """The sealed canonical solutions and hidden tests used for leak checks."""
    fields = [nd.get("reference_field", "canonical_solution")]
    test_map = nd.get("test") or {}
    fields.append(test_map.get("field", "test"))
    texts: list[str] = []
    for task in tasks:
        for field in fields:
            value = task.get(field)
            if isinstance(value, str):
                texts.append(value)
    return texts


def _response_text(row: Mapping[str, Any]) -> Any:
    return row.get("raw_response", row.get("response", row.get("module")))


def run_hosted_prepare(
    work: str | os.PathLike[str],
    results_dir: str | os.PathLike[str],
    u_inputs: str | os.PathLike[str],
    u_retrieval: str | os.PathLike[str],
    tokenizer: Any,
    out_public: str | os.PathLike[str],
    out_private: str | os.PathLike[str],
    out_prompts: str | os.PathLike[str],
    *,
    expected_u_rows: int = 184,
    recall_probe_size: int = RECALL_PROBE_SIZE,
) -> dict[str, Any]:
    """Rebuild the preparation from sealed inputs; publish counts and blinded prompts only."""
    work, results_dir = Path(work), Path(results_dir)
    out_public, out_private, out_prompts = Path(out_public), Path(out_private), Path(out_prompts)
    nd, tasks, eligible_ids = _sealed_tasks(work, results_dir)

    corpus_rec = _read_json(results_dir / "corpus.r1.json")
    corpus_dir = work / "ndonnxeval" / "corpus" / f"environment-r{corpus_rec['environment_revision']}"
    units = _read_gzip_jsonl(corpus_dir / "units.jsonl.gz")
    texts, passages = u_core.corpus_passages(units)
    bodies = [u_core.unit_body(units[u])[s:e] for u, s, e in passages]
    index = u_core.load_index(corpus_dir / "index", len(texts))
    visible_field = nd["visible_prompt_fields"][0]
    scores_by_task = {
        task_id(task): dict(index.ranked(str(task[visible_field]), len(texts)))
        for task in tasks
    }
    families = _read_json(work / "families" / "family_ids.json")["ndonnxeval"]

    pools = prepare.reconstruct_u_donor_pools(
        u_inputs,
        work / "sealed" / "gitchameleon" / "dataset.jsonl",
        u_retrieval,
        tokenizer,
        work_dir=work / "tmp_u",
        expected_rows=expected_u_rows,
    )
    res = prepare.prepare_experiment(
        tasks, units, passages, bodies, scores_by_task, tokenizer,
        donor_pools=pools, families=families, recall_probe_size=recall_probe_size,
    )
    res["private"]["recall_prompt_map"] = [
        {"model": row["model"], "probe_id": row["probe_id"], "prompt_hash": row["prompt_hash"]}
        for row in res["prompts"] if row["kind"] == "recall_probe"
    ]

    sealed_texts = _sealed_texts(nd, tasks)
    fresh_feasibility.assert_count_only(res["public"])
    fresh_feasibility.leak_check(json.dumps(res["public"], sort_keys=True), sealed_texts)

    # Blinded generation prompts: {prompt_hash, messages} only, deduplicated and
    # sorted, one gzip per model.  Task ids, arms, probe ids, tests, and
    # references never reach the artifact.
    out_prompts.mkdir(parents=True, exist_ok=True)
    manifests: dict[str, dict[str, Any]] = {}
    for model in MODELS:
        blinded: dict[str, dict[str, Any]] = {}
        for row in res["prompts"]:
            if row["model"] != model:
                continue
            blinded.setdefault(
                row["prompt_hash"], {"prompt_hash": row["prompt_hash"], "messages": row["messages"]}
            )
        records = [blinded[prompt_hash] for prompt_hash in sorted(blinded)]
        payload = "".join(canonical_json(record) + "\n" for record in records)
        blob = gzip.compress(payload.encode("utf-8"), mtime=0)
        destination = out_prompts / f"prompts_{model}.jsonl.gz"
        destination.write_bytes(blob)
        manifests[model] = {
            "count": len(records),
            "sha256": hashlib.sha256(blob).hexdigest(),
            "jsonl_sha256": sha256_text(payload),
            "bytes": len(blob),
        }

    private_prep_bytes = _write_json(out_private / "private_prep.json", res["private"])
    private_prep_sha256 = hashlib.sha256(private_prep_bytes).hexdigest()
    prompt_manifest = {"models": manifests, "private_prep_sha256": private_prep_sha256}
    fresh_feasibility.assert_count_only(prompt_manifest)
    _write_json(out_public / "prep_summary.json", res["public"])
    _write_json(out_public / "prompt_manifests.json", prompt_manifest)
    return {
        "eligible_tasks": len(eligible_ids),
        "recall_prompts_per_model": len(res["private"]["recall_prompt_map"]) // len(MODELS),
        "models": {
            model: {"prompts": record["count"], "jsonl_sha256": record["jsonl_sha256"]}
            for model, record in manifests.items()
        },
        "private_prep_sha256": private_prep_sha256,
    }


def _verify_generations(
    answers_dir: Path,
    expected_manifests_dir: Path,
    private_prep: Mapping[str, Any],
) -> dict[str, list[dict]]:
    """Authenticate the committed manifests and hash presence BEFORE any hidden test is read."""
    generations: dict[str, list[dict]] = {}
    for model in MODELS:
        merged = _read_json(expected_manifests_dir / f"merged_{model}.json")
        path = answers_dir / f"generations_{model}.jsonl"
        if _sha256_file(path) != merged["generations_sha256"]:
            raise ValueError(f"generations for {model} do not match the committed answer manifest")
        rows = _read_jsonl(path)
        by_hash: dict[Any, dict] = {}
        for row in rows:
            digest = row.get("prompt_hash")
            if not isinstance(digest, str) or not digest or digest in by_hash:
                raise ValueError(f"invalid or duplicate prompt hash in generations for {model}")
            by_hash[digest] = row
        required = {
            cell["prompt_hash"] for cell in private_prep["cells"]
            if str(cell.get("model")) == model and cell.get("prompt_hash") is not None
        }
        required |= {
            row["prompt_hash"] for row in private_prep["recall_prompt_map"]
            if str(row["model"]) == model
        }
        missing = sorted(required - set(by_hash))
        if missing:
            raise ValueError(f"generations for {model} are missing {len(missing)} required prompt hashes")
        generations[model] = rows
    return generations


def run_hosted_score(
    work: str | os.PathLike[str],
    results_dir: str | os.PathLike[str],
    private_prep_path: str | os.PathLike[str],
    answers_dir: str | os.PathLike[str],
    expected_manifests_dir: str | os.PathLike[str],
    image_id: str,
    out_public: str | os.PathLike[str],
    out_private: str | os.PathLike[str],
    *,
    runner: Callable[..., Any] | None = None,
) -> dict[str, Any]:
    """Authenticate, join, and score; publish count-only results and private scored cells."""
    work, results_dir = Path(work), Path(results_dir)
    answers_dir, expected_manifests_dir = Path(answers_dir), Path(expected_manifests_dir)
    out_public, out_private = Path(out_public), Path(out_private)
    private_prep = _read_json(private_prep_path)

    # Manifest authentication and hash-presence checks precede every read of the
    # sealed tasks, so a bad manifest can never trigger a container run.
    generations = _verify_generations(answers_dir, expected_manifests_dir, private_prep)

    nd, tasks, _eligible = _sealed_tasks(work, results_dir)

    by_hash = {}
    for model, rows in generations.items():
        by_hash[model] = {row.get("prompt_hash"): row for row in rows}
    answers: list[dict] = []
    for cell in private_prep["cells"]:
        model = str(cell.get("model"))
        if model not in by_hash:
            raise ValueError(f"no verified generations file for model {model}")
        if cell.get("prompt_hash") is None:
            # Unmatched placebos generated no prompt; pass them straight through
            # so they stay missing in the scored output.
            answers.append(dict(cell))
            continue
        generation = by_hash[model][cell["prompt_hash"]]
        answer = dict(cell)
        answer["raw_response"] = _response_text(generation)
        answers.append(answer)

    manifest_payload = {
        "image_id": image_id,
        "models": {
            model: {
                "answers": sum(str(row.get("model")) == model for row in answers),
                "generations_sha256": _read_json(
                    expected_manifests_dir / f"merged_{model}.json"
                )["generations_sha256"],
            }
            for model in MODELS
        },
    }
    manifest_digest = sha256_text(canonical_json(manifest_payload))
    manifest = {**manifest_payload, "manifest_sha256": manifest_digest}
    scored = score_and_analyse.score_model_answers(
        answers, tasks,
        answer_merge_manifest=manifest,
        expected_manifest_sha256=manifest_digest,
        runner=runner,
        image_id=image_id,
        field_map=results_dir / "field_map.json",
    )

    recall_summary: dict[str, dict[str, Any]] = {}
    for model in MODELS:
        probes = {
            row["prompt_hash"]: row["probe_id"] for row in private_prep["recall_prompt_map"]
            if str(row["model"]) == model
        }
        rows = [
            {
                "model": model,
                "probe_id": probes[row.get("prompt_hash")],
                "response": _response_text(row),
            }
            for row in generations[model] if row.get("prompt_hash") in probes
        ]
        recall_summary[model] = score_and_analyse.score_recall_probe(
            rows, private_prep["recall_ground_truth"]
        )

    score_and_analyse.analyse_results(
        scored["cells"], preparation=private_prep, recall=recall_summary, output_dir=out_public,
    )
    scored_cells_bytes = _write_json(out_private / "scored_cells.json", scored)
    summary = {
        "image_id": image_id,
        "models": list(MODELS),
        "scoring": scored["public"],
        "recall_probe": recall_summary,
        "results_sha256": sha256_text((out_public / "RESULTS.json").read_text(encoding="utf-8")),
        "report_sha256": sha256_text((out_public / "REPORT.md").read_text(encoding="utf-8")),
        "scored_cells_sha256": hashlib.sha256(scored_cells_bytes).hexdigest(),
    }
    fresh_feasibility.assert_count_only(summary)
    _write_json(out_public / "scoring_summary.json", summary)

    sealed_texts = _sealed_texts(nd, tasks)
    for name in ("RESULTS.json", "REPORT.md", "scoring_summary.json"):
        fresh_feasibility.leak_check((out_public / name).read_text(encoding="utf-8"), sealed_texts)
    return summary


def _load_tokenizer(path: str):
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(path, local_files_only=True)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    prep = sub.add_parser("prepare", aliases=["hosted-prepare"], help="evaluator-side preparation from local files")
    prep.add_argument("--work", required=True, type=Path)
    prep.add_argument("--results-dir", required=True, type=Path)
    prep.add_argument("--u-inputs", required=True, type=Path)
    prep.add_argument("--u-retrieval", required=True, type=Path)
    prep.add_argument("--tokenizer-path", required=True)
    prep.add_argument("--out-public", required=True, type=Path)
    prep.add_argument("--out-private", required=True, type=Path)
    prep.add_argument("--out-prompts", required=True, type=Path)
    prep.add_argument("--expected-u-rows", type=int, default=184)
    prep.add_argument("--recall-probe-size", type=int, default=RECALL_PROBE_SIZE)

    score = sub.add_parser("score", aliases=["hosted-score"], help="evaluator-side hidden scoring from local files")
    score.add_argument("--work", required=True, type=Path)
    score.add_argument("--results-dir", required=True, type=Path)
    score.add_argument("--private-prep", required=True, type=Path)
    score.add_argument("--answers-dir", required=True, type=Path)
    score.add_argument("--expected-manifests-dir", required=True, type=Path)
    score.add_argument("--image-id", required=True)
    score.add_argument("--out-public", required=True, type=Path)
    score.add_argument("--out-private", required=True, type=Path)

    args = parser.parse_args(argv)
    if args.command in {"prepare", "hosted-prepare"}:
        summary = run_hosted_prepare(
            args.work, args.results_dir, args.u_inputs, args.u_retrieval,
            _load_tokenizer(args.tokenizer_path), args.out_public, args.out_private,
            args.out_prompts, expected_u_rows=args.expected_u_rows,
            recall_probe_size=args.recall_probe_size,
        )
    else:
        summary = run_hosted_score(
            args.work, args.results_dir, args.private_prep, args.answers_dir,
            args.expected_manifests_dir, args.image_id, args.out_public, args.out_private,
        )
    print(json.dumps(summary, indent=1, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
