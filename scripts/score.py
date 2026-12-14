"""Tier 2: run sandboxed scoring and experiment analyses on authorized inputs.

For each prepared DS-1000 database:
  execute --config configs/models/qwen-7b.yaml --generations PATH
  ds1000 analyse qwen-7b; ds1000 c3 qwen-7b; after all models, ds1000 holm
Use configs/ds1000.yaml for whole documents. For the routing comparison use
the 7B config with --routing, then routing routes and routing analyse.
Controls: controls score, controls analyse. GitChameleon: gitchameleon score MODEL,
gitchameleon analyse MODEL --exposure-mask results/gitchameleon/prior_exposure.csv.
Mixed stream: part-c {record,score,replay,analyse}, part-d {replay,analyse}.
NdonnxEval: ndonnx uses local evaluator assets and a pinned image; count-step
requires the authorized protocol files. Keep the scoring workspace private.
"""

import argparse
from contextlib import closing
import json
from pathlib import Path
from _tier2 import dispatch


def validate_merge(con, path, model_id, decode_hash):
    """Reject a partial or conflicting merge before writing to the first-answer cache."""
    expected = {
        (prompt, sample)
        for prompt, sample in con.execute(
            "SELECT DISTINCT prompt_hash, sample_idx FROM conditions WHERE model_id=? AND decode_hash=?",
            (model_id, decode_hash),
        )
    }
    if not expected:
        raise ValueError("no prepared conditions for the frozen model")
    cached = {
        (prompt, sample): response
        for prompt, sample, response in con.execute(
            "SELECT prompt_hash, sample_idx, raw_response FROM generations WHERE model_id=?", (model_id,)
        )
    }
    with path.open(encoding="utf-8") as stream:
        for line_no, line in enumerate(stream, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            if (
                not isinstance(row, dict)
                or not isinstance(row.get("prompt_hash"), str)
                or type(row.get("sample_idx", 0)) is not int
            ):
                raise ValueError(f"malformed generation key on line {line_no}")
            key = (row["prompt_hash"], row.get("sample_idx", 0))
            if row.get("model_id") != model_id or key not in expected or not isinstance(row.get("raw_response"), str):
                raise ValueError(f"unexpected, duplicate or malformed generation on line {line_no}")
            if key in cached and cached[key] != row["raw_response"]:
                raise ValueError(f"generation on line {line_no} conflicts with the cached answer")
            expected.remove(key)
    if expected:
        raise ValueError(f"generation file is missing {len(expected)} frozen prompt samples")


def execute(argv):
    from adaptcode import config, db, pipeline

    parser = argparse.ArgumentParser(description="Ingest merged generations and execute in the configured sandbox.")
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--generations", required=True, type=Path)
    parser.add_argument("--slots", type=int)
    parser.add_argument("--routing", action="store_true", help="score the separate 7B routing database")
    args = parser.parse_args(argv)
    cfg = config.load_config(args.config)
    path = config.resolve(cfg, "db")
    if args.routing:
        from analysis.mixed_workload.freeze_w import MODEL_FILE, WORK

        if args.config.resolve() != MODEL_FILE.resolve():
            parser.error("--routing requires configs/models/qwen-7b.yaml")
        path = WORK / "adaptcode.db"
    if not path.is_file():
        parser.error("prepare the database first")
    with closing(db.connect(path, init=False)) as con:
        model_id, decode_hash = cfg["model"]["id"], config.decode_hash(cfg)
        if db.get_config(con, "frozen_model_id") != model_id or db.get_config(con, "frozen_decode_hash") != decode_hash:
            parser.error("model or decode settings differ from the prepared database")
        try:
            validate_merge(con, args.generations, model_id, decode_hash)
        except ValueError as exc:
            parser.error(str(exc))
        report = pipeline.ingest(con, args.generations)
        if report["unknown_prompt"] or report["refused_fake"]:
            parser.error("generation file does not match the frozen prompts")
        result = pipeline.execute(con, cfg, slots=args.slots)
        return int(bool(result.get("infra_skipped")))


if __name__ == "__main__":
    raise SystemExit(
        dispatch(
            __doc__,
            {
                "execute": execute,
                "ds1000": "ds1000.analyse_n",
                "embedding-router": "ds1000.router_n route",
                "whole": "whole_document.run_g",
                "extension": "whole_document.run_extension",
                "routing": "mixed_workload.analyse_w",
                "controls": "mixed_workload.analyse_b",
                "part-c": "mixed_workload.analyse_c",
                "part-d": "mixed_workload.analyse_d",
                "gitchameleon": "gitchameleon.analyse_u",
                "diagnostic": "gitchameleon.diagnostic_b",
                "ndonnx": "ndonnxeval.experiment.hosted_bridge score",
                "count-step": "ndonnxeval.count_step.count_step",
            },
        )
    )
