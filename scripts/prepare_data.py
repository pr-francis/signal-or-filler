"""Tier 2: prepare licensed local assets in a separate experiment copy.

Run from the project root. Install the retrieval extra before building indexes.
Whole documents: whole corpus, whole index, whole prompts.
Listed pages: crb_docs SHARD.parquet [SHARD ...] --out PATH; then run
analysis/crb_check.py inside the pinned evaluation image (see its docstring).
DS-1000: ds1000 {passages,index,retrieve,placebo,bound,certify}, then
freeze-ds1000 {canary,prompts,split} MODEL and freeze-ds1000 manifest.
Controls: controls {passages,index,tasks,retrieve,leakage,calibrate,certify},
then freeze-controls {roster,prompts,split,manifest}. Part A uses freeze-routing.
GitChameleon: gitchameleon {engine,attest,corpus,index,retrieve,placebo,certify},
then freeze-gitchameleon. Mixed replay: mixed {flags,keys,tokens}, freeze-c, freeze-d.
NdonnxEval: ndonnx-first or ndonnx-rebuilt requires evaluator-supplied local inputs.
Freezes write new results; keep the offline evidence copy separate.
"""

import argparse
from contextlib import closing

from _tier2 import dispatch


def whole(argv):
    from adaptcode import config, db, pipeline

    parser = argparse.ArgumentParser(description="Prepare the whole-document DS-1000 matrix.")
    parser.add_argument("action", choices=("corpus", "index", "prompts"))
    parser.add_argument("--config", default=config.DEFAULT_CONFIG)
    parser.add_argument("--source", choices=config.SOURCES, help="default: all three")
    args = parser.parse_args(argv)
    cfg = config.load_config(args.config)
    if args.action == "prompts":
        from adaptcode import paths
        from adaptcode.index import available_sources

        # The historical tokenizer for retrieval stays pinned in ds1000.yaml.
        # Also pin the generation build so the piece splitter can validate it.
        if "revision" not in cfg["model"]:
            pinned = config.load_config(paths.MODELS / "qwen-7b.yaml")["model"]
            if cfg["model"]["id"] != pinned["id"]:
                parser.error("supply a model config with explicit generation pins")
            cfg = {**cfg, "model": {**pinned, **cfg["model"]}}
        if set(available_sources(cfg)) != set(config.SOURCES):
            parser.error("build the three whole-document indexes first")
        with closing(db.connect(config.resolve(cfg, "db"))) as con:
            pipeline.init_db(con, cfg)
            pipeline.load_problems(con, cfg)
            pipeline.build_retrievals(con, cfg)
            pipeline.build_prompts(con, cfg, config.resolve(cfg, "artifacts_dir") / "prompts.jsonl")
    else:
        from adaptcode import corpora, index

        action = corpora.build_docstore if args.action == "corpus" else index.build_index
        for name in [args.source] if args.source else config.SOURCES:
            action(cfg, name)


if __name__ == "__main__":
    raise SystemExit(
        dispatch(
            __doc__,
            {
                "whole": whole,
                "crb_docs": "crb_docs",
                "inventory": "whole_document.inventory",
                "retrieval": "whole_document.part_e",
                "ds1000": "ds1000.prep_n",
                "freeze-ds1000": "ds1000.freeze_n",
                "embed": "ds1000.router_n embed",
                "controls": "mixed_workload.prep_w",
                "freeze-controls": "mixed_workload.freeze_b",
                "freeze-routing": "mixed_workload.freeze_w",
                "mixed": "mixed_workload.prep_c",
                "freeze-c": "mixed_workload.freeze_c",
                "freeze-d": "mixed_workload.freeze_d",
                "gitchameleon": "gitchameleon.prep_u",
                "freeze-gitchameleon": "gitchameleon.freeze_u",
                "diagnostic": "gitchameleon.diagnostic_b",
                "ndonnx-first": "ndonnxeval.experiment.hosted_bridge prepare",
                "ndonnx-rebuilt": "ndonnxeval.experiment.rebuild hosted-prepare",
            },
        )
    )
