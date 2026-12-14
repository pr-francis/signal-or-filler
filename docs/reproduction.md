# Running new experiments

For the paper tables, run `uv sync --frozen --python 3.11` and `make reproduce`. The commands below generate new answers and overwrite files under `results/`. Use a separate working copy with the [datasets](datasets.md), a GPU for inference and a container engine for scoring.

## DS-1000

Build the CPU sandbox and prepare the whole-document prompts:

```sh
uv sync --frozen --extra retrieval --extra onnx
source .venv/bin/activate
docker build -t adaptcode/ds1000-env:v2 adaptcode/sandbox
for step in corpus index prompts; do
  python scripts/prepare_data.py whole "$step" || exit 1
done
work=artifacts/full
python scripts/generate.py pieces split --prompts "$work/prompts.jsonl" \
  --label whole-7b --batch-size 64 --batches-per-piece 8 --out "$work/split"
```

Run the generation steps below, then score with `python scripts/score.py execute --config configs/ds1000.yaml --generations artifacts/full/generations.jsonl`.

The [passage loader](../analysis/ds1000/prep_n.py) checks the exact original `artifacts/full/adaptcode.db`, which is not distributed. A new database generally has different bytes even when the verdicts agree. For a new study, record its digest and update the input pin in your copy.

With the original database and CodeRAG-Bench shards in source order:

```sh
python scripts/prepare_data.py retrieval passages
python scripts/prepare_data.py crb_docs data/crb-ds1000/*.parquet --out artifacts/full/analysis/crb_docs.json
docker run --rm --network none -v "$PWD/artifacts/full/analysis:/w:ro" \
  -v "$PWD/analysis:/a:ro" -e HOME=/tmp --entrypoint python adaptcode/ds1000-env:v2 \
  /a/crb_check.py /w/crb_docs.json > artifacts/full/analysis/crb_check.json
for step in passages index retrieve placebo bound certify; do
  python scripts/prepare_data.py ds1000 "$step" || exit 1
done
python scripts/prepare_data.py embed
for model in qwen-7b qwen-1.5b qwen-14b; do
  for step in canary prompts split; do
    python scripts/prepare_data.py freeze-ds1000 "$step" "$model" || exit 1
  done
done
python scripts/prepare_data.py freeze-ds1000 manifest
```

## Generation and scoring

Use a separate GPU environment with `vllm==0.15.1`. We used Tesla T4s, greedy decoding and a 512-token output limit. Save the checksum printed by `split` as `MANIFEST_SHA256`. Set `PIECES` to comma-separated piece IDs and `work` to `artifacts/full` or `artifacts/ds1000/$model`.

```sh
python scripts/generate.py run --manifest "$work/split/manifest.json" \
  --manifest-sha256 "$MANIFEST_SHA256" --pieces "$PIECES" --account session-1 --work "$work/split"
```

After all pieces finish, return to the CPU environment:

```sh
python scripts/generate.py pieces merge --manifest "$work/split/manifest.json" \
  --prompts "$work/prompts.jsonl" --work "$work/split" \
  --out "$work/generations.jsonl" --report "$work/merge_report.json"
```

For each passage model, run:

```sh
python scripts/score.py execute --config "configs/models/$model.yaml" --generations "$work/generations.jsonl"
python scripts/score.py ds1000 analyse "$model"
python scripts/score.py embedding-router "$model"
```

Run `python scripts/score.py ds1000 holm` after all three. For the separate routing run, use `freeze-routing` and add `--routing` to `execute` with the same 7B config.

## Other benchmarks

We retain [`count_step.py`](../analysis/ndonnxeval/count_step/count_step.py) verbatim for checksum-verified replay of the dated NdonnxEval analysis record. Its historical document references belong to that record. The paper tables use the [aggregate summaries](../results/ndonnxeval/summary.json).

- HumanEval and MBPP: run `python scripts/prepare_data.py controls` with `passages`, `index`, `tasks`, `retrieve`, `leakage`, `calibrate --pass 1`, `calibrate --pass 2` and `certify`. Use `freeze-controls` for `roster`, `prompts`, `split` and `manifest`. After generation, run `python scripts/score.py controls score` and `python scripts/score.py controls analyse`.
- GitChameleon needs [62 images](../results/gitchameleon/environments.json), a persistent rootless Docker engine with cgroup v2 and systemd, and the [local evaluator bundle](../adaptcode/evaluation/gitchameleon.py). Run `python scripts/prepare_data.py gitchameleon engine` and then `attest` before extracting documentation or scoring. Repeat both after changing engines.
- Mixed workloads use the completed 7B runs. See `python scripts/prepare_data.py mixed --help` and `python scripts/score.py part-c --help` for replay inputs.
- NdonnxEval requires separate permission and private evaluator files. We used an L4 with `awq_marlin`. See `python scripts/prepare_data.py ndonnx-rebuilt --help` for the preparation arguments.
