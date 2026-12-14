"""Resumable vLLM blinded-prompt generator for the NdonnxEval documentation check.

Runs on a Colab GPU runtime (T4, L4, or A100) using the frozen model pins from
EXPERIMENT_FREEZE.md (greedy decoding: temperature=0, top_p=1, max_tokens=512,
end-of-turn stop only). Reads only blinded `{prompt_hash, messages}` JSONL.GZ
and writes `{prompt_hash, raw_response, model_id, prompt_tokens, gen_tokens,
finish_reason}` JSONL plus its exact `merged_<model>.json` SHA-256 manifest.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import os
from pathlib import Path
import time

MODEL_PINS = {
    "qwen-7b": {
        "id": "qwen2.5-coder-7b-instruct-awq@hf-8e8ed243bbe6+vllm-colab",
        "hf_repo": "Qwen/Qwen2.5-Coder-7B-Instruct-AWQ",
        "revision": "8e8ed243bbe6f9a5aff549a0924562fc719b2b8a",
        "quantization": "awq_marlin",
        "gpu_memory_utilization": 0.85,
        "max_model_len": 8192,
    },
    "qwen-14b": {
        "id": "qwen2.5-coder-14b-instruct-awq@hf-eb3172f06a6d+vllm-colab",
        "hf_repo": "Qwen/Qwen2.5-Coder-14B-Instruct-AWQ",
        "revision": "eb3172f06a6d6b3a15f08947b0668d782e4d2d2c",
        "quantization": "awq_marlin",
        "gpu_memory_utilization": 0.90,
        "max_model_len": 8192,
    },
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def run_model(model_key: str, prompts_gz: Path, out_jsonl: Path, manifest_json: Path,
              *, batch_size: int = 64, quantization: str | None = None) -> dict:
    import torch
    import vllm
    from transformers import AutoTokenizer

    pin = dict(MODEL_PINS[model_key])
    if quantization:
        pin["quantization"] = quantization

    with gzip.open(prompts_gz, "rt", encoding="utf-8") as f:
        prompts = [json.loads(line) for line in f if line.strip()]

    done: dict[str, dict] = {}
    if out_jsonl.exists():
        for line in out_jsonl.read_text(encoding="utf-8").splitlines():
            if line.strip():
                row = json.loads(line)
                done[row["prompt_hash"]] = row

    todo = [p for p in prompts if p["prompt_hash"] not in done]
    print(f"[{model_key}] total={len(prompts)} already_done={len(done)} todo={len(todo)}", flush=True)

    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "unknown"
    t0 = time.monotonic()

    if todo:
        tok = AutoTokenizer.from_pretrained(pin["hf_repo"], revision=pin["revision"])
        rendered = [
            tok.apply_chat_template(p["messages"], tokenize=False, add_generation_prompt=True)
            for p in todo
        ]
        llm_kwargs = {
            "model": pin["hf_repo"],
            "revision": pin["revision"],
            "tokenizer": pin["hf_repo"],
            "tokenizer_revision": pin["revision"],
            "quantization": pin["quantization"],
            "dtype": "half",
            "max_model_len": pin["max_model_len"],
            "gpu_memory_utilization": pin["gpu_memory_utilization"],
            "seed": 0,
        }
        # On 15 GiB T4 with 14B AWQ, cap concurrency/prefill just like Experiment N/U
        if "T4" in gpu_name and model_key == "qwen-14b":
            llm_kwargs["max_num_seqs"] = 16
            llm_kwargs["max_num_batched_tokens"] = 2048
            os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

        llm = vllm.LLM(**llm_kwargs)
        sampling = vllm.SamplingParams(temperature=0.0, top_p=1.0, max_tokens=512)

        out_jsonl.parent.mkdir(parents=True, exist_ok=True)
        with out_jsonl.open("a", encoding="utf-8") as sink:
            for start in range(0, len(todo), batch_size):
                batch_p = todo[start:start + batch_size]
                batch_r = rendered[start:start + batch_size]
                outputs = llm.generate(batch_r, sampling, use_tqdm=False)
                for p, out in zip(batch_p, outputs):
                    gen = out.outputs[0]
                    row = {
                        "prompt_hash": p["prompt_hash"],
                        "raw_response": gen.text,
                        "model_id": pin["id"],
                        "prompt_tokens": len(out.prompt_token_ids),
                        "gen_tokens": len(gen.token_ids),
                        "finish_reason": gen.finish_reason,
                    }
                    sink.write(json.dumps(row, sort_keys=True, ensure_ascii=False) + "\n")
                    done[p["prompt_hash"]] = row
                sink.flush()
                print(f"[{model_key}] progress {min(start + batch_size, len(todo))}/{len(todo)} "
                      f"({time.monotonic() - t0:.1f}s)", flush=True)

        del llm
        torch.cuda.empty_cache()

    # Rewrite in deterministic sorted prompt_hash order so generations_sha256 is canonical
    ordered = [done[p["prompt_hash"]] for p in sorted(prompts, key=lambda r: r["prompt_hash"])]
    canonical_text = "".join(json.dumps(r, sort_keys=True, ensure_ascii=False) + "\n" for r in ordered)
    out_jsonl.write_text(canonical_text, encoding="utf-8")

    out_gz = out_jsonl.with_suffix(".jsonl.gz")
    out_gz.write_bytes(gzip.compress(canonical_text.encode("utf-8"), mtime=0))

    manifest = {
        "model": model_key,
        "model_id": pin["id"],
        "hf_repo": pin["hf_repo"],
        "revision": pin["revision"],
        "quantization": pin["quantization"],
        "vllm_version": vllm.__version__,
        "gpu": gpu_name,
        "prompts_count": len(prompts),
        "generations_count": len(ordered),
        "prompts_gz_sha256": sha256_file(prompts_gz),
        "generations_sha256": sha256_file(out_jsonl),
        "generations_gz_sha256": sha256_file(out_gz),
        "elapsed_seconds": round(time.monotonic() - t0, 1),
    }
    manifest_json.parent.mkdir(parents=True, exist_ok=True)
    manifest_json.write_text(json.dumps(manifest, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(manifest, indent=1, sort_keys=True), flush=True)
    return manifest


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", required=True, choices=tuple(MODEL_PINS))
    p.add_argument("--prompts-gz", required=True, type=Path)
    p.add_argument("--out-jsonl", required=True, type=Path)
    p.add_argument("--manifest-json", required=True, type=Path)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--quantization", default=None)
    args = p.parse_args()
    run_model(args.model, args.prompts_gz, args.out_jsonl, args.manifest_json,
              batch_size=args.batch_size, quantization=args.quantization)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
