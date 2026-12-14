def main():

    import hashlib
    import json
    import os
    import subprocess
    import sys
    import time

    KEY = sys.argv[1]
    SRC = "n_check_prompts.jsonl"
    SRC_SHA = "885413ca64a6852691cd7968e66643afe1fb122123d464ba7b0223fa6a67c242"
    B14 = {
        "model_id": "qwen2.5-coder-14b-instruct-awq@hf-eb3172f06a6d+vllm-0.15.1-colab-t4",
        "sha": "0a24edeafd8635e4fa1a5008222bb632f029716184fcc9da6ae51cde8f114986",
        "require": {
            "model": "Qwen/Qwen2.5-Coder-14B-Instruct-AWQ",
            "revision": "eb3172f06a6d6b3a15f08947b0668d782e4d2d2c",
            "tokenizer": "Qwen/Qwen2.5-Coder-14B-Instruct-AWQ",
            "tokenizer_revision": "eb3172f06a6d6b3a15f08947b0668d782e4d2d2c",
            "chat_template_sha256": "cd8e9439f0570856fd70470bf8889ebd8b5d1107207f67a5efb46e342330527f",
            "engine": "vllm==0.15.1",
            "load": {
                "quantization": "awq",
                "dtype": "half",
                "max_model_len": 8192,
                "gpu_memory_utilization": 0.9,
                "seed": 0,
            },
        },
    }

    def sha(b):
        return hashlib.sha256(b).hexdigest()

    raw = open(SRC, "rb").read()
    assert sha(raw) == SRC_SHA, "not the expected prompt file"
    rows = [json.loads(line) for line in raw.decode("utf-8").splitlines() if line.strip()]
    if KEY == "qwen-14b":
        out = []
        for r in rows:
            text = json.dumps(r["messages"], ensure_ascii=False, sort_keys=True)
            h = sha((B14["model_id"] + "‖" + r["decode_hash"] + "‖" + text).encode("utf-8"))
            out.append(
                {
                    "prompt_hash": h,
                    "problem_id": r["problem_id"],
                    "group": r["group"],
                    "arm_id": r["arm_id"],
                    "model_id": B14["model_id"],
                    "decode_hash": r["decode_hash"],
                    "messages": r["messages"],
                    "params": r["params"],
                    "prompt_tokens": r["prompt_tokens"],
                    "require": B14["require"],
                }
            )
        text = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in out)
        assert sha(text.encode("utf-8")) == B14["sha"], "rebuilt 14B prompt file differs from the local one"
        rows = out
    for extra in sys.argv[2:]:
        name, value = extra.split("=", 1)
        for r in rows:
            r["require"]["load"][name] = float(value) if "." in value else int(value)
    REQ = rows[0]["require"]
    assert len({json.dumps(r["require"], sort_keys=True) for r in rows}) == 1
    OUT = f"n_check_{KEY}_generations.jsonl"
    META = f"n_check_{KEY}_meta.json"
    if os.path.exists(OUT):
        os.remove(OUT)
    os.environ["VLLM_WORKER_MULTIPROC_METHOD"] = "spawn"
    os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    os.environ["CUDA_VISIBLE_DEVICES"] = "0"
    import vllm
    from vllm import LLM, SamplingParams

    assert f"vllm=={vllm.__version__}" == REQ["engine"], vllm.__version__
    t_load = time.time()
    llm = LLM(model=REQ["model"], revision=REQ["revision"], **REQ["load"])
    load_s = time.time() - t_load
    tok = llm.get_tokenizer()
    template_sha = sha((tok.chat_template or "").encode())
    assert template_sha == REQ["chat_template_sha256"], template_sha
    PV = f"vllm-{vllm.__version__}/{REQ['model']}@{REQ['revision'][:12]}"

    def gpu():
        return subprocess.run(
            "nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader",
            shell=True,
            capture_output=True,
            text=True,
        ).stdout.strip()

    gpu_after_load = gpu()

    def sampling(r):
        p = r["params"]
        return SamplingParams(
            temperature=p["temperature"],
            top_p=p["top_p"],
            max_tokens=p["max_tokens"],
            stop=p["stop"],
            seed=p.get("seed", 0),
        )

    def ids(r):
        x = tok.apply_chat_template(r["messages"], tokenize=True, add_generation_prompt=True)
        return {"prompt_token_ids": list(x["input_ids"] if hasattr(x, "keys") else x)}

    CHUNK = 64
    t0 = time.time()
    chunks = []
    for i in range(0, len(rows), CHUNK):
        batch = rows[i : i + CHUNK]
        t1 = time.time()
        outs = llm.generate([ids(r) for r in batch], [sampling(r) for r in batch], use_tqdm=False)
        ms = (time.time() - t1) * 1000 / len(batch)
        chunks.append(
            {
                "n": len(batch),
                "seconds": round(time.time() - t1, 2),
                "tokens_out": sum(len(o.outputs[0].token_ids) for o in outs),
            }
        )
        with open(OUT, "a") as fh:
            for r, o in zip(batch, outs):
                c = o.outputs[0]
                fh.write(
                    json.dumps(
                        {
                            "prompt_hash": r["prompt_hash"],
                            "model_id": r["model_id"],
                            "sample_idx": 0,
                            "provider_version": PV,
                            "raw_response": c.text,
                            "finish_reason": c.finish_reason,
                            "stop_reason": str(c.stop_reason),
                            "tokens_in": len(o.prompt_token_ids),
                            "tokens_out": len(c.token_ids),
                            "gen_ms": ms,
                        }
                    )
                    + "\n"
                )
        print(f"{i + len(batch)}/{len(rows)} ({time.time() - t0:.0f}s)", flush=True)
    json.dump(
        {
            "key": KEY,
            "provider_version": PV,
            "load": REQ["load"],
            "load_seconds": round(load_s, 1),
            "generate_seconds": round(time.time() - t0, 1),
            "chunks": chunks,
            "gpu_memory_after_load": gpu_after_load,
            "gpu_memory_after_run": gpu(),
            "gpu": subprocess.run(
                "nvidia-smi --query-gpu=name --format=csv,noheader", shell=True, capture_output=True, text=True
            ).stdout.strip(),
            "python": sys.version.split()[0],
            "chat_template_sha256": template_sha,
            "generations_sha256": sha(open(OUT, "rb").read()),
        },
        open(META, "w"),
        indent=1,
    )
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
