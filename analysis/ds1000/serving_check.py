"""Build synthetic prompts to check whether each checkpoint fits on a T4."""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import statistics
import sys

DEMO = Path(__file__).resolve().parents[2]
if str(DEMO) not in sys.path:
    sys.path.insert(0, str(DEMO))

from adaptcode import paths  # noqa: E402

from analysis.ds1000 import n_core as core  # noqa: E402

MODELS = {"qwen-1.5b": 13578, "qwen-14b": 7802}       # answers N plans for the model (PREPARATION.md, section 8)
NO_RETRIEVAL_PROMPT_TOKENS = 420                      # mean of the stored no-retrieval prompts, rounded up
CHECK_ARM = 91                                        # outside the bandit arms and every experiment arm
SOURCES = ("docs", "stackoverflow", "github")


def config(name: str) -> dict:
    from adaptcode.config import load_config
    if name not in MODELS:
        raise SystemExit(f"model must be one of {sorted(MODELS)}")
    return load_config(paths.MODELS / f"{name}.yaml")


def folder(name: str) -> Path:
    return core.WORK / name / "check"


def retrieved_units(question: str, source: str, tok, limits: dict) -> list[dict]:
    """What retriever v2 returns for a made-up question: up to five units of its detected library."""
    import numpy as np
    from adaptcode.l1.features import detect_library
    from analysis.ds1000 import prep_n
    from analysis.gitchameleon.u_core import load_index

    library = detect_library(question).library
    directory = prep_n.index_dir(source, library)
    if not (directory / "rows.npy").exists():
        return []
    table = np.load(core.WORK / f"passages_{source}.npy")
    rows = np.load(directory / "rows.npy")
    index = load_index(directory, len(rows))
    ranked = index.ranked(question, core.CANDIDATES)
    wanted = {p: tuple(int(v) for v in table[rows[p], :3]) for p, _ in ranked}
    con = prep_n.docstore(source)
    docs = prep_n.fetch(con, [w[0] for w in wanted.values()])
    con.close()
    texts = {p: docs[d][1][s:e] for p, (d, s, e) in wanted.items()}
    cuts = {}

    def shown(passage: int) -> str:
        if passage not in cuts:
            ids = tok.encode(texts[passage], add_special_tokens=False)
            cuts[passage] = texts[passage] if len(ids) <= limits["snippet"] else tok.decode(ids[:limits["snippet"]])
        return cuts[passage]

    kept, _ = core.select(ranked, shown)
    return [{"doc_id": docs[wanted[p][0]][0], "source_url": docs[wanted[p][0]][2], "text": cuts[p]} for p in kept]


def long_question() -> str:
    """About 6,000 tokens: above the longest prompt of N's arms (5,656 tokens, PREPARATION.md), so that
    the memory needed for the largest real prompt is covered with room to spare."""
    from adaptcode.evaluation.canary import question
    rows = ", ".join(f"[{i}, {i * 3 % 17}, {i * 7 % 11}.5]" for i in range(440))
    return question("Return the rows of df whose column 'c' is larger than the mean of 'c', sorted by 'a'.",
                    f"import pandas as pd\ndf = pd.DataFrame([{rows}], columns=['a', 'b', 'c'])\n")


def build(cfg: dict) -> list[tuple[str, str, list[dict]]]:
    """(label, group, messages): 64 questions without context, 16 with one retrieved unit, 16 with five,
    and one long question that is above the longest prompt N will send."""
    from adaptcode.prompt import build_messages, model_tokenizer
    from adaptcode.evaluation.canary import TASKS, question

    tok, limits = model_tokenizer(cfg), cfg["pipeline"]["truncation"]
    out = []
    for i, (lib, text, setup, data, _draft, _err) in enumerate(TASKS):
        for j, d in enumerate(data):
            out.append((f"check/{lib}/t{i}v{j}", "none", build_messages(question(text, setup.format(data=d)), [])))
        first = question(text, setup.format(data=data[0]))
        source = SOURCES[i % len(SOURCES)]
        units = retrieved_units(first, source, tok, limits) or retrieved_units(first, "stackoverflow", tok, limits)
        if not units:
            raise SystemExit(f"retriever v2 returned nothing for made-up task {i}")
        out.append((f"check/{lib}/t{i}-k1-{source}", "one unit", build_messages(first, units[:1])))
        out.append((f"check/{lib}/t{i}-k5-{source}", "five units", build_messages(first, units)))
    out.append(("check/Pandas/long", "long", build_messages(long_question(), [])))
    return out


def write(name: str) -> None:
    from adaptcode.config import decode_hash, decode_params, model_identity, notebook_require, prompt_hash
    from adaptcode.prompt import full_prompt_text, model_tokenizer

    cfg = config(name)
    model, tok, dh, params = model_identity(cfg), model_tokenizer(cfg), decode_hash(cfg), decode_params(cfg)
    rows = [{"prompt_hash": prompt_hash(model["model_id"], dh, full_prompt_text(m)), "problem_id": label,
             "group": group, "arm_id": CHECK_ARM, "model_id": model["model_id"], "decode_hash": dh, "messages": m,
             "params": params,
             "prompt_tokens": len(tok.apply_chat_template(m, tokenize=True, add_generation_prompt=True)),
             "require": notebook_require(model)} for label, group, m in build(cfg)]
    assert len({r["prompt_hash"] for r in rows}) == len(rows)
    out = folder(name)
    out.mkdir(parents=True, exist_ok=True)
    text = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
    (out / "prompts.jsonl").write_text(text, encoding="utf-8")
    groups = {g: [r["prompt_tokens"] for r in rows if r["group"] == g] for g in ("none", "one unit", "five units", "long")}
    manifest = {"model": model, "prompts": len(rows), "prompt_file_sha256": core.sha_text(text),
                "prompt_tokens_by_group": {g: {"n": len(v), "min": min(v), "median": statistics.median(v), "max": max(v)}
                                           for g, v in groups.items()},
                "status": "made-up questions; nothing frozen"}
    core.OUT.mkdir(parents=True, exist_ok=True)
    (core.OUT / f"serving_check_{name}_prompts.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    print(json.dumps({k: manifest[k] for k in ("prompts", "prompt_file_sha256", "prompt_tokens_by_group")}, indent=1))


def planned_prompt_tokens(name: str) -> int | None:
    """Prompt tokens of the batches N plans for the model, from the preparation's own counts: the six
    arms and their placebos (the 14B model: the three five-unit arms only), the bound and its placebo,
    and the no-retrieval arm. Counted with the 7B tokenizer, which shares its vocabulary. Prompts
    without units are in the arm means, so this is slightly high."""
    try:
        cert = json.loads((core.OUT / "certification.json").read_text())
        bound = json.loads((core.OUT / "bound.json").read_text())
    except FileNotFoundError:
        return None
    arms = [a for a in cert["arms"].values() if name != "qwen-14b" or a["k"] == 5]
    total = sum(a[kind]["prompt_tokens"]["mean"] * a[kind]["prompt_tokens"]["n"] for a in arms for kind in ("v2", "placebo"))
    total += sum(bound["prompt_tokens"][kind]["mean"] * bound["prompt_tokens"][kind]["n"] for kind in ("gd", "gp"))
    total += 1000 * NO_RETRIEVAL_PROMPT_TOKENS
    return int(total)


def report(name: str) -> None:
    import ast
    from adaptcode.config import model_identity
    from adaptcode.extract import extract_code

    cfg = config(name)
    model = model_identity(cfg)
    prompts = {r["prompt_hash"]: r for r in map(json.loads, (folder(name) / "prompts.jsonl").read_text().splitlines())}
    path = folder(name) / "generations.jsonl"
    gens = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if {g["prompt_hash"] for g in gens} != set(prompts):
        raise SystemExit("answers and prompts differ")
    rows = []
    for g in gens:
        p = prompts[g["prompt_hash"]]
        q = next(m["content"] for m in p["messages"] if m["role"] == "user").split("Problem:\n", 1)[-1]
        raw = g["raw_response"] or ""
        code = extract_code(raw, q)
        try:
            ast.parse(code)
            parses = bool(code.strip())
        except SyntaxError:
            parses = False
        shape = ("python fence" if raw.lstrip().startswith("```") else
                 "code tags" if raw.lstrip().startswith("<code>") else "other")
        rows.append({"problem_id": p["problem_id"], "group": p["group"], "answer_format": shape,
                     "extracted_code_parses": parses,
                     "build_ok": g["provider_version"] == model["provider_version"] and g["model_id"] == model["model_id"],
                     "tokens_match": g["tokens_in"] == p["prompt_tokens"], "tokens_in": g["tokens_in"],
                     "tokens_out": g["tokens_out"], "finish": g["finish_reason"], "stop": g["stop_reason"],
                     "fences": raw.count("```python"), "code_found": bool(code.strip()),
                     "gen_ms": g["gen_ms"]})
    per_prompt_ms = statistics.mean(r["gen_ms"] for r in rows)
    meta_path = folder(name) / "meta.json"
    meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}
    seconds = meta.get("generate_seconds")
    tokens_in, tokens_out = sum(r["tokens_in"] for r in rows), sum(r["tokens_out"] for r in rows)
    planned_tokens = planned_prompt_tokens(name)
    result = {
        "model": model, "prompts": len(rows),
        "all_from_pinned_build": all(r["build_ok"] for r in rows),
        "prompt_tokens_equal_local_count": sum(r["tokens_match"] for r in rows),
        "finish_reasons": dict(Counter(r["finish"] for r in rows)),
        "stop_reasons": dict(Counter(str(r["stop"]) for r in rows)),
        "answers_ending_at_512_tokens": sum(r["finish"] == "length" for r in rows),
        "code_found_by_extraction_v2": sum(r["code_found"] for r in rows),
        "extracted_code_parses_as_python": sum(r["extracted_code_parses"] for r in rows),
        "answer_formats": dict(Counter(r["answer_format"] for r in rows)),
        "exactly_one_python_fence": sum(r["fences"] == 1 for r in rows),
        "tokens_out": {"mean": round(statistics.mean(r["tokens_out"] for r in rows), 1),
                       "max": max(r["tokens_out"] for r in rows)},
        "longest_prompt_tokens": max(r["tokens_in"] for r in rows),
        "mean_ms_per_prompt": round(per_prompt_ms),
        "run": {k: meta.get(k) for k in ("load_seconds", "generate_seconds", "chunks", "gpu", "gpu_memory_after_load",
                                         "load", "python", "generations_sha256", "script_sha256", "environment",
                                         "attempts") if k in meta},
        "prompt_tokens_sent": tokens_in, "output_tokens": tokens_out,
        "prompt_tokens_per_second": round(tokens_in / seconds) if seconds else None,
        "planned_answers": MODELS[name],
        # Two readings of the same run. By prompt count it is too low, because two thirds of the check's
        # prompts carry no context and N's mostly do. By prompt tokens it is the better guide.
        "projected_t4_hours_by_prompt_count": round(per_prompt_ms * MODELS[name] / 3.6e6, 1),
        "planned_prompt_tokens": planned_tokens,
        "projected_t4_hours_by_prompt_tokens": (round(planned_tokens / (tokens_in / seconds) / 3600, 1)
                                                if seconds and planned_tokens else None),
        "rows": sorted(rows, key=lambda r: r["problem_id"]),
    }
    (core.OUT / f"serving_check_{name}.json").write_text(json.dumps(result, indent=1, sort_keys=True) + "\n")
    print(json.dumps({k: v for k, v in result.items() if k not in ("rows", "model")}, indent=1))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("step", choices=["write", "report"])
    parser.add_argument("model", choices=sorted(MODELS))
    args = parser.parse_args()
    {"write": write, "report": report}[args.step](args.model)
