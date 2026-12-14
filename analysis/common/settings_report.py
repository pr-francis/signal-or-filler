"""Settings test of the 14B model on made-up prompts: which load settings start, survive the longest prompt,
and how fast they answer the same 33 prompts (the one-unit, five-unit and long prompts of the DS-1000 serving
check). Each variant is its own split with one batch of 33 prompts, run by the pinned runner in its own
process; this script reads what the runs left behind and compares them with variant v0 (the working
settings of the serving check).

    uv run python analysis/common/settings_report.py artifacts/pieces/settings \
        results/pieces/settings_test.json
"""
from __future__ import annotations

import json
from pathlib import Path
import re
import sys

DEMO = Path(__file__).resolve().parents[2]
if str(DEMO) not in sys.path:
    sys.path.insert(0, str(DEMO))

from analysis.common import piece_runner as pr  # noqa: E402
from analysis.common import pieces  # noqa: E402

LOG_LINES = ("GPU KV cache size", "Maximum concurrency", "out of memory", "OutOfMemory", "Error", "REFUSED")


def variant(folder: Path) -> dict:
    manifest = json.loads((folder / "manifest.json").read_text())
    pin = manifest["pin"]
    out = {"label": manifest["label"], "load": pin["load"],
           "PYTORCH_CUDA_ALLOC_CONF": pin["env"].get("PYTORCH_CUDA_ALLOC_CONF"), "pin_sha256": manifest["pin_sha256"]}
    sessions = pieces.sessions_of(folder)
    if not sessions:
        return {**out, "outcome": "not run"}
    sid = sorted(sessions)[-1]
    rec = sessions[sid]
    out["session"] = sid
    out["load_seconds"] = (rec.get("loaded") or {}).get("load_seconds")
    out["kv_cache"] = (rec.get("loaded") or {}).get("kv_cache")
    out["gpu_memory_after_load"] = (rec.get("loaded") or {}).get("gpu_memory_after_load")
    log = folder / "logs" / f"{sid}.log"
    text = log.read_text(errors="replace") if log.exists() else ""
    out["log_lines"] = [re.sub(r"\x1b\[[0-9;]*m", "", line)[-220:] for line in text.splitlines()
                        if any(k in line for k in LOG_LINES)][:12]
    files = pr.scan_piece(folder, "p001")
    done = [a for f in files for a in f["complete"]]
    if not rec.get("loaded"):
        out["outcome"] = "the engine did not start"
    elif not done:
        out["outcome"] = "started, did not finish the batch"
    else:
        d = done[0]["done"]
        out.update({"outcome": "answered all 33", "seconds": d["seconds"], "tokens_in": d["tokens_in"],
                    "tokens_out": d["tokens_out"], "prompt_tokens_per_second": round(d["tokens_in"] / d["seconds"]),
                    "answers": {a["key"]: a for a in done[0]["answers"]}})
    return out


def main(root: Path, out_path: Path) -> None:
    results = {v.name: variant(v) for v in sorted(root.glob("v[0-9]")) if (v / "manifest.json").exists()}
    base = results.get("v0", {}).get("answers")
    for name, r in results.items():
        if base and r.get("answers"):
            same = sum(r["answers"][k]["raw_response"] == base[k]["raw_response"] for k in base)
            r["same_text_as_v0"] = f"{same} of {len(base)}"
        if r.get("seconds") and results.get("v0", {}).get("seconds"):
            r["time_relative_to_v0"] = round(r["seconds"] / results["v0"]["seconds"], 2)
    for r in results.values():
        r.pop("answers", None)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=1, sort_keys=True) + "\n")
    for name, r in results.items():
        print(name, r["label"], "|", r["outcome"], "| kv", (r.get("kv_cache") or {}).get("tokens"),
              "| s", r.get("seconds"), "| x v0", r.get("time_relative_to_v0"), "| same as v0", r.get("same_text_as_v0"))


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
