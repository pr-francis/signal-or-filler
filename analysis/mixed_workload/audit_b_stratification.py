"""Split controls by retrieval index, benchmark and top-ranked documentation source.

Check the pooled estimates against the 586-task results before reporting the
subsets. Each contrast uses the same bootstrap seed as the pooled analysis."""
from __future__ import annotations

from adaptcode import paths
import argparse
import json
from pathlib import Path

import numpy as np

DEMO = Path(__file__).resolve().parents[2]
RES = paths.CONTROLS
DEFAULT_RETRIEVAL = RES / "prep" / "retrieval.jsonl"
DEFAULT_SCORES = RES / "part_b" / "scores.jsonl"
DEFAULT_RESULTS = RES / "part_b" / "results.json"
DEFAULT_OUT_DIR = RES / "audit_2026_12_10"

SEED, REPS = 20261026, 10_000          # exactly `analyse_b.SEED` / `analyse_b.REPS`
RETRIEVAL_ARMS = (1, 2, 3, 4, 5, 6)
TOL = 1e-9
STRATUM_NAMES = (
    "all_586",
    "other_532",
    "ds1000_lib_54",
    "humaneval_other_138",
    "humaneval_ds1000_lib_24",
    "mbpp_other_394",
    "mbpp_ds1000_lib_30",
    "other_py_stdlib_doc_399",
    "other_third_party_doc_133",
)


def read_jsonl(path) -> list[dict]:
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").split("\n") if line.strip()]


def write_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=1, sort_keys=True, default=float) + "\n", encoding="utf-8")


# frozen definitions
# The next three functions are `analyse_b.mcnemar_exact`, `analyse_b.holm` and `analyse_b.contrast`
# copied without change (the bootstrap size and seed are parameters only so tests can pass a smaller
# number of repetitions; the defaults are the frozen values).
def mcnemar_exact(fixes: int, breaks: int) -> float:
    """Two-sided exact McNemar test: the binomial test on the pairs that changed."""
    from scipy.stats import binomtest
    n = fixes + breaks
    return 1.0 if n == 0 else float(binomtest(fixes, n, 0.5).pvalue)


def holm(ps: list[float]) -> list[float]:
    order, out, run = np.argsort(ps), [0.0] * len(ps), 0.0
    for r, i in enumerate(order):
        run = max(run, min(1.0, (len(ps) - r) * ps[i]))
        out[i] = run
    return out


def contrast(a: np.ndarray, b: np.ndarray, rng_seed: int = SEED, reps: int = REPS) -> dict:
    """a minus b over tasks (NaN where a verdict is missing): the difference in points, a task bootstrap
    interval and the exact McNemar test. `fixes` are tasks a passes and b fails."""
    ok = ~np.isnan(a) & ~np.isnan(b)
    a, b = a[ok], b[ok]
    n = len(a)
    d = a - b
    rng = np.random.default_rng(rng_seed)
    boot = d[rng.integers(0, n, size=(reps, n))].mean(axis=1) if n else np.zeros(reps)
    fixes, breaks = int(((a == 1) & (b == 0)).sum()), int(((a == 0) & (b == 1)).sum())
    return {"n": n, "missing": int((~ok).sum()), "a_rate": float(a.mean()) if n else None,
            "b_rate": float(b.mean()) if n else None,
            "diff_pp": float(100 * d.mean()) if n else None,
            "ci_pp": [float(100 * np.percentile(boot, 2.5)), float(100 * np.percentile(boot, 97.5))],
            "fixes": fixes, "breaks": breaks, "p_mcnemar": mcnemar_exact(fixes, breaks),
            "harm_rate": float(breaks / (b == 1).sum()) if (b == 1).any() else None,
            "help_rate": float(fixes / (b == 0).sum()) if (b == 0).any() else None}


def statement(c: dict) -> str:
    """Classify a paired result using the same thresholds as analyse_b."""
    lo, hi = c["ci_pp"]
    if c["holm"] < 0.05 and hi < 0:
        return "worse than no retrieval on the control"
    if c["holm"] < 0.05 and lo > 0:
        return "better than no retrieval on the control"
    return "no demonstrated difference from no retrieval"


# documents
def doc_id_of_unit(unit) -> str | None:
    """The `doc_id` of one Docs unit: a mapping's `doc_id`/`unit` value, or the text before ``@range``."""
    if unit is None:
        return None
    if isinstance(unit, dict):
        value = unit.get("doc_id") or unit.get("unit") or ""
    else:
        value = str(unit)
    value = str(value).split("@", 1)[0].strip()
    return value or None


def doc_prefix(doc_id: str | None) -> str:
    """The corpus prefix of a `doc_id`: `python.library.*` collapsed, otherwise the first component."""
    if not doc_id:
        return "<none>"
    if doc_id.startswith("python.library."):
        return "python.library.*"
    head = doc_id.split(".", 1)[0].split("#", 1)[0].split("@", 1)[0].strip()
    return head or "<none>"


def docs_units(retrieval_row: dict) -> list:
    return (((retrieval_row or {}).get("sources") or {}).get("docs") or {}).get("units") or []


def top1_doc_id(retrieval_row: dict) -> str | None:
    units = docs_units(retrieval_row)
    return doc_id_of_unit(units[0]) if units else None


# data
def ordered_task_ids(score_rows: list[dict]) -> list[str]:
    """Tasks in first-appearance order in the scores file. In the committed file this is the roster
    order used by `analyse_b.cmd_analyse` (verified against `part_b/results.json` below)."""
    seen, out = set(), []
    for r in score_rows:
        if r["task_id"] not in seen:
            seen.add(r["task_id"])
            out.append(r["task_id"])
    return out


def verdict_matrix(score_rows: list[dict], task_ids: list[str]) -> np.ndarray:
    """Pass/fail by task and arm as in `analyse_b.matrix`: infrastructure verdicts stay NaN."""
    index = {t: i for i, t in enumerate(task_ids)}
    R = np.full((len(task_ids), 7), np.nan)
    for r in score_rows:
        if r["class"] != "infrastructure":
            R[index[r["task_id"]], int(r["arm_id"])] = float(r["class"] == "pass")
    return R


def benchmark_of(task_id: str) -> str:
    """Exactly `analyse_b.cmd_analyse`: humaneval for `HumanEval/...`, else mbpp."""
    return "humaneval" if task_id.startswith("HumanEval/") else "mbpp"


def stratum_masks(task_ids: list[str], retrieval_by_id: dict) -> dict[str, np.ndarray]:
    """Boolean masks (in `task_ids` order) for every stratum. Retrieval rows for tasks outside the
    scored roster (the preparation has five more tasks) are ignored."""
    idx, bench, top1 = [], [], []
    for t in task_ids:
        row = retrieval_by_id.get(t)
        if row is None:
            raise ValueError(f"task {t} has no retrieval record")
        idx.append(row.get("index"))
        bench.append(benchmark_of(t))
        top1.append(top1_doc_id(row))
    idx, bench = np.array(idx, dtype=object), np.array(bench, dtype=object)
    other = idx == "other"
    py_stdlib = np.array([bool(d and d.startswith("python.library.")) for d in top1])
    humaneval, mbpp = bench == "humaneval", bench == "mbpp"
    return {
        "all_586": np.ones(len(task_ids), dtype=bool),
        "other_532": other.copy(),
        "ds1000_lib_54": ~other,
        "humaneval_other_138": humaneval & other,
        "humaneval_ds1000_lib_24": humaneval & ~other,
        "mbpp_other_394": mbpp & other,
        "mbpp_ds1000_lib_30": mbpp & ~other,
        "other_py_stdlib_doc_399": other & py_stdlib,
        "other_third_party_doc_133": other & ~py_stdlib,
    }


def error_counts_by_arm(score_rows: list[dict], task_ids: list[str]) -> dict:
    """Class and error-type counts for the rows of these tasks, per arm."""
    wanted = set(task_ids)
    out = {str(a): {"n_rows": 0, "class_counts": {}, "error_counts": {}} for a in range(7)}
    for r in score_rows:
        if r["task_id"] not in wanted:
            continue
        entry = out[str(int(r["arm_id"]))]
        entry["n_rows"] += 1
        for field, key in (("class_counts", r.get("class")), ("error_counts", r.get("error") or "")):
            if key is not None:
                entry[field][str(key)] = entry[field].get(str(key), 0) + 1
    return out


def docs_corpus_composition(task_ids: list[str], retrieval_by_id: dict, other_mask: np.ndarray) -> dict:
    """Docs prefix breakdown over the `index == "other"` tasks: rank-1 (one per task) and top-5
    (every unit among the first five Docs units, plus how many tasks have the prefix in their top 5)."""
    rank1: dict[str, int] = {}
    top5_units: dict[str, int] = {}
    top5_tasks: dict[str, int] = {}
    top5_files = 0
    n_other = 0
    for t, is_other in zip(task_ids, other_mask):
        if not is_other:
            continue
        n_other += 1
        units = docs_units(retrieval_by_id[t])[:5]
        top5_files += len(units)
        if units:
            prefix = doc_prefix(doc_id_of_unit(units[0]))
            rank1[prefix] = rank1.get(prefix, 0) + 1
        seen_prefixes = set()
        for u in units:
            prefix = doc_prefix(doc_id_of_unit(u))
            top5_units[prefix] = top5_units.get(prefix, 0) + 1
            seen_prefixes.add(prefix)
        for prefix in seen_prefixes:
            top5_tasks[prefix] = top5_tasks.get(prefix, 0) + 1
    return {
        "scope": 'tasks with index == "other" among the scored tasks',
        "tasks": n_other,
        "rank1_prefix_counts": dict(sorted(rank1.items())),
        "rank1_total": int(sum(rank1.values())),
        "top5_prefix_unit_counts": dict(sorted(top5_units.items())),
        "top5_total_units": int(top5_files),
        "top5_prefix_task_counts": dict(sorted(top5_tasks.items())),
        "prefix_rule": "python.library.* for doc_ids starting with 'python.library.', else the first "
                       "dot-separated component of the doc_id",
    }


# tables
def stratum_table(R: np.ndarray, mask: np.ndarray, task_ids: list[str], score_rows: list[dict],
                  reps: int = REPS, seed: int = SEED) -> dict:
    """The 6-arm table of one stratum on its complete cases (all seven verdicts present), mirroring
    `analyse_b.analyse`. Completeness is reported; no stratum is withheld."""
    ids = [t for t, m in zip(task_ids, mask) if m]
    sub = R[np.asarray(mask, dtype=bool)]
    complete = ~np.isnan(sub).any(axis=1) if len(sub) else np.zeros(0, dtype=bool)
    Rc = sub[complete]
    entry = {
        "n_tasks": int(len(ids)),
        "n_complete": int(complete.sum()),
        "n_incomplete": int(len(ids) - complete.sum()),
        "incomplete_task_ids": [t for t, ok in zip(ids, complete) if not ok],
        "pass_rates": {str(a): (float(Rc[:, a].mean()) if len(Rc) else None) for a in range(7)},
        "error_type_counts_by_arm": error_counts_by_arm(score_rows, ids),
    }
    if len(Rc):
        primary = {str(a): contrast(Rc[:, a], Rc[:, 0], rng_seed=seed, reps=reps) for a in RETRIEVAL_ARMS}
        for a, h in zip(RETRIEVAL_ARMS, holm([primary[str(a)]["p_mcnemar"] for a in RETRIEVAL_ARMS])):
            primary[str(a)]["holm"] = float(h)
            primary[str(a)]["statement"] = statement(primary[str(a)])
    else:
        primary = {str(a): None for a in RETRIEVAL_ARMS}
    entry["primary_arm_minus_no_retrieval"] = primary
    return entry


def verify_all_586(all_entry: dict, expected: dict, tol: float = TOL) -> dict:
    """Raise unless the recomputed `all_586` table agrees with `part_b/results.json` within `tol`."""
    problems, worst = [], 0.0

    def check(label, got, want):
        nonlocal worst
        if got is None or want is None:
            if got is not want:
                problems.append(f"{label}: got {got!r}, expected {want!r}")
            return
        diff = abs(float(got) - float(want))
        worst = max(worst, diff)
        if not diff < tol:
            problems.append(f"{label}: got {got!r}, expected {want!r} (|diff| {diff:.3g} >= {tol:g})")

    for a in range(7):
        check(f"pass_rates[{a}]", all_entry["pass_rates"][str(a)], expected["pass_rates"][str(a)])
    primary = expected["primary_arm_minus_no_retrieval"]
    for a in RETRIEVAL_ARMS:
        got, want = all_entry["primary_arm_minus_no_retrieval"][str(a)], primary[str(a)]
        for field in ("a_rate", "b_rate", "diff_pp", "p_mcnemar", "holm", "harm_rate", "help_rate"):
            check(f"arm {a} {field}", got[field], want[field])
        check(f"arm {a} ci_pp[0]", got["ci_pp"][0], want["ci_pp"][0])
        check(f"arm {a} ci_pp[1]", got["ci_pp"][1], want["ci_pp"][1])
        for field in ("n", "missing", "fixes", "breaks"):
            if got[field] != want[field]:
                problems.append(f"arm {a} {field}: got {got[field]!r}, expected {want[field]!r}")
        if got["statement"] != want["statement"]:
            problems.append(f"arm {a} statement: got {got['statement']!r}, expected {want['statement']!r}")
    if problems:
        raise ValueError("all_586 does not reproduce part_b/results.json: " + "; ".join(problems))
    return {"matches": True, "tolerance": tol, "max_abs_diff": float(worst),
            "fields_checked": "pass_rates[0..6]; per arm 1..6: a_rate, b_rate, diff_pp, ci_pp, "
                              "p_mcnemar, holm, harm_rate, help_rate, n, missing, fixes, breaks, statement"}


def compute_audit(retrieval_rows: list[dict], score_rows: list[dict], expected_results: dict | None = None,
                  reps: int = REPS, seed: int = SEED) -> dict:
    task_ids = ordered_task_ids(score_rows)
    retrieval_by_id = {r["task_id"]: r for r in retrieval_rows}
    R = verdict_matrix(score_rows, task_ids)
    masks = stratum_masks(task_ids, retrieval_by_id)
    strata = {name: stratum_table(R, mask, task_ids, score_rows, reps=reps, seed=seed)
              for name, mask in masks.items()}
    verification = verify_all_586(strata["all_586"], expected_results) if expected_results is not None else None
    return {
        "audit": "Experiment W part B stratification (additive audit; frozen files are not modified)",
        "seed": seed,
        "bootstrap_reps": reps,
        "tolerance": TOL,
        "tasks_scored": len(task_ids),
        "task_order": "first appearance in part_b/scores.jsonl (the roster order)",
        "verification_all_586_vs_part_b_results": verification,
        "strata": strata,
        "corpus_composition_docs_other": docs_corpus_composition(task_ids, retrieval_by_id, masks["other_532"]),
    }


# rendering
def _fmt(x, digits=4):
    return "NA" if x is None else f"{x:.{digits}f}"


def render_markdown(result: dict) -> str:
    lines = [
        "# Experiment W, part B - stratification audit (2026-12-10)",
        "",
        "Additive audit of the frozen part B analysis. The exact two-sided McNemar test, step-down Holm "
        "adjustment over arms 1-6 versus arm 0, and the 10,000-rep task bootstrap with seed 20261026 are "
        "the definitions of `analyse_b.py`. Each stratum is reported on its complete cases (all seven "
        "verdicts present); completeness is shown and no stratum is withheld.",
        "",
    ]
    ver = result.get("verification_all_586_vs_part_b_results")
    if ver:
        lines.append(f"Verification: recomputed `all_586` matches `part_b/results.json` "
                     f"(max abs diff {ver['max_abs_diff']:.3g}, tolerance {ver['tolerance']:g}).")
        lines.append("")
    lines += ["## Strata", ""]
    for name, entry in result["strata"].items():
        lines.append(f"### `{name}` (n={entry['n_tasks']}, complete={entry['n_complete']})")
        lines.append("")
        lines.append("| arm | n | pass (arm) | pass (arm 0) | diff (pp) | 95% CI (pp) | fixes | breaks | "
                     "p (McNemar) | Holm p | statement |")
        lines.append("|---:|---:|---:|---:|---:|:---|---:|---:|---:|---:|:---|")
        for a in RETRIEVAL_ARMS:
            c = entry["primary_arm_minus_no_retrieval"][str(a)]
            if c is None:
                lines.append(f"| {a} | 0 | NA | NA | NA | NA | NA | NA | NA | NA | no complete tasks |")
                continue
            lines.append(
                f"| {a} | {c['n']} | {_fmt(c['a_rate'])} | {_fmt(c['b_rate'])} | {c['diff_pp']:+.2f} | "
                f"[{c['ci_pp'][0]:+.2f}, {c['ci_pp'][1]:+.2f}] | {c['fixes']} | {c['breaks']} | "
                f"{c['p_mcnemar']:.3g} | {c['holm']:.3g} | {c['statement']} |")
        lines.append("")
    comp = result["corpus_composition_docs_other"]
    lines += [
        "## Docs corpus composition for `index == \"other\"` tasks",
        "",
        f"{comp['tasks']} tasks. Rank-1 is the first Docs unit of each task; top-5 counts every unit "
        f"among the first five Docs units ({comp['top5_total_units']} units). Prefix rule: "
        f"`{comp['prefix_rule']}`.",
        "",
        "| Docs prefix | rank-1 tasks | top-5 units | tasks with prefix in top-5 |",
        "|---|---:|---:|---:|",
    ]
    prefixes = sorted(set(comp["rank1_prefix_counts"]) | set(comp["top5_prefix_unit_counts"])
                      | set(comp["top5_prefix_task_counts"]))
    for p in prefixes:
        lines.append(f"| {p} | {comp['rank1_prefix_counts'].get(p, 0)} | "
                     f"{comp['top5_prefix_unit_counts'].get(p, 0)} | {comp['top5_prefix_task_counts'].get(p, 0)} |")
    lines += ["", "## Error-type counts", "",
              "Per stratum and arm, the stored `class` and `error` values of the scored rows.", ""]
    for name, entry in result["strata"].items():
        lines.append(f"#### `{name}`")
        lines.append("")
        lines.append("| arm | rows | class counts | error counts |")
        lines.append("|---:|---:|:---|:---|")
        for a in range(7):
            e = entry["error_type_counts_by_arm"][str(a)]
            cls = ", ".join(f"{k}: {v}" for k, v in sorted(e["class_counts"].items())) or "-"
            err = ", ".join(f"{k or '(empty)'}: {v}" for k, v in sorted(e["error_counts"].items())) or "-"
            lines.append(f"| {a} | {e['n_rows']} | {cls} | {err} |")
        lines.append("")
    return "\n".join(lines)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    ap.add_argument("--retrieval", type=Path, default=DEFAULT_RETRIEVAL)
    ap.add_argument("--scores", type=Path, default=DEFAULT_SCORES)
    ap.add_argument("--results", type=Path, default=DEFAULT_RESULTS)
    args = ap.parse_args(argv)
    expected = json.loads(Path(args.results).read_text(encoding="utf-8"))
    result = compute_audit(read_jsonl(args.retrieval), read_jsonl(args.scores), expected)
    out_dir = Path(args.out_dir)
    write_json(out_dir / "part_b_stratification.json", result)
    (out_dir / "part_b_stratification.md").parent.mkdir(parents=True, exist_ok=True)
    (out_dir / "part_b_stratification.md").write_text(render_markdown(result) + "\n", encoding="utf-8")
    print(f"all_586 verification: {result['verification_all_586_vs_part_b_results']}")
    for name, entry in result["strata"].items():
        print(f"{name}: n={entry['n_tasks']} complete={entry['n_complete']}")


if __name__ == "__main__":
    main()
