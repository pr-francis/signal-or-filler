"""Rebuild the paper tables and figure coordinates from results/."""

import argparse
import json
import os
from pathlib import Path
import sys

for var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[var] = "1"
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402

from adaptcode import paths  # noqa: E402
from adaptcode.routing import learners  # noqa: E402
from analysis.ds1000 import matching, n_stats, router_n_sensitivity as routers  # noqa: E402
from analysis.gitchameleon import analyse_u  # noqa: E402
from analysis.mixed_workload import analyse_b, audit_b_stratification as strata, audit_cd_seeds  # noqa: E402
from analysis.ndonnxeval.experiment.score_and_analyse import _mcnemar_exact  # noqa: E402
from analysis.whole_document import freeze_inputs, run_extension, run_g  # noqa: E402

MODELS = {"qwen-1.5b": "1.5B", "qwen-7b": "7B", "qwen-14b": "14B"}
ARMS = ["Docs 1", "Docs 5", "SO 1", "SO 5", "GitHub 1", "GitHub 5"]
ORDER = "1 2 3 4 5 A1 B1 C1 C2 C3 D1 D2 D3 D4 D5 D6 D7 D8 E1 E2 F1".split()


def load(path):
    return json.loads(path.read_bytes())


def check(actual, expected, label):
    if actual != expected:
        raise ValueError(f"{label} disagrees with the saved results")


def signed(x):
    return f"{x:+.2f}" if round(x, 2) else "0.00"


def ci(row):
    if isinstance(row, dict):
        row = [row["diff_pp"], *row["ci_pp"]]
    mean, lo, hi = map(signed, row)
    return f"{mean} [{lo}, {hi}]"


def probability(p):
    return (f"{p:.2e}" if p < 0.0005 else f"{p:#.3g}").replace("e-0", "e-") if p < 1 else "1"


def matching_rates(tables, figures, audit, records):
    real, placebo = matching.indexed("retrieval_v2.jsonl"), matching.indexed("placebo.jsonl")
    inputs = {}
    tables["B1"] = [["Arm", "Slots", "Trimmed", "Openings", "Differ"]]
    figures["B1"] = [["arm", "y", "real_pct", "donor_lower_pct", "donor_upper_pct", "first_eligible_pct"]]
    for j, name in enumerate(ARMS, 1):
        arm, diagnostics = matching.audit_arm(j, real, placebo)
        inputs[j] = arm
        check(arm, audit["inputs"][str(j)], name)
        check(diagnostics, audit["matching_diagnostics"][str(j)], name)
        r = arm["recorded"]
        n, opened, donor = r["real_units"], r["real_opening"], r["donor_opening_identified"]
        trimmed = f"{r['real_shortened']:,} / {r['donor_shortened_identified']:,}"
        tables["B1"].append(
            [name, f"{n:,}", trimmed, f"{opened:,} / {donor:,}", r["opening_count_differs_complete_prompts"]]
        )
        first = arm["length_only_replay"].get("first_eligible_openings", 0)
        counts = [opened, donor, donor + r.get("unknown_pool_slots", 0), first]
        figures["B1"].append([name, 4 + 16 * j, *(round(100 * x / n, 2) for x in counts)])
    check(matching.audit_pages(), audit["listed_pages"], "listed pages")
    for model, record in records.items():
        check(matching.audit_model(model, inputs, record), audit["public"][model], model)


def accounting(obs, public, record):
    k, a = len(public["pairs"]), obs["A0_passes"]
    fields = ["distinct_rescues", "additional_rescue_cells", "distinct_broken_tasks", "break_cells"]
    counts = [[obs[side][key] for side in "RP"] for key in fields]
    totals = [k * a + u + e - b for u, e, _, b in zip(*counts)]
    check(totals, public["pass_counts_R_P"], "T = KA + U + E - B")
    u, e, _, b = [x - y for x, y in counts]
    net = totals[0] - totals[1]
    np.testing.assert_allclose([net / (10 * k), u / 10], [record["content"]["diff_pp"], record["room"]["diff_pp"]])

    def partition(key, size):
        parts = [obs[key][x] for x in ("real_only", "filler_only", "both", "neither")]
        check(sum(parts), size, key)
        return " / ".join(map(str, parts))

    cells = [k, 1000 - a, partition("rescues_among_failures", 1000 - a), a, partition("breaks_among_passes", a)]
    cells += [f"{x:,} / {y:,}" for x, y in [*counts, totals]]
    cells += [f"{e - b:+d}", f"{u:+d}{e:+d}{-b:+d}={net:+d}", "Estimate [95% CI]"]
    cells += [ci(obs[s + "_minus_A0_posthoc"]) for s in "RP"]
    return cells, [u, e, -b, net]


def ds1000(tables, figures):
    root = paths.DS1000
    records = {m: load(root / f"analysis/{m}.json") for m in MODELS}
    post = load(root / "n_posthoc_local.json")["local_posthoc"]
    audit = load(paths.RESULTS / "paper/audit_inputs.json")
    matching_rates(tables, figures, audit, records)
    planned = load(root / "analysis/holm.json")
    for key, ref in [
        ("content", {m: planned[m]["holm"] for m in MODELS}),
        ("room", audit["N3_Holm_three_models_posthoc"]),
    ]:
        check(n_stats.holm([r[key]["p_signflip"] for r in records.values()]), [ref[m] for m in MODELS], key)

    tables["1"] = [["Arm", "Retrieved (%)", "Placebo (%)", "Retrieved - placebo (pp) [95% CI]"]]
    tables["2"] = [
        [
            "DS-1000 contrast",
            *[f"{label} (A0 {post[m]['A0_passes'] / 10:.1f}%) [95% CI]" for m, label in MODELS.items()],
        ]
    ]
    for key, title in [
        ("content", "Average pass rate, retrieved - placebo"),
        ("room", "Hindsight coverage, retrieved - placebo"),
    ]:
        tables["2"].append([title, *(ci(r[key]) for r in records.values())])
    gates = [ci([r["gate"]["H_ctx_star_pp"], *r["gate"]["ci_pp"]]) for r in records.values()]
    tables["2"].append(["Held-out selection, library rule - fixed arm", *gates])
    tables["3"] = [["Policy", "Model", "Fixed", "Estimate [95% CI]"]]
    for i, (model, label) in enumerate(MODELS.items()):
        gate = records[model]["gate"]
        fixed = round(gate["n"] * gate["L0_star"])
        tables["3"].append(["Library rule" if not i else "", label, fixed, gates[i]])
    primary = load(paths.CONTROLS / "part_a/results.json")["primary"]
    for name in ("Zero-shot router", "Concatenate-All"):
        row = primary["N: " + name]
        tables["3"].append([name, "7B", round(row["n"] * row["b_mean"]), ci(row)])

    tables["D1"] = [
        [
            "Model",
            "Arm",
            "Pass % Retrieved / Placebo",
            "Retrieved - placebo [95% CI]",
            "Holm p",
            "Retrieved - A0 [95% CI]",
            "Placebo - A0 [95% CI]",
        ]
    ]
    labels = [
        "Average, exact pairs",
        "Average, Docs available",
        "Average, duplicate closure",
        "Coverage, duplicate closure",
        "Average, k=5",
        "Coverage, k=5",
        "Rule - fixed, k=5",
        "GD-A0",
        "GP-A0",
        "GD-GP",
    ]
    tables["D2"] = [["Comparison", *(f"{m} [95% CI]" for m in MODELS.values())], *[[x] for x in labels]]
    labels = [
        "Arms per set (J)",
        "Baseline failures",
        "Rescue partition (Retrieved only / Placebo only / Both / Neither)",
        "Baseline passes (N0)",
        "Breakage partition (Retrieved only / Placebo only / Both / Neither)",
        "Rescued tasks (U_R / U_P)",
        "Extra passes on rescued tasks (E_R / E_P)",
        "Distinct broken tasks (Retrieved / Placebo)",
        "Broken cells (B_R / B_P)",
        "Passing cells (T_R / T_P)",
        "(E_R-E_P)-(B_R-B_P)",
        "T_R-T_P",
        "Difference (pp)",
        "Pooled Retrieved - A0",
        "Pooled Placebo - A0",
    ]
    tables["D4"] = [["DS-1000", *MODELS.values()], *[[x] for x in labels]]
    figures["3"] = [["y", "rescues", "extra_passes", "negative_breaks", "net"]]
    tables["D5"] = [["Pair", "Source", "k", *MODELS.values()]]
    for j, name in enumerate(ARMS, 1):
        tables["D5"].append([f"R_{j},P_{j}", *name.split()])
    for i, (m, label) in enumerate(MODELS.items()):
        rec = records[m]
        pairs = rec["per_pair"]
        adjusted = n_stats.holm([v["p_signflip"] for v in pairs.values()])
        check(adjusted, [rec["per_pair_holm"][k] for k in pairs], m)
        for idx, (key, r) in enumerate(pairs.items()):
            real, filler = key.split("-")
            name = ARMS[int(real[1:]) - 1]
            rates = [f"{100 * r[k]:.1f}" for k in ("a_mean", "b_mean")]
            if m == "qwen-7b":
                tables["1"].append([name, *rates, ci(r)])
            tables["D1"].append(
                [
                    label if not idx else "",
                    name,
                    " / ".join(rates),
                    ci(r),
                    f"{adjusted[idx]:.3f}".rstrip("0").rstrip("."),
                    ci(rec["per_arm_vs_A0"][real]),
                    ci(rec["placebo_vs_A0"][filler]),
                ]
            )
        comp = audit["comparisons"][m]
        for row, value in zip(tables["D2"][1:], [*comp["sensitivities"], comp["gd"]], strict=True):
            row.append(ci(value))
        cells, changes = accounting(post[m], audit["public"][m], rec)
        figures["3"].append([50 + 36 * i, *changes])
        for row, value in zip(tables["D4"][1:], cells, strict=True):
            row.append(value)
        for j, row in enumerate(tables["D5"][1:], 1):
            item = post[m]["same_pair_descriptive"].get(f"R{j}-P{j}")
            if item:
                x, y = item["also_fails_P"], item["real_rescues"]
                row.append(f"{x} / {y} ({100 * x / y:.1f}%)")
            else:
                row.append("")

    tables["A1"] = [["Setting", *MODELS.values()]]
    serving = load(root / "serving_summary.json")
    for name in [
        "KV blocks",
        "GPU share",
        "Sessions",
        "Distinct prompts",
        "At output limit",
        "Scored cells",
        "Primary cells",
        "Checkpoint",
        "Revision",
    ]:
        tables["A1"].append([name])
    for m in MODELS:
        s = serving[m]
        values = [
            f"{s['load']['num_gpu_blocks_override']:,}",
            f"{s['load']['gpu_memory_utilization']:.2f}",
            *(f"{s[k]:,}" for k in ("sessions", "distinct_prompts", "stopped_at_512", "scored_cells", "primary_cells")),
            s["model"],
            s["revision"],
        ]
        for row, value in zip(tables["A1"][1:], values, strict=True):
            row.append(value)
    tables["D3"] = [["Arm", "Input", *MODELS.values()]]
    for key in (0, 1, 21, 2, 22, 3, 23, 4, 24, 5, 25, 6, 26, 31, 32):
        name = {0: "A0", 31: "GD", 32: "GP"}.get(key, f"{'P' if key > 20 else 'R'}_{key % 20}")
        rows = [r["tokens"].get(str(key)) for r in records.values()]
        n = f"{rows[1]['tokens_in'] / rows[1]['answers']:,.0f}"
        tables["D3"].append([name, n, *(f"{r['tokens_out'] / r['answers']:.1f}" if r else "" for r in rows)])


def whole_document(tables, fast):
    root = paths.WHOLE_DOCUMENT
    data = freeze_inputs.load_inputs(
        per_task=root / "per_task.csv",
        query_features=root / "query_features.npy",
        task_index=root / "task_index.csv",
        groups=root / "groups.csv",
        folds=root / "folds.csv",
        freeze=root / "inputs.json",
    )
    rows = freeze_inputs.keyed_csv(root / "per_task.csv")
    ext = freeze_inputs.keyed_csv(root / "extension_per_task.csv", ids=data.pids)
    features = run_extension.load_retrieval_features(paths.RETRIEVAL / "features_by_task.csv", data.pids, verify=True)
    groups = freeze_inputs.keyed_csv(root / "groups.csv")
    origins = np.array([groups[p]["origin_root"] for p in data.pids])
    stored = load(paths.DS1000 / "analysis/qwen-7b.json")["stored"]
    tables["D6"] = [
        ["Arm", "Whole document pass %", "Whole document - A0 [95% CI]", "Passage - Whole document [95% CI]"]
    ]
    for j, name in enumerate(ARMS, 1):
        row = n_stats.paired_values(data.R[:, j], data.R[:, 0], origins)
        check(row, stored["stored_arm_vs_A0"][f"arm{j}"], name)
        tables["D6"].append([name, f"{100 * row['a_mean']:.1f}", ci(row), ci(stored["N4_v2_vs_stored_arm"][f"R{j}"])])

    def outcomes(source, policy):
        return np.array([float(source[p][policy + " | held-out pass"]) for p in data.pids])

    fixed = outcomes(rows, "FI best fixed")
    for fold in range(5):
        train, test = np.flatnonzero(data.outer != fold), np.flatnonzero(data.outer == fold)
        np.testing.assert_equal(data.R[test, data.R[train].mean(0).argmax()], fixed[test])
        obs = learners.full_information(data.R, train)
        extended = run_extension.fold_features(data.X, features, data.outer, fold)
        for x, source, policy in [(data.X, rows, "FI supervised"), (extended, ext, "FI supervised +R")]:
            scorer, _, _ = learners.fit_supervised(x, obs, data.inner[fold])
            np.testing.assert_equal(data.R[test, learners.decide(scorer(x[test]))], outcomes(source, policy)[test])

    if not fast:
        fit = run_g.estimate(data, log=lambda *args: None)
        for name, result in fit["policies"].items():
            np.testing.assert_allclose(result["y"], outcomes(rows, name))
        for result in run_extension.estimate(data, rows, features, log=lambda *args: None)["rows"]:
            np.testing.assert_allclose(result["y"], outcomes(ext, result["policy"]))

    indices, _, weights, denom = data.bootstrap(10_000)

    def interval(diff):
        draws = (weights @ np.bincount(indices, diff)) / denom
        return [100 * diff.mean(), *np.percentile(100 * draws, [2.5, 97.5])]

    estimates = {}
    summary = load(root / "summary.json")["table"]
    for item in summary:
        name = item["policy"]
        values = interval(outcomes(rows, name) - fixed)
        np.testing.assert_allclose(values, item["vs_best_fixed_pp"], atol=1e-9)
        estimates[name] = ci(values)
    for item in load(root / "extension.json")["rows"]:
        values = interval(outcomes(ext, item["policy"]) - fixed)
        np.testing.assert_allclose(values, item["vs_best_fixed_pp"], atol=1e-9)
        if item["policy"] == "FI supervised +R":
            print("Extended logistic vs fixed:", ci(values))
    fixed_rate = next(item["pass"] for item in summary if item["policy"] == "FI best fixed")
    tables["3"].append(["Logistic router", "7B", round(len(data.pids) * fixed_rate), estimates["FI supervised"]])
    tables["D7"] = [
        ["Policy", "All labels [95% CI]", "Uniform log [95% CI]", "One pass [95% CI]", "Ten passes [95% CI]"]
    ]
    estimates["FI best fixed"] = "Reference"
    for policy in ("supervised", "LinUCB", "LinTS", "CTS", "per-library best", "best fixed"):
        name = {"supervised": "Supervised", "per-library best": "Per library", "best fixed": "Fixed"}.get(
            policy, policy
        )
        keys = [f"FI {policy}", f"ML {policy}", f"SS {policy}", f"HP {policy} (ten epochs)"]
        tables["D7"].append([name, *(estimates.get(k, "") for k in keys)])


def embeddings(tables):
    tables["D8"] = [["Model", "Router / fixed", "Estimate [95% CI]"]]
    for i, (model, label) in enumerate(MODELS.items()):
        row = load(paths.DS1000 / f"analysis/{model}_router.json")["router_minus_best_fixed"]
        tables["D8"].append([label, f"{round(1000 * row['a_mean'])} / {round(1000 * row['b_mean'])}", ci(row)])
        tables["3"].append(["Embedding router" if not i else "", label, round(row["n"] * row["b_mean"]), ci(row)])
    synthetic = routers.synthetic_benchmark(variants=("orig_std_c01_10",))
    print(
        f"Synthetic oracle {synthetic['params']['oracle_gain_pp']:+.2f} pp, orig_std_c01_10",
        ci(synthetic["variants"]["orig_std_c01_10"]["paired_vs_best_fixed"]),
    )
    fits = routers.evaluate_on_arrays(
        paths.WHOLE_DOCUMENT / "per_task.csv",
        paths.DS1000 / "question_embeddings.npy",
        embedding_ids=paths.DS1000 / "embedding_task_ids.csv",
        freeze_json=paths.DS1000 / "freeze/question_embeddings.json",
    )
    for name, fit in fits["variants"].items():
        print("Whole-document", name, ci(fit["paired_vs_best_fixed"]))


def controls(tables, figures):
    root = paths.CONTROLS
    scores = strata.read_jsonl(root / "part_b/scores.jsonl")
    ids = load(root / "part_b/freeze/roster.json")["task_ids"]
    result = analyse_b.analyse(scores, ids, [strata.benchmark_of(t) for t in ids])
    expected = load(root / "part_b/results.json")
    for key, value in result.items():
        check(value, expected[key], key)
    audit = strata.compute_audit(strata.read_jsonl(root / "prep/retrieval.jsonl"), scores, expected)
    groups = [list(audit["strata"][k]["primary_arm_minus_no_retrieval"].values()) for k in strata.STRATUM_NAMES]
    tables["4"] = [["Arm", "Tokens", "Resc. / Brk.", "Estimate [95% CI]"]]
    tables["E1"] = [
        [
            "Arm", "Tokens", "Resc. / Brk.", "All 586 [95% CI]", "Holm p",
            "HumanEval (162) [95% CI]", "MBPP (424) [95% CI]",
        ]
    ]
    figures["E1"] = [["y", "marker", "estimate_pp", "lo_pp", "hi_pp", "holm"]]

    def contrast(r):
        p = r["holm"]
        return [f"{r['fixes']} / {r['breaks']}", ci(r), f"{p:.3g}".replace("e-0", "e-")]

    for i, name in enumerate(ARMS):
        key = str(i + 1)
        row = [name, f"{result['prompt_tokens_mean'][key]:,.0f}", *contrast(groups[0][i])]
        tables["4"].append(row[:4])
        tables["E1"].append([*row, *(ci(result["by_benchmark"][b][key]) for b in ("humaneval", "mbpp"))])
        for j, group in enumerate(groups[:2]):
            r = group[i]
            figures["E1"].append(
                [
                    22 + 26 * i + 10 * j,
                    2 * j,
                    *(round(x, 2) for x in [r["diff_pp"], *r["ci_pp"]]),
                    float(probability(r["holm"])),
                ]
            )
    columns = ["Rescue / break", "Estimate [95% CI]", "Holm p"]
    tables["E2"] = [["Arm", *columns, "", *columns]]
    titles = [
        "Routed to other (532)",
        "Routed to NumPy or Matplotlib (54)",
        "HumanEval, other (138)",
        "HumanEval, NumPy or Matplotlib (24)",
        "MBPP, other (394)",
        "MBPP, NumPy or Matplotlib (30)",
        "Other, standard library at rank one (399)",
        "Other, third party at rank one (133)",
    ]
    for i in range(0, 8, 2):
        tables["E2"].append([titles[i], "", "", "", "", titles[i + 1], "", ""])
        for j, name in enumerate(ARMS):
            tables["E2"].append([name, *contrast(groups[i + 1][j]), "", *contrast(groups[i + 2][j])])


def gitchameleon(tables):
    root = paths.GITCHAMELEON
    tables["F1"] = [["Arm", "n/g", "+/-", "Estimate [95% CI]", "Holm p"]]
    for key, label in [
        ("primary_175", "Primary (175)"),
        ("sensitivity_184", "Full (184)"),
        ("primary_without_exposed_tasks", "Without closely examined tasks (117)"),
    ]:
        tables["F1"].append([label, "", "", "", ""])
        for model in ("qwen-7b", "qwen-14b"):
            rows = analyse_u.read_jsonl(root / f"analysis/{model}_scores.jsonl")
            cells = {(r["task_id"], r["condition"]): r for r in rows}
            check((len(cells), len(rows)), (552, 552), model)
            tasks = analyse_u.population(model, key != "sensitivity_184")
            if key == "primary_without_exposed_tasks":
                mask = analyse_u.exposed_tasks(root / "prior_exposure.csv", roster={t for t, c in cells})
                tasks = [r for r in tasks if r["task_id"] not in mask]
            contrasts = {b: analyse_u.contrast(cells, tasks, "D", b) for b in ("P", "A0")}
            adjusted = n_stats.holm([r["p_signflip"] for r in contrasts.values()])
            for (b, r), p in zip(contrasts.items(), adjusted):
                if key != "primary_without_exposed_tasks":
                    r["holm"] = p
                check(r, load(root / f"analysis/{model}.json")[key]["D_minus_" + b], model)
                tables["F1"].append(
                    [
                        f"{MODELS[model]}, {b}",
                        f"{r['n']}/{r['groups']}",
                        f"{r['fixes']}/{r['breaks']}",
                        ci(r),
                        f"{p:.3f}"[1:] if "holm" in r else "",
                    ]
                )


def ndonnxeval(tables):
    data = load(paths.NDONNX / "summary.json")
    order = "O_all-OP_all O-OP D-P D-A0 O-A0 O_all-A0 O_all-OP_same O_all-O OP_all-A0 OP-A0 P-A0 OP_same-A0".split()
    tables["5"] = [["Model", "Contrast", "Estimate [95% CI]"]]
    contrasts = {
        "O_all-OP_all": "Ref. docs - placebo",
        "O_all-A0": "Ref. docs - no retr.",
        "OP_all-A0": "Ref. placebo - no retr.",
        "D-P": "Starter docs - placebo",
        "D-A0": "Starter docs - no retr.",
    }
    for number, run in [("C1", "first"), ("C2", "rebuilt")]:
        tables[number] = [["Model", "Contrast", "Rescue / break", "Estimate [Task 95% CI]", "Family 95% CI", "p"]]
        for m in ("7B", "14B"):
            rows = data[run][m]
            for j, key in enumerate(order):
                r = rows[key]
                x, y = r["fixes"], r["breaks"]
                p = _mcnemar_exact(x, y)
                np.testing.assert_allclose([p, 100 * (x - y) / r["n"]], [r["p"], r["pp"][0]])
                lo, hi = map(signed, r["family"])
                tables[number].append(
                    [m if not j else "", key, f"{x} / {y}", ci(r["pp"]), f"[{lo},{hi}]", probability(p)]
                )
            if run == "rebuilt":
                for j, (key, label) in enumerate(contrasts.items()):
                    tables["5"].append([m if not j else "", label, ci(rows[key]["pp"])])
    tables["C3"] = [["Arm", "Tokens", "7B", "14B", "Same"]]
    same = data["repeat"]["7B"]["tasks_with_the_same_prompt_in_both_runs"]
    for arm in "A0 D P O OP O_all OP_all OP_same".split():
        row = data["arms"][arm]
        a, b, c, d = row["passes"]
        tokens = " / ".join(f"{x:.0f}" if arm == "A0" else f"{x:.1f}" for x in row["tokens"])
        tables["C3"].append([arm, tokens, f"{a} / {b}", f"{c} / {d}", same[arm]])


def write_results(tables, figures):
    out = paths.ROOT / "build"
    out.mkdir(exist_ok=True)
    result = {"tables": {k: tables[k] for k in ORDER}, "figures": {k: figures[k] for k in ("1", "3", "B1", "E1")}}
    lines = ["# Paper tables and figure coordinates", "", "Intervals are 95% confidence intervals.", ""]
    for group, blocks in result.items():
        for number, rows in blocks.items():
            lines.extend([f"## {group[:-1].title()} {number}", ""])
            for i, row in enumerate(rows):
                lines.append("| " + " | ".join(map(str, row)) + " |")
                if not i:
                    lines.append("|" + "---|" * len(row))
            lines.append("")
    (out / "tables.md").write_text("\n".join(lines))
    (out / "tables.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(f"{len(tables)} tables, {len(figures)} figures: build/tables.md and build/tables.json")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fast", action="store_true", help="use saved randomized policy outcomes instead of refitting")
    args = parser.parse_args()
    tables = {}
    figures = {"1": [["y", "library", "A0", "R1", "R2", "P1", "P2", "real_coverage", "filler_coverage"]]}
    # Figure 1 is the paper's five-task illustration.
    for i, (lib, bits) in enumerate(zip("XXYXY", ["01011", "01010", "00100", "10011", "00100"])):
        a, r, s, p, q = map(int, bits)
        figures["1"].append([36 + 14 * i, lib, a, r, s, p, q, max(a, r, s), max(a, p, q)])
    ds1000(tables, figures)
    controls(tables, figures)
    ndonnxeval(tables)
    gitchameleon(tables)
    mixed = audit_cd_seeds.compute_audit_cd()
    print(
        f"Mixed workload: {mixed['n_seeds']} seeds, {mixed['bootstrap_reps']} group bootstrap draws, "
        f"max error {mixed['verification']['max_abs_diff']:.2g}"
    )
    whole_document(tables, args.fast)
    embeddings(tables)
    write_results(tables, figures)


if __name__ == "__main__":
    main()
