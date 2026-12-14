"""Recount passage lengths, matched donors and opening positions from DS-1000 retrieval logs."""
from collections import Counter
from hashlib import sha256
import json
from statistics import mean, median

from adaptcode.paths import DS1000

ARMS = [(source, k) for source in ("docs", "stackoverflow", "github") for k in (1, 5)]


def read(name):
    return (DS1000 / name).read_bytes()


def indexed(name):
    records = [json.loads(line) for line in read(name).splitlines()]
    rows = {r["problem_id"]: r for r in records}
    if len(rows) != 1000 or len(records) != len(rows):
        raise ValueError(f"Invalid roster in {name}")
    return rows


def opening(unit):
    return int(unit["unit"].rsplit("@", 1)[1].split("-")[0]) == 0


def audit_arm(arm, retrieval, placebo):
    source, k = ARMS[arm - 1]
    units = {p: r["sources"][source]["units"][:k] for p, r in retrieval.items()}
    labels = {p: r["detected"] for p, r in retrieval.items()}
    lengths = {p: sorted((u["tokens_full"] for u in us), reverse=True) for p, us in units.items()}
    counts, replay = Counter(), Counter()
    detail = Counter()
    transitions = Counter()
    for task, row in placebo.items():
        pair = row["arms"][str(arm)]
        real, shown = units[task], pair["placebo_tokens"]
        # The matcher re-encodes the displayed text. tokens_kept counts IDs
        # before decoding, so it is a cut indicator, not the matching target.
        wanted = pair["real_tokens"]
        positions = pair["donor_unit_order"]
        if (
            len(real) != len(wanted)
            or len(wanted) != len(shown)
            or len(shown) != len(positions)
            or pair["same_lengths"] != (wanted == shown)
        ):
            raise ValueError((task, arm, "inconsistent passage metadata"))
        if not real:
            counts["empty"] += 1
            continue
        donor = pair["donor"]
        if labels[task] == labels[donor]:
            raise ValueError((task, arm, "same-library donor"))
        counts["nonempty"] += 1
        counts["exact_nonempty"] += wanted == shown
        detail["numpy_or_pandas_donors"] += labels[donor] in ("numpy", "pandas")
        detail["expanded_exact"] += pair["uses_donor_pool"] and wanted == shown
        counts["real_units"] += len(real)
        counts["real_shortened"] += sum(u["tokens_kept"] < u["tokens_full"] for u in real)
        openings = sum(map(opening, real))
        counts["real_opening"] += openings
        known = []
        for index, size, target_size in zip(positions, shown, wanted):
            # The wider pool has no archived passage identifiers beyond the top k.
            if index >= len(units[donor]) and pair["uses_donor_pool"]:
                counts["unknown_pool_slots"] += 1
                continue
            unit = units[donor][index]
            if size != min(target_size, unit["tokens_full"]):
                raise ValueError((task, arm, "unexpected donor length"))
            detail["ties"] += unit["tokens_full"] == target_size
            detail["shortfalls"] += size < target_size
            known.append(unit)
            counts["identified_donor_units"] += 1
            counts["donor_shortened_identified"] += size < unit["tokens_full"]
            counts["donor_opening_identified"] += opening(unit)
        if len(known) == len(real):
            counts["prompts_with_all_slots_known"] += 1
            counts["opening_count_differs_complete_prompts"] += openings != sum(map(opening, known))

        if arm in (1, 6):
            # The replay predicts donor choice from length alone.
            if pair["uses_donor_pool"] or len(wanted) != k:
                raise ValueError((task, arm, "cannot replay from top k"))
            prefix = f"20261111:{source}:{k}:{task}:"
            candidates = sorted(
                (d for d in units if labels[d] != labels[task] and len(units[d]) == k),
                key=lambda d: sha256((prefix + d).encode()).digest(),
            )
            target = sorted(wanted, reverse=True)
            fit = next(d for d in candidates if all(x >= y for x, y in zip(lengths[d], target)))
            first = candidates[0]
            before = sum(map(opening, units[first]))
            after = sum(map(opening, units[fit]))
            replay["first_eligible_openings"] += before
            replay["first_length_fit_openings"] += after
            replay["recorded_donor_recovered"] += fit == donor
            if arm == 1:
                transitions["opening_fits" if before else "other_fits"] += lengths[first][0] >= wanted[0]
                transitions["lost"] += before > after
                transitions["gained"] += before < after
    diagnostics = dict(detail)
    if transitions:
        diagnostics["first_donor"] = transitions
    if k == 5:
        for label, status in (("openings", True), ("other", False)):
            sizes = [u["tokens_full"] for us in units.values() for u in us if opening(u) == status]
            diagnostics[label] = dict(n=len(sizes), median=median(sizes), mean=round(mean(sizes), 1))
    return dict(source=source, k=k, recorded=counts, length_only_replay=replay), diagnostics


def audit_pages():
    counts = Counter()
    seen = set()
    for task in map(json.loads, read("bound.jsonl").splitlines()):
        if task["problem_id"] in seen:
            raise ValueError("Duplicate reference-listed task")
        seen.add(task["problem_id"])
        counts["covered"] += 1
        if task["passages_of_listed_pages"] > 5:
            units = task["units"]
            counts["over_five"] += 1
            counts["no_opening"] += not any(map(opening, units))
            pages = {u["unit"].rsplit("@", 1)[0] for u in units}
            counts["omitted_page"] += len(pages) < task["listed_pages"]
    return counts


def audit_model(model, inputs, summary):
    folder = f"freeze/{model}"
    raw = read(f"{folder}/conditions.jsonl")
    meta = json.loads(read(f"{folder}/prompts.json"))
    if sha256(raw).hexdigest() != meta["conditions_file_sha256"]:
        raise ValueError(f"Condition map checksum mismatch for {model}")
    rows = [json.loads(line) for line in raw.splitlines()]
    baseline = {r["problem_id"]: r["prompt_hash"] for r in rows if r["condition"] == "A0"}
    arms = [int(a[1:]) for a in summary["gate"]["arms"] if a.startswith("R")]
    expected = sum(inputs[a]["recorded"]["nonempty"] for a in arms)
    result = {"pairs": arms, "exact_nonempty_per_side": sum(inputs[a]["recorded"]["exact_nonempty"] for a in arms)}
    for side in "RP":
        cells = [r for r in rows if r["condition"].startswith(side)]
        hashes = [r["prompt_hash"] for r in cells if r["units"]]
        sizes = Counter(r["problem_id"] for r in cells if r["units"])
        if (
            len(baseline) != 1000
            or len(cells) != len(arms) * 1000
            or len(hashes) != expected
            or Counter(sizes.values()) != {len(arms): 888, len(arms) * 2 // 3: 112}
            or any(r["prompt_hash"] != baseline[r["problem_id"]] for r in cells if not r["units"])
        ):
            raise ValueError((model, side, "coverage or empty baseline mismatch"))
        if side == "R":
            real_sizes = sizes
        elif real_sizes != sizes:
            raise ValueError((model, "unequal per-task menu sizes"))
        result[side] = dict(cells=len(cells), nonempty=len(hashes), unique_nonempty_hashes=len(set(hashes)))
    # Only the net residual is identified from public marginals.
    pairs = [summary["per_pair"][f"R{a}-P{a}"] for a in arms]
    real, filler = (sum(round(p[k] * p["n"]) for p in pairs) for k in ("a_mean", "b_mean"))
    room = summary["room"]
    gap = round((room["a_mean"] - room["b_mean"]) * room["n"])
    result["pass_counts_R_P"] = [real, filler]
    result["net_distinct_rescues_R_minus_P"] = gap
    result["extra_rescue_hits_minus_break_cells_R_minus_P"] = real - filler - gap
    return result
