"""Bootstrap mixed workloads over tasks and seeds.

The replay order is DS-1000, controls, then version-pinned tasks (three-family replay only).
Resample whole library groups for the last segment and single tasks for controls.
Draw one common seed per replicate to preserve paired differences across families.
"""
from __future__ import annotations

from adaptcode import paths as layout
import argparse
import json
from pathlib import Path

import numpy as np

DEMO = Path(__file__).resolve().parents[2]
RES = layout.MIXED_WORKLOAD
DEFAULT_OUT_DIR = RES / "audit_2026_12_10"
PATHS = {
    "part_c_replay_primary": RES / "part_c" / "replay_primary.npz",
    "part_c_replay_sensitivity_184": RES / "part_c" / "replay_sensitivity_184.npz",
    "part_c_scores": RES / "part_c" / "scores.jsonl",
    "part_b_scores": layout.CONTROLS / "part_b" / "scores.jsonl",
    "u_scores": layout.GITCHAMELEON / "analysis" / "qwen-7b_scores.jsonl",
    "part_c_keys": RES / "prep" / "part_c_keys.json",
    "part_c_results": RES / "part_c" / "results.json",
    "part_d_replay_verdict": RES / "part_d" / "replay_stream_verdict.npz",
    "part_d_replay_ran": RES / "part_d" / "replay_stream_ran.npz",
    "part_d_replay_ran_live": RES / "part_d" / "replay_stream_ran_live.npz",
    "part_d_replay_constant": RES / "part_d" / "replay_stream_constant.npz",
    "part_d_results": RES / "part_d" / "results.json",
}
LEARNERS = ("keyed_ts", "pooled_ts", "linucb")
CONDITIONS_D = ("verdict", "ran", "ran_live", "constant")
POPULATIONS_C = (("primary", "part_c_replay_primary"), ("sensitivity_184", "part_c_replay_sensitivity_184"))
BOOT_SEED, REPS = 20261026, 10_000
VERIFY_TOL = 1e-6
Z95 = 1.96


def read_jsonl(path) -> list[dict]:
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").split("\n") if line.strip()]


def write_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=1, sort_keys=True, default=float) + "\n", encoding="utf-8")


def load_npz(path) -> dict[str, np.ndarray]:
    with np.load(path) as z:
        return {k: z[k] for k in z.files}


# verdicts
def verdict_u(row: dict) -> float:
    """`analyse_c.verdict`: 1 passed, 0 failed (a timeout is a failure), NaN when unscored."""
    if row["status"] != "scored":
        return float("nan")
    return float(bool(row["passed"]))


def ordered_unique(rows: list[dict], key: str = "task_id") -> list[str]:
    seen, out = set(), []
    for r in rows:
        if r[key] not in seen:
            seen.add(r[key])
            out.append(r[key])
    return out


def vp_order_and_groups(u_rows: list[dict]) -> tuple[list[str], list[str]]:
    """Version-pinned tasks (and their `group_id`) in A0 file order, as in `prep_c.pinned`."""
    a0 = [r for r in u_rows if r.get("condition") == "A0"]
    ids = [r["task_id"] for r in a0]
    if len(ids) != len(set(ids)):
        raise ValueError("duplicate version-pinned A0 task ids")
    return ids, [str(r["group_id"]) for r in a0]


def control_verdicts(b_rows: list[dict], control_ids: list[str]) -> np.ndarray:
    """Control pass matrix: pass is 1, any non-infrastructure failure 0, infrastructure NaN
    (`analyse_c.load` on the control rows)."""
    index = {t: i for i, t in enumerate(control_ids)}
    R = np.full((len(control_ids), 7), np.nan)
    for r in b_rows:
        if r["class"] != "infrastructure":
            R[index[r["task_id"]], int(r["arm_id"])] = float(r["class"] == "pass")
    return R


def vp_verdicts(u_rows: list[dict], c_rows: list[dict], vp_ids: list[str]) -> np.ndarray:
    """Version-pinned pass matrix: arm 0 from GitChameleon A0 scores, arms 1-6 from mixed-workload scores."""
    index = {t: i for i, t in enumerate(vp_ids)}
    R = np.full((len(vp_ids), 7), np.nan)
    for r in u_rows:
        if r.get("condition") == "A0":
            R[index[r["task_id"]], 0] = verdict_u(r)
    for r in c_rows:
        R[index[r["task_id"]], int(r["arm_id"])] = verdict_u(r)
    return R


# segments
def segment_slices(n_total: int, n_control: int, n_vp: int = 0) -> tuple[slice, slice, slice | None]:
    """(ds1000, control, version_pinned) slices of a replay array in stream order."""
    n_ds = n_total - n_control - n_vp
    if n_ds < 0:
        raise ValueError(f"{n_total} requests cannot hold {n_control} control + {n_vp} version-pinned tasks")
    ds = slice(0, n_ds)
    ctrl = slice(n_ds, n_ds + n_control)
    vp = slice(n_ds + n_control, n_total) if n_vp else None
    return ds, ctrl, vp


def eligible_positions(eligible: np.ndarray, sl: slice) -> tuple[np.ndarray, np.ndarray]:
    """(segment-relative, global) positions of the eligible requests inside one segment."""
    rel = np.flatnonzero(np.asarray(eligible, dtype=bool)[sl])
    return rel, rel + sl.start


def chosen_values(chosen: np.ndarray, R: np.ndarray, global_idx: np.ndarray) -> np.ndarray:
    """Stored verdict of the chosen arm, shape (seeds, eligible tasks of one family)."""
    cols = np.asarray(chosen)[:, global_idx].astype(int)
    if (cols < 0).any():
        raise ValueError("an eligible request has no chosen arm")
    local = np.arange(len(global_idx))
    values = R[local[None, :], cols]
    if np.isnan(values).any():
        raise ValueError("an eligible request has a missing verdict for a chosen arm")
    return values


def abstain_values(chosen: np.ndarray, global_idx: np.ndarray) -> np.ndarray:
    cols = np.asarray(chosen)[:, global_idx].astype(int)
    if (cols < 0).any():
        raise ValueError("an eligible request has no chosen arm")
    return (cols == 0).astype(float)


# seed summaries
def seed_stats(values, threshold: float | None = None) -> dict:
    """Distribution of a quantity over seeds. `std` uses ddof=1; percentiles are `np.percentile`."""
    v = np.asarray(values, dtype=float)
    if v.ndim != 1 or len(v) == 0 or not np.isfinite(v).all():
        raise ValueError("seed values must be a non-empty finite 1-D array")
    p2_5, median, p97_5 = (float(x) for x in np.percentile(v, [2.5, 50, 97.5]))
    out = {
        "n_seeds": int(len(v)),
        "mean": float(v.mean()),
        "std": float(v.std(ddof=1)) if len(v) > 1 else 0.0,
        "std_ddof": 1,
        "min": float(v.min()),
        "p2_5": p2_5,
        "median": median,
        "p97_5": p97_5,
        "max": float(v.max()),
    }
    if threshold is not None:
        out["threshold"] = float(threshold)
        out["threshold_rule"] = f"value > {float(threshold):g}"
        out["fraction_of_seeds_meeting_threshold"] = float((v > threshold).mean())
        out["n_seeds_meeting_threshold"] = int((v > threshold).sum())
    return out


class SeedInclusiveResampler:
    """Whole-group resampling within each family, plus one seed index per draw.

    The group weight matrix construction mirrors `policy_c.Resampler`: within a family, groups are
    drawn with replacement (`reps` draws of `G` groups) and a family's bootstrap value is the sum over
    drawn groups divided by the number of drawn tasks. The seed-inclusive extension draws a single
    seed index per repetition (after all families' group draws, from the same generator) and evaluates
    every family at that seed, so differences between families remain paired by seed.
    """

    def __init__(self, groups_by_family: dict[str, list], n_seeds: int, reps: int = REPS, seed: int = BOOT_SEED):
        if reps < 1 or n_seeds < 1:
            raise ValueError("reps and n_seeds must be positive")
        self.n_seeds, self.reps = int(n_seeds), int(reps)
        rng = np.random.default_rng(seed)
        self.parts = {}
        for fam, groups in groups_by_family.items():
            labels = list(groups)
            names = sorted(set(labels))
            position = {g: j for j, g in enumerate(names)}
            gi = np.array([position[g] for g in labels])
            G = len(names)
            draws = rng.integers(0, G, size=(reps, G))
            W = np.zeros((reps, G))
            np.add.at(W, (np.arange(reps)[:, None], draws), 1.0)
            sizes = np.bincount(gi, minlength=G).astype(float)
            self.parts[fam] = {"gi": gi, "G": G, "W": W, "den": W @ sizes, "n": len(labels)}
        self.seed_idx = rng.integers(0, n_seeds, size=reps)

    def _group_sums(self, values: np.ndarray, fam: str) -> np.ndarray:
        p = self.parts[fam]
        v = np.asarray(values, dtype=float)
        if v.shape != (self.n_seeds, p["n"]) or np.isnan(v).any():
            raise ValueError(f"{fam}: values must have shape ({self.n_seeds}, {p['n']}) without NaN")
        out = np.empty((self.n_seeds, p["G"]))
        for s in range(self.n_seeds):
            out[s] = np.bincount(p["gi"], weights=v[s], minlength=p["G"])
        return out

    def family_boot(self, values: np.ndarray, fam: str) -> np.ndarray:
        """Seed-inclusive bootstrap values for one family: per draw, a random seed and resampled groups."""
        p = self.parts[fam]
        selected = self._group_sums(values, fam)[self.seed_idx]
        return np.einsum("rg,rg->r", p["W"], selected) / p["den"]

    def per_seed_ci95(self, values: np.ndarray, fam: str) -> np.ndarray:
        """Conventional (policy fixed per seed) whole-group bootstrap 95% intervals, one row per seed."""
        p = self.parts[fam]
        gs = self._group_sums(values, fam)                       # (seeds, groups)
        boot = (p["W"] @ gs.T).T / p["den"]                       # (seeds, reps)
        return np.percentile(boot, [2.5, 97.5], axis=1).T        # (seeds, 2)

    @staticmethod
    def interval(boot: np.ndarray) -> list[float]:
        return [float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))]


def level_block(per_seed: np.ndarray, boot: np.ndarray, threshold: float | None = None) -> dict:
    block = seed_stats(per_seed, threshold=threshold)
    block["seed_inclusive_bootstrap_ci95"] = SeedInclusiveResampler.interval(boot)
    if threshold is not None:
        block["seed_inclusive_ci_lo_meets_threshold"] = bool(block["seed_inclusive_bootstrap_ci95"][0] > threshold)
    return block


def paired_diff_block(per_seed_pp: np.ndarray, values_pp: np.ndarray, resampler: SeedInclusiveResampler,
                      family: str) -> dict:
    """Paired per-seed difference (percentage points): seed distribution, counts, Monte-Carlo error bar
    of the seed mean, and the seed-inclusive cluster bootstrap interval."""
    stats = seed_stats(per_seed_pp)
    n = stats["n_seeds"]
    mc_se = stats["std"] / np.sqrt(n)
    mc_err = Z95 * mc_se
    boot = resampler.family_boot(values_pp, family)
    return {
        "n_seeds": n,
        "seed_stats_pp": stats,
        "mean_pp": stats["mean"],
        "std_pp": stats["std"],
        "min_pp": stats["min"],
        "max_pp": stats["max"],
        "n_ran_greater_than_verdict": int((per_seed_pp > 0).sum()),
        "n_ran_less_than_verdict": int((per_seed_pp < 0).sum()),
        "n_equal": int((per_seed_pp == 0).sum()),
        "mc_se_of_seed_mean_pp": float(mc_se),
        "mc_error_95_pp": float(mc_err),
        "mc_ci95_of_seed_mean_pp": [float(stats["mean"] - mc_err), float(stats["mean"] + mc_err)],
        "seed_inclusive_bootstrap_ci95_pp": SeedInclusiveResampler.interval(boot),
    }


def key_purity(keys_doc: dict) -> dict:
    """Requests landing in 100% single-family keys versus shared keys, from `part_c_keys.json`."""
    merged: dict[str, dict[str, int]] = {}
    for fam, entry in keys_doc["families"].items():
        for key, count in entry["keys"].items():
            merged.setdefault(str(key), {})[str(fam)] = int(count)
    total = sum(sum(v.values()) for v in merged.values())
    single = sum(sum(v.values()) for v in merged.values() if len(v) == 1)
    by_family = {}
    for fam, entry in keys_doc["families"].items():
        in_single = sum(int(n) for k, n in entry["keys"].items() if len(merged[str(k)]) == 1)
        by_family[str(fam)] = {
            "requests": int(entry["requests"]),
            "in_single_family_keys": int(in_single),
            "in_shared_keys": int(entry["requests"]) - int(in_single),
        }
    return {
        "total_requests": int(total),
        "single_family_key_requests": int(single),
        "shared_key_requests": int(total - single),
        "single_family_share": float(single / total) if total else None,
        "by_family": by_family,
        "keys": {k: {"families": merged[k], "requests": int(sum(merged[k].values())),
                     "single_family": len(merged[k]) == 1} for k in sorted(merged)},
    }


def check_points(checks: list[tuple[str, float, float]], tol: float = VERIFY_TOL) -> dict:
    diffs, problems = {}, []
    for label, got, want in checks:
        diff = abs(float(got) - float(want))
        diffs[label] = float(diff)
        if not np.isfinite(diff) or diff >= tol:
            problems.append(f"{label}: reconstructed {got!r}, committed {want!r} (|diff| {diff:.3g} >= {tol:g})")
    if problems:
        raise ValueError("seed-averaged point estimates do not reproduce the committed results: "
                         + "; ".join(problems))
    return {"tolerance": tol, "n_checked": len(checks), "max_abs_diff": float(max(diffs.values(), default=0.0)),
            "abs_diffs": diffs}


# loading
def load_committed(demo: Path = DEMO) -> dict:
    paths = {k: Path(demo) / v.relative_to(DEMO) for k, v in PATHS.items()}
    missing = [str(p) for p in paths.values() if not p.exists()]
    if missing:
        raise FileNotFoundError(f"missing committed inputs: {missing}")
    b_rows = read_jsonl(paths["part_b_scores"])
    u_rows = read_jsonl(paths["u_scores"])
    c_rows = read_jsonl(paths["part_c_scores"])
    control_ids = ordered_unique(b_rows)
    vp_ids, vp_groups = vp_order_and_groups(u_rows)
    return {
        "paths": paths,
        "b_rows": b_rows, "u_rows": u_rows, "c_rows": c_rows,
        "control_ids": control_ids,
        "vp_ids": vp_ids, "vp_groups": vp_groups,
        "control_R": control_verdicts(b_rows, control_ids),
        "vp_R": vp_verdicts(u_rows, c_rows, vp_ids),
        "part_c_results": json.loads(paths["part_c_results"].read_text(encoding="utf-8")),
        "part_d_results": json.loads(paths["part_d_results"].read_text(encoding="utf-8")),
        "part_c_keys": json.loads(paths["part_c_keys"].read_text(encoding="utf-8")),
        "part_c_npz": {pop: load_npz(paths[key]) for pop, key in POPULATIONS_C},
        "part_d_npz": {c: load_npz(paths[f"part_d_replay_{c}"]) for c in CONDITIONS_D},
    }


def _require_eligible_counts(label: str, eligible: np.ndarray, slices: dict, expected: dict) -> dict:
    got = {fam: int(np.asarray(eligible, dtype=bool)[sl].sum()) for fam, sl in slices.items()}
    for fam, want in expected.items():
        if got.get(fam) != int(want):
            raise ValueError(f"{label}: eligible {fam} requests {got.get(fam)} != committed {want}")
    return got


def _choices(npz: dict, n_total: int) -> dict[str, np.ndarray]:
    out = {}
    for learner in LEARNERS:
        arr = np.asarray(npz[f"chosen_{learner}"])
        if arr.shape[1] != n_total:
            raise ValueError(f"chosen_{learner} has {arr.shape[1]} columns, expected {n_total}")
        out[learner] = arr
    return out


# Three-family replay
def compute_part_c(data: dict, reps: int = REPS, boot_seed: int = BOOT_SEED) -> tuple[dict, dict]:
    results, all_diffs = {}, {}
    checks_all: list[tuple[str, float, float]] = []
    for pop, _key in POPULATIONS_C:
        committed = data["part_c_results"][pop]
        z = data["part_c_npz"][pop]
        eligible = np.asarray(z["eligible"], dtype=bool)
        n_total = len(eligible)
        ds_sl, ctrl_sl, vp_sl = segment_slices(n_total, len(data["control_ids"]), len(data["vp_ids"]))
        elig_counts = _require_eligible_counts(
            f"part C {pop}", eligible,
            {"ds1000": ds_sl, "control": ctrl_sl, "version_pinned": vp_sl},
            committed["requests"])
        ctrl_rel, ctrl_glob = eligible_positions(eligible, ctrl_sl)
        vp_rel, vp_glob = eligible_positions(eligible, vp_sl)
        if np.isnan(data["control_R"][ctrl_rel]).any() or np.isnan(data["vp_R"][vp_rel]).any():
            raise ValueError(f"part C {pop}: an eligible control/version-pinned request lacks a verdict")
        chosen = _choices(z, n_total)
        R_vp = data["vp_R"][vp_rel]
        groups_ctrl = [data["control_ids"][i] for i in ctrl_rel]
        groups_vp = [data["vp_groups"][i] for i in vp_rel]

        abst_ctrl, abst_vp = {}, {}
        for learner in LEARNERS:
            abst_ctrl[learner] = abstain_values(chosen[learner], ctrl_glob)
            abst_vp[learner] = abstain_values(chosen[learner], vp_glob)
        keyed = chosen["keyed_ts"]
        retr_ctrl = 1.0 - abst_ctrl["keyed_ts"]
        retr_vp = 1.0 - abst_vp["keyed_ts"]
        cond2_per_seed = retr_vp.mean(axis=1) - retr_ctrl.mean(axis=1)
        pass_vp_keyed = chosen_values(keyed, R_vp, vp_glob)
        cond3_matrix_pp = 100.0 * (pass_vp_keyed - R_vp[:, 0][None, :])
        cond3_per_seed_pp = cond3_matrix_pp.mean(axis=1)

        # ---- verification of the seed-averaged point estimates, before any per-seed statistic
        checks: list[tuple[str, float, float]] = []
        for learner in LEARNERS:
            checks.append((f"{pop} {learner} control no-retrieval share",
                           float(abst_ctrl[learner].mean()),
                           float(committed["policies"][learner]["control"]["no_retrieval_share"]["value"])))
        checks.append((f"{pop} keyed_ts version-pinned no-retrieval share",
                       float(abst_vp["keyed_ts"].mean()),
                       float(committed["policies"]["keyed_ts"]["version_pinned"]["no_retrieval_share"]["value"])))
        checks.append((f"{pop} keyed_ts retrieval share pinned minus control",
                       float(cond2_per_seed.mean()),
                       float(committed["learners"]["keyed_ts"]["retrieval_share_pinned_minus_control"]["value"])))
        checks.append((f"{pop} keyed_ts version-pinned pass minus A0 (pp)",
                       float(cond3_per_seed_pp.mean()),
                       float(committed["learners"]["keyed_ts"]["minus"]["fixed_0"]["version_pinned"]["value"])))
        ver = check_points(checks)
        checks_all.extend(checks)
        all_diffs.update(ver["abs_diffs"])

        # ---- per-seed distributions with seed-inclusive intervals
        n_seeds = chosen["keyed_ts"].shape[0]
        resampler = SeedInclusiveResampler({"control": groups_ctrl, "version_pinned": groups_vp},
                                           n_seeds=n_seeds, reps=reps, seed=boot_seed)
        control_blocks = {}
        for learner in LEARNERS:
            control_blocks[learner] = level_block(
                abst_ctrl[learner].mean(axis=1),
                resampler.family_boot(abst_ctrl[learner], "control"),
                threshold=0.80)
        cond2_boot = (resampler.family_boot(retr_vp, "version_pinned")
                      - resampler.family_boot(retr_ctrl, "control"))
        cond2 = level_block(cond2_per_seed, cond2_boot, threshold=0.0)
        per_seed_ci = resampler.per_seed_ci95(cond3_matrix_pp, "version_pinned")
        lo_gt0 = per_seed_ci[:, 0] > 0
        cond3_boot = resampler.family_boot(cond3_matrix_pp, "version_pinned")
        cond3_stats = seed_stats(cond3_per_seed_pp)
        cond3 = {
            **cond3_stats,
            "threshold_rule": "per-seed cluster-bootstrap lo95 > 0 (pp), and seed-inclusive CI lo > 0",
            "fraction_of_seeds_with_point_gt_0": float((cond3_per_seed_pp > 0).mean()),
            "fraction_of_seeds_with_per_seed_lo95_gt_0": float(lo_gt0.mean()),
            "n_seeds_with_per_seed_lo95_gt_0": int(lo_gt0.sum()),
            "per_seed_ci95_pp": [[float(a), float(b)] for a, b in per_seed_ci],
            "seed_inclusive_bootstrap_ci95_pp": SeedInclusiveResampler.interval(cond3_boot),
            "seed_inclusive_ci_lo_gt_0": bool(SeedInclusiveResampler.interval(cond3_boot)[0] > 0),
        }
        results[pop] = {
            "eligible_requests": int(eligible.sum()),
            "eligible_by_family": elig_counts,
            "ds1000_segment_length": int(ds_sl.stop - ds_sl.start),
            "conditions": {
                "condition_1_keyed_control_no_retrieval_share": control_blocks["keyed_ts"],
                "condition_2_keyed_retrieval_share_vp_minus_control": cond2,
                "condition_3_keyed_vp_pass_minus_a0_pp": cond3,
            },
            "control_abstention_by_learner": control_blocks,
            "point_estimates_reconstructed": {
                "control_no_retrieval_share_by_learner": {ln: float(abst_ctrl[ln].mean()) for ln in LEARNERS},
                "keyed_ts_version_pinned_no_retrieval_share": float(abst_vp["keyed_ts"].mean()),
                "condition_2_mean": float(cond2_per_seed.mean()),
                "condition_3_mean_pp": float(cond3_per_seed_pp.mean()),
            },
            "verification_max_abs_diff": ver["max_abs_diff"],
        }
    combined = {"tolerance": VERIFY_TOL, "n_checked": len(checks_all),
                "max_abs_diff": float(max(all_diffs.values(), default=0.0)), "abs_diffs": all_diffs}
    return results, combined


# Feedback replay
def compute_part_d(data: dict, reps: int = REPS, boot_seed: int = BOOT_SEED) -> tuple[dict, dict]:
    committed = data["part_d_results"]["stream"]
    control_ids = data["control_ids"]
    chosen_by_cond, abst_by_cond, pass_by_cond = {}, {}, {}
    checks_all: list[tuple[str, float, float]] = []
    elig_counts = None
    ctrl_rel_all = None
    for cond in CONDITIONS_D:
        z = data["part_d_npz"][cond]
        eligible = np.asarray(z["eligible"], dtype=bool)
        n_total = len(eligible)
        ds_sl, ctrl_sl, _ = segment_slices(n_total, len(control_ids), 0)
        counts = _require_eligible_counts(f"part D stream {cond}", eligible,
                                          {"ds1000": ds_sl, "control": ctrl_sl}, committed["requests"])
        if elig_counts is None:
            elig_counts = counts
        ctrl_rel, ctrl_glob = eligible_positions(eligible, ctrl_sl)
        ctrl_rel_all, _ctrl_glob_all = ctrl_rel, ctrl_glob
        R_ctrl = data["control_R"][ctrl_rel]
        if np.isnan(R_ctrl).any():
            raise ValueError(f"part D {cond}: an eligible control request lacks a verdict")
        chosen = _choices(z, n_total)
        chosen_by_cond[cond] = chosen
        abst_by_cond[cond], pass_by_cond[cond] = {}, {}
        for learner in LEARNERS:
            abst_by_cond[cond][learner] = abstain_values(chosen[learner], ctrl_glob)
            pass_by_cond[cond][learner] = chosen_values(chosen[learner], R_ctrl, ctrl_glob)
            checks_all.append((f"stream {cond} {learner} control no-retrieval share",
                               float(abst_by_cond[cond][learner].mean()),
                               float(committed["policies"][cond][learner]["control"]["no_retrieval_share"]["value"])))
            checks_all.append((f"stream {cond} {learner} control pass rate",
                               float(pass_by_cond[cond][learner].mean()),
                               float(committed["policies"][cond][learner]["control"]["pass_rate"]["value"])))
    # paired ran - verdict point estimates (percentage points, as in the committed contrasts)
    for learner in LEARNERS:
        abst_pp = 100.0 * (abst_by_cond["ran"][learner].mean(axis=1)
                           - abst_by_cond["verdict"][learner].mean(axis=1))
        pass_pp = 100.0 * (pass_by_cond["ran"][learner].mean(axis=1)
                           - pass_by_cond["verdict"][learner].mean(axis=1))
        checks_all.append((f"stream {learner} ran-minus-verdict control abstention (pp)",
                           float(abst_pp.mean()),
                           float(committed["contrasts"][learner]["ran_minus_verdict"]["control"]
                                 ["no_retrieval_share_pp"]["value"])))
        checks_all.append((f"stream {learner} ran-minus-verdict control pass rate (pp)",
                           float(pass_pp.mean()),
                           float(committed["contrasts"][learner]["ran_minus_verdict"]["control"]
                                 ["pass_rate_pp"]["value"])))
    ver = check_points(checks_all)

    n_seeds = chosen_by_cond["verdict"]["keyed_ts"].shape[0]
    groups_ctrl = [control_ids[i] for i in ctrl_rel_all]
    resampler = SeedInclusiveResampler({"control": groups_ctrl}, n_seeds=n_seeds, reps=reps, seed=boot_seed)
    by_condition = {}
    for cond in CONDITIONS_D:
        by_condition[cond] = {}
        for learner in LEARNERS:
            abst = abst_by_cond[cond][learner]
            pas = pass_by_cond[cond][learner]
            by_condition[cond][learner] = {
                "control_no_retrieval_share": level_block(abst.mean(axis=1),
                                                          resampler.family_boot(abst, "control"),
                                                          threshold=0.80),
                "control_pass_rate": level_block(pas.mean(axis=1),
                                                 resampler.family_boot(pas, "control")),
            }
    paired = {}
    for learner in LEARNERS:
        abst_diff_pp_matrix = 100.0 * (abst_by_cond["ran"][learner] - abst_by_cond["verdict"][learner])
        pass_diff_pp_matrix = 100.0 * (pass_by_cond["ran"][learner] - pass_by_cond["verdict"][learner])
        paired[learner] = {
            "control_abstention_pp": paired_diff_block(abst_diff_pp_matrix.mean(axis=1),
                                                       abst_diff_pp_matrix, resampler, "control"),
            "control_pass_rate_pp": paired_diff_block(pass_diff_pp_matrix.mean(axis=1),
                                                      pass_diff_pp_matrix, resampler, "control"),
        }
    result = {
        "eligible_requests": elig_counts,
        "conditions_by_learner": by_condition,
        "paired_ran_minus_verdict": paired,
        "verification_max_abs_diff": ver["max_abs_diff"],
    }
    return result, ver


def compute_audit_cd(demo: Path = DEMO, reps: int = REPS, boot_seed: int = BOOT_SEED) -> dict:
    data = load_committed(Path(demo))
    part_c, ver_c = compute_part_c(data, reps=reps, boot_seed=boot_seed)
    part_d, ver_d = compute_part_d(data, reps=reps, boot_seed=boot_seed)
    purity = key_purity(data["part_c_keys"])
    ordering = {
        "part_c_request_order": "ds1000 segment, then control tasks in first-appearance order in "
                                "part_b/scores.jsonl, then version-pinned tasks in A0 order in "
                                "gitchameleon qwen-7b_scores.jsonl; segment lengths from the array "
                                "length minus the control and version-pinned counts, cross-checked "
                                "against the committed eligible counts",
        "part_d_stream_order": "the same order without the version-pinned segment (ds1000, then control)",
        "eligibility": "the `eligible` mask stored in each replay .npz file",
        "groups": "control: one group per task; version_pinned: the A0 `group_id` (library groups)",
        "n_control_tasks": len(data["control_ids"]),
        "n_version_pinned_tasks": len(data["vp_ids"]),
        "inputs_read_no_gitignored_trees": True,
    }
    return {
        "audit": "Experiment W parts C and D seed distributions (additive audit; frozen files are not modified)",
        "n_seeds": 50,
        "bootstrap_reps": reps,
        "bootstrap_seed": boot_seed,
        "seed_inclusive_bootstrap": "each draw resamples whole groups within each family and picks one "
                                    "seed index uniformly from the 50 seeds (the same seed for every "
                                    "family in the draw)",
        "ordering": ordering,
        "verification": {"tolerance": VERIFY_TOL, "part_c": ver_c, "part_d": ver_d,
                         "max_abs_diff": float(max(ver_c["max_abs_diff"], ver_d["max_abs_diff"]))},
        "part_c": part_c,
        "part_c_key_purity": purity,
        "part_d_stream": part_d,
    }


# rendering
def _stats_line(label: str, block: dict, ci_key: str = "seed_inclusive_bootstrap_ci95", scale_note: str = "") -> str:
    ci = block[ci_key]
    frac = ""
    if "fraction_of_seeds_meeting_threshold" in block:
        frac = (f", {block['n_seeds_meeting_threshold']}/{block['n_seeds']} seeds > "
                f"{block['threshold']:g} ({block['fraction_of_seeds_meeting_threshold']:.2%})")
    return (f"- {label}: mean {block['mean']:.4f}, std {block['std']:.4f}, min {block['min']:.4f}, "
            f"p2.5 {block['p2_5']:.4f}, median {block['median']:.4f}, p97.5 {block['p97_5']:.4f}, "
            f"max {block['max']:.4f}{frac}; seed-inclusive 95% CI [{ci[0]:.4f}, {ci[1]:.4f}]{scale_note}")


def render_markdown(result: dict) -> str:
    lines = [
        "# Experiment W, parts C and D - 50-seed distributions (audit, 2026-12-10)",
        "",
        "Additive audit on the committed replay arrays and score files only (no gitignored artifact "
        "trees). The seed-averaged point estimates reconstructed from the located control and "
        "version-pinned segments reproduce the committed results before any per-seed statistic is "
        f"computed (max abs diff {result['verification']['max_abs_diff']:.3g}, tolerance "
        f"{result['verification']['tolerance']:g}). Standard deviations use ddof=1. The seed-inclusive "
        "bootstrap resamples whole groups within each family and, in every draw, picks one seed index "
        "uniformly from the 50 seeds (the same seed for every family in that draw).",
        "",
        "## Part C",
        "",
    ]
    for pop, block in result["part_c"].items():
        conds = block["conditions"]
        c1 = conds["condition_1_keyed_control_no_retrieval_share"]
        lines.append(f"### Population `{pop}` (eligible {block['eligible_by_family']})")
        lines.append("")
        lines.append(_stats_line("Condition 1, keyed_ts Control no-retrieval share (threshold > 0.80)", c1))
        c2 = conds["condition_2_keyed_retrieval_share_vp_minus_control"]
        lines.append(_stats_line("Condition 2, keyed_ts VP retrieval share minus Control retrieval share "
                                 "(threshold > 0)", c2))
        c3 = conds["condition_3_keyed_vp_pass_minus_a0_pp"]
        ci = c3["seed_inclusive_bootstrap_ci95_pp"]
        lines.append(
            f"- Condition 3, keyed_ts VP pass rate minus A0 pass rate (pp): mean {c3['mean']:.4f}, "
            f"std {c3['std']:.4f}, min {c3['min']:.4f}, p2.5 {c3['p2_5']:.4f}, median {c3['median']:.4f}, "
            f"p97.5 {c3['p97_5']:.4f}, max {c3['max']:.4f}; seeds with point > 0: "
            f"{c3['fraction_of_seeds_with_point_gt_0']:.2%}; seeds with per-seed cluster-bootstrap "
            f"lo95 > 0: {c3['n_seeds_with_per_seed_lo95_gt_0']}/50 "
            f"({c3['fraction_of_seeds_with_per_seed_lo95_gt_0']:.2%}); seed-inclusive 95% CI "
            f"[{ci[0]:.4f}, {ci[1]:.4f}], lo > 0: {c3['seed_inclusive_ci_lo_gt_0']}")
        for learner in ("pooled_ts", "linucb"):
            lines.append(_stats_line(f"{learner} Control abstention across 50 seeds",
                                     block["control_abstention_by_learner"][learner]))
        lines.append("")
    purity = result["part_c_key_purity"]
    lines += [
        "### Key purity (from `prep/part_c_keys.json`)",
        "",
        f"Of {purity['total_requests']} requests, {purity['single_family_key_requests']} land in keys "
        f"used by a single family ({purity['single_family_share']:.2%}) and "
        f"{purity['shared_key_requests']} land in keys shared between families.",
        "",
        "| family | requests | in single-family keys | in shared keys |",
        "|---|---:|---:|---:|",
    ]
    for fam, e in purity["by_family"].items():
        lines.append(f"| {fam} | {e['requests']} | {e['in_single_family_keys']} | {e['in_shared_keys']} |")
    lines += ["", "## Part D (stream)", "",
              "### Control no-retrieval share across 50 seeds", "",
              "| condition | learner | mean | std | min | p2.5 | median | p97.5 | max | seeds > 0.80 | "
              "seed-inclusive 95% CI |",
              "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|:---|"]
    for cond, learners in result["part_d_stream"]["conditions_by_learner"].items():
        for learner, entry in learners.items():
            b = entry["control_no_retrieval_share"]
            ci = b["seed_inclusive_bootstrap_ci95"]
            lines.append(
                f"| {cond} | {learner} | {b['mean']:.4f} | {b['std']:.4f} | {b['min']:.4f} | "
                f"{b['p2_5']:.4f} | {b['median']:.4f} | {b['p97_5']:.4f} | {b['max']:.4f} | "
                f"{b['n_seeds_meeting_threshold']}/50 | [{ci[0]:.4f}, {ci[1]:.4f}] |")
    lines += ["", "### Paired difference `ran - verdict` on the Control (per seed)", ""]
    lines.append("Abstention differences are in percentage points (pp); the Monte-Carlo bar is "
                 "1.96 * std(ddof=1) / sqrt(50) around the 50-seed mean.")
    lines.append("")
    for learner, pair in result["part_d_stream"]["paired_ran_minus_verdict"].items():
        for what, b in (("Control abstention", pair["control_abstention_pp"]),
                        ("Control pass rate", pair["control_pass_rate_pp"])):
            ci = b["seed_inclusive_bootstrap_ci95_pp"]
            mc = b["mc_ci95_of_seed_mean_pp"]
            lines.append(
                f"- {learner}, {what}: mean {b['mean_pp']:+.4f} pp, std {b['std_pp']:.4f} pp, "
                f"min {b['min_pp']:+.4f} pp, max {b['max_pp']:+.4f} pp; ran > verdict in "
                f"{b['n_ran_greater_than_verdict']}/50 seeds, ran < verdict in "
                f"{b['n_ran_less_than_verdict']}/50, equal in {b['n_equal']}/50; MC 95% interval of the "
                f"seed mean [{mc[0]:+.4f}, {mc[1]:+.4f}] pp; seed-inclusive bootstrap 95% CI "
                f"[{ci[0]:+.4f}, {ci[1]:+.4f}] pp")
    lines += ["", "## Methods note", "",
              "Control tasks are located in the replay arrays as the segment after the DS-1000 segment "
              "(control order = first appearance in `part_b/scores.jsonl`, verdicts from the same rows); "
              "version-pinned tasks follow them (A0 order and `group_id` from U's committed scores, "
              "verdicts arm 0 there and arms 1-6 in part C's committed scores). Eligibility comes from "
              "each replay file's stored mask. Control groups are single tasks; version-pinned groups "
              "are the library `group_id`s. Condition 3's per-seed intervals hold that seed's policy "
              "fixed and resample whole version-pinned groups.", ""]
    return "\n".join(lines)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    args = ap.parse_args(argv)
    result = compute_audit_cd()
    out_dir = Path(args.out_dir)
    write_json(out_dir / "part_cd_seeds.json", result)
    (out_dir / "part_cd_seeds.md").parent.mkdir(parents=True, exist_ok=True)
    (out_dir / "part_cd_seeds.md").write_text(render_markdown(result) + "\n", encoding="utf-8")
    print(f"verification max abs diff: {result['verification']['max_abs_diff']:.3g} "
          f"(tolerance {result['verification']['tolerance']:g})")
    for pop, block in result["part_c"].items():
        c1 = block["conditions"]["condition_1_keyed_control_no_retrieval_share"]
        print(f"part C {pop}: keyed control abstention mean {c1['mean']:.4f}, "
              f"seeds > 0.80: {c1['n_seeds_meeting_threshold']}/50")
    for learner, pair in result["part_d_stream"]["paired_ran_minus_verdict"].items():
        b = pair["control_abstention_pp"]
        print(f"part D {learner} ran-verdict control abstention: mean {b['mean_pp']:+.4f} pp, "
              f"ran > verdict {b['n_ran_greater_than_verdict']}/50, ran < verdict {b['n_ran_less_than_verdict']}/50")


if __name__ == "__main__":
    main()
