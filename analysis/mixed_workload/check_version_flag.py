"""Evaluate version constraints against a held-out suite of labelled requests."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys

DEMO = Path(__file__).resolve().parents[2]
if str(DEMO) not in sys.path:
    sys.path.insert(0, str(DEMO))

from analysis.mixed_workload import version_flag as vf  # noqa: E402

TARGETS = {"specificity_each_category": 0.95, "recall_requirements": 0.90, "recall_prose": 0.80,
           "recall_code": 0.80, "precision_overall": 0.95}


def canon(pairs) -> set[tuple[str, str]]:
    return {(str(a).lower().replace("_", "-"), str(b)) for a, b in pairs}


def rates(cases: list[dict]) -> dict:
    tp = sum(c["flag"] and c["got"] for c in cases)
    fp = sum((not c["flag"]) and c["got"] for c in cases)
    fn = sum(c["flag"] and not c["got"] for c in cases)
    tn = sum((not c["flag"]) and not c["got"] for c in cases)
    return {"cases": len(cases), "tp": tp, "fp": fp, "fn": fn, "tn": tn,
            "recall": tp / (tp + fn) if tp + fn else None,
            "specificity": tn / (tn + fp) if tn + fp else None,
            "precision": tp / (tp + fp) if tp + fp else None}


def evaluate(suite: dict) -> dict:
    rows = []
    for c in suite["cases"]:
        got = vf.pins(c["text"])
        rows.append({"id": c["id"], "category": c["category"], "flag": bool(c["flag"]), "got": bool(got),
                     "ambiguous": bool(c.get("ambiguous")), "pins_expected": sorted(canon(c.get("pins", []))),
                     "pins_found": sorted(canon(got))})
    clear = [r for r in rows if not r["ambiguous"]]
    by_cat = {cat: rates([r for r in clear if r["category"] == cat]) for cat in sorted({r["category"] for r in rows})}
    overall = rates(clear)
    met = {
        "specificity_each_category": all(v["specificity"] is None or v["specificity"] >= TARGETS["specificity_each_category"]
                                         for v in by_cat.values()),
        "precision_overall": overall["precision"] is not None and overall["precision"] >= TARGETS["precision_overall"],
    }
    for cat in ("requirements", "prose", "code"):
        if cat in by_cat and by_cat[cat]["recall"] is not None:
            met[f"recall_{cat}"] = by_cat[cat]["recall"] >= TARGETS[f"recall_{cat}"]
    true_pos = [r for r in clear if r["flag"] and r["got"]]
    return {"rule_version": vf.RULE_VERSION, "targets": TARGETS, "targets_met": met, "all_targets_met": all(met.values()),
            "clear_cases": len(clear), "ambiguous_cases": len(rows) - len(clear), "overall": overall,
            "by_category": by_cat,
            "pairs_exact_on_true_positives": sum(r["pins_expected"] == r["pins_found"] for r in true_pos),
            "true_positives": len(true_pos),
            "wrong_flags": [{k: r[k] for k in ("id", "category", "flag", "got", "pins_expected", "pins_found")}
                            for r in clear if r["flag"] != r["got"]],
            "ambiguous": [{k: r[k] for k in ("id", "flag", "got")} for r in rows if r["ambiguous"]]}


def main() -> None:
    suite_path, out_path = Path(sys.argv[1]), Path(sys.argv[2])
    out = evaluate(json.loads(suite_path.read_text(encoding="utf-8")))
    out["suite_sha256"] = hashlib.sha256(suite_path.read_bytes()).hexdigest()
    out["parser_sha256"] = hashlib.sha256(Path(vf.__file__).read_bytes()).hexdigest()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=1, sort_keys=True) + "\n")
    print(json.dumps({k: out[k] for k in ("all_targets_met", "targets_met", "overall", "by_category",
                                          "pairs_exact_on_true_positives", "true_positives")}, indent=1))
    print("wrong flags:", [w["id"] for w in out["wrong_flags"]])


if __name__ == "__main__":
    main()
