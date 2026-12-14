"""Local NdonnxEval preparation, grouping, calibration and aggregate-only validation."""
from __future__ import annotations

from collections import Counter
from datetime import datetime, timedelta, timezone
from difflib import SequenceMatcher
import hashlib
import io
import json
from pathlib import Path
import re
import subprocess
import symtable
import time
import tokenize
import uuid


from adaptcode import paths

OUT = paths.NDONNX
WORK = paths.ARTIFACTS / "ndonnxeval"
SCORING_IMAGE = paths.CONFIGS / "ndonnx-scoring.json"
EVALUATOR = "evaluator"

NDONNX_REPOSITORY = "THU-Agent/PriCoder"
NDONNX_COMMIT_PREFIX = "398b147"
NDONNX_ENVIRONMENT_FILE = "infer_and_eval/ndonnx_environment.yml"
NDONNX_FILE_MANIFEST = "file_hashes.json"
NDONNX_DESCRIBED = 2                        # the cases the paper describes (its Figure 1; evaluator's review)

FAMILY_THRESHOLD = 0.80
IDENTICAL_TESTS_LINK = True
IDENTICAL_TEST_GROUP_STOP = 10              # a stop-for-review heuristic (see SHARED_TEST_RULE)
SHARED_TEST_RULE = ("a test shared by more than 10 tasks stops the step for review; this is a stop-for-review "
                    "heuristic and does not show that tests shared by fewer tasks are task-specific")

# ---- calibration (draft, section 6)
RUNS, ATTEMPTS = 2, 3
TASK_SECONDS, OUTER_SECONDS = 240, 250      # E's limits
CLASSES = ("eligible", "fails", "runs_disagree", "timeout", "infrastructure_failure", "environment_not_usable",
           "no_test")

PUBLIC_MAX, LEAK_WINDOW = 400, 24
PLAIN = re.compile(r"[A-Za-z0-9 _.,:;/@+=()\[\]%<>'\-]*")
NAME = re.compile(r"[A-Za-z0-9_./\-]{1,80}")
MODULE = re.compile(r"[A-Za-z0-9_]{1,60}")
REFERENCE_NAME = re.compile(r"solution|reference|canonical|ground_?truth|answer", re.IGNORECASE)

def now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def sha_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha_text(text: str) -> str:
    return sha_bytes(text.encode("utf-8"))


def file_sha(path: Path) -> str:
    return sha_bytes(Path(path).read_bytes())


def canonical(value) -> str:
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"))


def digest(value) -> str:
    return sha_text(canonical(value))


def git_blob_sha1(raw: bytes) -> str:
    return hashlib.sha1(b"blob " + str(len(raw)).encode() + b"\0" + raw).hexdigest()


def read_jsonl_text(text: str) -> list[dict]:
    # newline only: str.splitlines() would also split inside strings at U+2028 (N's amendment 1)
    return [json.loads(line) for line in text.split("\n") if line.strip()]


def safe_name(value) -> str:
    """A task id, field name, package name or file path as it may be printed; anything else is named
    by a checksum."""
    text = str(value)
    return text if NAME.fullmatch(text) else "unprintable:" + sha_text(text)[:12]




class Store:
    """Paths for authorized local evaluation records and private inputs."""

    def __init__(self, out: Path = OUT, work: Path = WORK):
        self.out, self.work = out, work

    @property
    def sealed(self) -> Path:
        return self.work / "sealed"



V = "value"        # a number, a boolean, nothing, or a short plain string
F = "flat"         # a value, or lists and maps of values nested at most three deep (ids, counts, checksums)
IDENTITY = {"step": V, "recorded_utc": V, "script_sha256": V, "commit": V, "inputs": F}

FAMILIES = {"tasks_examined": V, "exposed_tasks": V, "links": F, "tests": F, "families_removed": V,
            "tasks_removed_with_an_exposed_family": V, "candidates": V, "families": V, "family_sizes": F,
            "candidates_before_families": V, "candidates_removed_beyond_the_twins": V}

CALIBRATION = {"identity": IDENTITY, "revision": V, "source": V, "environment_revision": V,
               "environment_record_sha256": V, "corpus_revision": V, "upstream_record_sha256": V, "image_id": V,
               "tasks": V, "runs_per_task": V, "attempts_per_run_at_most": V, "classes": F, "eligible": F,
               "exit_codes_of_final_runs": F, "retried_runs": V, "missing_modules": F, "receipts_sha256": V,
               "receipt_identity": F, "usable_environments": V, "calibrated_utc": V, "meaning": V, "note": V}

ADDITION = {"package": V, "declared_version": V, "date": V, "module": V, "justification": V}

def depth(value) -> int:
    if isinstance(value, dict):
        return 1 + max((depth(v) for v in value.values()), default=0)
    if isinstance(value, (list, tuple)):
        return 1 + max((depth(v) for v in value), default=0)
    return 0


def check_allowed(value, schema, where: str) -> None:
    """Every key of a public record must be on the allow-list of its file."""
    if schema == V:
        if isinstance(value, (dict, list, tuple)):
            raise SystemExit(f"refused: {where} must be a single value")
    elif schema == F:
        if depth(value) > 3:
            raise SystemExit(f"refused: {where} is nested deeper than a list of counts or identities needs")
    elif isinstance(schema, list):
        if not isinstance(value, list):
            raise SystemExit(f"refused: {where} must be a list")
        for index, item in enumerate(value):
            check_allowed(item, schema[0], f"{where}[{index}]")
    else:
        if not isinstance(value, dict):
            raise SystemExit(f"refused: {where} must be a record")
        for key, item in value.items():
            if "*" in schema:
                check_allowed(item, schema["*"], f"{where}.{safe_name(key)}")
            elif key not in schema:
                raise SystemExit(f"refused: {where} holds the key {safe_name(key)}, which is outside its allow-list")
            else:
                check_allowed(item, schema[key], f"{where}.{key}")


def public_strings(value, where: str = "$"):
    if isinstance(value, str):
        yield where, value
    elif isinstance(value, dict):
        for key, item in value.items():
            yield where + ".<key>", str(key)
            yield from public_strings(item, f"{where}.{key}")
    elif isinstance(value, (list, tuple)):
        for index, item in enumerate(value):
            yield from public_strings(item, f"{where}[{index}]")


def assert_count_only(value) -> None:
    """A public record holds numbers, identities, checksums and short plain labels. Nothing else."""
    for _where, text in public_strings(value):
        if len(text) > PUBLIC_MAX or not PLAIN.fullmatch(text):
            raise SystemExit("refused: a string is not short and plain; a public record never carries text")


def leak_check(public_text: str, sealed_texts, window: int = LEAK_WINDOW) -> None:
    """No window of `window` characters of any sealed text may appear in a public record."""
    seen = {public_text[i:i + window] for i in range(max(0, len(public_text) - window + 1))}
    if not seen:
        return
    for text in sealed_texts:
        if not isinstance(text, str):
            continue
        for i in range(len(text) - window + 1):
            if text[i:i + window] in seen:
                raise SystemExit("refused: a public record would repeat a piece of sealed text")


def checked_json(value, sealed_texts=()) -> str:
    assert_count_only(value)
    text = json.dumps(value, indent=1, sort_keys=True, ensure_ascii=True) + "\n"
    leak_check(text, sealed_texts)
    return text



def write_private(path: Path, value) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(value, indent=1, sort_keys=True, ensure_ascii=False) + "\n"
    path.write_text(text, encoding="utf-8")
    return sha_text(text)

def latest_date_anywhere() -> str:
    return (datetime.now(timezone.utc) + timedelta(hours=14)).strftime("%Y-%m-%d")


def calendar_date(value) -> bool:
    """A real calendar date written YYYY-MM-DD, such as 2026-12-02. 2026-11-31, 2026-02-30 and 2026-13-01 have
    that form and are not dates."""
    if not isinstance(value, str) or not re.fullmatch(r"[0-9]{4}-[0-9]{2}-[0-9]{2}", value):
        return False
    try:
        datetime.strptime(value, "%Y-%m-%d")
    except ValueError:
        return False
    return True


def date_refusal(value, today: str | None = None) -> str | None:
    """The one rule for every date that a person writes into a record that the steps read: the approval
    record, the field map, an addition to the scoring image, the evaluator's attribution record and the drop
    record. The date is a real calendar date (`calendar_date`), and it has begun: it is not later than today
    in the time zone furthest ahead (`latest_date_anywhere`), or than `today` when one is given. Returns None
    for such a date, and otherwise the reason, which the caller puts into its refusal. A record keeps its own
    rules beside this one, such as the drop record's "2 December 2026 or later".

    evaluator, 20 November: "Require a real calendar date that has begun." Until then each of these dates was
    checked by its form only, so 2026-11-31 was accepted in a made-up attribution record, and only the drop
    record refused a date that had not begun (reproduced on the script of `a0c4921`)."""
    if not calendar_date(value):
        return "its date is not a real calendar date written YYYY-MM-DD"
    if value > (today or latest_date_anywhere()):
        return f"its date {value} has not begun"
    return None

def scoring_image() -> dict:
    return json.loads(SCORING_IMAGE.read_text())


def scoring_rule_sha(value: dict) -> str:
    """What the approval pins: the mode, the Python, the base tag and the declared pins. A package added
    later at its declared version (evaluator's point d) is recorded in the same file, outside this digest,
    and gives a new environment revision."""
    return digest({key: value[key] for key in ("mode", "python", "base_image_tag", "library", "pins")})

def validate_field_map(value: dict, fetch_sha: str | None = None) -> dict:
    """The dated note that says which field is the visible prompt and which are sealed. It is written
    from the field names of `fetch` and the benchmark's README, never from a row. Which tasks the paper
    describes is not in it: that comes from evaluator's semantic review."""
    def need(condition, message):
        if not condition:
            raise SystemExit("refused: the field map " + message)

    need(isinstance(value, dict), "is not a record")
    problem = date_refusal(value.get("date"))
    need(problem is None, f"has no date that is a real calendar date and has begun ({problem})")
    need(value.get("written_by") and value.get("confirmed_by") == EVALUATOR,
         f"must name its writer and be confirmed by {EVALUATOR}")
    if fetch_sha is not None:
        need(value.get("fetch_record_sha256") == fetch_sha, "was written for another fetch record")
    nd, gc = value.get("ndonnxeval"), value.get("gitchameleon")
    need(isinstance(nd, dict) and isinstance(gc, dict), "must describe both sources")
    for key in ("data_file", "id_field", "reference_field"):
        need(isinstance(nd.get(key), str) and nd[key], f"gives no {key} (without references we stop and decide)")
    need(re.fullmatch(r"[0-9a-f]{64}", str(nd.get("data_file_sha256", ""))), "gives no checksum of the data file")
    need(nd.get("format") in ("jsonl", "json"), "names a file format this script cannot read")
    need(isinstance(nd.get("visible_prompt_fields"), list) and nd["visible_prompt_fields"], "gives no visible prompt field")
    test = nd.get("test")
    need(isinstance(test, dict) and set(test) in ({"field"}, {"file_template"})
         and all(isinstance(item, str) and item.strip() for item in test.values()),
         "must give the test as one field or as one file template")
    sealed = set(nd.get("sealed_fields") or [])
    need(nd["reference_field"] in sealed and (test.get("field") is None or test["field"] in sealed),
         "must list the reference and the test among the sealed fields")
    need(not sealed & set(nd["visible_prompt_fields"]), "marks a field as visible and sealed")
    ndonnx_assembly_plan(nd, "example")
    need(gc.get("reference_assembly") in ("starting_code+solution", "solution"),
         "must say how GitChameleon's reference module is put together")
    return value



def value_shape(values: list) -> dict:
    kinds = Counter(type(v).__name__ for v in values)
    record = {"present": len(values), "types": dict(sorted(kinds.items()))}
    lengths = sorted(len(v) for v in values if isinstance(v, str))
    if lengths:
        record["characters"] = {"min": lengths[0], "median": lengths[len(lengths) // 2], "max": lengths[-1]}
    return record


def all_strings(value):
    """Every string inside a value, at any depth (for the leak check only)."""
    if isinstance(value, str):
        yield value
    elif isinstance(value, dict):
        for item in value.values():
            yield from all_strings(item)
    elif isinstance(value, list):
        for item in value:
            yield from all_strings(item)


def rows_of(text: str, fmt: str) -> list[dict]:
    if fmt == "jsonl":
        rows = read_jsonl_text(text)
    else:
        value = json.loads(text)
        if isinstance(value, dict) and value and all(isinstance(v, dict) for v in value.values()):
            rows = [{"_key": key, **row} for key, row in value.items()]
        else:
            rows = value
    if not isinstance(rows, list) or any(not isinstance(r, dict) for r in rows):
        raise ValueError("not a list of records")
    return rows



def declared_pins(yml_text: str) -> dict[str, str]:
    """Every exact pin of a conda environment export, by canonical package name: `name=version=build`
    entries and the `pip:` list's `name==version` entries. Entries that are not exact pins are skipped."""
    import yaml
    from packaging.utils import canonicalize_name
    from packaging.version import InvalidVersion, Version

    value = yaml.safe_load(yml_text)
    if not isinstance(value, dict) or not isinstance(value.get("dependencies"), list):
        raise SystemExit("refused: the declared environment file is not a conda export with a dependency list")
    pins: dict[str, str] = {}

    def add(name: str, version: str) -> None:
        if not re.fullmatch(r"[A-Za-z0-9]([A-Za-z0-9._\-]*[A-Za-z0-9])?", name.strip()):
            return                      # not a name a Python package can have (conda's own helpers)
        try:
            Version(version)
        except InvalidVersion:
            return
        key = canonicalize_name(name.strip())
        if key in pins and Version(pins[key]) != Version(version):
            raise SystemExit(f"refused: the declared file pins {key} twice, at different versions")
        pins[key] = version

    for entry in value["dependencies"]:
        if isinstance(entry, str) and re.fullmatch(r"[A-Za-z0-9_.\-]+=[^=\s]+(=[^=\s]+)?", entry):
            add(*entry.split("=")[:2])
        elif isinstance(entry, dict):
            for item in entry.get("pip") or []:
                if isinstance(item, str) and re.fullmatch(r"[A-Za-z0-9_.\-]+==[^=\s;]+", item.strip()):
                    add(*item.strip().split("=="))
    return pins


def resolved_image(image: dict, pins: dict[str, str], additions: list[dict] | None = None) -> dict:
    """The scoring image with the packages added by hand. A missing module is mapped to a package by hand;
    each addition records the package, the module it repairs, the version the benchmark's file declares
    for it, a date and a justification. The script checks the version against the file and refuses a
    package that the file does not declare."""
    from packaging.utils import canonicalize_name
    from packaging.version import InvalidVersion, Version

    out = []
    for item in additions or []:
        if not isinstance(item, dict) or set(item) != set(ADDITION):
            raise SystemExit("refused: an addition records its package, module, declared version, date and "
                             "justification, and nothing else")
        assert_count_only(item)
        name = canonicalize_name(str(item["package"]))
        if not name or not MODULE.fullmatch(str(item["module"])) or not str(item["justification"]).strip():
            raise SystemExit("refused: an addition needs a package name, the module it repairs, a date and a "
                             "justification")
        problem = date_refusal(item["date"])
        if problem:
            raise SystemExit(f"refused: an addition needs a date that is a real calendar date and has begun; {problem}")
        declared = pins.get(name)
        if declared is None:
            raise SystemExit(f"refused: {safe_name(name)} is not declared in the benchmark's file; adding it "
                             "is not a repair at a declared version and needs both of us")
        try:
            same = Version(str(item["declared_version"])) == Version(declared)
        except InvalidVersion:
            same = False
        if not same:
            raise SystemExit(f"refused: {safe_name(name)} {safe_name(item['declared_version'])} is not the version "
                             "the benchmark's file declares")
        out.append({"package": name, "declared_version": declared, "date": item["date"], "module": item["module"],
                    "justification": item["justification"]})
    if len({a["package"] for a in out}) != len(out):
        raise SystemExit("refused: a package is added twice")
    return {**image, "additions": out}


def check_against_declared(image: dict, pins: dict[str, str]) -> None:
    """The versions come from the benchmark's own file and are never changed."""
    from packaging.utils import canonicalize_name
    from packaging.version import Version

    if image.get("mode") != "minimal":
        raise SystemExit("refused: this script builds only the minimal scoring image; another mode needs new code")
    for name, version in {"python": image["python"], **image["pins"]}.items():
        declared = pins.get(canonicalize_name(name))
        if declared is None or Version(declared) != Version(version):
            raise SystemExit(f"refused: {name} {version} is not the version the benchmark's file declares")


def image_spec_sha(image: dict) -> str:
    """The identity of what an environment revision is built from: the approved rule and the additions."""
    return digest({"rule": scoring_rule_sha(image),
                   "additions": sorted([a["package"], a["declared_version"]] for a in image.get("additions", []))})


def ndonnx_spec(image: dict) -> dict:
    """The environment in the shape of E's declarations, so that its key is made as E's keys are."""
    others = {**image["pins"], **{a["package"]: a["declared_version"] for a in image.get("additions", [])}}
    others.pop(image["library"])
    return {"python": image["python"], "library": image["library"], "version": image["pins"][image["library"]],
            "additional_dependencies": " ".join(f"{k}=={v}" for k, v in sorted(others.items())),
            "extra_dependencies": ""}


BASE_IMAGE_TOOLS = ("pip", "setuptools", "wheel")      # what the official Python image ships besides Python


def ndonnx_recipe(base_reference: str, image: dict, pins: dict[str, str]) -> tuple[str, str, str]:
    """(recipe, constraints, key). The recipe has the lines of E's production recipe (wheels resolved
    once, installed from them, `pip check`); E's own function accepts Python 3.7, 3.9 and 3.10 only, so
    the lines are written here. The constraints hold every declared pin, so that whatever pip installs
    as a dependency is installed at its declared version."""
    if not re.fullmatch(r"[^\s@]+@sha256:[0-9a-f]{64}", base_reference):
        raise SystemExit("refused: the base image must be named by its digest")
    spec = ndonnx_spec(image)
    key = digest(spec)
    packages = sorted([f"{spec['library']}=={spec['version']}", *spec["additional_dependencies"].split()])
    constraints = "".join(f"{name}=={version}\n" for name, version in sorted(pins.items()) if name != "python")
    lines = ["FROM --platform=linux/amd64 " + base_reference,
             "LABEL org.opencontainers.image.title=" + json.dumps("signal-or-filler"),
             "LABEL adaptcode.environment=" + json.dumps(key),
             "ENV PYTHONDONTWRITEBYTECODE=1 PIP_DISABLE_PIP_VERSION_CHECK=1 PIP_NO_CACHE_DIR=1 "
             "XDG_CACHE_HOME=/tmp/adaptcode-cache MPLBACKEND=Agg MPLCONFIGDIR=/tmp/matplotlib",
             "COPY constraints.txt /opt/adaptcode-constraints.txt"]
    # the base image's own tools at the versions that the benchmark's file declares, before anything is built: the
    # first environment revision of 29 November failed on the base image's setuptools (the dated amendment of 30 November)
    for tool in BASE_IMAGE_TOOLS:
        if tool in pins:
            lines.append("RUN " + json.dumps(["python", "-m", "pip", "install", "--no-cache-dir", "-c",
                                              "/opt/adaptcode-constraints.txt", f"{tool}=={pins[tool]}"]))
    lines.append("RUN " + json.dumps(["python", "-m", "pip", "wheel", "--no-cache-dir", "--prefer-binary",
                                      "--wheel-dir=/opt/adaptcode-wheels", "-c", "/opt/adaptcode-constraints.txt",
                                      *packages]))
    lines.append("RUN " + json.dumps(["python", "-m", "pip", "install", "--no-index",
                                      "--find-links=/opt/adaptcode-wheels", "--no-cache-dir", *packages]))
    lines.append("RUN " + json.dumps(["python", "-m", "pip", "check"]))
    return "\n".join(lines) + "\n", constraints, key


def installed_against_declared(installed: list[dict], image: dict, pins: dict[str, str]) -> dict:
    from packaging.utils import canonicalize_name
    from packaging.version import Version

    have = {canonicalize_name(p["name"]): p["version"] for p in installed}
    wanted = {**image["pins"], **{a["package"]: a["declared_version"] for a in image.get("additions", [])}}
    missing = sorted(n for n, v in wanted.items() if Version(have.get(canonicalize_name(n), "0")) != Version(v))
    differing = sorted(n for n, v in have.items() if n in pins and Version(pins[n]) != Version(v))
    return {"packages": len(have), "wanted_missing_or_wrong": missing, "differ_from_declared": differing,
            "without_a_declared_pin": sorted(safe_name(n) for n in have if n not in pins),
            "versions": {safe_name(n): safe_name(have.get(canonicalize_name(n), "absent")) for n in wanted}}


def installed_lock(installed: list[dict]) -> list[list[str]]:
    """The complete installed lock for the public record: every installed package with its version."""
    from packaging.utils import canonicalize_name
    return sorted([safe_name(canonicalize_name(p["name"])), safe_name(p["version"])] for p in installed)



def ndonnx_root(st: Store) -> Path:
    fetch = json.loads((st.out / "fetch.json").read_text())["ndonnxeval"]
    folder = st.sealed / "ndonnxeval" / "repository"
    tops = [p for p in folder.iterdir() if p.is_dir()] if folder.exists() else []
    if len(tops) != 1 or not tops[0].name.endswith(fetch["commit"]):
        raise SystemExit("the private folder does not hold the fetched commit")
    return tops[0]



def corpus_record(units: list[dict], summary: dict, receipt: dict, texts: list[str], image_id: str) -> dict:
    text = "".join(json.dumps(unit, sort_keys=True, ensure_ascii=False) + "\n" for unit in units)
    lengths = sorted(len(t) for t in texts)
    return {"image_id": image_id, "units": len(units), "corpus_sha256": sha_text(text),
            "corpus_characters": sum(len(u.get("d") or "") for u in units), "passages": len(texts),
            "passage_characters": {"median": lengths[len(lengths) // 2] if lengths else 0,
                                   "max": lengths[-1] if lengths else 0},
            "walk": {k: summary.get(k) for k in ("status", "stopped_by", "units", "dropped_no_text", "docs_cut",
                                                 "text_timeouts", "import_error_count", "python", "library_version",
                                                 "modules_not_walked", "modules_cut_by_depth")},
            "worker_sha256": receipt["worker_sha256"], "seconds": receipt["elapsed_seconds"]}

def closure(nodes: list, edges) -> dict:
    """Connected groups: each node's family is named after its smallest member."""
    parent = {node: node for node in nodes}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for a, b in edges:
        ra, rb = find(a), find(b)
        if ra != rb:
            low, high = sorted((ra, rb))
            parent[high] = low
    return {node: find(node) for node in nodes}


def similar_pairs(ids: list, texts: dict, threshold: float) -> list[tuple]:
    """Pairs whose similarity is at least the threshold: the measure of E's screen (Python's
    `SequenceMatcher` ratio with `autojunk=False`, on the text after E's own normalisation)."""
    from adaptcode.evaluation.gitchameleon import _neutral

    plain = {i: _neutral(texts[i]) for i in ids}
    out = []
    for n, a in enumerate(ids):
        matcher = SequenceMatcher(None, autojunk=False)
        matcher.set_seq2(plain[a])
        for b in ids[n + 1:]:
            matcher.set_seq1(plain[b])
            if matcher.real_quick_ratio() >= threshold and matcher.quick_ratio() >= threshold \
                    and SequenceMatcher(None, plain[a], plain[b], autojunk=False).ratio() >= threshold:
                out.append((a, b))
    return out


def shared_test_stats(groups) -> dict:
    """Refuse a possibly shared harness before using identical tests to link tasks."""
    sizes = [len(group) for group in groups if len(group) > 1]
    largest = max(sizes, default=0)
    if largest > IDENTICAL_TEST_GROUP_STOP:
        raise SystemExit(f"STOP for review: one test is shared by {largest} tasks. It may be a common harness "
                         "rather than a task-specific test; nothing is linked and evaluator and I decide")
    return {"groups_of_identical_tests": len(sizes), "largest_group": largest}


def identical_test_links(ids: list, tests: dict) -> tuple[list[tuple], dict]:
    """Two tasks are linked when their complete task-specific tests are byte-identical. A test that is
    missing or empty never links anything. One test shared by more than IDENTICAL_TEST_GROUP_STOP tasks
    stops the step for review: a stop-for-review heuristic, which does not show that tests shared by fewer
    tasks are task-specific."""
    groups: dict[str, list] = {}
    counts = {"present": 0, "missing": 0, "empty": 0}
    for i in ids:
        test = tests.get(i)
        if test is None:
            counts["missing"] += 1
        elif not str(test).strip():
            counts["empty"] += 1
        else:
            counts["present"] += 1
            groups.setdefault(sha_text(str(test)), []).append(i)
    stats = shared_test_stats(groups.values())
    pairs = [(group[0], other) for group in groups.values() for other in group[1:]]
    return pairs, {**counts, **stats}


def require_test_inputs(source: str, tests) -> None:
    invalid = sum(not isinstance(test, str) or not test.strip() for test in tests)
    if invalid:
        raise SystemExit(f"refused: {source} has {invalid} missing, empty or non-text test inputs; review before linking")


def families_record(nodes: list, links: dict[str, list[tuple]], exposed: set, names=str) -> dict:
    """Families are the connected groups of the links of every rule. A family that holds an exposed
    task leaves whole."""
    order = {node: index for index, node in enumerate(nodes)}
    family = closure(nodes, [tuple(sorted(pair, key=order.get)) for pairs in links.values() for pair in pairs])
    members: dict = {}
    for node in nodes:
        members.setdefault(family[node], []).append(node)
    removed = {root for root, group in members.items() if exposed & set(group)}
    kept = {root: group for root, group in members.items() if root not in removed}
    return {"tasks_examined": len(nodes), "exposed_tasks": len(exposed),
            "links": {rule: len(set(pairs)) for rule, pairs in sorted(links.items())},
            "families_removed": [{"tasks": [names(n) for n in members[root]],
                                  "exposed": [names(n) for n in members[root] if n in exposed]}
                                 for root in sorted(removed, key=order.get)],
            "tasks_removed_with_an_exposed_family": sum(len(set(members[r]) - exposed) for r in removed),
            "candidates": sum(len(g) for g in kept.values()), "families": len(kept),
            "family_sizes": {str(size): n for size, n in sorted(Counter(len(g) for g in kept.values()).items())},
            "family_of": {names(n): names(root) for root, group in kept.items() for n in group}}


PRIVATE_FAMILY_KEYS = ("family_of", "families_removed", "candidates_removed_beyond_the_twins")


def split_families(record: dict) -> tuple[dict, dict]:
    """The public part of a source's families is counts only; the ids (which task is in which family, which
    families left) go to the private folder, with their checksum in the public record."""
    public = {k: v for k, v in record.items() if k not in PRIVATE_FAMILY_KEYS}
    public["families_removed"] = len(record["families_removed"])
    if "candidates_removed_beyond_the_twins" in record:
        public["candidates_removed_beyond_the_twins"] = len(record["candidates_removed_beyond_the_twins"])
    return public, {k: record[k] for k in PRIVATE_FAMILY_KEYS if k in record}


def family_ids(st: Store) -> dict:
    """The private ids of the families, after checking them against the committed public record."""
    public = json.loads((st.out / "families.json").read_text())
    path = st.work / "families" / "family_ids.json"
    if not path.exists() or file_sha(path) != public["family_ids_sha256"]:
        raise SystemExit("the private family ids differ from the checksum in families.json")
    return json.loads(path.read_text())


def review_pairs(pairs: list, known: set, convert=str) -> list[tuple]:
    out = []
    for a, b in pairs:
        a, b = convert(a), convert(b)
        if a not in known or b not in known:
            raise SystemExit("refused: the semantic review names a task that is not among the tasks examined")
        out.append((a, b))
    return out


def ndonnx_rows(fmap: dict, root: Path) -> list[dict]:
    """The NdonnxEval rows as the field map describes them. How many there are comes from the data and is
    reported; it is never asserted."""
    nd = fmap["ndonnxeval"]
    path = root / nd["data_file"]
    if file_sha(path) != nd["data_file_sha256"]:
        raise SystemExit("the NdonnxEval data file differs from the one the field map names")
    rows = rows_of(path.read_text(encoding="utf-8"), nd["format"])
    ids = [str(r[nd["id_field"]]) for r in rows]
    if len(set(ids)) != len(ids):
        raise SystemExit("the NdonnxEval data file repeats an id")
    return rows


def ndonnx_test_file_hashes(st: Store, nd: dict) -> dict[str, str]:
    """Read the private fetch manifest only when the field map selects file-backed tests."""
    if "file_template" not in nd["test"]:
        return {}
    path = st.sealed / "ndonnxeval" / NDONNX_FILE_MANIFEST
    if not path.is_file():
        raise SystemExit("refused: the private NdonnxEval file manifest is missing")
    manifest = json.loads(path.read_text(encoding="utf-8"))
    fetch = json.loads((st.out / "fetch.json").read_text(encoding="utf-8"))
    if digest(manifest) != fetch["ndonnxeval"]["tree_sha256"]:
        raise SystemExit("refused: the private NdonnxEval file manifest differs from the fetch record")
    return dict(manifest)


def ndonnx_test_text(row: dict, nd: dict, root: Path, file_hashes: dict[str, str] | None = None) -> str | None:
    """Read an embedded test or verify the exact fetched bytes of a separate test file."""
    test = nd["test"]
    if test.get("field"):
        value = row.get(test["field"])
        if value is not None and not isinstance(value, str):
            raise SystemExit("refused: an NdonnxEval test field is not text")
        return value
    relative = Path(test["file_template"].format(id=row[nd["id_field"]]))
    root = root.resolve()
    path = root / relative
    if relative.is_absolute() or ".." in relative.parts or path.resolve() != path:
        raise SystemExit("refused: an NdonnxEval test must name a regular path inside the fetched repository")
    expected = (file_hashes or {}).get(relative.as_posix())
    if expected is None or not path.is_file():
        raise SystemExit("refused: an NdonnxEval test file was not pinned at fetch or is missing")
    raw = path.read_bytes()
    if sha_bytes(raw) != expected:
        raise SystemExit("refused: an NdonnxEval test file differs from the bytes pinned at fetch")
    return raw.decode("utf-8")


def ndonnx_families(rows: list[dict], nd: dict, tests: dict, review: dict) -> tuple[dict, list[str]]:
    """NdonnxEval: similar visible prompts, byte-identical complete tests, or related in meaning by
    evaluator's review. The tasks his review names as described are the exposed ones, so a family that
    holds one leaves whole."""
    ids = [str(r[nd["id_field"]]) for r in rows]
    described = set(map(str, review["described_task_ids"]))
    if not described <= set(ids):
        raise SystemExit("refused: the semantic review names a described task that is not in the data file")
    prompts = {str(r[nd["id_field"]]): "\n".join(str(r.get(f) or "") for f in nd["visible_prompt_fields"]) for r in rows}
    test_links, test_counts = identical_test_links(ids, tests) if IDENTICAL_TESTS_LINK else ([], {})
    links = {"similar_prompt": similar_pairs(ids, prompts, FAMILY_THRESHOLD), "identical_test": test_links,
             "related_in_meaning": review_pairs(review.get("related_pairs", []), set(ids))}
    record = families_record(ids, links, described, names=safe_name)
    record["tests"] = test_counts
    sealed_texts = (list(prompts.values()) + [t for t in tests.values() if isinstance(t, str)]
                    + [str(r.get(nd["reference_field"]) or "") for r in rows])
    return record, sealed_texts



CALIBRATION_WORKER = r'''
import faulthandler, hashlib, json, os, re, subprocess, sys, tempfile
import xml.etree.ElementTree as ET
CONTRACT = "fresh-tasks-calibration-worker-v4"
request = json.loads(sys.stdin.buffer.read(4 * 1024 * 1024 + 1).decode())
seconds = int(request["seconds"])
# the hard timer inside the container: a hang in compiled code that no Python timer reaches still ends
faulthandler.dump_traceback_later(seconds + 5, exit=True)
work = request.get("workdir") or "/tmp/adaptcode-calibration"
os.makedirs(work, exist_ok=True)
os.chdir(work)
identity = hashlib.sha256()
for name in sorted(request["files"]):
    if not re.fullmatch(r"[A-Za-z0-9_]+\.py", name):
        raise ValueError("invalid file name")
    with open(name, "w", encoding="utf-8", newline="") as output:
        output.write(request["files"][name])
    identity.update(name.encode() + b"\0" + request["files"][name].encode() + b"\0")
if request["target"] not in request["files"]:
    raise ValueError("the target is not one of the files")
command = {"pytest": [sys.executable, "-m", "pytest", "--disable-warnings", "-q", "-p", "no:cacheprovider",
                      "-o", "junit_family=xunit1", "--rootdir=" + work, request["target"]],
           "python": [sys.executable, request["target"]]}[request["kind"]]
environment = dict(os.environ, PYTEST_DISABLE_PLUGIN_AUTOLOAD="1", PYTHONDONTWRITEBYTECODE="1", PYTHONPATH=work)
result = {"contract": CONTRACT, "files_sha256": identity.hexdigest(), "kind": request["kind"]}

def task_test_passed(report, target, test_lines):
    root = ET.parse(report).getroot()
    suites = list(root) if root.tag == "testsuites" else [root]
    if not suites or any(s.tag != "testsuite" or not s.get("tests", "").isdigit() for s in suites):
        raise ValueError("invalid pytest report")
    start, end = test_lines
    passed = False
    for suite in suites:
        cases = suite.findall("testcase")
        # Check emptiness, not equality: pytest can count both a call and a teardown skip in one record.
        if bool(int(suite.attrib["tests"])) != bool(cases):
            raise ValueError("inconsistent pytest testcase count")
        for case in cases:
            if any(case.find(tag) is not None for tag in ("error", "failure", "skipped")):
                continue
            source = os.path.realpath(case.attrib["file"])
            line = int(case.attrib["line"])  # pytest xunit1 locations are zero-based
            if source == target and start <= line < end:
                passed = True
    return passed

with tempfile.TemporaryDirectory() as reports, tempfile.TemporaryFile() as captured:
    report = os.path.join(reports, "pytest.xml")
    if request["kind"] == "pytest":
        command.append("--junitxml=" + report)
    try:
        done = subprocess.run(command, stdout=captured, stderr=subprocess.STDOUT, env=environment, timeout=seconds)
        result.update(exit_code=done.returncode, timed_out=False)
    except subprocess.TimeoutExpired:
        result.update(exit_code=None, timed_out=True)
    if request["kind"] == "pytest" and not result["timed_out"]:
        try:
            result["test_passed"] = task_test_passed(report, os.path.realpath(request["target"]), request["test_lines"])
        except (OSError, ET.ParseError, KeyError, ValueError):
            # No valid verdict. Keep the failure distinct from a readable report with no passing task test.
            result["test_passed"] = None
    captured.seek(0)
    result["output_tail"] = captured.read().decode("utf-8", "replace")[-3000:]
faulthandler.cancel_dump_traceback_later()
print(json.dumps(result, sort_keys=True))
'''
WORKER_CONTRACT = "fresh-tasks-calibration-worker-v4"
MISSING_MODULE = re.compile(r"(?:ModuleNotFoundError|ImportError): No module named '([A-Za-z0-9_.]{1,80})'")


def files_identity(files: dict[str, str]) -> str:
    total = hashlib.sha256()
    for name in sorted(files):
        total.update(name.encode() + b"\0" + files[name].encode() + b"\0")
    return total.hexdigest()


def missing_modules(output_tail: str) -> list[str]:
    """Top-level names of modules that a run could not import. A module name is an identity, not text."""
    names = {m.split(".")[0] for m in MISSING_MODULE.findall(output_tail or "")}
    return sorted(n for n in names if MODULE.fullmatch(n))


def read_worker_result(rc: int, out: bytes, files: dict[str, str], elapsed: float, seconds: int) -> dict:
    """One run's outcome from the worker's single line: pass, fail, timeout or infrastructure. The
    output tail is kept for the private receipt; `missing_modules` is what a public record may count."""
    record = None
    try:
        record = json.loads(out.decode("utf-8", "replace").strip().split("\n")[-1]) if out.strip() else None
    except ValueError:
        record = None
    valid = (rc == 0 and isinstance(record, dict) and record.get("contract") == WORKER_CONTRACT
             and record.get("kind") in ("pytest", "python")
             and record.get("files_sha256") == files_identity(files))
    if not valid:
        outcome = "timeout" if elapsed >= seconds else "infrastructure"      # the hard timer ended the run
        return {"outcome": outcome, "exit_code": None, "elapsed_seconds": round(elapsed, 1), "missing_modules": [],
                "output_tail": ""}
    if record["timed_out"]:
        outcome = "timeout"
    elif record["kind"] == "pytest" and type(record.get("test_passed")) is not bool:
        outcome = "infrastructure"
    else:
        passed = record["exit_code"] == 0 and (record["kind"] != "pytest" or record["test_passed"])
        outcome = "pass" if passed else "fail"
    tail = str(record.get("output_tail") or "")
    return {"outcome": outcome, "exit_code": record["exit_code"], "elapsed_seconds": round(elapsed, 1),
            "missing_modules": missing_modules(tail) if outcome == "fail" else [], "output_tail": tail}


def container_run(image: str, files: dict[str, str], kind: str, target: str, test_lines: tuple[int, int],
                  *, outer_seconds: int = OUTER_SECONDS) -> dict:
    """One reference against its tests in a fresh container, with E's isolation arguments unchanged
    (no network, read-only root, 1 CPU, 2 GiB, unprivileged user). The run gets at most `outer_seconds`
    and the hard timer inside it ten seconds less: E's 250 and 240 by default, less when a deadline leaves
    less (the NdonnxEval smoke test)."""
    from adaptcode.evaluation.runner import _bounded_process, docker_arguments, remove_container

    seconds = outer_seconds - (OUTER_SECONDS - TASK_SECONDS)
    if seconds < 1:
        raise ValueError("a run needs at least one second inside the container")
    payload = json.dumps({"files": files, "kind": kind, "target": target, "seconds": seconds,
                          "test_lines": test_lines}).encode()
    name = "adaptcode-fresh-calibration-" + uuid.uuid4().hex
    started = time.monotonic()
    blank = {"exit_code": None, "missing_modules": [], "output_tail": ""}
    try:
        rc, out, _err = _bounded_process(docker_arguments(image, name, CALIBRATION_WORKER), payload, outer_seconds,
                                         32768)
        result = read_worker_result(rc, out, files, time.monotonic() - started, seconds)
    except subprocess.TimeoutExpired:
        result = {"outcome": "timeout", "elapsed_seconds": round(time.monotonic() - started, 1), **blank}
    except Exception:                                                          # transport or output cap
        result = {"outcome": "infrastructure", "elapsed_seconds": round(time.monotonic() - started, 1), **blank}
    finally:
        if not remove_container(name):
            result = {"outcome": "infrastructure", "elapsed_seconds": round(time.monotonic() - started, 1), **blank}
    return result


def ndonnx_assembly_plan(nd: dict, task_id: str) -> tuple[dict[str, list[dict]], str]:
    """Validate the assembly both at field-map review and for each concrete task."""
    assembly = nd.get("assembly")
    if not isinstance(assembly, dict) or not isinstance(assembly.get("files"), list) or not assembly["files"] \
            or not isinstance(assembly.get("run"), dict):
        raise SystemExit("refused: the field map must say how a reference and its test are put together and run")
    run = assembly["run"]
    if run.get("kind") != "pytest":
        raise SystemExit("refused: NdonnxEval calibration requires a pytest target containing the task test")

    def filename(template) -> str:
        if not isinstance(template, str) or not re.fullmatch(r"(?:[A-Za-z0-9_]|\{id\})+\.py", template):
            raise SystemExit("refused: the field map names an invalid assembly filename")
        name = template.replace("{id}", re.sub(r"\W", "_", task_id, flags=re.ASCII))
        if not re.fullmatch(r"[A-Za-z0-9_]+\.py", name):
            raise SystemExit("refused: the field map generates an invalid assembly filename")
        return name

    target = filename(run.get("target"))
    planned = {}
    for item in assembly["files"]:
        if not isinstance(item, dict) or not isinstance(item.get("parts"), list) or not item["parts"]:
            raise SystemExit("refused: the field map must name the parts of each assembly file")
        name = filename(item.get("name"))
        if name in planned:
            raise SystemExit("refused: the field map generates duplicate assembly filenames")
        for part in item["parts"]:
            if not isinstance(part, dict) or not (
                (set(part) == {"field"} and isinstance(part["field"], str) and bool(part["field"]))
                or (set(part) == {"literal"} and isinstance(part["literal"], str))
                or (set(part) == {"test"} and part["test"] is True)
                or (set(part) == {"test", "wrapped_in"} and part["test"] is True
                    and isinstance(part["wrapped_in"], str) and re.fullmatch(WRAPPER_NAME, part["wrapped_in"]))
            ):
                raise SystemExit("refused: the field map's assembly has a part this script does not know")
        planned[name] = item["parts"]
    if not any(part.get("test") is True for part in planned.get(target, ())):
        raise SystemExit("refused: the pytest target must contain the declared task test")
    if sum(part.get("test") is True for parts in planned.values() for part in parts) != 1:
        raise SystemExit("refused: the assembly must insert the declared task test exactly once")
    if not any(part.get("field") == nd["reference_field"] for parts in planned.values() for part in parts):
        raise SystemExit("refused: the assembly must contain the declared reference field")
    return planned, target


WRAPPER_NAME = r"test_[A-Za-z0-9_]{1,40}"
WRAPPER_PREAMBLE = '    __name__ = "__main__"\n'


def compiles(text: str) -> bool:
    """Whether a text compiles as a module, which is stricter than `ast.parse` (a top-level `return`, or a star import
    inside a function, parses and does not compile)."""
    try:
        compile(text, "<task test>", "exec", dont_inherit=True)
    except (SyntaxError, ValueError):
        return False
    return True


def top_level_bindings(text: str) -> list[str]:
    """The names that a script binds at its top level (imports, assignments, definitions, loop, `with` and `except`
    targets), but annotated ones, which a `global` statement cannot name, and `__name__`."""
    table = symtable.symtable(text, "<task test>", "exec")
    return sorted(symbol.get_name() for symbol in table.get_symbols()
                  if (symbol.is_assigned() or symbol.is_imported()) and not symbol.is_annotated()
                  and symbol.get_name() != "__name__")


def string_rows(text: str) -> set[int]:
    """The rows (counted from 1) that begin inside a string that began on an earlier row: their text is the string's
    own, and indenting them would change it."""
    rows: set[int] = set()
    try:
        for token in tokenize.generate_tokens(io.StringIO(LINE_BREAK.sub("\n", text)).readline):
            if token.type == tokenize.STRING and token.end[0] > token.start[0]:
                rows.update(range(token.start[0] + 1, token.end[0] + 1))
    except (tokenize.TokenError, SyntaxError):
        return set()
    return rows


LINE_BREAK = re.compile(r"\r\n|\r|\n")


def inserted_test(part: dict, test_text: str) -> str:
    """The text that the assembly inserts for the task test: the test itself, or, for a part with `wrapped_in`, the
    test wrapped in one pytest function of that name (the dated amendment of 29 November). NdonnxEval's tests are
    scripts that the benchmark's own runner runs as a whole. Wrapped, the function first declares global every name
    that the script binds at its top level, so that the script binds them where it would as a script (the reference
    then sees a module that only the test imports, and a helper's `global` holds); it sets a local `__name__` of
    "__main__", so that checks under `if __name__ == "__main__"` run; and each line of the script is indented once,
    but the lines of a string over several lines, which keep their text. The function is one pytest case, and its
    lines are the inserted test's. A script that does not compile as one, or that does not compile wrapped (a star or
    future import), is inserted as it is: its run then fails, or holds no case inside the inserted test, as it would
    hold no pytest case of its own."""
    if "wrapped_in" not in part or not compiles(test_text):
        return test_text
    pieces = re.split(r"(\r\n|\r|\n)", test_text)
    lines, breaks = pieces[0::2], pieces[1::2] + [""]
    inside = string_rows(test_text)
    body = "".join((("    " + line) if line.strip() and row not in inside else line) + brk
                   for row, (line, brk) in enumerate(zip(lines, breaks), start=1))
    names = top_level_bindings(test_text)
    wrapped = (f"def {part['wrapped_in']}():\n" + (f"    global {', '.join(names)}\n" if names else "")
               + WRAPPER_PREAMBLE + body)
    return wrapped if compiles(wrapped) else test_text


def source_line_breaks(text: str) -> int:
    return len(re.findall(r"\r\n|[\r\n]", text))


def source_line_count(text: str) -> int:
    return source_line_breaks(text) + bool(text and not text.endswith(("\n", "\r")))


def assemble(row: dict, nd: dict, test_text: str) -> tuple[dict[str, str], str, str, tuple[int, int]]:
    """Assemble exact bytes and identify the half-open, zero-based range of the inserted test."""
    planned, target = ndonnx_assembly_plan(nd, str(row[nd["id_field"]]))
    reference = row.get(nd["reference_field"])
    if not isinstance(reference, str) or not reference.strip():
        raise SystemExit("refused: the declared NdonnxEval reference is missing, empty or non-text")
    require_test_inputs("NdonnxEval", (test_text,))
    files = {}
    test_index = next(i for i, part in enumerate(planned[target]) if part.get("test") is True)
    inserted = inserted_test(planned[target][test_index], test_text)
    for name, parts in planned.items():
        contents = []
        for part in parts:
            if "field" in part:
                contents.append(str(row[part["field"]]))
            elif "literal" in part:
                contents.append(part["literal"])
            else:
                contents.append(inserted)
        if name == target:
            prefix, suffix = "".join(contents[:test_index]), "".join(contents[test_index + 1:])
            if ((prefix and not prefix.endswith(("\n", "\r")))
                    or (suffix and not (inserted.endswith(("\n", "\r")) or suffix.startswith(("\n", "\r"))))
                    or (prefix.endswith("\r") and inserted.startswith("\n"))):
                raise SystemExit("refused: the task test must occupy whole lines in its pytest target")
            start = source_line_breaks(prefix)
            test_lines = (start, start + source_line_count(inserted))
        files[name] = "".join(contents)
    return files, "pytest", target, test_lines



def classify(outcomes: list[str]) -> str:
    """Eligible only when the reference passes both times. A timeout in either run is a timeout."""
    if len(outcomes) < RUNS or "infrastructure" in outcomes:
        return "infrastructure_failure"
    if "timeout" in outcomes:
        return "timeout"
    if all(o == "pass" for o in outcomes):
        return "eligible"
    return "fails" if all(o == "fail" for o in outcomes) else "runs_disagree"


def scoring_configuration(source: str) -> dict:
    """What a calibration verdict depends on besides the image and the inputs: the limits, the container
    command, and the worker or scorer code."""
    from adaptcode.evaluation.runner import docker_arguments

    base = {"source": source, "task_seconds": TASK_SECONDS, "outer_seconds": OUTER_SECONDS, "runs": RUNS,
            "attempts_per_run": ATTEMPTS, "command": docker_arguments("<image>", "<name>", "<worker>")}
    if source == "ndonnxeval":
        return {**base, "worker_contract": WORKER_CONTRACT, "worker_sha256": sha_text(CALIBRATION_WORKER)}
    directory = paths.ROOT / "adaptcode" / "evaluation"
    return {**base, "scorer": {name: file_sha(directory / name) for name in ("scoring.py", "score_worker.py", "runner.py")}}


def receipt_identity(task: dict, common: dict) -> dict:
    """The identity a calibration receipt is made under: the task, its image and layer list, the
    checksum of its inputs as assembled, the field map and the scoring configuration."""
    return {"task_id": str(task["task_id"]), "image_id": str(task.get("image_id") or ""),
            "layer_list_sha256": str(task.get("layer_list_sha256") or ""),
            "inputs_sha256": str(task.get("inputs_sha256") or ""),
            "field_map_sha256": str(common.get("field_map_sha256") or ""),
            "scoring_configuration_sha256": str(common.get("scoring_configuration_sha256") or "")}


def receipt_path(receipts: Path, task_id) -> Path:
    """Named by a checksum of the task id, so that two ids whose sanitised names coincide never share a
    receipt; the receipt also records its task id and identity, and reuse is decided by the identity."""
    return receipts / (sha_text(json.dumps(str(task_id)))[:32] + ".json")


def calibrate_tasks(tasks: list[dict], run_once, receipts: Path, names=str, common: dict | None = None) -> tuple[dict, dict]:
    """Each task's reference against its own tests, RUNS times in fresh containers. A run that ends in an
    infrastructure failure is tried again, at most ATTEMPTS times.

    A stored receipt is reused only when its recorded identity equals the current one (image, layer list,
    assembled inputs, field map, scoring configuration, task). Any other receipt is set aside as stale,
    kept under a new name, never read again, and the task is run again from the beginning. `tasks` rows:
    {"task_id", "usable", "no_test", "image_id", "layer_list_sha256", "inputs_sha256"}; `run_once(task)`
    gives {"outcome", ...}. The receipts are private: they may hold the tail of a test's output."""
    common = common or {}
    by_task, exit_codes, missing = {}, Counter(), Counter()
    reused = stale = 0
    for task in tasks:
        identity = receipt_identity(task, common)
        path = receipt_path(receipts, task["task_id"])
        receipt = None
        if path.exists():
            old = json.loads(path.read_text())
            if old.get("identity") == identity and old.get("identity_sha256") == digest(identity):
                receipt, reused = old, reused + 1
            else:
                number = 1
                while path.with_name(f"{path.stem}.stale-{number}.json").exists():
                    number += 1
                path.rename(path.with_name(f"{path.stem}.stale-{number}.json"))
                stale += 1
        if receipt is None:
            if task.get("no_test") or not task.get("usable", True):
                kind, runs = ("no_test" if task.get("no_test") else "environment_not_usable"), []
            else:
                runs = []
                for _ in range(RUNS):
                    attempts = []
                    while len(attempts) < ATTEMPTS and (not attempts or attempts[-1]["outcome"] == "infrastructure"):
                        attempts.append(run_once(task))
                    runs.append({"outcome": attempts[-1]["outcome"], "attempts": attempts})
                    if attempts[-1]["outcome"] == "infrastructure":
                        break
                kind = classify([r["outcome"] for r in runs])
            receipt = {"task_id": task["task_id"], "identity": identity, "identity_sha256": digest(identity),
                       "class": kind, "runs": runs}
            write_private(path, receipt)
        by_task[task["task_id"]] = receipt
        finals = [r["attempts"][-1] for r in receipt["runs"]]
        exit_codes.update(str(a.get("exit_code")) for a in finals)
        missing.update({m for a in finals for m in a.get("missing_modules", []) if MODULE.fullmatch(m)})
    classes = Counter(r["class"] for r in by_task.values())
    public = {"tasks": len(tasks), "runs_per_task": RUNS, "attempts_per_run_at_most": ATTEMPTS,
              "classes": {name: classes.get(name, 0) for name in CLASSES},
              "eligible": [names(t) for t, r in by_task.items() if r["class"] == "eligible"],
              "exit_codes_of_final_runs": dict(sorted(exit_codes.items())),
              "retried_runs": sum(len(run["attempts"]) > 1 for r in by_task.values() for run in r["runs"]),
              "missing_modules": dict(sorted(missing.items())),
              "receipts_sha256": digest({str(t): digest(r) for t, r in by_task.items()}),
              "receipt_identity": {"field_map_sha256": str(common.get("field_map_sha256") or ""),
                                   "scoring_configuration_sha256": str(common.get("scoring_configuration_sha256") or ""),
                                   "image_ids": sorted({str(t.get("image_id") or "") for t in tasks} - {""}),
                                   "layer_lists": sorted({str(t.get("layer_list_sha256") or "") for t in tasks} - {""}),
                                   "receipts_reused": reused, "stale_receipts_set_aside": stale,
                                   "rule": "a receipt is reused only when its recorded identity equals the current one"}}
    return public, by_task
