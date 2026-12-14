"""Resolve library-qualified names inside the pinned sandbox image.

Runs inside adaptcode/ds1000-env:v2 with no network. Input: a JSON object {"names": [...],
"calls": {name: [keyword, ...]}}. Output (stdout): {"versions": {...}, "names": {name: state},
"calls": {name: state}}. A name is "present" when every attribute resolves (importing submodules
on a miss), "absent_*" when the root imports but an attribute does not
exist, "unknown" when the root cannot be imported or the lookup raises. An attribute missing from a class
is "absent_class" (it may be an instance attribute set at run time, such as scikit-learn's fitted
`coef_`); missing from a module it is "absent_module". A call's keywords are
"accepted" when every keyword is a parameter of inspect.signature (or the signature takes
**kwargs: "unknown"), "rejected" when some are not, "unknown" when no signature is available.

The passage comparison instead submits a list of [name, keywords] pairs. In that case the key
is name|kw1,kw2 so calls of one function can have different states.

    docker run --rm --network none -v <dir>:/w:ro -v <this dir>:/a:ro -e HOME=/tmp \
        --entrypoint python adaptcode/ds1000-env:v2 /a/compat_probe.py /w/names.json
"""
import importlib
import inspect
import json
import sys
import warnings

ROOTS = {"np": "numpy", "numpy": "numpy", "pd": "pandas", "pandas": "pandas", "plt": "matplotlib.pyplot",
         "matplotlib": "matplotlib", "scipy": "scipy", "sklearn": "sklearn", "torch": "torch",
         "tf": "tensorflow", "tensorflow": "tensorflow", "keras": "keras"}
_mods = {}


def root_module(alias):
    if alias not in _mods:
        try:
            _mods[alias] = importlib.import_module(ROOTS[alias])
        except Exception:
            _mods[alias] = None
    return _mods[alias]


def resolve(name):
    parts = name.split(".")
    obj = root_module(parts[0])
    if obj is None:
        return "unknown", None
    try:
        for part in parts[1:]:
            if hasattr(obj, part):
                obj = getattr(obj, part)
                continue
            base = getattr(obj, "__name__", None)
            if inspect.ismodule(obj) and base:
                try:
                    obj = importlib.import_module(f"{base}.{part}")
                    continue
                except Exception:
                    pass
            return ("absent_module" if inspect.ismodule(obj) else "absent_class"), None
        return "present", obj
    except Exception:
        return "unknown", None


def check_call(obj, keywords):
    try:
        sig = inspect.signature(obj)
    except Exception:
        return "unknown"
    params = sig.parameters
    if any(p.kind == p.VAR_KEYWORD for p in params.values()):
        return "unknown"
    return "accepted" if all(k in params for k in keywords) else "rejected"


def call_key(name, keywords):
    return name + "|" + ",".join(sorted(keywords))


def main():
    warnings.filterwarnings("ignore")
    req = json.load(open(sys.argv[1]))
    names, calls = {}, {}
    for n in req["names"]:
        names[n] = resolve(n)[0]
    requests = req.get("calls", {})
    per_call = isinstance(requests, list)
    for n, kws in requests if per_call else requests.items():
        state, obj = resolve(n)
        calls[call_key(n, kws) if per_call else n] = check_call(obj, kws) if state == "present" and callable(obj) else "unknown"
    versions = {}
    for alias in ("numpy", "pandas", "scipy", "sklearn", "matplotlib", "torch", "tensorflow", "keras"):
        m = root_module(alias)
        versions[alias] = getattr(m, "__version__", None) if m is not None else None
    versions["python"] = sys.version.split()[0]
    json.dump({"versions": versions, "names": names, "calls": calls}, sys.stdout, sort_keys=True)


if __name__ == "__main__":
    main()
