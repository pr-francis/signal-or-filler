"""Task D, runs inside the sandbox image (pinned library versions, no network): does each page in
CodeRAG-Bench's DS-1000 docs lists name something that exists under that path in our versions?

A title like `sklearn.modules.generated...#sklearn.linear_model.ElasticNet` carries the exact path after
the `#`; one like `pandas.reference.api.pandas.dataframe.where` is lower-cased, so the path starts at the
last segment naming a top-level module and each part is matched without regard to case.

    docker run --rm --network none -v "$PWD/artifacts/full/analysis:/w:ro" -v "$PWD/analysis:/a:ro" \
        -e HOME=/tmp --entrypoint python adaptcode/ds1000-env:v2 /a/crb_check.py /w/crb_docs.json \
        > artifacts/full/analysis/crb_check.json
"""
import importlib
import json
import sys
import warnings

TOP = ("numpy", "pandas", "matplotlib", "mpl_toolkits", "sklearn", "tensorflow", "torch", "scipy")


def path_of(title):
    if "#" in title:
        return title.split("#", 1)[1].split(".")
    parts = title.split(".")
    starts = [i for i, p in enumerate(parts) if p in TOP]
    return parts[starts[-1]:] if starts else None


def resolve(parts):
    try:
        obj = importlib.import_module(parts[0])
    except Exception:
        return None
    name = parts[0]
    for p in parts[1:]:
        nxt = getattr(obj, p, None)
        if nxt is None:
            match = [a for a in dir(obj) if a.lower() == p.lower()]
            nxt = getattr(obj, match[0], None) if len(match) == 1 else None
            p = match[0] if len(match) == 1 else p
        if nxt is None:
            try:
                nxt = importlib.import_module(f"{name}.{p}")
            except Exception:
                return None
        obj, name = nxt, f"{name}.{p}"
    return name


def check(rows):
    out = {}
    for t in sorted({d["title"] for r in rows for d in r["docs"]}):
        parts = path_of(t)
        out[t] = resolve(parts) if parts else None
    return out


if __name__ == "__main__":
    warnings.filterwarnings("ignore")
    with open(sys.argv[1], encoding="utf-8") as stream:
        json.dump(check(json.load(stream)), sys.stdout, indent=0)
