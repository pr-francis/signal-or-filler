"""Runs INSIDE a task image (Python 3.7 to 3.10, no network): walks the installed library and prints
one JSON line per documented public object, then one summary line.

The controller sends this file's text with `python -c` and a JSON payload on standard input:

    {"module": "sklearn", "roots": ["sklearn"], "max_depth": 4, "max_units": 60000,
     "max_seconds": 240, "max_doc_chars": 20000, "import_seconds": 20}

Rules of the walk (all fixed here, none depends on a task):

- Modules: the library's import module, then breadth first every submodule that `pkgutil` lists or
  that a module exposes as an attribute, to `max_depth` levels below the top. A submodule whose
  last name part starts with an underscore, or is one of SKIPPED, is not imported.
- Names of a module: `__all__` when it exists, otherwise `dir()` names without a leading underscore.
- An object is kept only when it belongs to the library (its `__module__`, or its type's, starts
  with one of `roots`), and it is printed once, under its best public name: the shallowest one;
  among equally shallow names, the one in the module that defines the object; then alphabetical.
- Classes also give their public methods and properties, each as its own unit.
- A unit is the qualified name, the signature when `inspect` gives one, and the text of
  `pydoc.getdoc`, cut to `max_doc_chars`. A unit with neither a signature nor documentation is
  dropped and counted.
- Building one signature or one documentation text may take at most two seconds; after that the
  text is left empty and the event is counted.
- In a signature, a default value that is an array or another sized library object is shown by
  its type, for example `<numpy.ndarray>`, and is never printed. Plain values print as usual.

Whatever the library prints while it is imported is discarded: the real standard output is kept
aside for the JSON lines, and file descriptors 1 and 2 point to /dev/null during the walk.
"""
import collections
import faulthandler
import importlib
import inspect
import json
import os
import pkgutil
import pydoc
import signal
import sys
import time
import types
import warnings

SKIPPED = ("tests", "test", "conftest", "setup", "__main__")


class TypeNamed(object):
    """Stands in for a default value that is an array or another sized library object: a signature
    then shows `<numpy.ndarray>` and the value itself is never printed. Printing such a value can
    be slow, and in an image whose NumPy was built with a faulty compiler it never returns."""

    def __init__(self, value):
        kind = type(value)
        self.text = "<" + str(getattr(kind, "__module__", "")) + "." + str(getattr(kind, "__name__", "object")) + ">"

    def __repr__(self):
        return self.text


class WalkTimeout(BaseException):
    """Raised by the timer. Not an `Exception`, so a library's `except Exception` does not swallow it."""


def main():
    payload = json.loads(sys.stdin.read() or "{}")
    out = os.fdopen(os.dup(1), "w", encoding="utf-8")
    globals()["_OUT"] = out
    # last resort for a hang that no timer reaches: print where it is and stop the container
    faulthandler.dump_traceback_later(float(payload.get("max_seconds", 240)) + 45,
                                      file=os.fdopen(os.dup(out.fileno()), "w"), exit=True)
    null = os.open(os.devnull, os.O_WRONLY)
    os.dup2(null, 1)      # the streams keep their names, so a default such as `file=sys.stderr`
    os.dup2(null, 2)      # prints in a signature as it does in the library's own documentation
    warnings.simplefilter("ignore")

    roots = tuple(payload.get("roots") or [payload["module"]])
    max_depth = int(payload.get("max_depth", 4))
    max_units = int(payload.get("max_units", 60000))
    max_doc = int(payload.get("max_doc_chars", 20000))
    deadline = time.time() + float(payload.get("max_seconds", 240))
    import_seconds = int(payload.get("import_seconds", 20))
    counts = collections.Counter()
    import_errors = []
    stopped = [""]
    seen = set()

    def owned(obj):
        owner = getattr(obj, "__module__", None)
        if not isinstance(owner, str):
            owner = getattr(type(obj), "__module__", None)
        if not isinstance(owner, str):
            return ""
        top = owner.split(".", 1)[0]
        return owner if top in roots else ""

    def alarm(_signum, _frame):
        raise WalkTimeout("took too long")

    signal.signal(signal.SIGALRM, alarm)

    def bounded(function, obj, seconds=2.0):
        """One call under a short timer: a default value with a slow repr (a large array, for
        example) must not stall the walk. A timeout gives an empty text and is counted."""
        signal.setitimer(signal.ITIMER_REAL, seconds, seconds)     # repeats, in case a library swallows it
        try:
            return function(obj) or ""
        except WalkTimeout:
            counts["text_timeouts"] += 1
            return ""
        except Exception:
            return ""
        finally:
            signal.setitimer(signal.ITIMER_REAL, 0)

    def plain(value, depth=0):
        """True when printing a default value cannot be slow: builtin scalars, names, and small
        builtin containers of them. Arrays, frames and other sized library objects are not."""
        if value is None or isinstance(value, (bool, int, float, complex, str, bytes, type,
                                               types.FunctionType, types.BuiltinFunctionType)):
            return not isinstance(value, (str, bytes)) or len(value) <= 200
        if isinstance(value, (tuple, list, set, frozenset, dict)) and type(value).__module__ == "builtins":
            items = list(value.items()) if isinstance(value, dict) else list(value)
            flat = [x for item in items for x in (item if isinstance(value, dict) else (item,))]
            return depth < 2 and len(flat) <= 20 and all(plain(x, depth + 1) for x in flat)
        return not (hasattr(value, "__array__") or hasattr(value, "__array_interface__")
                    or hasattr(value, "__len__") or hasattr(value, "__iter__"))

    def signature_text(obj):
        found = inspect.signature(obj)
        parameters = []
        for parameter in found.parameters.values():
            default = parameter.default
            if default is not inspect.Parameter.empty and not plain(default):
                counts["defaults_named_by_type"] += 1
                parameter = parameter.replace(default=TypeNamed(default))
            parameters.append(parameter)
        return str(found.replace(parameters=parameters))

    def signature(obj):
        return bounded(signature_text, obj)

    def doc(obj):
        text = bounded(pydoc.getdoc, obj)
        if len(text) > max_doc:
            counts["docs_cut"] += 1
            text = text[:max_doc]
        return text

    def emit(kind, name, obj, owner, sig=None):
        if counts["units"] >= max_units:
            stopped[0] = stopped[0] or "max_units"
            return
        sig = signature(obj) if sig is None else sig
        text = doc(obj)
        if not sig and not text.strip():
            counts["dropped_no_text"] += 1
            return
        counts["units"] += 1
        counts["kind_" + kind] += 1
        out.write(json.dumps({"q": name, "k": kind, "s": sig, "d": text, "o": owner}) + "\n")

    def bounded_import(name):
        signal.alarm(import_seconds)
        try:
            return importlib.import_module(name)
        except BaseException as error:    # SystemExit and friends too: one bad module must not stop the walk
            if len(import_errors) < 200:
                import_errors.append([name, type(error).__name__])
            counts["import_errors"] += 1
            return None
        finally:
            signal.alarm(0)

    def public_names(module):
        names = getattr(module, "__all__", None)
        if isinstance(names, (list, tuple)) and all(isinstance(n, str) for n in names):
            return sorted(set(names)), True
        return sorted(n for n in dir(module) if not n.startswith("_")), False

    def class_members(cls, cls_name):
        try:
            names = sorted(n for n in dir(cls) if not n.startswith("_"))
        except Exception:
            return
        for name in names:
            if time.time() > deadline or stopped[0]:
                return
            try:
                static = inspect.getattr_static(cls, name)
                value = getattr(cls, name)
            except Exception:
                continue
            if id(static) in seen:
                continue
            if isinstance(static, property):
                target = static.fget or static
                if not owned(target):
                    continue
                seen.add(id(static))
                emit("property", cls_name + "." + name, static, owned(target), sig="")
                continue
            if inspect.isclass(value):
                continue
            if not callable(value):
                # a documented data descriptor, such as an array's `shape`
                holder = getattr(static, "__objclass__", None)
                if inspect.isdatadescriptor(static) and holder is not None and owned(holder):
                    seen.add(id(static))
                    emit("attribute", cls_name + "." + name, static, owned(holder), sig="")
                continue
            target = getattr(value, "__func__", value)
            owner = owned(target)
            if not owner or id(target) in seen:
                continue
            seen.add(id(static))
            seen.add(id(target))
            emit("method", cls_name + "." + name, value, owner)

    top = bounded_import(payload["module"])
    if top is None:
        out.write(json.dumps({"summary": {"status": "import_failed", "import_errors": import_errors}}) + "\n")
        out.flush()
        return
    # Pass 1: walk the modules breadth first and note, for every object, the best public name.
    # The best name is the shallowest one; among equally shallow ones, the one in the module that
    # defines the object; then alphabetical order. So `tornado.ioloop.IOLoop` wins over the same
    # class re-exported as `tornado.gen.IOLoop`.
    queue = collections.deque([(top, payload["module"], 0)])
    queued = {payload["module"]}
    modules_by_depth = collections.Counter()
    modules_cut_by_depth = 0
    walked = []            # (depth, module name, module, listed names, has __all__)
    best = {}              # id(object) -> (depth, not defined here, module name, name, kind, object, owner)
    while queue:
        if time.time() > deadline:
            stopped[0] = stopped[0] or "max_seconds"
            break
        module, mod_name, depth = queue.popleft()
        modules_by_depth[str(depth)] += 1
        names, has_all = public_names(module)
        children = set()
        if hasattr(module, "__path__"):
            try:
                children.update(info.name for info in pkgutil.iter_modules(module.__path__))
            except Exception:
                pass
        listed = []
        for name in names:
            try:
                value = getattr(module, name)
            except BaseException:
                continue
            if isinstance(value, types.ModuleType):
                if getattr(value, "__name__", "") == mod_name + "." + name:
                    children.add(name)
                continue
            listed.append(name)
            owner = owned(value)
            if not owner:
                continue
            if inspect.isclass(value):
                kind, key = "class", id(value)
            elif callable(value):
                kind, key = "function", id(getattr(value, "__func__", value))
            else:
                continue
            candidate = (depth, 0 if owner == mod_name else 1, mod_name, name, kind, value, owner)
            if key not in best or candidate[:4] < best[key][:4]:
                best[key] = candidate
        walked.append((depth, mod_name, module, listed, has_all))
        for child in sorted(children):
            full = mod_name + "." + child
            if child.startswith("_") or child in SKIPPED or full in queued:
                continue
            if depth + 1 > max_depth:
                modules_cut_by_depth += 1
                continue
            if time.time() > deadline:
                stopped[0] = stopped[0] or "max_seconds"
                break
            queued.add(full)
            loaded = bounded_import(full)
            if loaded is not None:
                queue.append((loaded, full, depth + 1))

    # Pass 2: print the units, module by module in walk order, each object under its best name.
    by_module = collections.defaultdict(list)
    for candidate in best.values():
        by_module[candidate[2]].append(candidate)
    for depth, mod_name, module, listed, has_all in walked:
        if time.time() > deadline:
            stopped[0] = stopped[0] or "max_seconds"
        if stopped[0]:
            break
        module_doc = doc(module)
        if counts["units"] < max_units and (module_doc.strip() or listed):
            counts["units"] += 1
            counts["kind_module"] += 1
            out.write(json.dumps({"q": mod_name, "k": "module", "s": "", "d": module_doc, "o": mod_name,
                                  "names": listed[:400], "all": has_all}) + "\n")
        for _depth, _other, _module, name, kind, value, owner in sorted(by_module[mod_name], key=lambda c: c[3]):
            if kind == "class":
                emit("class", mod_name + "." + name, value, owner)
                class_members(value, mod_name + "." + name)
            else:
                emit("function", mod_name + "." + name, value, owner)
    out.write(json.dumps({"summary": {
        "status": "ok", "stopped_by": stopped[0], "units": counts["units"],
        "kinds": {k[5:]: v for k, v in sorted(counts.items()) if k.startswith("kind_")},
        "dropped_no_text": counts["dropped_no_text"], "docs_cut": counts["docs_cut"],
        "text_timeouts": counts["text_timeouts"],
        "defaults_named_by_type": counts["defaults_named_by_type"],
        "modules_by_depth": dict(modules_by_depth), "modules_not_walked": len(queue),
        "modules_cut_by_depth": modules_cut_by_depth,
        "import_error_count": counts["import_errors"], "import_errors": import_errors,
        "python": sys.version.split()[0],
        "library_version": str(getattr(top, "__version__", "")),
    }}) + "\n")
    out.flush()


if __name__ == "__main__":
    try:
        main()
    except BaseException as error:  # Report a crash as a summary line; the controller treats it as a failure.
        stream = globals().get("_OUT")
        if stream is not None:
            stream.write("\n" + json.dumps({"summary": {"status": "worker_error",
                                                         "error": type(error).__name__ + ": " + str(error)[:300]}}) + "\n")
    finally:
        try:
            globals()["_OUT"].flush()
        except Exception:
            pass
        os._exit(0)  # A library's leftover threads or exit hooks must not keep the container alive.
