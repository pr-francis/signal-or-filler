"""Static API extraction and reference-passage selection for the fresh-task experiment.

The extractor parses source but never executes it.  Dependence summaries are deliberately
count-only; resolved API names and task identities stay in the evaluator-side return value.
"""
from __future__ import annotations

import ast
import builtins
from dataclasses import dataclass, field
import statistics

from analysis.ndonnxeval import fresh_feasibility
from analysis.gitchameleon import diagnostic_b, u_core

_TIERS = ("exact", "suffix", "shortened")
_TIER_RANK = {"exact": 0, "suffix": 1, "shortened": 2}
_FUNCTION_SCOPES = {"function", "lambda", "comprehension"}


def _import_binding(node: ast.Import | ast.ImportFrom, alias: ast.alias,
                    target_package: str) -> tuple[str, str | None] | None:
    """Return the local name and target-package prefix introduced by one import alias."""
    if isinstance(node, ast.Import):
        if alias.asname:
            local = alias.asname
            imported = alias.name
        else:
            local = alias.name.split(".", 1)[0]
            imported = local
    else:
        if alias.name == "*":
            return None
        local = alias.asname or alias.name
        module = node.module or ""
        imported = module + "." + alias.name if module else alias.name
        if getattr(node, "level", 0):
            # A relative name is not an unambiguous import of the installed
            # target package, but it still shadows the local binding.
            imported = ""
    if imported == target_package or imported.startswith(target_package + "."):
        return local, imported
    return local, None


def _target_names(target: ast.AST) -> set[str]:
    if isinstance(target, ast.Name):
        return {target.id}
    if isinstance(target, (ast.Tuple, ast.List)):
        return {name for item in target.elts for name in _target_names(item)}
    if isinstance(target, ast.Starred):
        return _target_names(target.value)
    return set()


class _BindingCollector(ast.NodeVisitor):
    """Collect bindings belonging to one function-like scope, not its nested scopes."""

    def __init__(self) -> None:
        self.names: set[str] = set()
        self.nonlocal_names: set[str] = set()

    def visit_Name(self, node: ast.Name) -> None:
        if isinstance(node.ctx, (ast.Store, ast.Del)):
            self.names.add(node.id)

    def visit_Import(self, node: ast.Import) -> None:
        for alias in node.names:
            self.names.add(alias.asname or alias.name.split(".", 1)[0])

    def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
        for alias in node.names:
            if alias.name != "*":
                self.names.add(alias.asname or alias.name)

    def visit_ExceptHandler(self, node: ast.ExceptHandler) -> None:
        if node.name:
            self.names.add(node.name)
        self.generic_visit(node)

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        self.names.add(node.name)

    visit_AsyncFunctionDef = visit_FunctionDef

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        self.names.add(node.name)

    def visit_Lambda(self, node: ast.Lambda) -> None:
        return

    def _visit_comprehension_bindings(self, node: ast.AST, values: tuple[ast.AST, ...]) -> None:
        # Iteration targets belong to the comprehension, but assignment
        # expressions bind in the containing function. Visit expressions only.
        for generator in node.generators:
            self.visit(generator.iter)
            for condition in generator.ifs:
                self.visit(condition)
        for value in values:
            self.visit(value)

    def visit_ListComp(self, node: ast.ListComp) -> None:
        self._visit_comprehension_bindings(node, (node.elt,))

    def visit_SetComp(self, node: ast.SetComp) -> None:
        self._visit_comprehension_bindings(node, (node.elt,))

    def visit_GeneratorExp(self, node: ast.GeneratorExp) -> None:
        self._visit_comprehension_bindings(node, (node.elt,))

    def visit_DictComp(self, node: ast.DictComp) -> None:
        self._visit_comprehension_bindings(node, (node.key, node.value))

    def visit_Global(self, node: ast.Global) -> None:
        self.nonlocal_names.update(node.names)

    def visit_Nonlocal(self, node: ast.Nonlocal) -> None:
        self.nonlocal_names.update(node.names)


def _local_bindings(body: list[ast.stmt] | ast.AST) -> dict[str, None]:
    collector = _BindingCollector()
    if isinstance(body, list):
        for statement in body:
            collector.visit(statement)
    else:
        collector.visit(body)
    return dict.fromkeys(collector.names - collector.nonlocal_names)


@dataclass
class _Frame:
    kind: str
    bindings: dict[str, str | None] = field(default_factory=dict)
    callables: set[str] = field(default_factory=set)


class _TargetCallVisitor(ast.NodeVisitor):
    def __init__(self, target_package: str, prompt_line_count: int) -> None:
        self.target_package = target_package
        self.prompt_line_count = prompt_line_count
        self.frames: list[_Frame] = []
        self.calls: list[str] = []
        self.call_count = 0
        self.unresolved_receivers = 0
        self._seen: set[str] = set()

    def _resolve(self, name: str) -> str | None:
        crossed_function = False
        for frame in reversed(self.frames):
            # Python functions and comprehensions do not close over a class namespace.
            if frame.kind == "class" and crossed_function:
                continue
            if name in frame.bindings:
                return frame.bindings[name]
            if frame.kind in _FUNCTION_SCOPES:
                crossed_function = True
        return None

    def _is_local_callable(self, name: str) -> bool:
        crossed_function = False
        for frame in reversed(self.frames):
            if frame.kind == "class" and crossed_function:
                continue
            if name in frame.callables:
                return True
            if frame.kind in _FUNCTION_SCOPES:
                crossed_function = True
        return False

    def _bind(self, name: str, prefix: str | None = None) -> None:
        self.frames[-1].bindings[name] = prefix

    def _bind_target(self, target: ast.AST) -> None:
        for name in _target_names(target):
            self._bind(name)

    @staticmethod
    def _parameters(args: ast.arguments) -> set[str]:
        parameters = [*args.posonlyargs, *args.args, *args.kwonlyargs]
        if args.vararg:
            parameters.append(args.vararg)
        if args.kwarg:
            parameters.append(args.kwarg)
        return {parameter.arg for parameter in parameters}

    def _visit_parameters_outer(self, args: ast.arguments) -> None:
        for default in args.defaults:
            self.visit(default)
        for default in args.kw_defaults:
            if default is not None:
                self.visit(default)
        for parameter in [*args.posonlyargs, *args.args, *args.kwonlyargs]:
            if parameter.annotation is not None:
                self.visit(parameter.annotation)
        for parameter in (args.vararg, args.kwarg):
            if parameter is not None and parameter.annotation is not None:
                self.visit(parameter.annotation)

    def _visit_function(self, node: ast.FunctionDef | ast.AsyncFunctionDef) -> None:
        for decorator in node.decorator_list:
            self.visit(decorator)
        self._visit_parameters_outer(node.args)
        if node.returns is not None:
            self.visit(node.returns)
        self._bind(node.name)
        self.frames[-1].callables.add(node.name)
        bindings = _local_bindings(node.body)
        bindings.update(dict.fromkeys(self._parameters(node.args)))
        self.frames.append(_Frame("function", bindings))
        try:
            for statement in node.body:
                self.visit(statement)
        finally:
            self.frames.pop()

    visit_FunctionDef = _visit_function
    visit_AsyncFunctionDef = _visit_function

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        for decorator in node.decorator_list:
            self.visit(decorator)
        for base in node.bases:
            self.visit(base)
        for keyword in node.keywords:
            self.visit(keyword.value)
        self._bind(node.name)
        self.frames[-1].callables.add(node.name)
        self.frames.append(_Frame("class"))
        try:
            for statement in node.body:
                self.visit(statement)
        finally:
            self.frames.pop()

    def visit_Lambda(self, node: ast.Lambda) -> None:
        self._visit_parameters_outer(node.args)
        bindings = _local_bindings(node.body)
        bindings.update(dict.fromkeys(self._parameters(node.args)))
        self.frames.append(_Frame("lambda", bindings))
        try:
            self.visit(node.body)
        finally:
            self.frames.pop()

    def _visit_comprehension(self, node: ast.ListComp | ast.SetComp | ast.DictComp | ast.GeneratorExp,
                             values: tuple[ast.AST, ...]) -> None:
        generators = node.generators
        self.visit(generators[0].iter)  # The first iterable is evaluated in the enclosing scope.
        bindings: dict[str, str | None] = {}
        for generator in generators:
            bindings.update(dict.fromkeys(_target_names(generator.target)))
        self.frames.append(_Frame("comprehension", bindings))
        try:
            for index, generator in enumerate(generators):
                if index:
                    self.visit(generator.iter)
                for condition in generator.ifs:
                    self.visit(condition)
            for value in values:
                self.visit(value)
        finally:
            self.frames.pop()

    def visit_ListComp(self, node: ast.ListComp) -> None:
        self._visit_comprehension(node, (node.elt,))

    visit_SetComp = visit_ListComp
    visit_GeneratorExp = visit_ListComp

    def visit_DictComp(self, node: ast.DictComp) -> None:
        self._visit_comprehension(node, (node.key, node.value))

    def visit_Import(self, node: ast.Import) -> None:
        for alias in node.names:
            binding = _import_binding(node, alias, self.target_package)
            if binding is not None:
                self._bind(*binding)

    def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
        for alias in node.names:
            binding = _import_binding(node, alias, self.target_package)
            if binding is not None:
                self._bind(*binding)

    def visit_Assign(self, node: ast.Assign) -> None:
        self.visit(node.value)
        for target in node.targets:
            self.visit(target)
            self._bind_target(target)

    def visit_AnnAssign(self, node: ast.AnnAssign) -> None:
        self.visit(node.annotation)
        if node.value is not None:
            self.visit(node.value)
        self.visit(node.target)
        self._bind_target(node.target)

    def visit_AugAssign(self, node: ast.AugAssign) -> None:
        self.visit(node.target)
        self.visit(node.value)
        self._bind_target(node.target)

    def visit_NamedExpr(self, node: ast.NamedExpr) -> None:
        self.visit(node.value)
        frame_index = len(self.frames) - 1
        while frame_index >= 0 and self.frames[frame_index].kind == "comprehension":
            frame_index -= 1
        if frame_index >= 0:
            for name in _target_names(node.target):
                self.frames[frame_index].bindings[name] = None

    def _visit_for(self, node: ast.For | ast.AsyncFor) -> None:
        self.visit(node.iter)
        self.visit(node.target)
        self._bind_target(node.target)
        for statement in [*node.body, *node.orelse]:
            self.visit(statement)

    visit_For = _visit_for
    visit_AsyncFor = _visit_for

    def _visit_with(self, node: ast.With | ast.AsyncWith) -> None:
        for item in node.items:
            self.visit(item.context_expr)
            if item.optional_vars is not None:
                self.visit(item.optional_vars)
                self._bind_target(item.optional_vars)
        for statement in node.body:
            self.visit(statement)

    visit_With = _visit_with
    visit_AsyncWith = _visit_with

    def visit_ExceptHandler(self, node: ast.ExceptHandler) -> None:
        if node.type is not None:
            self.visit(node.type)
        if node.name:
            self._bind(node.name)
        for statement in node.body:
            self.visit(statement)

    def visit_Delete(self, node: ast.Delete) -> None:
        for target in node.targets:
            self.visit(target)
            self._bind_target(target)

    @staticmethod
    def _dotted_callee(node: ast.AST) -> tuple[str, list[str]] | None:
        attributes: list[str] = []
        while isinstance(node, ast.Attribute):
            attributes.append(node.attr)
            node = node.value
        if not isinstance(node, ast.Name):
            return None
        return node.id, list(reversed(attributes))

    def visit_Call(self, node: ast.Call) -> None:
        if node.lineno > self.prompt_line_count:
            callee = self._dotted_callee(node.func)
            if callee is not None:
                root, attributes = callee
                prefix = self._resolve(root)
                if prefix is not None:
                    resolved = ".".join([prefix, *attributes])
                    self.call_count += 1
                    if resolved not in self._seen:
                        self._seen.add(resolved)
                        self.calls.append(resolved)
                elif isinstance(node.func, ast.Attribute):
                    self.unresolved_receivers += 1
                elif root not in dir(builtins) and not self._is_local_callable(root):
                    self.unresolved_receivers += 1
        self.generic_visit(node)


def extract_target_calls(prompt_code: str, reference_body: str,
                         target_package: str = "ndonnx") -> dict:
    """Resolve target-package calls occurring strictly inside ``reference_body``."""
    prompt_line_count = len(prompt_code.splitlines())
    try:
        tree = ast.parse(prompt_code + "\n" + reference_body)
    except SyntaxError:
        return {"parseable": False, "calls": [], "call_count": 0, "unresolved_receivers": 0}
    visitor = _TargetCallVisitor(target_package, prompt_line_count)
    visitor.frames.append(_Frame("module"))
    visitor.visit(tree)
    return {
        "parseable": True,
        "calls": visitor.calls,
        "call_count": visitor.call_count,
        "unresolved_receivers": visitor.unresolved_receivers,
    }


def match_calls_to_corpus(calls: list[str], units: list[dict]) -> dict:
    """Match unique resolved names with B's exact, suffix, then shortened rule."""
    qualified = [unit["q"] for unit in units]
    per_call: dict[str, dict] = {}
    for name in calls:
        if name in per_call:
            continue
        indices, tier = diagnostic_b.candidate_units(qualified, name)
        per_call[name] = {"tier": tier, "unit_indices": indices}
    matched_calls = [name for name, record in per_call.items() if record["unit_indices"]]
    unmatched_calls = [name for name, record in per_call.items() if not record["unit_indices"]]
    return {
        "per_call": per_call,
        "matched_by_name": per_call,
        "matched_calls": matched_calls,
        "matched_names": matched_calls,
        "unmatched_calls": unmatched_calls,
        "unmatched_names": unmatched_calls,
        "tiers": {
            tier: sum(record["tier"] == tier for record in per_call.values())
            for tier in (*_TIERS, "none")
        },
        "shortened_only": bool(matched_calls) and all(
            per_call[name]["tier"] == "shortened" for name in matched_calls
        ),
    }


def select_reference_passages(matched_by_name, passages, bodies, scores, *,
                              max_units: int | None, max_total_tokens: int,
                              unit_token_limit: int, tokenizer, units: list[dict]) -> dict:
    """Select B-matched passages under O/O_all's deterministic round-robin rule.

    Within a name, BM25 order is descending with passage id as the tie-break.
    Names are ordered by tier, best score and qualified name. Duplicate passage
    ids and stripped body texts never survive twice. O_all stops after one
    surviving passage per matched name; O may use later rounds up to three units.
    """
    if isinstance(matched_by_name, dict) and "matched_by_name" in matched_by_name:
        matched = matched_by_name
        per_call = matched["matched_by_name"]
        matched_names = list(matched.get("matched_names", matched.get("matched_calls", [])))
        shortened_only = bool(matched.get("shortened_only"))
    elif isinstance(matched_by_name, dict) and "per_call" in matched_by_name:
        matched = matched_by_name
        per_call = matched["per_call"]
        matched_names = list(matched.get("matched_names", matched.get("matched_calls", [])))
        shortened_only = bool(matched.get("shortened_only"))
    else:
        per_call = dict(matched_by_name)
        matched_names = [name for name, row in per_call.items() if row.get("unit_indices", row.get("units", []))]
        shortened_only = bool(matched_names) and all(per_call[name].get("tier") == "shortened" for name in matched_names)
    if max_units is not None and max_units < 0:
        raise ValueError("max_units must be nonnegative or None")

    raw_rows = list(passages.items()) if isinstance(passages, dict) else list(enumerate(passages))
    corpus = []

    def value_for(values, passage_id, position, default=None):
        if isinstance(values, dict):
            return values.get(passage_id, values.get(str(passage_id), default))
        if isinstance(values, (list, tuple)):
            if 0 <= position < len(values):
                return values[position]
            if isinstance(passage_id, int) and 0 <= passage_id < len(values):
                return values[passage_id]
        return default

    for position, (row_key, row) in enumerate(raw_rows):
        if isinstance(row, dict):
            passage_id = row.get("passage_id", row.get("id", row_key))
            unit_index = int(row.get("unit_index", row.get("unit")))
            start, end = row.get("start"), row.get("end")
        else:
            passage_id = row_key
            unit_index, start, end = row
            unit_index = int(unit_index)
        unit = units[unit_index]
        body = value_for(bodies, passage_id, position)
        if body is None:
            body = row.get("body") if isinstance(row, dict) else None
        if body is None and start is not None and end is not None:
            body = u_core.unit_body(unit)[int(start):int(end)]
        text = row.get("text", row.get("full_text")) if isinstance(row, dict) else None
        if text is None and start is not None and end is not None:
            text = u_core.passage_text(unit, int(start), int(end))
        if text is None:
            text = body or ""
        score = value_for(scores, passage_id, position, 0.0)
        corpus.append({"id": passage_id, "unit": unit_index, "body": str(body or ""),
                       "text": str(text), "score": float(score or 0.0), "cut": None})

    entries = []
    for name in matched_names:
        record = per_call[name]
        wanted = {int(index) for index in record.get("unit_indices", record.get("units", []))}
        tier = record.get("tier", "none")
        if not wanted or tier not in _TIER_RANK:
            continue
        candidates = [row for row in corpus if row["unit"] in wanted]
        candidates.sort(key=lambda row: (-row["score"], (0, row["id"], "") if isinstance(row["id"], (int, float)) else (1, str(row["id"]), "")))
        best_score = candidates[0]["score"] if candidates else 0.0
        qualified = units[candidates[0]["unit"]]["q"] if candidates else name
        entries.append({"name": name, "tier": tier, "candidates": candidates,
                        "best": best_score, "qualified": qualified, "position": 0})
    entries.sort(key=lambda entry: (_TIER_RANK[entry["tier"]], -entry["best"], entry["qualified"]))
    matched_names = [entry["name"] for entry in entries]

    selected = []
    selected_ids = set()
    selected_bodies = set()
    covered_names = set()
    total_tokens = 0
    truncated = False
    while entries and (max_units is not None or len(covered_names) < len(entries)):
        if max_units is not None and len(selected) >= max_units:
            truncated = truncated or any(entry["position"] < len(entry["candidates"]) for entry in entries)
            break
        made_progress = False
        for entry in entries:
            if max_units is None and entry["name"] in covered_names:
                continue
            if max_units is not None and len(selected) >= max_units:
                break
            while entry["position"] < len(entry["candidates"]):
                candidate = entry["candidates"][entry["position"]]
                entry["position"] += 1
                body_key = candidate["body"].strip()
                if candidate["id"] in selected_ids or body_key in selected_bodies:
                    continue
                if candidate["cut"] is None:
                    candidate["cut"] = diagnostic_b.cut(candidate["text"], tokenizer, unit_token_limit)
                text, tokens_full, tokens_kept = candidate["cut"]
                if total_tokens + tokens_kept > max_total_tokens:
                    truncated = True
                    continue
                unit = units[candidate["unit"]]
                qualified_name = unit["q"]
                selected.append({
                    "passage_id": candidate["id"], "unit_index": candidate["unit"],
                    "name": qualified_name, "qualified_name": qualified_name,
                    "matched_name": entry["name"], "text": text,
                    "tokens_full": tokens_full, "tokens_kept": tokens_kept,
                    "score": candidate["score"], "tier": entry["tier"],
                    "text_sha256": u_core.sha_text(text),
                    "source": u_core.source_label(str(unit.get("library", "ndonnx")),
                                                  str(unit.get("version", "0.17.1")), qualified_name),
                })
                selected_ids.add(candidate["id"])
                selected_bodies.add(body_key)
                covered_names.add(entry["name"])
                total_tokens += tokens_kept
                made_progress = True
                break
        if not made_progress:
            break
    covered = [entry["name"] for entry in entries if entry["name"] in covered_names]
    return {
        "selected": selected, "units": selected,
        "matched_names": matched_names, "covered_names": covered,
        "matched_names_count": len(matched_names), "covered_names_count": len(covered),
        "total_tokens": total_tokens, "total_tokens_kept": total_tokens,
        "truncated_by_budget": truncated, "shortened_only": shortened_only,
        "units_by_tier": {tier: sum(row["tier"] == tier for row in selected) for tier in _TIERS},
    }


def shared_api_dependence(task_calls: dict[str, list[str]],
                          families: dict[str, str]) -> tuple[dict, dict[str, str]]:
    """Summarize API-sharing components without publishing task IDs or API names."""
    all_task_ids = sorted(task_calls)
    # Tasks without a resolved call do not belong to a shared-API component;
    # the analyser treats each as an independent singleton cluster.
    task_ids = [task for task in all_task_ids if task_calls[task]]
    apis = {task: set(task_calls[task]) for task in task_ids}
    adjacency = {task: set() for task in task_ids}
    pair_count = 0
    cross_family_count = 0
    for left_index, left in enumerate(task_ids):
        for right in task_ids[left_index + 1:]:
            if apis[left].isdisjoint(apis[right]):
                continue
            adjacency[left].add(right)
            adjacency[right].add(left)
            pair_count += 1
            cross_family_count += families.get(left) != families.get(right)

    components: list[list[str]] = []
    unseen = set(task_ids)
    while unseen:
        first = min(unseen)
        unseen.remove(first)
        component = []
        stack = [first]
        while stack:
            task = stack.pop()
            component.append(task)
            for neighbour in sorted(adjacency[task], reverse=True):
                if neighbour in unseen:
                    unseen.remove(neighbour)
                    stack.append(neighbour)
        components.append(sorted(component))
    components.sort(key=lambda component: component[0])
    task_to_component = {
        task: f"api_comp_{index:03d}"
        for index, component in enumerate(components)
        for task in component
    }
    sizes = [len(component) for component in components]
    size_histogram = {
        str(size): sizes.count(size) for size in sorted(set(sizes))
    }
    counts = [len(task_calls[task]) for task in task_ids]
    call_stats = {
        "min": min(counts, default=0),
        "median": statistics.median(counts) if counts else 0,
        "mean": sum(counts) / len(counts) if counts else 0,
        "max": max(counts, default=0),
    }
    public_summary = {
        "tasks": len(task_ids),
        "tasks_total": len(all_task_ids),
        "tasks_with_resolved_calls": len(task_ids),
        "unique_resolved_apis": len(set().union(*apis.values())) if apis else 0,
        "resolved_calls_per_task": call_stats,
        "task_pairs_sharing_api": pair_count,
        "cross_family_pairs_sharing_api": cross_family_count,
        "prompt_families_count": len({families.get(task) for task in task_ids}),
        "api_components_count": len(components),
        "api_component_sizes": size_histogram,
        "largest_api_component_size": max(sizes, default=0),
        # Explicit scalar aliases make the counts-only contract convenient for
        # callers without exposing any API identity or per-task join.
        "mean_calls": float(call_stats["mean"]),
        "median_calls": float(call_stats["median"]),
        "max_calls": call_stats["max"],
        "unique_apis": len(set().union(*apis.values())) if apis else 0,
        "pairs_sharing_api": pair_count,
        "cross_family_pairs": cross_family_count,
        "components": len(components),
        "component_sizes": size_histogram,
    }
    fresh_feasibility.assert_count_only(public_summary)
    return public_summary, task_to_component
