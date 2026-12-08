"""DAG validation, cycle detection and layering."""

from __future__ import annotations

from collections.abc import Iterable, Mapping

from .models import WorkflowSpec


class ValidationError(Exception):
    def __init__(self, message: str, cycle: list[str] | None = None) -> None:
        super().__init__(message)
        self.cycle = cycle


def find_cycle(edges: Mapping[str, Iterable[str]]) -> list[str] | None:
    """Return one cycle as [a, b, ..., a] in a graph of node -> nodes it waits on.

    Iterative three-colour depth-first search, so deep graphs cannot overflow the stack.
    """
    white, grey, black = 0, 1, 2
    colour = {n: white for n in edges}
    for root in edges:
        if colour[root] != white:
            continue
        path: list[str] = []
        stack: list[tuple[str, Iterable[str]]] = [(root, iter(edges[root]))]
        colour[root] = grey
        path.append(root)
        while stack:
            node, it = stack[-1]
            advanced = False
            for nxt in it:
                if nxt not in colour:
                    continue
                if colour[nxt] == grey:
                    return path[path.index(nxt) :] + [nxt]
                if colour[nxt] == white:
                    colour[nxt] = grey
                    path.append(nxt)
                    stack.append((nxt, iter(edges[nxt])))
                    advanced = True
                    break
            if not advanced:
                colour[node] = black
                path.pop()
                stack.pop()
    return None


def validate(spec: WorkflowSpec) -> None:
    """Reject duplicate ids, unknown dependencies and dependency cycles."""
    ids = [n.id for n in spec.nodes]
    if not ids:
        raise ValidationError("workflow has no nodes")
    if len(set(ids)) != len(ids):
        raise ValidationError("duplicate node ids")
    known = set(ids)
    for n in spec.nodes:
        for d in n.deps:
            if d not in known:
                raise ValidationError(f"node {n.id} depends on unknown node {d}")
    cycle = find_cycle({n.id: list(n.deps) for n in spec.nodes})
    if cycle:
        raise ValidationError("dependency cycle: " + " -> ".join(cycle), cycle=cycle)


def topo_order(spec: WorkflowSpec) -> list[str]:
    """Kahn's algorithm; stable with respect to declaration order."""
    indeg = {n.id: len(n.deps) for n in spec.nodes}
    children: dict[str, list[str]] = {n.id: [] for n in spec.nodes}
    for n in spec.nodes:
        for d in n.deps:
            children[d].append(n.id)
    ready = [n.id for n in spec.nodes if indeg[n.id] == 0]
    order: list[str] = []
    while ready:
        cur = ready.pop(0)
        order.append(cur)
        for c in children[cur]:
            indeg[c] -= 1
            if indeg[c] == 0:
                ready.append(c)
    if len(order) != len(indeg):
        raise ValidationError("dependency cycle")
    return order


def levels(spec: WorkflowSpec) -> dict[str, int]:
    """Longest-path layer of each node (0 for sources)."""
    lvl: dict[str, int] = {}
    for nid in topo_order(spec):
        deps = spec.node(nid).deps
        lvl[nid] = 1 + max((lvl[d] for d in deps), default=-1)
    return lvl


def descendants(spec: WorkflowSpec, node_id: str) -> set[str]:
    children: dict[str, list[str]] = {n.id: [] for n in spec.nodes}
    for n in spec.nodes:
        for d in n.deps:
            if d in children:
                children[d].append(n.id)
    seen: set[str] = set()
    stack = [node_id]
    while stack:
        for c in children[stack.pop()]:
            if c not in seen:
                seen.add(c)
                stack.append(c)
    return seen
