"""Genetic programming primitives with bounded subtree mutation and recombination."""
from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
import json
import math
import random
from typing import Any

import numpy as np

FEATURES = (
    "ret_1", "ret_2", "ret_4", "ret_8", "body", "upper_wick", "lower_wick", "range_pct",
    "gap", "volume_change", "volume_pressure", "close_location", "path_efficiency", "compression",
    "expansion", "higher_high_count", "lower_low_count", "drawdown_from_peak", "rebound_from_trough",
    "time_sin", "time_cos",
)
NUM_OPS = ("add", "sub", "mul", "min", "max", "absdiff")
CMP_OPS = ("gt", "lt")
BOOL_OPS = ("and", "or")
BOOL_NODE_OPS = frozenset((*CMP_OPS, *BOOL_OPS, "not"))

MAX_TREE_DEPTH = 8
MAX_TREE_NODES = 127


@dataclass
class Node:
    op: str
    value: Any = None
    children: tuple["Node", ...] = ()

    def evaluate(self, features: dict[str, float]) -> float | bool:
        if self.op == "feature":
            return float(features.get(self.value, 0.0))
        if self.op == "const":
            return float(self.value)
        values = [child.evaluate(features) for child in self.children]
        if self.op == "add": return _clip(float(values[0]) + float(values[1]))
        if self.op == "sub": return _clip(float(values[0]) - float(values[1]))
        if self.op == "mul": return _clip(float(values[0]) * float(values[1]))
        if self.op == "min": return min(float(values[0]), float(values[1]))
        if self.op == "max": return max(float(values[0]), float(values[1]))
        if self.op == "absdiff": return abs(float(values[0]) - float(values[1]))
        if self.op == "gt": return float(values[0]) > float(values[1])
        if self.op == "lt": return float(values[0]) < float(values[1])
        if self.op == "and": return bool(values[0]) and bool(values[1])
        if self.op == "or": return bool(values[0]) or bool(values[1])
        if self.op == "not": return not bool(values[0])
        return False

    def evaluate_array(self, features: dict[str, np.ndarray]) -> np.ndarray | float:
        """Vectorized equivalent of evaluate(); one NumPy pass per expression node."""
        if self.op == "feature":
            return features[self.value]
        if self.op == "const":
            return float(self.value)
        values = [child.evaluate_array(features) for child in self.children]
        left = values[0]
        if self.op == "not": return np.logical_not(left)
        right = values[1]
        if self.op == "add": return np.clip(left + right, -10.0, 10.0)
        if self.op == "sub": return np.clip(left - right, -10.0, 10.0)
        if self.op == "mul": return np.clip(left * right, -10.0, 10.0)
        if self.op == "min": return np.minimum(left, right)
        if self.op == "max": return np.maximum(left, right)
        if self.op == "absdiff": return np.abs(left - right)
        if self.op == "gt": return np.greater(left, right)
        if self.op == "lt": return np.less(left, right)
        if self.op == "and": return np.logical_and(left, right)
        if self.op == "or": return np.logical_or(left, right)
        return np.zeros_like(next(iter(features.values())), dtype=bool)

    def to_dict(self) -> dict:
        return {"op": self.op, "value": self.value, "children": [child.to_dict() for child in self.children]}

    @classmethod
    def from_dict(cls, data: dict) -> "Node":
        return cls(data["op"], data.get("value"), tuple(cls.from_dict(item) for item in data.get("children", [])))

    def size(self) -> int:
        return 1 + sum(child.size() for child in self.children)

    def depth(self) -> int:
        """Tree height measured in nodes; a terminal node has depth one."""
        return 1 + max((child.depth() for child in self.children), default=0)


def _clip(value: float) -> float:
    return max(-10.0, min(10.0, value))


def random_num(rng: random.Random, depth: int) -> Node:
    if depth <= 0 or rng.random() < .35:
        return Node("feature", rng.choice(FEATURES)) if rng.random() < .75 else Node("const", round(rng.uniform(-1, 1), 3))
    return Node(rng.choice(NUM_OPS), children=(random_num(rng, depth - 1), random_num(rng, depth - 1)))


def random_bool(rng: random.Random, depth: int) -> Node:
    if depth <= 0 or rng.random() < .25:
        return Node(rng.choice(CMP_OPS), children=(random_num(rng, 2), random_num(rng, 2)))
    if rng.random() < .15:
        return Node("not", children=(random_bool(rng, depth - 1),))
    return Node(rng.choice(BOOL_OPS), children=(random_bool(rng, depth - 1), random_bool(rng, depth - 1)))


def _random_num_bounded(rng: random.Random, max_depth: int) -> Node:
    if max_depth <= 1 or rng.random() < .35:
        if rng.random() < .75:
            return Node("feature", rng.choice(FEATURES))
        return Node("const", round(rng.uniform(-1, 1), 3))
    return Node(
        rng.choice(NUM_OPS),
        children=(
            _random_num_bounded(rng, max_depth - 1),
            _random_num_bounded(rng, max_depth - 1),
        ),
    )


def _random_bool_bounded(rng: random.Random, max_depth: int) -> Node:
    # A comparison with two numeric terminals is the smallest valid boolean tree.
    if max_depth <= 2 or rng.random() < .30:
        return Node(
            rng.choice(CMP_OPS),
            children=(
                _random_num_bounded(rng, max(1, max_depth - 1)),
                _random_num_bounded(rng, max(1, max_depth - 1)),
            ),
        )
    if rng.random() < .12:
        return Node("not", children=(_random_bool_bounded(rng, max_depth - 1),))
    return Node(
        rng.choice(BOOL_OPS),
        children=(
            _random_bool_bounded(rng, max_depth - 1),
            _random_bool_bounded(rng, max_depth - 1),
        ),
    )


def _is_boolean(node: Node) -> bool:
    return node.op in BOOL_NODE_OPS


def _walk_paths(node: Node, path: tuple[int, ...] = ()) -> list[tuple[tuple[int, ...], Node]]:
    output = [(path, node)]
    for index, child in enumerate(node.children):
        output.extend(_walk_paths(child, path + (index,)))
    return output


def _at_path(node: Node, path: tuple[int, ...]) -> Node:
    current = node
    for index in path:
        current = current.children[index]
    return current


def _replace_at_path(node: Node, path: tuple[int, ...], replacement: Node) -> Node:
    if not path:
        return deepcopy(replacement)
    index = path[0]
    children = list(node.children)
    children[index] = _replace_at_path(children[index], path[1:], replacement)
    return Node(node.op, node.value, tuple(children))


def _valid_tree(node: Node) -> bool:
    return node.depth() <= MAX_TREE_DEPTH and node.size() <= MAX_TREE_NODES


def _point_mutate(node: Node, rng: random.Random) -> Node:
    if node.op == "feature":
        choices = [feature for feature in FEATURES if feature != node.value]
        return Node("feature", rng.choice(choices))
    if node.op == "const":
        changed = float(node.value) + rng.gauss(0.0, 0.25)
        return Node("const", round(max(-2.0, min(2.0, changed)), 3))
    if node.op in NUM_OPS:
        return Node(rng.choice([op for op in NUM_OPS if op != node.op]), children=node.children)
    if node.op in CMP_OPS:
        return Node("lt" if node.op == "gt" else "gt", children=node.children)
    if node.op in BOOL_OPS:
        return Node("or" if node.op == "and" else "and", children=node.children)
    # "not" is the only unary boolean operator; replace it with a bounded boolean condition.
    return _random_bool_bounded(rng, 2)


def _mutate_tree(root: Node, rng: random.Random) -> Node:
    paths = _walk_paths(root)
    path, target = rng.choice(paths)
    remaining_depth = max(1, MAX_TREE_DEPTH - len(path))
    if rng.random() < .55:
        if _is_boolean(target):
            replacement = _random_bool_bounded(rng, remaining_depth)
        else:
            replacement = _random_num_bounded(rng, remaining_depth)
    else:
        replacement = _point_mutate(target, rng)

    candidate = _replace_at_path(root, path, replacement)
    return candidate if _valid_tree(candidate) else root


def _subtree_crossover(first: Node, second: Node, rng: random.Random) -> Node:
    """Swap same-typed subtrees so the child contains logic from both parents."""
    first_nodes = _walk_paths(first)
    second_nodes = _walk_paths(second)
    compatible = [
        (path_a, path_b)
        for path_a, node_a in first_nodes
        for path_b, node_b in second_nodes
        if _is_boolean(node_a) == _is_boolean(node_b)
    ]
    if not compatible:
        return deepcopy(rng.choice((first, second)))

    for _ in range(min(24, len(compatible))):
        path_a, path_b = rng.choice(compatible)
        donor = _at_path(second, path_b)
        candidate = _replace_at_path(first, path_a, donor)
        if _valid_tree(candidate):
            return candidate
    return deepcopy(rng.choice((first, second)))


@dataclass
class Genome:
    entry: Node
    exit: Node
    stop_loss: float
    take_profit: float
    max_hold: int
    risk_fraction: float
    lineage: tuple[int, ...] = ()

    @classmethod
    def random(cls, rng: random.Random, brain_id: int) -> "Genome":
        return cls(random_bool(rng, 2), random_bool(rng, 2), rng.uniform(.008, .06),
                   rng.uniform(.012, .15), rng.randint(4, 96), rng.uniform(.05, .25), (brain_id,))

    def to_dict(self) -> dict:
        return {"entry": self.entry.to_dict(), "exit": self.exit.to_dict(), "stop_loss": self.stop_loss,
                "take_profit": self.take_profit, "max_hold": self.max_hold,
                "risk_fraction": self.risk_fraction, "lineage": list(self.lineage)}

    @classmethod
    def from_dict(cls, data: dict) -> "Genome":
        return cls(Node.from_dict(data["entry"]), Node.from_dict(data["exit"]), float(data["stop_loss"]),
                   float(data["take_profit"]), int(data["max_hold"]), float(data["risk_fraction"]),
                   tuple(data.get("lineage", [])))


def _mutate_fraction(value: float, rng: random.Random, probability: float,
                     sigma: float, lower: float, upper: float) -> float:
    if rng.random() < probability:
        value *= math.exp(rng.gauss(0.0, sigma))
    return max(lower, min(upper, value))


def mutate(genome: Genome, rng: random.Random, child_id: int) -> Genome:
    """Apply local tree edits and independent risk-gene mutations.

    Unlike the original implementation, a mutation does not normally discard an
    entire entry or exit program. Each tree has a 70% chance of one bounded edit.
    Risk parameters mutate independently, preserving useful inherited values.
    """
    entry = _mutate_tree(genome.entry, rng) if rng.random() < .70 else deepcopy(genome.entry)
    exit_node = _mutate_tree(genome.exit, rng) if rng.random() < .70 else deepcopy(genome.exit)

    if entry.to_dict() == genome.entry.to_dict() and exit_node.to_dict() == genome.exit.to_dict():
        if rng.random() < .5:
            entry = _mutate_tree(genome.entry, rng)
        else:
            exit_node = _mutate_tree(genome.exit, rng)

    stop_loss = _mutate_fraction(genome.stop_loss, rng, .35, .16, .003, .12)
    take_profit = _mutate_fraction(genome.take_profit, rng, .35, .18, .005, .30)
    max_hold = int(round(_mutate_fraction(float(genome.max_hold), rng, .30, .20, 2.0, 240.0)))
    risk_fraction = _mutate_fraction(genome.risk_fraction, rng, .30, .15, .01, .30)

    return Genome(
        entry, exit_node, stop_loss, take_profit, max_hold, risk_fraction,
        genome.lineage + (child_id,),
    )


def _blend_gene(a: float, b: float, rng: random.Random) -> float:
    weight = rng.random()
    return a * weight + b * (1.0 - weight)


def crossover(a: Genome, b: Genome, rng: random.Random, child_id: int) -> Genome:
    """Create a child by swapping typed logic subtrees and blending risk genes."""
    if rng.random() < .12:
        entry = deepcopy(rng.choice((a.entry, b.entry)))
    else:
        entry = _subtree_crossover(a.entry, b.entry, rng)

    if rng.random() < .12:
        exit_node = deepcopy(rng.choice((a.exit, b.exit)))
    else:
        exit_node = _subtree_crossover(a.exit, b.exit, rng)

    stop_loss = max(.003, min(.12, _blend_gene(a.stop_loss, b.stop_loss, rng)))
    take_profit = max(.005, min(.30, _blend_gene(a.take_profit, b.take_profit, rng)))
    max_hold = max(2, min(240, int(round(_blend_gene(float(a.max_hold), float(b.max_hold), rng)))))
    risk_fraction = max(.01, min(.30, _blend_gene(a.risk_fraction, b.risk_fraction, rng)))

    return Genome(
        entry, exit_node, stop_loss, take_profit, max_hold, risk_fraction,
        a.lineage[-2:] + b.lineage[-2:] + (child_id,),
    )


def species_signature(genome: Genome) -> tuple:
    """Coarse structural niche key; intentionally excludes lineage identity."""
    features: set[str] = set()
    operators: set[str] = set()

    def walk(node: Node) -> None:
        operators.add(node.op)
        if node.op == "feature":
            features.add(str(node.value))
        for child in node.children:
            walk(child)

    walk(genome.entry)
    walk(genome.exit)
    risk_bucket = round(genome.risk_fraction / .05)
    stop_bucket = round(genome.stop_loss / .01)
    return tuple(sorted(features)), tuple(sorted(operators)), risk_bucket, stop_bucket


def genome_signature(genome: Genome) -> str:
    """Canonical genome identity excluding ancestry metadata."""
    payload = {"entry": genome.entry.to_dict(), "exit": genome.exit.to_dict(),
               "stop_loss": round(genome.stop_loss, 12), "take_profit": round(genome.take_profit, 12),
               "max_hold": genome.max_hold, "risk_fraction": round(genome.risk_fraction, 12)}
    return json.dumps(payload, sort_keys=True, separators=(",", ":"))
