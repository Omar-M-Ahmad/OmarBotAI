"""Typed expression genomes and evolutionary operators."""
from __future__ import annotations

from dataclasses import dataclass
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


def mutate(genome: Genome, rng: random.Random, child_id: int) -> Genome:
    entry = genome.entry if rng.random() >= .65 else random_bool(rng, rng.randint(1, 3))
    exit_node = genome.exit if rng.random() >= .65 else random_bool(rng, rng.randint(1, 3))
    return Genome(entry, exit_node,
                  max(.003, min(.12, genome.stop_loss * rng.uniform(.65, 1.45))),
                  max(.005, min(.30, genome.take_profit * rng.uniform(.65, 1.45))),
                  max(2, min(240, int(genome.max_hold * rng.uniform(.65, 1.45)))),
                  max(.01, min(.30, genome.risk_fraction * rng.uniform(.7, 1.3))), genome.lineage + (child_id,))


def crossover(a: Genome, b: Genome, rng: random.Random, child_id: int) -> Genome:
    return Genome(rng.choice([a.entry, b.entry]), rng.choice([a.exit, b.exit]),
                  rng.choice([a.stop_loss, b.stop_loss]), rng.choice([a.take_profit, b.take_profit]),
                  rng.choice([a.max_hold, b.max_hold]), rng.choice([a.risk_fraction, b.risk_fraction]),
                  a.lineage[-2:] + b.lineage[-2:] + (child_id,))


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
    import json
    payload = {"entry": genome.entry.to_dict(), "exit": genome.exit.to_dict(),
               "stop_loss": round(genome.stop_loss, 12), "take_profit": round(genome.take_profit, 12),
               "max_hold": genome.max_hold, "risk_fraction": round(genome.risk_fraction, 12)}
    return json.dumps(payload, sort_keys=True, separators=(",", ":"))
