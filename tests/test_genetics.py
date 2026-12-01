import random

import numpy as np

from omarbotai.genetics import Genome, Node, crossover, genome_signature, mutate


def test_genome_roundtrip_and_evolution():
    rng = random.Random(3)
    first = Genome.random(rng, 1)
    restored = Genome.from_dict(first.to_dict())
    assert restored.entry.to_dict() == first.entry.to_dict()
    second = mutate(first, rng, 2)
    child = crossover(first, second, rng, 3)
    assert child.stop_loss > 0 and child.take_profit > 0
    assert child.entry.evaluate({"ret_1": .01}) in (True, False)


def test_vectorized_node_matches_scalar_evaluation():
    node = Node("gt", children=(
        Node("mul", children=(Node("feature", "ret_1"), Node("const", 2))),
        Node("feature", "body"),
    ))
    features = {"ret_1": np.array([.1, -.2, .4]), "body": np.array([.1, -.1, .9])}
    actual = node.evaluate_array(features)
    expected = np.array([node.evaluate({key: values[index] for key, values in features.items()})
                         for index in range(3)])
    assert np.array_equal(actual, expected)


def test_genome_identity_does_not_include_lineage():
    rng = random.Random(10)
    original = Genome.random(rng, 1)
    clone = Genome.from_dict(original.to_dict())
    clone.lineage = (999, 1000)
    assert genome_signature(original) == genome_signature(clone)
