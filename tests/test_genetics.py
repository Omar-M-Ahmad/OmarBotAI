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



def _feature_names(node):
    names = set()
    if node.op == "feature":
        names.add(str(node.value))
    for child in node.children:
        names.update(_feature_names(child))
    return names


def test_subtree_crossover_recombines_logic_from_both_parents():
    from omarbotai.genetics import crossover

    parent_a = Genome(
        Node("and", children=(
            Node("gt", children=(Node("feature", "ret_1"), Node("const", 0.0))),
            Node("lt", children=(Node("feature", "ret_2"), Node("const", 0.0))),
        )),
        Node("gt", children=(Node("feature", "body"), Node("const", 0.0))),
        .02, .04, 20, .10, (1,),
    )
    parent_b = Genome(
        Node("or", children=(
            Node("lt", children=(Node("feature", "volume_pressure"), Node("const", 0.0))),
            Node("gt", children=(Node("feature", "close_location"), Node("const", 0.0))),
        )),
        Node("lt", children=(Node("feature", "gap"), Node("const", 0.0))),
        .04, .08, 40, .20, (2,),
    )
    before_a = parent_a.to_dict()
    before_b = parent_b.to_dict()

    hybrids = []
    for seed in range(100):
        child = crossover(parent_a, parent_b, random.Random(seed), 99)
        names = _feature_names(child.entry)
        if names.intersection({"ret_1", "ret_2"}) and names.intersection({"volume_pressure", "close_location"}):
            hybrids.append(child)
            break

    assert hybrids, "Subtree crossover should produce a child containing logic from both parents"
    assert parent_a.to_dict() == before_a
    assert parent_b.to_dict() == before_b


def test_mutation_is_local_bounded_and_preserves_gene_constraints():
    from omarbotai.genetics import MAX_TREE_DEPTH, MAX_TREE_NODES

    rng = random.Random(2026)
    parent = Genome.random(rng, 7)
    original = parent.to_dict()
    children = [mutate(parent, random.Random(seed), seed + 100) for seed in range(100)]

    assert parent.to_dict() == original
    for child in children:
        assert child.entry.depth() <= MAX_TREE_DEPTH
        assert child.exit.depth() <= MAX_TREE_DEPTH
        assert child.entry.size() <= MAX_TREE_NODES
        assert child.exit.size() <= MAX_TREE_NODES
        assert .003 <= child.stop_loss <= .12
        assert .005 <= child.take_profit <= .30
        assert 2 <= child.max_hold <= 240
        assert .01 <= child.risk_fraction <= .30
        assert isinstance(child.entry.evaluate({"ret_1": .01, "body": -.02}), bool)
        assert isinstance(child.exit.evaluate({"ret_1": .01, "body": -.02}), bool)


def test_crossover_offspring_are_bounded_and_deterministic():
    from omarbotai.genetics import MAX_TREE_DEPTH, MAX_TREE_NODES, crossover

    rng = random.Random(18)
    first = Genome.random(rng, 1)
    second = Genome.random(rng, 2)
    child_a = crossover(first, second, random.Random(77), 3)
    child_b = crossover(first, second, random.Random(77), 3)

    assert child_a.to_dict() == child_b.to_dict()
    assert child_a.entry.depth() <= MAX_TREE_DEPTH
    assert child_a.exit.depth() <= MAX_TREE_DEPTH
    assert child_a.entry.size() <= MAX_TREE_NODES
    assert child_a.exit.size() <= MAX_TREE_NODES
    assert .003 <= child_a.stop_loss <= .12
    assert .005 <= child_a.take_profit <= .30
    assert 2 <= child_a.max_hold <= 240
    assert .01 <= child_a.risk_fraction <= .30
