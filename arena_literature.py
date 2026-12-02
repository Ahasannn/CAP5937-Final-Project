"""Fixed communication DAGs inspired by multi-agent and test-time scaling research."""
import networkx as nx

from topology_families import node


def layered_aggregation(g, rng):
    """Every member of a layer consults all members of the preceding layer."""
    layer = [node(g) for _ in range(rng.randint(2, 5))]
    for _ in range(rng.randint(2, 3)):
        layer = [node(g, layer) for _ in range(rng.randint(2, 4))]
    node(g, layer)


def neighbor_debate(g, rng):
    """Debaters retain their own reply and consult neighbors on a fixed sparse network."""
    size = rng.randint(4, 7)
    links = nx.random_labeled_tree(size, seed=rng)
    if rng.randrange(2):
        links.add_edge(*rng.choice(sorted(nx.non_edges(links))))
    layer = [node(g) for _ in range(size)]
    for _ in range(rng.randint(2, 3)):
        layer = [node(g, [layer[i], *(layer[j] for j in sorted(links[i]))]) for i in range(size)]
    node(g, layer)


def proposal_tree(g, rng):
    """Explore a fixed branching proposal tree, then collect all terminal replies."""
    leaves = [node(g)]
    for _ in range(rng.randint(3, 5)):
        parent = leaves.pop(rng.randrange(len(leaves)))
        leaves.extend(node(g, [parent]) for _ in range(rng.randint(2, 3)))
    node(g, leaves)


def parallel_revision(g, rng):
    """Each trajectory contributes its initial draft and its last revision to a judge."""
    candidates = []
    for _ in range(rng.randint(2, 4)):
        draft = node(g)
        revised = draft
        for _ in range(rng.randint(1, 3)):
            revised = node(g, [revised])
        candidates.extend([draft, revised])
    node(g, candidates)


def cumulative_review(g, rng):
    """New proposals consult earlier review checkpoints. The reporter reads the record."""
    record = []
    for _ in range(rng.randint(3, 4)):
        draft = node(g, record)
        for _ in range(rng.randint(1, 3)):
            record.append(node(g, [draft]))
    node(g, record)


def feedback_revision(g, rng):
    """A revision consults the current draft and feedback on it from a panel."""
    draft = node(g)
    for _ in range(rng.randint(2, 4)):
        panel = [node(g, [draft]) for _ in range(rng.randint(1, 3))]
        checked = [node(g, [reply]) if rng.randrange(2) else reply for reply in panel]
        draft = node(g, [draft, *checked])


FAMILIES = {
    "layered-aggregation": layered_aggregation,
    "sparse-neighbor-debate": neighbor_debate,
    "branching-proposal-tree": proposal_tree,
    "parallel-draft-revision": parallel_revision,
    "cumulative-review": cumulative_review,
    "feedback-revision": feedback_revision,
}

DEV_BATCHES = {
    "literature-communication": ("layered-aggregation", "sparse-neighbor-debate", "branching-proposal-tree"),
    "literature-revision": ("parallel-draft-revision", "cumulative-review", "feedback-revision"),
}
