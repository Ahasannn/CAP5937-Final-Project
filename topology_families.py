"""Build the second course panel from eight explicit collaboration motifs."""
import itertools
import json
import random
from collections import defaultdict

import networkx as nx

from arena_graph_utils import read_jsonl
from design import MODELS, ROOT

DATA = ROOT/"data/course"
from mixed import LARGER, POOL

SEED = 5937240
CATALOG = DATA / "additional-graphs.jsonl"


def node(graph, parents=()):
    index = len(graph)
    graph.add_node(index)
    graph.add_edges_from((p, index) for p in parents)
    return index


def tournament(g, rng):
    """Pairs of proposals advance through a single-elimination bracket with byes."""
    current = [node(g) for _ in range(rng.randint(5, 12))]
    while len(current) > 1:
        rng.shuffle(current)
        current = [node(g, current[i:i+2]) if len(current[i:i+2]) == 2 else current[i]
                   for i in range(0, len(current), 2)]


def delegation_tree(g, rng):
    """A coordinator delegates to leads. Each lead's workers report to a branch reviewer."""
    coordinator = node(g)
    leads = [node(g, [coordinator]) for _ in range(rng.randint(2, 4))]
    reports = []
    for lead in leads:
        workers = [node(g, [lead]) for _ in range(rng.randint(1, 4))]
        reports.append(node(g, workers))
    node(g, reports)


def rotating_peers(g, rng):
    """Panel members read their prior answer and a rotating neighbor at each round."""
    width = rng.randint(3, 6)
    current = [node(g) for _ in range(width)]
    for _ in range(rng.randint(2, 4)):
        offset = rng.randrange(1, width)
        current = [node(g, [current[i], current[(i+offset) % width]]) for i in range(width)]
    node(g, current)


def blackboard(g, rng):
    """At each round, independent contributors and the last shared summary feed a new summary."""
    summary = node(g)
    for _ in range(rng.randint(2, 4)):
        updates = [node(g, [summary]) for _ in range(rng.randint(2, 5))]
        summary = node(g, [summary, *updates])


def relay_lanes(g, rng):
    """Two parallel relay teams exchange one directional handoff per stage."""
    a, b = node(g), node(g)
    for _ in range(rng.randint(3, 7)):
        if rng.randrange(2):
            a, b = node(g, [a]), node(g, [a, b])
        else:
            a, b = node(g, [a, b]), node(g, [b])
    node(g, [a, b])


def specialist_relays(g, rng):
    """Independent chains of unequal length submit their last reply to one adjudicator."""
    ends = []
    for _ in range(rng.randint(3, 5)):
        end = node(g)
        for _ in range(rng.randint(0, 4)):
            end = node(g, [end])
        ends.append(end)
    node(g, ends)


def wavefront(g, rng):
    """A ragged grid passes replies from the previous row and the left neighbor."""
    widths = sorted((rng.randint(2, 6) for _ in range(rng.randint(3, 5))), reverse=True)
    prior = []
    boundary = []
    for width in widths:
        if len(prior) > width:
            boundary.append(prior[-1])
        row = []
        for j in range(width):
            parents = ([prior[j]] if prior else []) + (row[-1:] if row else [])
            row.append(node(g, parents))
        prior = row
    node(g, [*boundary, prior[-1]])


def shared_committees(g, rng):
    """Each proposal serves on two or more overlapping committees before a council vote."""
    roots = [node(g) for _ in range(rng.randint(4, 7))]
    panels = [set() for _ in range(rng.randint(3, 5))]
    for root in roots:
        for panel in rng.sample(panels, 2):
            panel.add(root)
    for panel in panels:
        if len(panel) < 2:
            panel.update(rng.sample(sorted(set(roots) - panel), 2 - len(panel)))
    reports = [node(g, sorted(panel)) for panel in panels]
    node(g, reports)


FAMILIES = {
    "elimination-bracket": tournament,
    "delegation-tree": delegation_tree,
    "rotating-peer-panel": rotating_peers,
    "shared-blackboard": blackboard,
    "two-lane-relay": relay_lanes,
    "specialist-relays": specialist_relays,
    "wavefront-grid": wavefront,
    "overlapping-committees": shared_committees,
}


def signature(g):
    return len(g), g.number_of_edges(), tuple(sorted((g.in_degree(n), g.out_degree(n)) for n in g))


def additional_designs(prior, families=FAMILIES, seed=SEED):
    rng = random.Random(seed)
    buckets = defaultdict(list)
    existing = {}
    for row in prior:
        existing.setdefault(row.get("execution_shape", row["shape"]), row)
    for row in existing.values():
        g = nx.DiGraph(row["edges"])
        buckets[signature(g)].append(g)
    outputs = {}
    for split, count in (("train", 12 * len(families)), ("test", 3 * len(families))):
        for variant, pool in (("a", MODELS), ("b", MODELS), ("mixed", POOL)):
            finals = list(itertools.islice(itertools.cycle(pool), count))
            rng.shuffle(finals)
            outputs[split, variant] = iter(finals)
    rows = []
    for family, generator in families.items():
        held = set(rng.sample(range(15), 3))
        for index in range(15):
            for _ in range(10000):
                g = nx.DiGraph()
                generator(g, rng)
                key = signature(g)
                if all(not nx.is_isomorphic(g, other) for other in buckets[key]):
                    break
            else:
                raise ValueError(f"Could not find a distinct shape for {family}")
            buckets[key].append(g)
            sink = len(g) - 1
            assert all(a < b for a, b in g.edges)
            assert len(nx.ancestors(g, sink)) == sink
            shape = f"{family}-{index+1:02d}"
            split = "test" if index in held else "train"
            placements = set()
            for variant, pool in (("a", MODELS), ("b", MODELS), ("mixed", POOL)):
                last = next(outputs[split, variant])
                while True:
                    placement = tuple(rng.choices(pool, k=sink) + [last])
                    if placement not in placements and (variant != "mixed" or set(placement).intersection(LARGER)):
                        break
                placements.add(placement)
                nodes = [dict(id=f"n{i}", model=m, role="decide" if i == sink else
                              "review" if g.in_degree(i) else "propose") for i, m in enumerate(placement)]
                rows.append(dict(id=f"{shape}-{variant}", shape=shape, family=family, split=split, nodes=nodes,
                                 edges=[[f"n{a}", f"n{b}"] for a, b in sorted(g.edges)], output=f"n{sink}"))
    return rows


def build():
    rows = additional_designs(read_jsonl(DATA / "base-designs.jsonl") + read_jsonl(DATA / "graphs.jsonl"))
    CATALOG.write_text("".join(json.dumps(row) + "\n" for row in rows))
    print(f"{len(rows)//3} new shapes across {len(FAMILIES)} families")


if __name__ == "__main__":
    build()
