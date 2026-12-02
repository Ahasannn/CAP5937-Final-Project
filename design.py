"""Generate non-isomorphic collaboration DAGs and counterbalanced model placements."""
import json
import random
from collections import defaultdict
from pathlib import Path

import networkx as nx

ROOT = Path(__file__).resolve().parent
MODELS = [
    "Qwen/Qwen2.5-0.5B-Instruct@7ae557604adf67be50417f59c2c2f167def9a775",
    "Qwen/Qwen3-0.6B@c1899de289a04d12100db370d81485cdf75e47ca",
    "unsloth/Llama-3.2-1B-Instruct@5a8abab4a5d6f164389b1079fb721cfab8d7126c",
    "HuggingFaceTB/SmolLM2-1.7B-Instruct@31b70e2e869a7173562077fd711b654946d38674",
    "Qwen/Qwen3-1.7B@70d244cc86ccca08cf5af4e1e306ecf908b1ad5e",
]

# Layers are proposal, exchange/review, and final adjudication rounds.
LAYERS = {
    "review-chain": [(1,) * k for k in range(4, 9)],
    "parallel-synthesis": [(k, 1, 1) for k in range(2, 7)],
    "fork-join": [(1, k, 1) for k in range(2, 7)] + [(1, k, 1, 1) for k in range(2, 5)],
    "two-panel-debate": [(k, k, 1) for k in range(2, 5)],
    "plan-debate-review": [(1, a, b, 1) for a in (2, 3) for b in (2, 3)],
    "evidence-funnel": [(a, b, 1, 1) for a in (3, 4, 5) for b in (2, 3)],
    "cross-examination": [(2, a, b, 1) for a in (2, 3) for b in (2, 3)],
    "two-stage-refinement": [(1, a, 1, b, 1) for a in (2, 3) for b in (2, 3)],
}

def draw(widths, rng, shortcuts=True):
    layers = []
    g = nx.DiGraph()
    for width in widths:
        layer = list(range(len(g), len(g) + width))
        g.add_nodes_from(layer)
        if layers:
            before = layers[-1]
            for a in before:
                g.add_edge(a, rng.choice(layer))
            for b in layer:
                if not g.in_degree(b):
                    g.add_edge(rng.choice(before), b)
            for a in before:
                for b in layer:
                    if rng.random() < .4:
                        g.add_edge(a, b)
            if shortcuts:
                for earlier in layers[:-1]:
                    for a in earlier:
                        for b in layer:
                            if rng.random() < .22:
                                g.add_edge(a, b)
        layers.append(layer)
    return g

def generate():
    rng = random.Random(5937)
    buckets = defaultdict(list)
    catalogue = []
    for family_index, (family, widths) in enumerate(LAYERS.items()):
        held_out = {1 + family_index % 4, 5 + (family_index + 2) % 5, 10 + (family_index + 4) % 5}
        for i in range(15):
            for attempt in range(10000):
                g = draw(widths[(i + attempt // 30) % len(widths)], rng, shortcuts=i != 0 or attempt > 0)
                key = len(g), len(g.edges), tuple(sorted((g.in_degree(n), g.out_degree(n)) for n in g))
                if all(not nx.is_isomorphic(g, seen) for seen in buckets[key]):
                    buckets[key].append(g)
                    break
            else:
                raise ValueError(f"exhausted designs for {family}")
            assert nx.is_directed_acyclic_graph(g) and len(nx.ancestors(g, len(g)-1)) == len(g)-1
            shape = f"{family}-{i+1:02d}"
            split = "test" if i in held_out else "train"
            placement = [j % 5 for j in range(len(g))]
            rng.shuffle(placement)
            # Rotate the readout identity over designs; every paired node changes model.
            offsets = [(i - placement[-1]) % 5, (i + 2 - placement[-1]) % 5]
            for v, offset in enumerate(offsets):
                nodes = [dict(id=f"n{n}", model=MODELS[(placement[n]+offset)%5],
                              role="decide" if n == len(g)-1 else "review" if g.in_degree(n) else "propose")
                         for n in g]
                catalogue.append(dict(id=f"{shape}-{'ab'[v]}", shape=shape, family=family, split=split,
                                      nodes=nodes, edges=[[f"n{a}", f"n{b}"] for a,b in sorted(g.edges)],
                                      output=nodes[-1]["id"]))
    return catalogue

if __name__ == "__main__":
    rows = generate()
    (ROOT/"data/topologies.jsonl").write_text("".join(json.dumps(r)+"\n" for r in rows))
    print(f"{len(rows)//2} unique DAGs; {len(rows)} assigned collaboration graphs")
