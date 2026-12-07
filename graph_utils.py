"""Graph-only construction, validation and representations shared by the generator, measurement and model code."""
import hashlib
import io
import json
import random
import subprocess
from collections import Counter, defaultdict

import networkx as nx

from design import LAYERS, MODELS, draw

SEED=59371211


def read_jsonl(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def graph_catalog(base):
    pool=list(dict.fromkeys(n["model"] for g in base for n in g["nodes"]))
    seen=defaultdict(list)
    def add_if_new(g):
        key=len(g),len(g.edges),tuple(sorted((g.in_degree(n),g.out_degree(n)) for n in g))
        if any(nx.is_isomorphic(g,h) for h in seen[key]): return False
        seen[key].append(g)
        return True
    shapes=set()
    for row in base:
        if row["shape"] in shapes: continue
        shapes.add(row["shape"])
        assert add_if_new(nx.DiGraph(row["edges"]))
    rows=[{k:v for k,v in g.items() if k!="measurements"} for g in base if g["split"]=="train"]
    rng=random.Random(SEED)
    finals=[pool*3,(MODELS*5)[:24],(MODELS*5)[:24]]
    for x in finals:rng.shuffle(x)
    j=0
    for family,widths in LAYERS.items():
        for i in range(3):
            for attempt in range(12000):
                widths_i=rng.choice(widths)
                if attempt>100: widths_i=(*widths_i[:-1],1,1)
                g=draw(widths_i,rng)
                if add_if_new(g):break
            else:raise ValueError(f"Could not produce new {family}")
            shape=f"fresh-{family}-{i+1:02d}"
            placements=set()
            for variant,allowed,last in zip(("mixed","a","b"),(pool,MODELS,MODELS),finals):
                while True:
                    ids=tuple([rng.choice(allowed) for _ in range(len(g)-1)]+[last[j]])
                    if ids not in placements and (variant!="mixed" or set(ids)-set(MODELS)):break
                placements.add(ids)
                nodes=[dict(id=f"n{k}",model=model,role="decide" if k==len(g)-1 else "review" if g.in_degree(k) else "propose") for k,model in enumerate(ids)]
                rows.append(dict(id=f"{shape}-{variant}",shape=shape,family=family,split="test",nodes=nodes,
                                 edges=[[f"n{a}",f"n{b}"] for a,b in sorted(g.edges)],output=nodes[-1]["id"]))
            j+=1
    assert len(rows)==360
    return rows


def validate_shapes(graphs):
    placements = defaultdict(list)
    buckets = defaultdict(list)
    for row in graphs:
        placements[row["shape"]].append(row)
    for shape, rows in placements.items():
        base = rows[0]
        graph = nx.DiGraph()
        graph.add_nodes_from(n["id"] for n in base["nodes"])
        graph.add_edges_from(base["edges"])
        assert nx.is_directed_acyclic_graph(graph)
        assert set(nx.ancestors(graph, base["output"])) == set(graph) - {base["output"]}
        assert len(rows) == 3
        assert len({tuple(n["model"] for n in row["nodes"]) for row in rows}) == 3
        for row in rows:
            assert all(row[key] == base[key] for key in ("family", "split", "edges", "output"))
            assert [n["id"] for n in row["nodes"]] == [n["id"] for n in base["nodes"]]
        key = len(graph), graph.number_of_edges(), tuple(sorted((graph.in_degree(v), graph.out_degree(v)) for v in graph))
        bucket = buckets[key]
        if any(nx.is_isomorphic(graph, other) for other in bucket):
            raise ValueError(f"Duplicate directed wiring at {shape}")
        bucket.append(graph)


def wl_features(row,depth):
    g=nx.DiGraph();g.add_nodes_from(n["id"] for n in row["nodes"]);g.add_edges_from(row["edges"])
    labels={n["id"]:n["model"]+"|"+("final" if n["id"]==row["output"] else "root" if not g.in_degree(n["id"]) else "review") for n in row["nodes"]}
    counts=Counter(labels.values())
    for _ in range(depth):
        labels={n:hashlib.sha256(json.dumps([labels[n],sorted(labels[p] for p in g.predecessors(n)),
                       sorted(labels[c] for c in g.successors(n))]).encode()).hexdigest() for n in g}
        counts.update(labels.values())
    return counts


def drawing(row):
    from PIL import Image
    colors = {"propose": "#2e8479", "review": "#deebed", "decide": "#e4a94e"}
    nodes = [f'{n["id"]} [fillcolor="{colors[n["role"]]}"];' for n in row["nodes"]]
    edges = [f"{a}->{b};" for a, b in row["edges"]]
    source = ('digraph { graph [rankdir=TB,bgcolor=white,margin=0.035,nodesep=0.14,ranksep=0.2,dpi=260];'
              'node [shape=circle,width=0.14,fixedsize=true,label="",style=filled,color="#315663",penwidth=1.1];'
              'edge [arrowsize=0.44,color="#436273",penwidth=1.05];' + "".join(nodes + edges) + "}")
    png = subprocess.run(["dot", "-Tpng"], input=source.encode(), capture_output=True, check=True).stdout
    fg = Image.open(io.BytesIO(png)).convert("RGBA")
    white = Image.new("RGBA", fg.size, "white")
    return Image.alpha_composite(white, fg).convert("RGB")
