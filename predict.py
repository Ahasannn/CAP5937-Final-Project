"""Hand-built graph features shared by the feature-based regressors, and a CSV writer."""
from collections import Counter
import csv

import networkx as nx

from design import MODELS

def features(row, view, model_pool=MODELS):
    nodes = {n["id"]: n["model"] for n in row["nodes"]}
    if len(nodes) != len(row["nodes"]) or not nodes or set(nodes.values()) - set(model_pool):
        raise ValueError("Supply unique node IDs and a checkpoint supported by this predictor at each node.")
    g = nx.DiGraph()
    g.add_nodes_from(nodes)
    g.add_edges_from(row["edges"])
    if set(g) != set(nodes) or not nx.is_directed_acyclic_graph(g):
        raise ValueError("Edges must connect declared nodes and form a DAG.")
    output = row["output"]
    if output not in nodes or set(nx.ancestors(g, output)) != set(nodes)-{output}:
        raise ValueError("Every node must reach the declared output.")
    features = Counter()
    if view == "mean":
        return {"bias": 1}
    if view in {"readout","full","models"}:
        features["final="+nodes[output]] = 1
    if view == "readout":
        return features
    if view in {"structure","full"}:
        levels = list(nx.topological_generations(g))
        features.update(dict(nodes=len(g),edges=g.number_of_edges(),depth=len(levels),
                             width=max(map(len,levels)),roots=len(levels[0]),
                             max_fanin=max(d for _,d in g.in_degree()),
                             max_fanout=max(d for _,d in g.out_degree()),
                             shortcuts=len(g.edges)-len(nx.transitive_reduction(g).edges)))
    if view in {"full","models"}:
        for model in nodes.values():
            features["count="+model] += 1
    if view == "full":
        for n, model in nodes.items():
            if not g.in_degree(n):
                features["root="+model] += 1
            if n in g.pred[output]:
                features["adviser="+model] += 1
        for a,b in g.edges:
            features["link="+nodes[a]+">"+nodes[b]] += 1
    return features

def write_csv(path, rows):
    with path.open("w",newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
