"""Represent a collaboration node as one or more explicit LLM calls."""
import random
from collections import defaultdict

import networkx as nx

from model_pool import POOL

SEED=5937711


def execution_graph(spec):
    """A multi-model node fans out to members and emits one combiner model's review."""
    if not any("models" in n for n in spec["nodes"]):
        return {k:spec[k] for k in ("nodes","edges","output")}
    ids=[n["id"] for n in spec["nodes"]]
    if len(set(ids))!=len(ids):
        raise ValueError("Logical node IDs must be unique")
    graph=nx.DiGraph()
    graph.add_nodes_from(ids); graph.add_edges_from(spec["edges"])
    if set(graph)!=set(ids) or graph.number_of_edges()!=len(spec["edges"]) or not nx.is_directed_acyclic_graph(graph):
        raise ValueError("Supply a directed acyclic graph with declared nodes and unique edges")
    if spec["output"] not in graph or set(nx.ancestors(graph,spec["output"]))!=set(ids)-{spec["output"]}:
        raise ValueError("Each logical node must reach the output")
    lookup={n["id"]:n for n in spec["nodes"]}
    reps={}; nodes=[]; edges=[]
    def call(model, parents):
        uid=f"n{len(nodes)}"
        nodes.append(dict(id=uid,model=model,role="review" if parents else "propose"))
        edges.extend([[p,uid] for p in parents])
        return uid
    # Use the declared node order whenever it already respects dependencies.
    positions={uid:i for i,uid in enumerate(ids)}
    for uid in nx.lexicographical_topological_sort(graph,key=positions.get):
        n=lookup[uid]
        members=n.get("models",[n.get("model")])
        if not isinstance(members,list) or not members or not all(isinstance(m,str) and m for m in members):
            raise ValueError("Each logical node needs a nonempty list of model IDs")
        if "model" in n and "models" in n:
            raise ValueError("Choose model or models for each node")
        parents=[reps[p] for p in graph.predecessors(uid)]
        outputs=[call(model,parents) for model in members]
        reps[uid]=outputs[0] if len(outputs)==1 else call(n.get("combiner",members[0]),outputs)
    sink=reps[spec["output"]]
    next(n for n in nodes if n["id"]==sink)["role"]="decide"
    return dict(nodes=nodes,edges=edges,output=sink)


def signature(g):
    return len(g),g.number_of_edges(),tuple(sorted((g.in_degree(n),g.out_degree(n)) for n in g))


def add_placements(core, reserved=(), seed=SEED):
    rng=random.Random(seed)
    representatives=[g for g in core if g["id"].endswith("-mixed")]
    buckets=defaultdict(list)
    for g in [*reserved, *representatives]:
        dag=nx.DiGraph(g["edges"])
        buckets[signature(dag)].append(dag)
    assignments=[]
    for g in representatives:
        for i,model in enumerate(POOL):
            nodes=[n|{"model":model} for n in g["nodes"]]
            assignments.append(g|dict(id=f'{g["shape"]}-uniform-{i+1}',nodes=nodes,placement="uniform",
                                      execution_shape=g["shape"]))
        for _ in range(1000):
            committee_nodes=set(rng.sample([n["id"] for n in g["nodes"]],rng.choice([1,2,2,3])))
            logical=[]
            for node in g["nodes"]:
                model=node["model"]
                members=[model]
                if node["id"] in committee_nodes:
                    members+=rng.sample([m for m in POOL if m!=model],rng.choice([1,2]))
                n=dict(id=node["id"],models=members)
                if len(members)>1:
                    n["combiner"]=model
                logical.append(n)
            spec=dict(nodes=logical,edges=g["edges"],output=g["output"])
            flat=execution_graph(spec)
            dag=nx.DiGraph(flat["edges"])
            bucket=buckets[signature(dag)]
            if all(not nx.is_isomorphic(dag,other) for other in bucket):
                bucket.append(dag)
                break
        else:
            raise ValueError(f'No novel committee wiring for {g["shape"]}')
        gid=g["shape"]+"-committee"
        assignments.append(g|flat|dict(id=gid,placement="committee",logical_graph=spec,execution_shape=gid))
    return assignments


def enrich(graph):
    if "placement" in graph:
        return graph
    kind="mixed" if graph["id"].endswith("-mixed") else "small"
    return graph|dict(placement=kind,execution_shape=graph["shape"])
