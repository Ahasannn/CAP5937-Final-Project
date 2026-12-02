"""Verify raw logical calls against GPU responses and join measurements to the DAG catalog."""
from collections import Counter, defaultdict
import gzip
import json
import sqlite3

import networkx as nx
from collect import ARENA, MAIN_GRAPHS, benchmark_items, digest, node_prompt, read_graphs
from design import MODELS, ROOT
from arena_revisited.evaluation import _grade
from arena_revisited.cli import load

def audit_shapes(rows):
    buckets=defaultdict(list)
    ids=set()
    pairs=defaultdict(list)
    for r in rows:
        assert r["id"] not in ids
        ids.add(r["id"])
        pairs[r["shape"]].append(r)
    for pair in pairs.values():
        a,b=pair
        assert a["edges"]==b["edges"] and a["split"]==b["split"]
        assert [n["id"] for n in a["nodes"]]==[n["id"] for n in b["nodes"]]
        assert all(x["model"]!=y["model"] for x,y in zip(a["nodes"],b["nodes"]))
        assert all(n["model"] in MODELS for r in pair for n in r["nodes"])
        g=nx.DiGraph(a["edges"])
        assert set(g)=={n["id"] for n in a["nodes"]} and len(g.edges)==len(a["edges"])
        assert nx.is_directed_acyclic_graph(g) and len(nx.ancestors(g,a["output"]))==len(g)-1
        bucket=buckets[(len(g),len(g.edges))]
        assert not any(nx.is_isomorphic(g,previous) for previous in bucket)
        bucket.append(g)
    assert len(pairs)>=100

def audit(panel, graphs, items, *, label_panel=None):
    label_panel = label_panel or panel
    folder=ROOT/"results"/panel
    meta=json.loads((folder/"settings.json").read_text())
    assert digest(json.dumps(graphs,sort_keys=True))==meta["graphs_sha256"]
    assert digest(json.dumps(items,sort_keys=True))==meta["items_sha256"]
    lookup={r["id"]:r for r in graphs}
    questions={r["id"]:r for r in items}
    db=sqlite3.connect(folder/"calls.sqlite")
    calls={}
    for key,model,prompt,text,n_in,n_out in db.execute("select * from replies"):
        assert key==digest(model+"\0"+prompt) and n_in>0 and 0<n_out<=meta["max_new_tokens"]
        calls[key]=(model,prompt,text,n_out)
    parents=defaultdict(list)
    for g in graphs:
        for a,b in g["edges"]:
            parents[g["id"],b].append(a)
    scores=Counter()
    tokens=Counter()
    used=set()
    visited=set()
    logical=0
    with gzip.open(folder/"observations.jsonl.gz","rt") as stream:
        for line in stream:
            obs=json.loads(line)
            gid,qid=obs["graph"],obs["item"]
            q,g=questions[qid],lookup[gid]
            assert (gid,qid) not in visited
            visited.add((gid,qid))
            messages={}
            assert len(obs["calls"])==len(g["nodes"])
            for key,n in zip(obs["calls"],g["nodes"]):
                model,prompt,text,n_out=calls[key]
                ps=parents[gid,n["id"]]
                assert model==n["model"] and prompt==node_prompt(q["prompt"],[messages[p] for p in ps])
                messages[n["id"]]=text
                tokens[gid]+=n_out
                used.add(key)
                logical+=1
            assert obs["answer"]==messages[g["output"]]
            correct=_grade(q,obs["answer"])[1]
            assert correct==obs["correct"]
            scores[gid]+=correct
    assert len(visited)==len(items)*len(graphs) and used==set(calls)
    labels=list(map(json.loads,(folder/"labels.jsonl").read_text().splitlines()))
    assert len(labels)==len(graphs) and {r["graph"] for r in labels}==set(lookup)
    for row in labels:
        gid=row["graph"]
        assert (row["panel"],row["shape"],row["split"])==(label_panel,lookup[gid]["shape"],lookup[gid]["split"])
        assert row["correct"]==scores[gid] and row["items"]==len(items)
        assert row["accuracy"]==scores[gid]/len(items) and row["output_tokens_per_item"]==tokens[gid]/len(items)
        if label_panel=="main":
            _,score=load(folder/f"cap5937-{gid}.json")
            assert score["correct"]==scores[gid] and score["calls"]==len(items)*len(lookup[gid]["nodes"])
    counts=dict(configurations=len(graphs),questions=len(items),graph_question_pairs=len(visited),
                logical_calls=logical,unique_gpu_responses=len(used))
    return labels,counts

if __name__=="__main__":
    rows=read_graphs()
    audit_shapes(rows)
    joined={r["id"]:r|{"measurements":{}} for r in rows}
    totals={}
    for panel,selected,questions in [
        ("dev",rows,json.loads((ARENA/"benchmarks/composition-main/composition-main-dev-r2.json").read_text())),
        ("field",[g for g in rows if g["split"]=="test"],json.loads((ROOT/"data/field-questions.json").read_text())),
        ("main",[g for g in rows if g["id"] in MAIN_GRAPHS],benchmark_items("composition-main")),
    ]:
        labels,totals[panel]=audit(panel,selected,questions)
        for label in labels:
            joined[label["graph"]]["measurements"][panel]={k:label[k] for k in ("items","correct","accuracy","output_tokens_per_item")}
    (ROOT/"data/measured-graphs.jsonl").write_text("".join(json.dumps(r)+"\n" for r in joined.values()))
    (ROOT/"results/trace-audit.json").write_text(json.dumps(totals,indent=2)+"\n")
    print(json.dumps(totals,indent=2))
