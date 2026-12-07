"""Check a measured run against its raw GPU responses and regrade every final answer.

For every graph and question, the audit rebuilds each node's prompt from its predecessors' recorded replies,
checks it against the stored response, regrades the output node's answer and recomputes the graph's label.
"""
from collections import Counter, defaultdict
import gzip
import json
import sqlite3

from collect import digest, node_prompt
from design import ROOT
from grading import grade

def audit(panel, graphs, items, *, label_panel=None):
    label_panel = label_panel or panel
    folder=ROOT/"results/runs"/panel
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
            correct=grade(q,obs["answer"])[1]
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
    counts=dict(configurations=len(graphs),questions=len(items),graph_question_pairs=len(visited),
                logical_calls=logical,unique_gpu_responses=len(used))
    return labels,counts
