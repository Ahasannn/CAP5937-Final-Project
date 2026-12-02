"""Export a full MoMArena-scored graph trace from a measured Main configuration."""
import argparse
import gzip
import json
import sqlite3
from collections import defaultdict
from pathlib import Path

from arena_measure import DATA, LEADERBOARD_PANELS, panel_dir
from arena_graph_utils import read_jsonl
from arena_revisited.evaluation import score


def export(gid, destination):
    graphs={g["id"]:g for g in read_jsonl(DATA/"dataset.jsonl")}
    if gid not in graphs:
        raise ValueError("Choose a configuration measured on all 448 Main questions")
    graph=graphs[gid]
    panel = next((name for name, graphs in LEADERBOARD_PANELS.items() if gid in graphs), None)
    if panel:
        labels = panel_dir(panel) / "labels.jsonl"
        if not (panel_dir(panel) / "audit.json").is_file():
            raise ValueError(f"Run and audit {panel} first")
        main = next(row for row in read_jsonl(labels) if row["graph"] == gid)
    else:
        main = graph["measurements"].get("main")
        if main is None:
            raise ValueError("Choose a configuration measured on all 448 Main questions")
        panel = "main" if graph["placement"] == "mixed" else "main-placement"
    folder=panel_dir(panel)
    parents=defaultdict(list)
    indices={n["id"]:i for i,n in enumerate(graph["nodes"])}
    for a,b in graph["edges"]:
        parents[b].append(indices[a])
    rows=[]
    with sqlite3.connect(f"file:{folder/'calls.sqlite'}?mode=ro",uri=True) as db, gzip.open(folder/"observations.jsonl.gz","rt") as stream:
        for row in map(json.loads,stream):
            if row["graph"]!=gid:
                continue
            calls=[]
            for i,(node,key) in enumerate(zip(graph["nodes"],row["calls"],strict=True)):
                model,prompt,text,nin,nout=db.execute(
                    "select model,prompt,text,input_tokens,output_tokens from replies where key=?", (key,)).fetchone()
                assert model==node["model"]
                calls.append(dict(id=i,model=model,prompt=prompt,text=text,input_tokens=nin,output_tokens=nout,
                                  after=parents[node["id"]],node=node["id"]))
            rows.append(dict(item=row["item"],answer=row["answer"],calls=calls))
    artifact=dict(schema=1,benchmark="composition-main",name=f"CAP5937 · {gid}",
                  recipe="RTX 3090, BF16 greedy, 16 tokens per node. Plurality review with stable parent-order ties.",
                  workflow=graph["family"],graph={k:graph[k] for k in ("nodes","edges")},
                  members=sorted({n["model"] for n in graph["nodes"]}),rows=rows)
    result=score(artifact)
    assert result["correct"] == main["correct"] and result["items"] == main["items"] == 448
    destination.write_text(json.dumps(artifact,ensure_ascii=False)+"\n")
    print(gid,result["correct"],"/",result["items"])


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("graph")
    p.add_argument("output",type=Path)
    args=p.parse_args()
    export(args.graph,args.output)
