"""Export graph-level MoMArena targets with trace-checked item-level evidence."""
import gzip
import hashlib
import io
import json
from collections import Counter, defaultdict

import networkx as nx

from arena_literature import DEV_BATCHES
from arena_measure import DATA, EXTRA, SPLITS, inputs, panel_dir
from arena_placements import execution_graph, signature
from assemble import audit
from arena_graph_utils import read_jsonl


def validate(graphs):
    ids={g["id"] for g in graphs}
    assert len(ids)==len(graphs)
    logical=defaultdict(list)
    execution_groups={}
    buckets=defaultdict(list)
    labeled_buckets=defaultdict(list)
    same_model=nx.algorithms.isomorphism.categorical_node_match("model",None)
    for row in graphs:
        logical[row["shape"]].append(row)
        dag=nx.DiGraph(row["edges"])
        assert [n["id"] for n in row["nodes"]]==list(dict.fromkeys(n["id"] for n in row["nodes"]))
        assert len(dag)==len(row["nodes"]) and nx.is_directed_acyclic_graph(dag)
        assert set(nx.ancestors(dag,row["output"]))==set(dag)-{row["output"]}
        if row["placement"]=="committee":
            flat=execution_graph(row["logical_graph"])
            assert all(row[k]==flat[k] for k in flat)
        if row["placement"]=="uniform":
            assert len({n["model"] for n in row["nodes"]})==1
        shape=row["execution_shape"]
        node_models={n["id"]:n["model"] for n in row["nodes"]}
        nx.set_node_attributes(dag,node_models,"model")
        model_key=shape,tuple(sorted(Counter(node_models.values()).items()))
        if any(nx.is_isomorphic(dag,other,node_match=same_model) for other in labeled_buckets[model_key]):
            raise ValueError(f"Duplicate model-labelled graph at {row['id']}")
        labeled_buckets[model_key].append(dag)
        if shape in execution_groups:
            previous=execution_groups[shape]
            assert previous["edges"]==row["edges"] and previous["output"]==row["output"]
        else:
            bucket=buckets[signature(dag)]
            assert all(not nx.is_isomorphic(other,dag) for other in bucket)
            bucket.append(dag)
            execution_groups[shape]=row
    for rows in logical.values():
        assert len({g["split"] for g in rows})==1
        assert Counter(g["placement"] for g in rows)=={"small":2,"mixed":1,"uniform":8,"committee":1}
        assert len({g["nodes"][0]["model"] for g in rows if g["placement"]=="uniform"})==8
        mixed=next(g for g in rows if g["placement"]=="mixed")
        spec=next(g["logical_graph"] for g in rows if g["placement"]=="committee")
        assert spec["edges"]==mixed["edges"] and spec["output"]==mixed["output"]
    return len(logical),len(execution_groups)


def save_rows(path, rows):
    path.write_text("".join(json.dumps(row)+"\n" for row in rows))


def build():
    graphs=read_jsonl(DATA/"graphs.jsonl")
    logical,physical=validate(graphs)
    scores={};counts={};items=[];seen_items=set()
    totals=Counter()
    temp=DATA/"item-outcomes.tmp"
    with (temp.open("wb") as raw, gzip.GzipFile(filename="",fileobj=raw,mode="wb",mtime=0) as packed,
          io.TextIOWrapper(packed,encoding="utf-8") as output):
        for batch in ("dev",*EXTRA,"main","main-placement",*DEV_BATCHES):
            panel="main" if batch in ("main","main-placement") else "dev"
            selected,workload=inputs(batch)
            measured,counts[batch]=audit(panel_dir(batch).name,selected,workload)
            for score in measured:
                key=score["graph"],panel
                assert key not in scores
                scores[key]={k:score[k] for k in ("items","correct","accuracy","output_tokens_per_item")}
            if batch in SPLITS:
                for q in workload:
                    assert q["id"] not in seen_items
                    seen_items.add(q["id"])
                    items.append(dict(item=q["id"],panel=panel,source=q["source"],subject=q["subject"]))
            with gzip.open(panel_dir(batch)/"observations.jsonl.gz","rt") as stream:
                for row in map(json.loads,stream):
                    output.write(json.dumps(dict(panel=panel,graph=row["graph"],item=row["item"],correct=int(row["correct"])))+"\n")
                    totals[panel]+=1
    rows=[g|{"measurements":{p:scores[g["id"],p] for p in SPLITS if (g["id"],p) in scores}} for g in graphs]
    assert all("dev" in g["measurements"] for g in rows)
    temp.replace(DATA/"item-outcomes.jsonl.gz")
    save_rows(DATA/"dataset.jsonl",rows)
    save_rows(DATA/"items.jsonl",items)
    manifest=dict(target="fraction of questions answered correctly by the output node on the specified question set",
                  logical_shapes=logical,execution_shapes=physical,families=len({g["family"] for g in graphs}),
                  configurations=len(graphs),distinct_model_labelled_graphs=len(graphs),placements=dict(Counter(g["placement"] for g in graphs)),
                  configurations_by_split=dict(Counter(g["split"] for g in graphs)),
                  item_outcomes=sum(totals.values()),outcomes_by_workload=dict(totals),collection_batches=counts,
                  upstream_sha256={p:v[1] for p,v in SPLITS.items()},
                  files_sha256={name:hashlib.sha256((DATA/name).read_bytes()).hexdigest()
                                for name in ("graphs.jsonl","dataset.jsonl","items.jsonl","item-outcomes.jsonl.gz")})
    (DATA/"manifest.json").write_text(json.dumps(manifest,indent=2)+"\n")
    print(json.dumps(manifest,indent=2))


if __name__=="__main__":
    build()
