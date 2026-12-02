"""Summarize measured changes across graphs while every node uses the same checkpoint."""
import gzip
import json
from collections import defaultdict

import matplotlib.pyplot as plt
import numpy as np

from arena_atlas import MODEL_NAMES
from arena_measure import DATA
from mixed import POOL
from predict import write_csv


def summarize():
    graphs=list(map(json.loads,(DATA/"dataset.jsonl").read_text().splitlines()))
    shapes={g["shape"] for g in graphs}
    outputs=defaultdict(dict)
    uniform={g["id"]:g for g in graphs if g["placement"]=="uniform"}
    main_example=defaultdict(dict)
    with gzip.open(DATA/"item-outcomes.jsonl.gz","rt") as stream:
        for r in map(json.loads,stream):
            if r["panel"]=="dev" and r["graph"] in uniform:
                outputs[r["graph"]][r["item"]]=r["correct"]
            if r["panel"]=="main" and r["graph"].startswith("fresh-fork-join-01-"):
                main_example[r["graph"]][r["item"]]=r["correct"]
    summary=[]
    fig,ax=plt.subplots(figsize=(7.2,3.6))
    for i,model in enumerate(POOL):
        group=[g for g in uniform.values() if g["nodes"][0]["model"]==model]
        assert len(group)==len(shapes) and {g["shape"] for g in group}==shapes
        counts=[g["measurements"]["dev"]["correct"] for g in group]
        patterns={tuple(v for k,v in sorted(outputs[g["id"]].items())) for g in group}
        summary.append(dict(model=model,shapes=len(group),questions=56,min_correct=min(counts),
                            median_correct=float(np.median(counts)),max_correct=max(counts),distinct_outcome_patterns=len(patterns)))
        ax.plot([min(counts),max(counts)],[i,i],color="#729ca1",lw=4,solid_capstyle="round")
        ax.scatter([np.median(counts)],[i],color="#174e5c",s=32,zorder=3)
    ax.set_yticks(range(8),MODEL_NAMES);ax.invert_yaxis()
    ax.set_xlabel(f"Correct answers out of 56 across {len(shapes)} graph structures")
    ax.spines[["top","right"]].set_visible(False);fig.tight_layout()
    fig.savefig(DATA/"uniform-wiring.png",dpi=180);plt.close(fig)
    write_csv(DATA/"uniform-wiring.csv",summary)
    baseline=main_example["fresh-fork-join-01-mixed"]
    assert len(baseline)==448 and len(main_example)==12
    controls=[]
    for gid,items in main_example.items():
        assert baseline.keys()==items.keys()
        controls.append(dict(graph=gid,items=len(items),correct=sum(items.values()),
                             gained_against_mixed=sum(items[q] and not baseline[q] for q in items),
                             lost_against_mixed=sum(baseline[q] and not items[q] for q in items)))
    write_csv(DATA/"main-placement-controls.csv",sorted(controls,key=lambda r:r["graph"]))


if __name__=="__main__":
    summarize()
