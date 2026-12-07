"""Render the execution graphs and their measured accuracy."""
import json
import subprocess
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor

import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages

from design import ROOT
from model_pool import POOL
from graph_utils import drawing
from literature_families import FAMILIES as LITERATURE

DATA=ROOT/"data/collab-graphs"
MODEL_NAMES=("Qwen2.5 0.5B","Qwen3 0.6B","Llama 3.2 1B","SmolLM2 1.7B","Qwen3 1.7B","Qwen3 4B","OLMoE 1B active","Llama 3.1 8B")


def committee_example(row):
    spec=row["logical_graph"]
    colors=dict(propose="#cbe5e0",review="#e4eff1",decide="#f5cf93")
    lookup={n["id"]:n for n in spec["nodes"]}
    all_nodes=set(lookup)
    incoming={n:[] for n in all_nodes}
    for a,b in spec["edges"]:
        incoming[b].append(a)
    lines=['digraph {rankdir=LR;graph [dpi=180,bgcolor=white,compound=true]; node [shape=box,style="rounded,filled",fontname=Helvetica,fontsize=11,color="#426875"];edge [color="#536e78",arrowsize=.62];']
    reps={}
    for n in spec["nodes"]:
        uid=n["id"];members=n["models"]
        role="decide" if uid==spec["output"] else "review" if incoming[uid] else "propose"
        physical=[f"{uid}_{i}" for i in range(len(members))]
        if len(members)>1:
            lines.append(f'subgraph cluster_{uid} {{label="Committee {uid}";style="rounded";color="#829fa1";')
        for name,model in zip(physical,members):
            lines.append(f'{name} [label="{MODEL_NAMES[POOL.index(model)]}",fillcolor="{colors[role]}"];')
        if len(members)>1:
            rep=uid+"_out"
            combiner=MODEL_NAMES[POOL.index(n["combiner"])]
            lines.append(f'{rep} [label="Combine\\n{combiner}",fillcolor="#f5cf93"];')
            lines.extend(f"{v}->{rep};" for v in physical)
            lines.append("}")
        else:rep=physical[0]
        reps[uid]=(physical,rep)
    for a,b in spec["edges"]:
        lines.extend(f'{reps[a][1]}->{member};' for member in reps[b][0])
    lines.append("}")
    target=DATA/"committee-example.png"
    subprocess.run(["dot","-Tpng","-o",str(target)],input="\n".join(lines).encode(),check=True)


def committee_detail(row):
    spec = row["logical_graph"]
    committee = max(spec["nodes"], key=lambda n: len(n["models"]))
    members = committee["models"]
    parents = [a for a, b in spec["edges"] if b == committee["id"]]
    assert len(parents) == 1
    parent = next(n for n in spec["nodes"] if n["id"] == parents[0])
    names = dict(zip(POOL, MODEL_NAMES))
    lines = [
        'digraph { graph [rankdir=LR,bgcolor=white,dpi=320,ranksep=.42,nodesep=.14];',
        'node [shape=box,style="rounded,filled",fontname=Helvetica,fontsize=13,margin=".13,.09",color="#365963"];',
        'edge [color="#49636a",arrowsize=.7];',
        f'draft [label="Draft\\n{names[parent["models"][0]]}",fillcolor="#cbe5e0"];',
        f'combine [label="Combine replies\\n{names[committee["combiner"]]}",fillcolor="#f5cf93"];',
    ]
    for i, model in enumerate(members):
        lines += [f'm{i} [label="{names[model]}",fillcolor="#e4eff1"];', f'draft -> m{i} -> combine;']
    lines.append("}")
    subprocess.run(["dot","-Tpng","-o",str(DATA/"committee-detail.png")],
                   input="\n".join(lines).encode(), check=True)


def literature_figure(rows):
    fig, axes = plt.subplots(2, 3, figsize=(6.6, 4.6))
    fig.subplots_adjust(left=.02, right=.98, top=.88, bottom=.03, hspace=.42, wspace=.16)
    for ax, family in zip(axes.flat, LITERATURE, strict=True):
        variants = sorted((g for g in rows if g["family"] == family and g["placement"] == "mixed"),
                          key=lambda g: (len(g["nodes"]), g["shape"]))
        graph = variants[len(variants)//2]
        ax.imshow(drawing(graph))
        ax.axis("off")
        box = ax.get_subplotspec().get_position(fig)
        fig.text((box.x0 + box.x1)/2, box.y1 + .015, family.replace("-", " ").capitalize(),
                 fontsize=9, weight="semibold", ha="center")
    fig.savefig(DATA/"literature-families.png", dpi=320, bbox_inches="tight", pad_inches=.05)
    plt.close(fig)


def render():
    rows=[json.loads(s) for s in (DATA/"dataset.jsonl").read_text().splitlines()]
    literature_figure(rows)
    groups=defaultdict(lambda:defaultdict(dict))
    for r in rows:
        suffix=r["id"][len(r["shape"])+1:]
        groups[r["family"]][r["shape"]][suffix]=r
    with PdfPages(DATA/"topology-atlas.pdf") as pdf, ThreadPoolExecutor(max_workers=4) as pool:
        for family,shapes in sorted(groups.items()):
            group=sorted(shapes.items(),key=lambda pair:(pair[1]["a"]["split"]=="test",pair[0]))
            for variant in ("a","committee"):
                diagrams=list(pool.map(drawing,[placements[variant] for _,placements in group]))
                for start in (0,8):
                    fig=plt.figure(figsize=(12,8.5))
                    fig.text(.04,.95,family.replace("-"," ").title(),size=22,weight="bold",color="#163b49")
                    subtitle=("One call per logical node. Scores are correct answers out of 56 development questions."
                              if variant=="a" else "Committee placements. Each circle is one member or combiner call. Scores are correct answers out of 56.")
                    fig.text(.04,.907,subtitle,size=11)
                    grid=fig.add_gridspec(2,4,left=.04,right=.96,bottom=.10,top=.78,wspace=.24,hspace=.62)
                    for j,(shape,placements) in enumerate(group[start:start+8]):
                        r=placements[variant];ax=fig.add_subplot(grid[j//4,j%4]);ax.imshow(diagrams[start+j]);ax.set_axis_off()
                        coords=grid[j//4,j%4].get_position(fig)
                        suffix=("fresh " if shape.startswith("fresh-") else "")+shape.rsplit("-",1)[-1]
                        if variant=="a":
                            a,b,m=(placements[k]["measurements"]["dev"]["correct"] for k in ("a","b","mixed"))
                            uni=[v["measurements"]["dev"]["correct"] for k,v in placements.items() if k.startswith("uniform-")]
                            text=f"A {a}  ·  B {b}  ·  Mixed {m}\nUniform scores {min(uni)}–{max(uni)}"
                        else:
                            text=f'{len(r["nodes"])} calls · {r["measurements"]["dev"]["correct"]}/56 correct'
                        fig.text((coords.x0+coords.x1)/2,coords.y1+.012,f'{suffix} ({r["split"]})\n{text}',ha="center",size=9.5)
                    fig.text(.04,.036,"Teal = independent proposal     •     Pale blue = review     •     Gold = final answer",size=10)
                    pdf.savefig(fig);plt.close(fig)
    example=groups["fork-join"]["fresh-fork-join-01"]
    committee_example(example["committee"])
    committee_detail(example["committee"])
    order=[f"uniform-{i+1}" for i in range(8)]+["a","b","mixed","committee"]
    titles=list(MODEL_NAMES)+["Small placement A","Small placement B","Mixed placement","Committee placement"]
    correct=[example[k]["measurements"]["dev"]["correct"] for k in order]
    fig,ax=plt.subplots(figsize=(7.3,4.2))
    bars=ax.barh(titles,correct,color=["#477a83"]*8+["#a06a2e"]*4)
    ax.bar_label(bars,padding=3);ax.invert_yaxis();ax.set_xlim(0,max(correct)*1.17)
    ax.set_xlabel("Correct final answers out of 56 development questions")
    ax.spines[["top","right"]].set_visible(False)
    fig.tight_layout();fig.savefig(DATA/"placement-example.png",dpi=180);plt.close(fig)


if __name__=="__main__":
    render()
