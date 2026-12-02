"""Fit or apply graph-only regressors for expected final-answer accuracy."""
import argparse
from collections import Counter
import csv
import json
from pathlib import Path

import joblib
import networkx as nx
import numpy as np
from scipy.stats import spearmanr
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import Ridge
from sklearn.model_selection import GridSearchCV, GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from design import MODELS, ROOT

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

def records(panel):
    return [json.loads(line) for line in (ROOT/f"results/{panel}/labels.jsonl").read_text().splitlines()]

def fit(rows, y, groups):
    forest = ExtraTreesRegressor(n_estimators=180,random_state=5937,n_jobs=2)
    learners = [
        ("Mean","mean",DummyRegressor(),{}),
        ("Final model","readout",Ridge(),{"alpha":[.1,1,10]}),
        ("Model counts + final","models",Ridge(),{"alpha":[1,10,100]}),
        ("Structure only","structure",Ridge(),{"alpha":[1,10,100]}),
        ("Graph ridge","full",Ridge(),{"alpha":[1,10,100,1000]}),
        ("Graph extra trees","full",forest,{"min_samples_leaf":[1,3,8],"max_features":[.6,1.0]}),
    ]
    for name,view,est,grid in learners:
        pipeline = Pipeline([("vector", DictVectorizer(sparse=False)),("scale", StandardScaler()),("model",est)])
        search = GridSearchCV(pipeline, {"model__"+k:v for k,v in grid.items()},
                              scoring="neg_mean_absolute_error",cv=GroupKFold(n_splits=5),refit=True)
        search.fit([features(r,view) for r in rows],y,groups=groups)
        yield name,view,search

def compare(prediction, baseline, y, groups):
    # Both placements share a shape. Resample or sign-flip the paired shape mean.
    delta = abs(baseline-y)-abs(prediction-y)
    means = np.array([delta[groups==g].mean() for g in sorted(set(groups))])
    rng = np.random.default_rng(5937)
    draws = rng.choice(means,(20000,len(means)),replace=True).mean(axis=1)
    perm = (rng.choice([-1,1],(20000,len(means)))*means).mean(axis=1)
    return dict(mae_improvement_pp=float(means.mean()),ci95_pp=np.quantile(draws,[.025,.975]).tolist(),
                paired_p=float((1+(abs(perm)>=abs(means.mean())-1e-12).sum())/(1+len(perm))))

def write_csv(path, rows):
    with path.open("w",newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

def train():
    graphs={r["id"]:r for r in map(json.loads,(ROOT/"data/topologies.jsonl").read_text().splitlines())}
    dev=records("dev")
    teaching=[r for r in dev if r["split"]=="train"]
    testing=[r for r in dev if r["split"]=="test"]
    field=records("field")
    assert {r["shape"] for r in teaching}.isdisjoint({r["shape"] for r in testing})
    assert {r["graph"] for r in field}=={r["graph"] for r in testing}
    learners=list(fit([graphs[r["graph"]] for r in teaching],
                      [100*r["accuracy"] for r in teaching],[r["shape"] for r in teaching]))
    best_name, best_view, best = max(learners, key=lambda t:t[2].best_score_)
    joblib.dump((best_name,best_view,best.best_estimator_),ROOT/"results/predictor.joblib")
    graph_name, graph_view, graph_model = max((t for t in learners if t[1]=="full"),key=lambda t:t[2].best_score_)
    joblib.dump((graph_name,graph_view,graph_model.best_estimator_),ROOT/"results/graph-predictor.joblib")
    summary, predictions, tests = [], [], {}
    for panel, rows in [("Arena dev holdout",testing),("Facilities transfer",field)]:
        y=np.array([100*r["accuracy"] for r in rows])
        estimates={}
        for name,view,search in learners:
            pred=search.predict([features(graphs[r["graph"]],view) for r in rows]).clip(0,100)
            estimates[name]=pred
            rho=float(spearmanr(y,pred).statistic) if np.ptp(pred)>1e-9 and np.ptp(y)>0 else None
            summary.append(dict(panel=panel,model=name,cv_mae_pp=-search.best_score_,mae_pp=np.mean(abs(pred-y)),
                                rmse_pp=np.sqrt(np.mean((pred-y)**2)),spearman=rho,
                                parameters=json.dumps(search.best_params_)))
            predictions.extend(dict(panel=panel,graph=r["graph"],model=name,actual_pct=a,estimate_pct=p)
                               for r,a,p in zip(rows,y,pred))
        groups=np.array([r["shape"] for r in rows])
        tests[panel]={base:compare(estimates[best_name],estimates[base],y,groups)
                      for base in ("Mean","Final model") if base!=best_name}
    write_csv(ROOT/"results/model-comparison.csv",summary)
    write_csv(ROOT/"results/predictions.csv",predictions)
    plot_estimates(predictions,best_name)
    report=dict(selected=best_name,selected_graph_model=graph_name,selection="lowest 5-fold grouped training MAE",paired_comparisons=tests)
    (ROOT/"results/evaluation.json").write_text(json.dumps(report,indent=2)+"\n")
    print(json.dumps(report,indent=2))

def plot_estimates(rows, name):
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator

    fig, axes = plt.subplots(1, 2, figsize=(9, 4.3), sharex=True, sharey=True)
    selected = [r for r in rows if r["model"] == name]
    values = [r[k] for r in selected for k in ("actual_pct", "estimate_pct")]
    lo = max(0, 5 * np.floor((min(values)-2)/5))
    hi = min(100, 5 * np.ceil((max(values)+2)/5))
    for ax, panel in zip(axes, ("Arena dev holdout", "Facilities transfer")):
        pairs = Counter((r["actual_pct"], r["estimate_pct"]) for r in selected if r["panel"] == panel)
        ax.plot([lo, hi], [lo, hi], linestyle="--", linewidth=1, color="#616770")
        x, y = zip(*pairs)
        ax.scatter(x, y, s=[22*n for n in pairs.values()], alpha=.68, color="#12666a", edgecolors="white")
        ax.set(title=panel, xlabel="Measured accuracy (%)", xlim=(lo, hi), ylim=(lo, hi), aspect="equal")
        ax.xaxis.set_major_locator(MaxNLocator(5))
        ax.grid(alpha=.15)
    axes[0].set_ylabel("Predicted accuracy (%)")
    fig.suptitle(f"{name} on 24 unseen wiring diagrams, two placements each")
    fig.text(.5, .025, "Dashed line indicates exact agreement. Point area counts overlapping configurations.",
             ha="center", fontsize=9)
    fig.tight_layout(rect=(0,.065,1,.96))
    fig.savefig(ROOT/"results/accuracy-estimates.png", dpi=170)
    plt.close(fig)

if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--graph",help="catalog ID or path to a new graph JSON")
    parser.add_argument("--graph-aware",action="store_true",help="apply the best joint graph/model regressor")
    inputs=parser.add_mutually_exclusive_group()
    inputs.add_argument("--query",help="estimate correctness for a supplied query")
    inputs.add_argument("--workload",type=Path,help="estimate accuracy on a JSON list of prompts")
    args=parser.parse_args()
    if not args.graph and (args.query is not None or args.workload):
        parser.error("supply --graph for inference")
    if args.graph:
        path=Path(args.graph)
        if path.is_file():
            graph=json.loads(path.read_text())
        else:
            graph=next((r for r in map(json.loads,(ROOT/"data/topologies.jsonl").read_text().splitlines())
                        if r["id"]==args.graph),None)
            if graph is None:
                expanded=ROOT/"data/mixed-topologies.jsonl"
                if expanded.is_file():
                    graph=next((r for r in map(json.loads,expanded.read_text().splitlines())
                                if r["id"]==args.graph),None)
            if graph is None:
                parser.error("unknown graph")
        if args.query is not None or args.workload or any(n["model"] not in MODELS for n in graph["nodes"]):
            from query_study import estimate
            estimate(graph,args.query,args.workload)
            parser.exit()
        name,view,model=joblib.load(ROOT/"results"/("graph-predictor.joblib" if args.graph_aware else "predictor.joblib"))
        estimate=float(np.clip(model.predict([features(graph,view)])[0],0,100))
        print(f"{name} estimates {estimate:.2f}% accuracy on the Arena development workload.")
    else:
        train()
